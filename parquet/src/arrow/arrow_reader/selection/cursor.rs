// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Execution time iteration over a [`RowSelection`].
//!
//! A [`ReadPlan`](crate::arrow::arrow_reader::ReadPlan) resolves a
//! [`RowSelectionPolicy`] into a [`RowSelectionStrategy`] and builds the
//! matching [`RowSelectionCursor`], which keeps the per-reader position while
//! the selection itself stays immutable.

use super::{RowSelection, RowSelector};
use crate::errors::ParquetError;
use arrow_array::BooleanArray;
use arrow_buffer::BooleanBuffer;
use arrow_buffer::bit_chunk_iterator::BitChunks;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

/// Policy for picking a strategy to materialize [`RowSelection`] during execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowSelectionPolicy {
    /// Use a queue of [`RowSelector`] values
    Selectors,
    /// Use a boolean mask to materialize the selection
    Mask,
    /// Choose between [`Self::Mask`] and [`Self::Selectors`] based on selector density
    Auto {
        /// Average selector length below which masks are preferred
        threshold: usize,
    },
}

impl Default for RowSelectionPolicy {
    fn default() -> Self {
        Self::Auto { threshold: 32 }
    }
}

impl RowSelectionPolicy {
    /// Resolve this policy for a selection without changing its backing.
    pub(crate) fn resolve(self, selection: Option<&RowSelection>) -> RowSelectionStrategy {
        match self {
            Self::Selectors => RowSelectionStrategy::Selectors,
            Self::Mask => RowSelectionStrategy::Mask,
            Self::Auto { threshold } => selection
                .map(|selection| selection.auto_selection_strategy(threshold))
                .unwrap_or(RowSelectionStrategy::Selectors),
        }
    }

    /// Materialize a selection according to this policy, preserving its full
    /// length, including trailing skips needed for selection composition.
    pub(crate) fn apply(self, selection: RowSelection) -> RowSelection {
        match (
            self.resolve(Some(&selection)),
            selection.as_mask().is_some(),
        ) {
            (RowSelectionStrategy::Mask, true) | (RowSelectionStrategy::Selectors, false) => {
                selection
            }
            (RowSelectionStrategy::Mask, false) => selection.force_mask(),
            (RowSelectionStrategy::Selectors, true) => {
                RowSelection::from(Vec::<RowSelector>::from(selection))
            }
        }
    }
}

/// Fully resolved strategy for materializing [`RowSelection`] during execution.
///
/// This is determined by [`RowSelectionPolicy`], including selector density for
/// [`RowSelectionPolicy::Auto`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RowSelectionStrategy {
    /// Use a queue of [`RowSelector`] values
    Selectors,
    /// Use a boolean mask to materialize the selection
    Mask,
}

impl RowSelectionStrategy {
    /// Build a cursor using this strategy. The selection must be trimmed of
    /// trailing skips before constructing a mask cursor.
    pub(crate) fn build_cursor(
        self,
        selection: RowSelection,
        loaded_row_ranges: Option<Arc<LoadedRowRanges>>,
    ) -> RowSelectionCursor {
        match self {
            Self::Mask => RowSelectionCursor::new_mask_from_buffer(
                selection.into_boolean_buffer(),
                loaded_row_ranges,
            ),
            Self::Selectors => RowSelectionCursor::new_selectors(selection.into()),
        }
    }
}

/// Cursor for iterating a [`RowSelection`] during execution within a
/// [`ReadPlan`](crate::arrow::arrow_reader::ReadPlan).
///
/// This keeps per-reader state such as the current position and delegates the
/// actual storage strategy to the internal `RowSelectionInner`.
#[derive(Debug)]
pub enum RowSelectionCursor {
    /// Reading all rows
    All,
    /// Use a bitmask to back the selection (dense selections)
    Mask(MaskCursor),
    /// Use a queue of selectors to back the selection (sparse selections)
    Selectors(SelectorsCursor),
}

impl RowSelectionCursor {
    /// Create a [`MaskCursor`] cursor backed by an existing bitmask.
    pub(crate) fn new_mask_from_buffer(
        mask: BooleanBuffer,
        loaded_row_ranges: Option<Arc<LoadedRowRanges>>,
    ) -> Self {
        debug_assert!(
            mask.is_empty() || mask.value(mask.len() - 1),
            "Mask selections must not end with a skip"
        );
        Self::Mask(MaskCursor {
            mask,
            position: 0,
            loaded_row_ranges,
        })
    }

    /// Create a [`RowSelectionCursor::Selectors`] from the provided selectors
    pub(crate) fn new_selectors(selectors: Vec<RowSelector>) -> Self {
        Self::Selectors(SelectorsCursor {
            selectors: selectors.into(),
            position: 0,
        })
    }

    /// Create a cursor that selects all rows
    pub(crate) fn new_all() -> Self {
        Self::All
    }
}

/// Ends the batches that a [`ParquetRecordBatchReader`] returns where decoded batches of its
/// columns end (see [`ArrayReader::batch_rows`]), so that none of those is split between two of
/// them: it would be copied in pieces, and joined with a piece of the next.
///
/// [`ParquetRecordBatchReader`]: crate::arrow::arrow_reader::ParquetRecordBatchReader
/// [`ArrayReader::batch_rows`]: crate::arrow::array_reader::ArrayReader::batch_rows
#[derive(Debug)]
pub(crate) struct BatchEnds {
    /// The rows to return at most.
    batch_size: usize,
    /// The rows of a decoded batch, if there are such.
    decoded: Option<usize>,
    /// The end of the decoded batch that rows were last read of.
    end: usize,
}

impl BatchEnds {
    pub(crate) fn new(batch_size: usize, decoded: Option<usize>) -> Self {
        Self {
            batch_size,
            decoded: decoded.filter(|&rows| rows > 0),
            end: 0,
        }
    }

    /// How many selected rows to read next, of those from `start` on, which is one, and the row
    /// to stop before, behind the `read` ones of this batch. `None` if the batch is to end here:
    /// it is full, or the next decoded batch, of which `selected_until(end)` rows are selected
    /// from `start` to its end, does not fit in it.
    pub(crate) fn next(
        &mut self,
        start: usize,
        read: usize,
        selected_until: impl FnOnce(usize) -> usize,
    ) -> Option<(usize, usize)> {
        let room = self.batch_size - read;
        let Some(decoded) = self.decoded else {
            return (room > 0).then_some((room, usize::MAX));
        };
        if start >= self.end {
            let end = (start / decoded + 1) * decoded;
            if read > 0 && selected_until(end) > room {
                return None;
            }
            self.end = end;
        }
        (room > 0).then_some((room, self.end))
    }
}

/// Cursor for iterating a selector-backed [`RowSelection`]
///
/// This is best for sparse selections where large contiguous
/// blocks of rows are selected or skipped.
#[derive(Debug)]
pub struct SelectorsCursor {
    selectors: VecDeque<RowSelector>,
    /// Current absolute offset into the selection
    position: usize,
}

impl SelectorsCursor {
    /// Returns `true` when no further rows remain
    pub fn is_empty(&self) -> bool {
        self.selectors.is_empty()
    }

    /// How many rows are selected before the row `end`.
    fn selected_until(&self, end: usize) -> usize {
        let (mut position, mut selected) = (self.position, 0);
        for selector in &self.selectors {
            let rows = selector.row_count.min(end.saturating_sub(position));
            if rows == 0 && selector.row_count > 0 {
                break;
            }
            selected += if selector.skip { 0 } else { rows };
            position += selector.row_count;
        }
        selected
    }

    /// Returns how many rows to read next, behind `read` rows of the batch that `ends` ends, and
    /// moves past them. The next selector must select rows. `None` if the batch ends here.
    pub(crate) fn next_rows(&mut self, ends: &mut BatchEnds, read: usize) -> Option<usize> {
        let start = self.position;
        let (room, end) = ends.next(start, read, |end| self.selected_until(end))?;
        let rows = room.min(end - start);
        let selector = self.next_selector();
        if selector.row_count <= rows {
            return Some(selector.row_count);
        }
        self.return_selector(RowSelector::select(selector.row_count - rows));
        Some(rows)
    }

    /// Whether the next rows are selected ones.
    pub(crate) fn selects_next(&self) -> bool {
        self.selectors
            .front()
            .is_some_and(|selector| !selector.skip && selector.row_count > 0)
    }

    /// Return the next [`RowSelector`]
    pub(crate) fn next_selector(&mut self) -> RowSelector {
        let selector = self.selectors.pop_front().unwrap();
        self.position += selector.row_count;
        selector
    }

    /// Return a selector to the front, rewinding the position
    pub(crate) fn return_selector(&mut self, selector: RowSelector) {
        self.position = self.position.saturating_sub(selector.row_count);
        self.selectors.push_front(selector);
    }
}

/// Cursor for iterating a mask-backed [`RowSelection`]
///
/// This is best for dense selections where there are many small skips
/// or selections. For example, selecting every other row.
///
/// When page pruning produces sparse column data, `loaded_row_ranges` limits
/// each decoded chunk to rows whose pages are loaded for every projected leaf.
/// For example, two projected columns can have different page boundaries:
///
/// ```text
/// Row ranges:       [0, 4) [4, 6) [6, 8) [8, 10) [10, 12)
/// Selection mask:   1000   00     00     00      01
/// Column A pages:   loaded | missing [4, 8) | loaded [8, 12)
/// Column B pages:   loaded [0, 6) | missing [6, 10) | loaded
/// LoadedRowRanges:  [0, 4)                         [10, 12)
/// ```
///
/// The first chunk decodes `[0, 1)` with mask `1`. The next chunk skips to row
/// 11 and decodes `[11, 12)` with mask `1`. When loaded ranges are present,
/// every returned chunk ends at a selected row and never includes trailing
/// unselected rows. [`ParquetRecordBatchReader`] still accumulates both chunks
/// and applies the combined mask `11` once.
///
/// [`ParquetRecordBatchReader`]: crate::arrow::arrow_reader::ParquetRecordBatchReader
#[derive(Debug)]
pub struct MaskCursor {
    mask: BooleanBuffer,
    /// Current absolute offset into the selection
    position: usize,
    /// Row ranges whose backing pages are loaded for every projected column.
    loaded_row_ranges: Option<Arc<LoadedRowRanges>>,
}

impl MaskCursor {
    /// Returns `true` when no further rows remain
    pub fn is_empty(&self) -> bool {
        self.position >= self.mask.len()
    }

    /// Advance through the mask representation, producing the next chunk summary
    pub fn next_mask_chunk(&mut self, batch_size: usize) -> Option<MaskChunk> {
        if self.is_empty() {
            return None;
        }

        Some(self.next_mask_chunk_non_empty(batch_size))
    }

    /// Produces the next chunk for a non-empty, trailing-skip-free mask.
    fn next_mask_chunk_non_empty(&mut self, batch_size: usize) -> MaskChunk {
        debug_assert!(!self.is_empty());
        let mask_start = self.next_selected_row().unwrap_or(self.mask.len());
        debug_assert!(
            mask_start < self.mask.len(),
            "ReadPlan must remove trailing skips from Mask selections"
        );
        self.scan_chunk(mask_start, self.mask.len(), batch_size)
    }

    /// Find the first selected row without inspecting every skipped bit.
    fn next_selected_row(&self) -> Option<usize> {
        let chunks = BitChunks::new(
            self.mask.values(),
            self.mask.offset() + self.position,
            self.mask.len() - self.position,
        );
        chunks.iter_padded().enumerate().find_map(|(idx, word)| {
            (word != 0).then(|| self.position + idx * 64 + word.trailing_zeros() as usize)
        })
    }

    /// Count whole words until the batch is full or the loaded range ends.
    /// `BitChunks` normalizes words to little-endian and masks the remainder,
    /// so padding and bits in an unloaded page cannot contribute to the count.
    // Keep the scanning loop out of the reader's selection dispatch.
    #[inline(never)]
    fn scan_chunk(&mut self, mask_start: usize, end: usize, batch_size: usize) -> MaskChunk {
        let chunks = BitChunks::new(
            self.mask.values(),
            self.mask.offset() + mask_start,
            end - mask_start,
        );
        let mut selected_rows = 0;
        let mut chunk_end = mask_start;

        if batch_size > 0 {
            for (idx, mut word) in chunks.iter_padded().enumerate() {
                let count = word.count_ones() as usize;
                if count == 0 {
                    continue;
                }

                let remaining = batch_size - selected_rows;
                let last_bit = if count <= remaining {
                    selected_rows += count;
                    63 - word.leading_zeros() as usize
                } else {
                    // Only the final word needs individual set-bit selection.
                    for _ in 1..remaining {
                        word &= word - 1;
                    }
                    selected_rows = batch_size;
                    word.trailing_zeros() as usize
                };
                chunk_end = mask_start + idx * 64 + last_bit + 1;
                if selected_rows == batch_size {
                    break;
                }
            }
        }

        let initial_skip = mask_start - self.position;
        // Stop immediately after the last selected row. Unset bits at the
        // end of a loaded range belong to the next chunk's initial skip.
        self.position = chunk_end;
        MaskChunk {
            initial_skip,
            chunk_rows: chunk_end - mask_start,
            selected_rows,
            mask_start,
        }
    }

    /// Returns the next non-empty mask chunk without crossing an unloaded row range.
    /// When loaded ranges are present, every returned chunk ends immediately after a
    /// selected row and therefore never contains trailing unselected rows. Those rows
    /// remain for the next call's initial skip.
    ///
    /// The [`ReadPlan`](crate::arrow::arrow_reader::ReadPlan) removes trailing
    /// skips before constructing this cursor. Callers therefore only invoke
    /// this method for a non-empty mask that has another selected row.
    ///
    /// Reads behind `read` rows of the batch that `ends` ends. `None` if that is before the next
    /// selected row. The chunk has at most `max_rows` rows, which must not be 0, selected or not.
    pub(crate) fn next_chunk(
        &mut self,
        ends: &mut BatchEnds,
        read: usize,
        max_rows: usize,
    ) -> Result<Option<MaskChunk>, ParquetError> {
        debug_assert!(!self.is_empty());

        let mask_start = self.next_selected_row().ok_or_else(|| {
            ParquetError::General(
                "Internal Error: Mask cursor reached the end without finding a selected row; \
                 ReadPlan must remove trailing skips"
                    .to_string(),
            )
        })?;
        let selected_until = |end: usize| {
            let end = end.min(self.mask.len());
            self.mask
                .slice(mask_start, end - mask_start)
                .count_set_bits()
        };
        let Some((rows, mut end)) = ends.next(mask_start, read, selected_until) else {
            return Ok(None);
        };

        if let Some(ranges) = &self.loaded_row_ranges {
            let loaded_end = ranges.end_containing(mask_start).ok_or_else(|| {
                ParquetError::General(format!(
                    "Internal Error: selected row {mask_start} has no loaded page range"
                ))
            })?;
            end = end.min(loaded_end);
        }

        Ok(Some(
            self.scan_chunk(
                mask_start,
                end.min(self.mask.len())
                    .min(mask_start.saturating_add(max_rows)),
                rows,
            ),
        ))
    }

    /// Materialise the boolean values for a mask-backed chunk
    pub fn mask_values_for(&self, chunk: &MaskChunk) -> Result<BooleanArray, ParquetError> {
        if chunk.mask_start.saturating_add(chunk.chunk_rows) > self.mask.len() {
            return Err(ParquetError::General(
                "Internal Error: MaskChunk exceeds mask length".to_string(),
            ));
        }
        Ok(BooleanArray::from(
            self.mask.slice(chunk.mask_start, chunk.chunk_rows),
        ))
    }
}

/// Result of computing the next chunk to read when using a [`MaskCursor`]
#[derive(Debug)]
pub struct MaskChunk {
    /// Number of leading rows to skip before reaching selected rows
    pub initial_skip: usize,
    /// Total rows covered by this chunk (selected + skipped)
    pub chunk_rows: usize,
    /// Rows actually selected within the chunk
    pub selected_rows: usize,
    /// Starting offset within the mask where the chunk begins
    pub mask_start: usize,
}

/// Row ranges whose backing pages are loaded for every projected column.
#[derive(Clone, Debug)]
pub(crate) struct LoadedRowRanges(Vec<Range<usize>>);

impl LoadedRowRanges {
    pub(crate) fn from_selection(selection: RowSelection) -> Self {
        let selectors: Vec<RowSelector> = selection.into();
        let mut position = 0;
        let ranges = selectors
            .into_iter()
            .filter_map(|selector| {
                let start = position;
                position += selector.row_count;
                (!selector.skip).then_some(start..position)
            })
            .collect();
        Self(ranges)
    }

    fn end_containing(&self, row: usize) -> Option<usize> {
        let idx = self.0.partition_point(|range| range.end <= row);
        self.0
            .get(idx)
            .filter(|range| range.start <= row)
            .map(|range| range.end)
    }

    #[cfg(test)]
    pub(crate) fn ranges(&self) -> &[Range<usize>] {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    /// The next chunk of a batch of its own, of up to `batch_size` rows.
    fn next_chunk(cursor: &mut MaskCursor, batch_size: usize) -> Result<MaskChunk, ParquetError> {
        let chunk = cursor.next_chunk(&mut BatchEnds::new(batch_size, None), 0, usize::MAX)?;
        Ok(chunk.expect("rows fit in an empty batch"))
    }

    /// Compare chunks with the selected row positions, independently of how
    /// the cursor scans the bitmap. A chunk may consume at most `batch_size`
    /// selected rows and may not leave the loaded range containing its first.
    fn assert_mask_chunks(mask: BooleanBuffer, loaded: Option<LoadedRowRanges>, batch_size: usize) {
        let selected: Vec<_> = (0..mask.len()).filter(|&row| mask.value(row)).collect();
        let loaded = loaded.map(Arc::new);
        let selection = RowSelection::from_boolean_buffer(mask).trim();
        let RowSelectionCursor::Mask(mut cursor) =
            RowSelectionStrategy::Mask.build_cursor(selection, loaded.clone())
        else {
            unreachable!()
        };
        let mut next = 0;
        let mut position = 0;
        while next < selected.len() {
            let first = selected[next];
            let end = loaded
                .as_ref()
                .map_or(usize::MAX, |ranges| ranges.end_containing(first).unwrap());
            let count = selected[next..]
                .iter()
                .take(batch_size)
                .take_while(|&&row| row < end)
                .count();
            let last = selected[next + count - 1];
            let chunk = next_chunk(&mut cursor, batch_size).unwrap();
            assert_eq!(chunk.initial_skip, first - position);
            assert_eq!(chunk.mask_start, first);
            assert_eq!(chunk.chunk_rows, last + 1 - first);
            assert_eq!(chunk.selected_rows, count);
            assert_eq!(cursor.position, last + 1);
            let values = cursor.mask_values_for(&chunk).unwrap();
            assert_eq!(values.true_count(), count);
            assert!(values.value(0));
            assert!(values.value(values.len() - 1));
            next += count;
            position = last + 1;
        }
        assert!(cursor.is_empty());
        assert!(cursor.next_mask_chunk(batch_size).is_none());
    }

    #[test]
    fn test_mask_chunks_sparse_aligned_words() {
        // Distinct byte positions expose native-endian word interpretation
        // on big-endian platforms. Both selections must form one-row chunks.
        let mask = BooleanBuffer::from_iter((0..256).map(|row| row == 0 || row == 255));
        assert_mask_chunks(mask, None, 1);
    }

    #[test]
    fn test_mask_chunks_word_boundaries_and_offsets() {
        use rand::{RngExt, SeedableRng, rngs::StdRng};

        for len in [0, 1, 7, 8, 63, 64, 65, 127, 128, 129, 511, 2049] {
            for offset in [0, 1, 3, 7, 8, 31, 63, 64, 65] {
                for pattern in 0..7 {
                    let mut rng = StdRng::seed_from_u64(42);
                    let mask = BooleanBuffer::from_iter((0..offset + len + 64).map(|row| {
                        if !(offset..offset + len).contains(&row) {
                            // Set padding on both sides to catch reads outside
                            // the logical slice, including its final word.
                            return true;
                        }
                        let row = row - offset;
                        match pattern {
                            0 => false,
                            1 => true,
                            2 => row % 2 == 0,
                            3 => row % 129 == 128,
                            4 => rng.random_bool(0.1),
                            5 => rng.random_bool(0.5),
                            _ => rng.random_bool(0.9),
                        }
                    }))
                    .slice(offset, len);
                    for batch_size in [1, 2, 3, 63, 64, 65, 1024] {
                        assert_mask_chunks(mask.clone(), None, batch_size);
                    }
                }
            }
        }
    }

    #[test]
    fn test_mask_chunks_loaded_ranges_word_boundaries() {
        for page_rows in [1, 31, 63, 64, 65, 127, 257] {
            let len = page_rows * 7 + 13;
            let ranges: Vec<_> = (0..len)
                .step_by(page_rows)
                .enumerate()
                .filter(|(page, _)| page % 3 != 1)
                .map(|(_, start)| start..(start + page_rows).min(len))
                .collect();
            let loaded = LoadedRowRanges::from_selection(RowSelection::from_consecutive_ranges(
                ranges.iter().cloned(),
                len,
            ));
            for offset in [0, 1, 3, 7, 31, 63, 64, 65] {
                for pattern in 0..4 {
                    let mask = BooleanBuffer::from_iter((0..offset + len + 64).map(|row| {
                        if !(offset..offset + len).contains(&row) {
                            return true;
                        }
                        let row = row - offset;
                        ranges.iter().any(|range| range.contains(&row))
                            && match pattern {
                                0 => true,
                                1 => row % 2 == 0,
                                // Leave an unset tail in every loaded range.
                                2 => row % page_rows == 0,
                                // Select directly on either side of page and
                                // word boundaries, including the final page.
                                _ => {
                                    row % page_rows == page_rows - 1
                                        || row % 64 == 0
                                        || row % 64 == 63
                                }
                            }
                    }))
                    .slice(offset, len);
                    for batch_size in [1, 2, 3, 63, 64, 65, 1024] {
                        assert_mask_chunks(mask.clone(), Some(loaded.clone()), batch_size);
                    }
                }
            }
        }
    }

    #[test]
    fn test_mask_chunk_does_not_read_selected_rows_outside_loaded_range() {
        let mut cursor = MaskCursor {
            mask: BooleanBuffer::new_set(130),
            position: 0,
            loaded_row_ranges: Some(Arc::new(LoadedRowRanges(vec![0..65, 66..130]))),
        };
        let chunk = next_chunk(&mut cursor, 1024).unwrap();
        assert_eq!(chunk.chunk_rows, 65);
        assert_eq!(chunk.selected_rows, 65);
        assert_eq!(cursor.position, 65);
        let err = next_chunk(&mut cursor, 1024).unwrap_err();
        assert!(
            err.to_string()
                .contains("selected row 65 has no loaded page range")
        );
        assert_eq!(cursor.position, 65);
    }

    #[test]
    fn selection_respects_policy() {
        let mask = BooleanBuffer::from(vec![true, true, false, false, true, true, false, false]);
        for (policy, expect_mask) in [
            (RowSelectionPolicy::Mask, true),
            (RowSelectionPolicy::Selectors, false),
            (RowSelectionPolicy::Auto { threshold: 1 }, false),
            (RowSelectionPolicy::Auto { threshold: 3 }, true),
        ] {
            for selection in [
                RowSelection::from_boolean_buffer(mask.clone()),
                RowSelection::from(vec![
                    RowSelector::select(2),
                    RowSelector::skip(2),
                    RowSelector::select(2),
                    RowSelector::skip(2),
                ]),
            ] {
                let selection = policy.apply(selection);
                assert_eq!(selection.as_mask().is_some(), expect_mask, "{policy:?}");
                assert_eq!(selection.into_boolean_buffer(), mask);
            }
        }
    }

    #[test]
    fn adaptive_selection_uses_selectors_for_long_runs() {
        let mask = BooleanBuffer::from_iter((0..1_024).map(|idx| (256..768).contains(&idx)));
        let selection =
            RowSelectionPolicy::default().apply(RowSelection::from_boolean_buffer(mask));
        assert!(selection.as_mask().is_none());
    }

    #[test]
    fn adaptive_selection_keeps_fragmented_masks() {
        let mask = BooleanBuffer::from_iter((0..1_024).map(|idx| idx % 2 == 0));
        let selection =
            RowSelectionPolicy::default().apply(RowSelection::from_boolean_buffer(mask));
        assert!(selection.as_mask().is_some());
    }

    #[test]
    fn test_loaded_mask_chunk_stops_at_trimmed_mask_end() {
        let loaded = LoadedRowRanges::from_selection(RowSelection::from_consecutive_ranges(
            std::iter::once(0..5),
            10,
        ));
        let RowSelectionCursor::Mask(mut cursor) = RowSelectionStrategy::Mask.build_cursor(
            RowSelection::from(vec![RowSelector::select(1)]),
            Some(loaded.into()),
        ) else {
            unreachable!()
        };

        let chunk = next_chunk(&mut cursor, 10).unwrap();
        assert_eq!(chunk.chunk_rows, 1);
        assert!(cursor.is_empty());
    }

    #[test]
    fn test_next_mask_chunk_until_cursor_is_empty() {
        let RowSelectionCursor::Mask(mut cursor) = RowSelectionStrategy::Mask.build_cursor(
            RowSelection::from(vec![
                RowSelector::skip(2),
                RowSelector::select(2),
                RowSelector::skip(1),
                RowSelector::select(1),
            ]),
            None,
        ) else {
            unreachable!()
        };

        let first = cursor.next_mask_chunk(2).unwrap();
        assert_eq!(first.initial_skip, 2);
        assert_eq!(first.chunk_rows, 2);
        assert_eq!(first.selected_rows, 2);

        let second = cursor.next_mask_chunk(2).unwrap();
        assert_eq!(second.initial_skip, 1);
        assert_eq!(second.chunk_rows, 1);
        assert_eq!(second.selected_rows, 1);

        assert!(cursor.next_mask_chunk(2).is_none());
    }

    /// The rows of each batch that a reader returns of `selection`, as [`BatchEnds`] ends them.
    fn batches(
        selection: &RowSelection,
        strategy: RowSelectionStrategy,
        batch_size: usize,
        decoded: Option<usize>,
        max_rows: usize,
    ) -> Vec<Vec<usize>> {
        let mut cursor = strategy.build_cursor(selection.clone().trim(), None);
        let mut batches = vec![];
        loop {
            let mut ends = BatchEnds::new(batch_size, decoded);
            let mut batch = vec![];
            match &mut cursor {
                RowSelectionCursor::Mask(cursor) => {
                    while batch.len() < batch_size && !cursor.is_empty() {
                        let chunk = cursor.next_chunk(&mut ends, batch.len(), max_rows).unwrap();
                        let Some(chunk) = chunk else { break };
                        assert!(chunk.chunk_rows <= max_rows);
                        let selected = cursor.mask_values_for(&chunk).unwrap();
                        let rows = selected.values().set_indices();
                        batch.extend(rows.map(|row| chunk.mask_start + row));
                    }
                }
                RowSelectionCursor::Selectors(cursor) => {
                    while batch.len() < batch_size && !cursor.is_empty() {
                        if cursor.selects_next() {
                            let start = cursor.position;
                            let Some(rows) = cursor.next_rows(&mut ends, batch.len()) else {
                                break;
                            };
                            batch.extend(start..start + rows);
                        } else {
                            cursor.next_selector();
                        }
                    }
                }
                RowSelectionCursor::All => unreachable!(),
            }
            if batch.is_empty() {
                return batches;
            }
            batches.push(batch);
        }
    }

    #[test]
    fn batches_end_where_decoded_batches_do() {
        let mut rng = StdRng::seed_from_u64(7);
        for case in 0..300 {
            let rows = rng.random_range(1..500);
            let (kept, batch_size) = ([0.02, 0.4, 0.9, 0.99, 1.0][case % 5], 32);
            let mask = BooleanBuffer::from_iter((0..rows).map(|_| rng.random_bool(kept)));
            let selected: Vec<usize> = mask.set_indices().collect();
            let selection = RowSelection::from_boolean_buffer(mask);
            for decoded in [None, Some(32), Some(20), Some(80)] {
                let [masked, selectors] =
                    [RowSelectionStrategy::Mask, RowSelectionStrategy::Selectors].map(|strategy| {
                        batches(&selection, strategy, batch_size, decoded, usize::MAX)
                    });
                assert_eq!(masked, selectors);
                for max_rows in [1, 7, 64] {
                    let mask = RowSelectionStrategy::Mask;
                    let short = batches(&selection, mask, batch_size, decoded, max_rows);
                    assert_eq!(masked, short);
                }
                assert_eq!(masked.concat(), selected);
                let Some(decoded) = decoded.filter(|&decoded| decoded <= batch_size) else {
                    let full = masked.iter().rev().skip(1);
                    assert!(decoded.is_some() || full.clone().all(|b| b.len() == batch_size));
                    continue;
                };
                for pair in masked.windows(2) {
                    let next = pair[1][0] / decoded;
                    // The next decoded batch is not split, and did not fit.
                    assert!(pair[0].last().unwrap() / decoded < next);
                    let rows = pair[1].iter().filter(|&row| row / decoded == next);
                    assert!(pair[0].len() + rows.count() > batch_size);
                }
            }
        }
    }
}
