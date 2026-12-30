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

//! [`DataRequest`] tracks and holds data needed to construct InMemoryRowGroups

use crate::arrow::ProjectionMask;
use crate::arrow::array_reader::SharedArrayReader;
use crate::arrow::arrow_reader::RowSelection;
use crate::arrow::in_memory_row_group::{
    ColumnChunkData, DecodedBatches, FetchRanges, InMemoryRowGroup,
};
use crate::arrow::schema::{ParquetField, ParquetFieldType};
use crate::errors::ParquetError;
use crate::file::metadata::ParquetMetaData;
use crate::file::page_cache::{ArrayCache, BatchKey, PageCache};
use crate::file::reader::ChunkReader;
use crate::util::push_buffers::PushBuffers;
use bytes::Bytes;
use std::ops::Range;
use std::sync::Arc;

/// Contains in-progress state to construct InMemoryRowGroups
///
/// See [`DataRequestBuilder`] for creating new requests
#[derive(Debug)]
pub(super) struct DataRequest {
    /// Any previously read column chunk data
    column_chunks: Vec<Option<Arc<ColumnChunkData>>>,
    /// The ranges of data that are needed next
    ranges: Vec<Range<u64>>,
    /// Optional page start offsets for each requested range. This is used
    /// to create the relevant InMemoryRowGroup
    page_start_offsets: Option<Vec<Option<Vec<u64>>>>,
    /// See [`InMemoryRowGroup::selected`].
    selected: Option<Arc<[usize]>>,
}

impl DataRequest {
    /// The column chunks read so far.
    pub(super) fn column_chunks(&self) -> &[Option<Arc<ColumnChunkData>>] {
        &self.column_chunks
    }

    /// return what ranges are still needed to satisfy this request. Returns an empty vec
    /// if all ranges are satisfied
    pub fn needed_ranges(&self, buffers: &PushBuffers) -> Vec<Range<u64>> {
        self.ranges
            .iter()
            .filter(|&range| !buffers.has_range(range))
            .cloned()
            .collect()
    }

    /// Returns the chunks from the buffers that satisfy this request
    fn get_chunks(&self, buffers: &PushBuffers) -> Result<Vec<Bytes>, ParquetError> {
        self.ranges
            .iter()
            .map(|range| {
                let length: usize = (range.end - range.start)
                    .try_into()
                    .expect("overflow for offset");
                // should have all the data due to the check above
                buffers.get_bytes(range.start, length).map_err(|e| {
                    ParquetError::General(format!(
                        "Internal Error missing data for range {range:?} in buffers: {e}",
                    ))
                })
            })
            .collect()
    }

    /// Create a new InMemoryRowGroup, and fill it with provided data
    ///
    /// Assumes that all needed data is present in the buffers
    /// and clears any explicitly requested ranges
    pub fn try_into_in_memory_row_group<'a>(
        self,
        row_group_idx: usize,
        row_count: usize,
        parquet_metadata: &'a ParquetMetaData,
        projection: &ProjectionMask,
        buffers: &mut PushBuffers,
        page_cache: Option<Arc<dyn PageCache>>,
    ) -> Result<InMemoryRowGroup<'a>, ParquetError> {
        let chunks = self.get_chunks(buffers)?;

        let Self {
            column_chunks,
            ranges,
            page_start_offsets,
            selected,
        } = self;

        let page_index = parquet_metadata.offset_indexes_for_row_group(row_group_idx);

        // Create an InMemoryRowGroup to hold the column chunks, this is a
        // temporary structure used to tell the ArrowReaders what pages are
        // needed for decoding
        let mut in_memory_row_group = InMemoryRowGroup {
            row_count,
            column_chunks,
            page_index,
            row_group_idx,
            metadata: parquet_metadata,
            page_cache,
            selected,
        };

        in_memory_row_group.fill_column_chunks(projection, page_start_offsets, chunks);
        in_memory_row_group.learn_page_locations();

        // Clear the ranges that were explicitly requested
        buffers.clear_ranges(&ranges);

        Ok(in_memory_row_group)
    }
}

/// Builder for [`DataRequest`]
pub(super) struct DataRequestBuilder<'a> {
    /// The row group index
    row_group_idx: usize,
    /// The number of rows in the row group
    row_count: usize,
    /// The batch size to read
    batch_size: usize,
    /// The parquet metadata
    parquet_metadata: &'a ParquetMetaData,
    /// The projection mask (which columns to read)
    projection: &'a ProjectionMask,
    /// Optional row selection to apply
    selection: Option<&'a RowSelection>,
    /// Optional projection mask if using
    /// [`RowGroupCache`](crate::arrow::array_reader::RowGroupCache)
    /// for caching decoded columns.
    cache_projection: Option<&'a ProjectionMask>,
    /// Any previously read column chunks
    column_chunks: Option<Vec<Option<Arc<ColumnChunkData>>>>,
    /// The decoded batches of the file, if the caller keeps them, and the file's fields.
    arrays: Option<(Arc<dyn ArrayCache>, &'a ParquetField)>,
}

impl<'a> DataRequestBuilder<'a> {
    pub(super) fn new(
        row_group_idx: usize,
        row_count: usize,
        batch_size: usize,
        parquet_metadata: &'a ParquetMetaData,
        projection: &'a ProjectionMask,
    ) -> Self {
        Self {
            row_group_idx,
            row_count,
            batch_size,
            parquet_metadata,
            projection,
            selection: None,
            cache_projection: None,
            column_chunks: None,
            arrays: None,
        }
    }

    /// Do not request the columns whose decoded batches `page_cache` keeps.
    pub(super) fn with_page_cache(
        mut self,
        page_cache: Option<&Arc<dyn PageCache>>,
        fields: Option<&'a ParquetField>,
    ) -> Self {
        self.arrays = page_cache.and_then(|cache| cache.arrays()).zip(fields);
        self
    }

    /// Takes the columns of which every row to read is in a decoded batch.
    /// Returns how many rows of each batch are selected, if a selection leaves some out.
    fn take_decoded(
        &self,
        column_chunks: &mut [Option<Arc<ColumnChunkData>>],
    ) -> Option<Arc<[usize]>> {
        let (arrays, root) = self.arrays.as_ref()?;
        // As for the readers: no level of a flat column of such a root is asked for.
        let ParquetFieldType::Group { children } = &root.field_type else {
            return None;
        };
        if root.def_level != 0 || root.rep_level != 0 || root.nullable || self.batch_size == 0 {
            return None;
        }
        let selected = match self.selection {
            Some(selection) => selection.selected_per_batch(self.batch_size, self.row_count),
            None => vec![self.batch_size; self.row_count.div_ceil(self.batch_size)],
        };
        if selected.iter().all(|&rows| rows == 0) {
            return None;
        }
        for field in children {
            let ParquetFieldType::Primitive { col_idx, .. } = field.field_type else {
                continue;
            };
            if !self.projection.leaf_included(col_idx)
                || column_chunks[col_idx].is_some()
                || !SharedArrayReader::supports(&field.arrow_type)
            {
                continue;
            }
            let first = BatchKey {
                row_group: self.row_group_idx,
                column: col_idx,
                batch_size: self.batch_size,
                batch: 0,
            };
            column_chunks[col_idx] = DecodedBatches::find(
                arrays.as_ref(),
                first,
                &field.arrow_type,
                &selected,
                self.row_count,
            )
            .map(|batches| Arc::new(ColumnChunkData::Decoded(Arc::new(batches))));
        }
        self.selection.map(|_| selected.into())
    }

    /// The columns of which the caller is about to keep batches that the selection reads in part,
    /// each with the selection and all rows of those batches, whose pages it takes to decode them.
    fn whole_batches(
        &self,
        column_chunks: &[Option<Arc<ColumnChunkData>>],
        selected: Option<&[usize]>,
    ) -> Vec<(usize, RowSelection)> {
        let mut wider = vec![];
        let (Some(selected), Some(selection), Some((arrays, root))) =
            (selected, self.selection, self.arrays.as_ref())
        else {
            return wider;
        };
        let ParquetFieldType::Group { children } = &root.field_type else {
            return wider;
        };
        let (size, row_count) = (self.batch_size, self.row_count);
        for field in children {
            let ParquetFieldType::Primitive { col_idx, .. } = field.field_type else {
                continue;
            };
            let metadata = self.parquet_metadata;
            if !self.projection.leaf_included(col_idx)
                || column_chunks[col_idx].is_some()
                || !SharedArrayReader::supports(&field.arrow_type)
                || metadata.offset_index(self.row_group_idx, col_idx).is_none()
            {
                continue;
            }
            let own_index = metadata.page_index();
            let whole_chunk = own_index
                .and_then(|index| index.offset_index(self.row_group_idx, col_idx))
                .is_none();
            let wanted = selected.iter().enumerate().filter_map(|(batch, &rows)| {
                let range = batch * size..row_count.min((batch + 1) * size);
                let key = BatchKey {
                    row_group: self.row_group_idx,
                    column: col_idx,
                    batch_size: size,
                    batch,
                };
                let is_part = rows > 0 && rows < range.len();
                (is_part && arrays.will_want(&key, rows, whole_chunk)).then_some(range)
            });
            let mut wanted = wanted.peekable();
            if wanted.peek().is_some() {
                let batches = RowSelection::from_consecutive_ranges(wanted, row_count);
                wider.push((col_idx, selection.union(&batches)));
            }
        }
        wider
    }

    /// Set an optional row selection to apply
    pub(super) fn with_selection(mut self, selection: Option<&'a RowSelection>) -> Self {
        self.selection = selection;
        self
    }

    /// set columns to cache, if any
    pub(super) fn with_cache_projection(
        mut self,
        cache_projection: Option<&'a ProjectionMask>,
    ) -> Self {
        self.cache_projection = cache_projection;
        self
    }

    /// Provide any previously read column chunks
    pub(super) fn with_column_chunks(
        mut self,
        column_chunks: Option<Vec<Option<Arc<ColumnChunkData>>>>,
    ) -> Self {
        self.column_chunks = column_chunks;
        self
    }

    pub(crate) fn build(mut self) -> DataRequest {
        // If no previously read column chunks are provided, create a new location to hold them
        let mut column_chunks = self.column_chunks.take().unwrap_or_else(|| {
            let row_group = self.parquet_metadata.row_group(self.row_group_idx);
            vec![None; row_group.columns().len()]
        });
        let selected = self.take_decoded(&mut column_chunks);
        let wider = self.whole_batches(&column_chunks, selected.as_deref());

        let Self {
            row_group_idx,
            row_count,
            batch_size,
            parquet_metadata,
            projection,
            selection,
            cache_projection,
            column_chunks: _,
            arrays: _,
        } = self;

        let page_index = parquet_metadata.offset_indexes_for_row_group(row_group_idx);

        // Create an InMemoryRowGroup to hold the column chunks, this is a
        // temporary structure used to tell the ArrowReaders what pages are
        // needed for decoding
        let row_group = InMemoryRowGroup {
            row_count,
            column_chunks,
            page_index,
            row_group_idx,
            metadata: parquet_metadata,
            page_cache: None,
            selected: None,
        };

        let FetchRanges {
            ranges,
            page_start_offsets,
        } = row_group.fetch_ranges(projection, selection, batch_size, cache_projection, &wider);

        DataRequest {
            // Save any previously read column chunks
            column_chunks: row_group.column_chunks,
            ranges,
            page_start_offsets,
            selected,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A zero-length requested range (for example, a column chunk with no
    /// bytes) must never be in `NeedsData`. Before, the decoder requested it
    /// again after each push, because an empty push is not stored, and did
    /// not make progress.
    #[test]
    fn needed_ranges_never_contains_an_empty_range() {
        let request = DataRequest {
            column_chunks: vec![None, None],
            ranges: vec![100..100, 200..210],
            page_start_offsets: None,
            selected: None,
        };
        let mut buffers = PushBuffers::new(1000);
        assert_eq!(request.needed_ranges(&buffers), vec![200..210]);

        // A caller that pushes the empty range anyway does not change this.
        buffers.push_range(100..100, Bytes::new()).unwrap();
        assert_eq!(request.needed_ranges(&buffers), vec![200..210]);

        buffers
            .push_range(200..210, Bytes::from_static(b"0123456789"))
            .unwrap();
        assert!(request.needed_ranges(&buffers).is_empty());
        let chunks = request.get_chunks(&buffers).unwrap();
        assert_eq!(
            chunks,
            vec![Bytes::new(), Bytes::from_static(b"0123456789")]
        );
    }
}
