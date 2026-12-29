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
//! [`SharedArrayReader`] wrapper around [`ArrayReader`]

use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{ByteViewType, UInt8Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, GenericByteViewArray, UInt8Array, new_empty_array,
};
use arrow_buffer::BooleanBufferBuilder;
use arrow_schema::DataType as ArrowType;

use crate::arrow::array_reader::{ArrayReader, SelectedRows, SharedBatches};
use crate::arrow::schema::ParquetField;
use crate::errors::{ParquetError, Result};
use crate::file::page_cache::{ArrayCache, BatchKey};

/// Reads the rows of a leaf column from the decoded batches that an [`ArrayCache`] has, and
/// decodes the others.
///
/// It offers the cache a batch if a read asks for all of its rows. Of a batch that is not cached
/// and of which a selection skips some rows, it decodes the others as without a cache, unless
/// the cache [wants](ArrayCache::wants) it whole and all of its pages were fetched.
pub(crate) struct SharedArrayReader {
    inner: Box<dyn ArrayReader>,
    cache: Arc<dyn ArrayCache>,
    /// See [`SharedBatches::fetched`].
    fetched: Option<Vec<Range<usize>>>,
    /// See [`SharedBatches::selected`].
    selected: Option<Arc<[usize]>>,
    /// The key of the batch last looked up.
    key: BatchKey,
    /// That batch, if the cache had it.
    found: Option<ArrayRef>,
    looked_up: bool,
    /// The rows of the row group.
    rows: usize,
    /// The next row to read or skip.
    position: usize,
    /// The next row that `inner` reads.
    inner_position: usize,
    /// The rows that `inner` has read and not returned.
    inner_rows: usize,
    /// What was read before those, in order.
    parts: Vec<Part>,
}

/// Rows of one batch.
struct Part {
    batch: ArrayRef,
    /// The first row, and which of the rows from it on are read.
    start: usize,
    selected: BooleanBufferBuilder,
    rows: usize,
}

impl Part {
    fn new(batch: ArrayRef, start: usize, rows: usize) -> Self {
        let mut selected = BooleanBufferBuilder::new(rows);
        selected.append_n(rows, true);
        Self {
            batch,
            start,
            selected,
            rows,
        }
    }

    /// Its rows, or those `wanted` of them, which are looked up only then if the batch has keys.
    fn finish(mut self, wanted: Option<&BooleanArray>) -> Result<ArrayRef> {
        let length = self.selected.len();
        let mut batch = if length == self.batch.len() {
            self.batch
        } else {
            self.batch.slice(self.start, length)
        };
        if self.rows != length {
            let mask = BooleanArray::from(self.selected.finish());
            batch = arrow_select::filter::filter(&batch, &mask)?;
        }
        if let Some(wanted) = wanted {
            batch = arrow_select::filter::filter(&batch, wanted)?;
        }
        unpack(batch)
    }
}

/// `batch` with values of `data_type`, or keys of such values that [`unpack`] takes; `None` if it
/// has others. Strings are also batches of the bytes they are made of, which takes no copy.
pub(crate) fn batch_of(batch: ArrayRef, data_type: &ArrowType) -> Option<ArrayRef> {
    let is_wanted = |found: &ArrowType| found == data_type;
    let is_string =
        |found: &ArrowType| *found == ArrowType::Utf8View && *data_type == ArrowType::BinaryView;
    let bytes = |strings: &ArrayRef| -> ArrayRef {
        Arc::new(strings.as_string_view().clone().to_binary_view())
    };
    match batch.data_type() {
        found if is_wanted(found) => Some(batch),
        found if is_string(found) => Some(bytes(&batch)),
        ArrowType::Dictionary(key, values) if **key == ArrowType::UInt8 => {
            if is_wanted(values) {
                return Some(batch);
            }
            let packed = batch.as_dictionary::<UInt8Type>();
            is_string(values).then(|| Arc::new(packed.with_values(bytes(packed.values()))) as _)
        }
        _ => None,
    }
}

/// The values of a batch that a cache keeps as keys of its few distinct ones.
fn unpack(batch: ArrayRef) -> Result<ArrayRef> {
    let Some(packed) = batch.as_dictionary_opt::<UInt8Type>() else {
        return Ok(batch);
    };
    let (keys, values) = (packed.keys(), packed.values());
    let unpacked = match values.data_type() {
        ArrowType::Utf8View => unpack_views(keys, values.as_string_view()),
        ArrowType::BinaryView => unpack_views(keys, values.as_binary_view()),
        _ => None,
    };
    match unpacked {
        Some(unpacked) => Ok(unpacked),
        None => Ok(arrow_select::take::take(values, keys, None)?),
    }
}

/// What `take` returns, in a third of its time: it has a view for every key there can be, so it
/// need not compare each with the number of `values`. `None` if some of those are null.
fn unpack_views<T: ByteViewType>(
    keys: &UInt8Array,
    values: &GenericByteViewArray<T>,
) -> Option<ArrayRef> {
    let mut views = [0; 1 << u8::BITS];
    if values.null_count() > 0 || values.len() > views.len() {
        return None;
    }
    views[..values.len()].copy_from_slice(values.views());
    let unpacked: Vec<u128> = (keys.values().iter())
        .map(|&key| views[usize::from(key)])
        .collect();
    let strings = Arc::clone(values.data_buffers());
    // SAFETY: each view is one of `values`, whose strings these are, or that of an empty string.
    let unpacked = unsafe {
        GenericByteViewArray::<T>::new_unchecked(unpacked.into(), strings, keys.nulls().cloned())
    };
    Some(Arc::new(unpacked))
}

impl SharedArrayReader {
    /// Whether batches of `data_type` are worth keeping decoded.
    pub(crate) fn supports(data_type: &ArrowType) -> bool {
        data_type.is_primitive()
            || matches!(
                data_type,
                ArrowType::Boolean | ArrowType::Utf8View | ArrowType::BinaryView
            )
    }

    pub(crate) fn new(
        inner: Box<dyn ArrayReader>,
        shared: SharedBatches,
        column: usize,
        rows: usize,
        batch_size: usize,
    ) -> Self {
        Self {
            inner,
            cache: shared.cache,
            fetched: shared.fetched,
            selected: shared.selected,
            key: BatchKey {
                row_group: shared.row_group,
                column,
                batch_size: batch_size.max(1),
                batch: 0,
            },
            found: None,
            looked_up: false,
            rows,
            position: 0,
            inner_position: 0,
            inner_rows: 0,
            parts: vec![],
        }
    }

    /// The batch of the next row, of `length` rows, if the cache has it.
    fn find(&mut self, batch: usize, length: usize) -> Option<ArrayRef> {
        if !self.looked_up || self.key.batch != batch {
            self.key.batch = batch;
            self.looked_up = true;
            self.found = self
                .cache
                .get(&self.key)
                .filter(|found| found.len() == length)
                .and_then(|found| batch_of(found, self.inner.get_data_type()));
        }
        self.found.clone()
    }

    /// Whether the pages of all of `rows` were fetched.
    fn is_fetched(&self, rows: Range<usize>) -> bool {
        self.fetched.as_ref().is_none_or(|fetched| {
            let at = fetched.partition_point(|range| range.end <= rows.start);
            fetched
                .get(at)
                .is_some_and(|range| range.start <= rows.start && rows.end <= range.end)
        })
    }

    /// Decodes all `length` rows of the batch of the next row, if the cache wants that, their
    /// pages were fetched and `inner` has not read past its first.
    fn decode_wanted(&mut self, first: usize, length: usize) -> Result<Option<ArrayRef>> {
        let rows = match &self.selected {
            Some(selected) => selected.get(self.key.batch).copied().unwrap_or(0),
            None => length,
        };
        if self.inner_position > first
            || !self.is_fetched(first..first + length)
            || !self.cache.wants(&self.key, rows)
        {
            return Ok(None);
        }
        self.take_inner()?;
        let skip = first - self.inner_position;
        let skipped = match skip {
            0 => 0,
            _ => self.inner.skip_records(skip)?,
        };
        let read = self.inner.read_records(length)?;
        self.inner_position += skipped + read;
        if skipped < skip || read < length {
            return Err(general_err!(
                "column has fewer rows than its row group, {}",
                self.rows
            ));
        }
        let batch = self.inner.consume_batch()?;
        self.cache.offer(&self.key, &batch);
        Ok(Some(batch))
    }

    /// Moves the rows that `inner` has read behind the parts before them.
    fn take_inner(&mut self) -> Result<()> {
        if self.inner_rows > 0 {
            let batch = self.inner.consume_batch()?;
            self.inner_rows = 0;
            let rows = batch.len();
            self.parts.push(Part::new(batch, 0, rows));
        }
        Ok(())
    }

    fn concat(&self, mut arrays: Vec<ArrayRef>) -> Result<ArrayRef> {
        match arrays.len() {
            0 => Ok(new_empty_array(self.inner.get_data_type())),
            1 => Ok(arrays.remove(0)),
            _ => {
                let arrays = arrays.iter().map(|array| array.as_ref());
                Ok(arrow_select::concat::concat(&arrays.collect::<Vec<_>>())?)
            }
        }
    }

    /// Reads the next `rows` rows into `inner`; returns how many there were.
    fn read_inner(&mut self, rows: usize) -> Result<usize> {
        if self.inner_position < self.position {
            let skipped = self
                .inner
                .skip_records(self.position - self.inner_position)?;
            self.inner_position += skipped;
            if self.inner_position < self.position {
                return Ok(0);
            }
        }
        let read = self.inner.read_records(rows)?;
        self.inner_position += read;
        self.inner_rows += read;
        Ok(read)
    }
}

impl ArrayReader for SharedArrayReader {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn get_data_type(&self) -> &ArrowType {
        self.inner.get_data_type()
    }

    fn read_records(&mut self, num_records: usize) -> Result<usize> {
        let mut read = 0;
        while read < num_records && self.position < self.rows {
            let batch_size = self.key.batch_size;
            let batch = self.position / batch_size;
            let first = batch * batch_size;
            let length = batch_size.min(self.rows - first);
            let start = self.position - first;
            let rows = (num_records - read).min(length - start);
            let visited = self.looked_up && self.key.batch == batch;
            let mut found = self.find(batch, length);
            if found.is_none() && rows < length && !visited {
                found = self.decode_wanted(first, length)?;
                self.found.clone_from(&found);
            }
            if let Some(found) = found {
                self.take_inner()?;
                match self.parts.last_mut() {
                    // More rows of the batch, behind some that were skipped.
                    Some(part)
                        if Arc::ptr_eq(&part.batch, &found)
                            && part.start + part.selected.len() <= start =>
                    {
                        let skipped = start - part.start - part.selected.len();
                        part.selected.append_n(skipped, false);
                        part.selected.append_n(rows, true);
                        part.rows += rows;
                    }
                    _ => self.parts.push(Part::new(found, start, rows)),
                }
            } else if rows == length {
                self.take_inner()?;
                let decoded = self.read_inner(rows)?;
                if decoded < rows {
                    // The column has fewer rows than its row group says.
                    self.position += decoded;
                    return Ok(read + decoded);
                }
                let decoded = self.inner.consume_batch()?;
                self.inner_rows = 0;
                self.cache.offer(&self.key, &decoded);
                self.parts.push(Part::new(decoded, 0, rows));
            } else {
                let decoded = self.read_inner(rows)?;
                if decoded < rows {
                    self.position += decoded;
                    return Ok(read + decoded);
                }
            }
            read += rows;
            self.position += rows;
        }
        Ok(read)
    }

    fn consume_batch(&mut self) -> Result<ArrayRef> {
        if self.parts.is_empty() && self.inner_rows > 0 {
            self.inner_rows = 0;
            return self.inner.consume_batch();
        }
        self.take_inner()?;
        let parts = std::mem::take(&mut self.parts);
        let parts = parts.into_iter().map(|part| part.finish(None));
        self.concat(parts.collect::<Result<_>>()?)
    }

    fn consume_selected(&mut self, selected: &SelectedRows) -> Result<ArrayRef> {
        if self.parts.is_empty() {
            return selected.filter(&self.consume_batch()?);
        }
        self.take_inner()?;
        let (mut start, mut arrays) = (0, vec![]);
        for part in std::mem::take(&mut self.parts) {
            let wanted = selected.mask().slice(start, part.rows);
            start += part.rows;
            match wanted.true_count() {
                0 => {}
                count if count == wanted.len() => arrays.push(part.finish(None)?),
                _ => arrays.push(part.finish(Some(&wanted))?),
            }
        }
        self.concat(arrays)
    }

    fn skip_records(&mut self, num_records: usize) -> Result<usize> {
        // `inner` skips them once it is next read, if it is.
        let skipped = num_records.min(self.rows - self.position);
        self.position += skipped;
        Ok(skipped)
    }

    fn get_def_levels(&self) -> Option<&[i16]> {
        None // no enclosing reader asks, see `ReaderArgs::levels_unread`
    }

    fn get_rep_levels(&self) -> Option<&[i16]> {
        None
    }

    fn max_def_level(&self) -> i16 {
        self.inner.max_def_level()
    }
}

/// The reader of a column whose pages were not fetched, as the batches of every row that is read
/// were at hand. It fails if it is read after all.
pub(crate) struct UnreadArrayReader {
    data_type: ArrowType,
    max_def_level: i16,
}

impl UnreadArrayReader {
    pub(crate) fn new(field: &ParquetField) -> Self {
        Self {
            data_type: field.arrow_type.clone(),
            max_def_level: field.def_level,
        }
    }
}

impl ArrayReader for UnreadArrayReader {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn get_data_type(&self) -> &ArrowType {
        &self.data_type
    }

    fn read_records(&mut self, _batch_size: usize) -> Result<usize> {
        Err(general_err!(
            "Internal Error: read rows of a column that is neither decoded nor fetched"
        ))
    }

    fn consume_batch(&mut self) -> Result<ArrayRef> {
        Ok(new_empty_array(&self.data_type))
    }

    fn skip_records(&mut self, num_records: usize) -> Result<usize> {
        Ok(num_records)
    }

    fn get_def_levels(&self) -> Option<&[i16]> {
        None
    }

    fn get_rep_levels(&self) -> Option<&[i16]> {
        None
    }

    fn max_def_level(&self) -> i16 {
        self.max_def_level
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use arrow_array::types::Int32Type;
    use arrow_array::{DictionaryArray, Int32Array, StringViewArray};
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;

    /// Reads the numbers from 0 on, some of them null, and counts those it decodes.
    struct Numbers {
        rows: i32,
        position: i32,
        read: Vec<Option<i32>>,
        decoded: Arc<Mutex<usize>>,
    }

    fn number(row: i32) -> Option<i32> {
        (row % 7 != 3).then_some(row)
    }

    impl ArrayReader for Numbers {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn get_data_type(&self) -> &ArrowType {
            &ArrowType::Int32
        }

        fn read_records(&mut self, batch_size: usize) -> Result<usize> {
            let end = self.rows.min(self.position + batch_size as i32);
            let read = (end - self.position) as usize;
            self.read.extend((self.position..end).map(number));
            self.position = end;
            *self.decoded.lock().unwrap() += read;
            Ok(read)
        }

        fn consume_batch(&mut self) -> Result<ArrayRef> {
            Ok(Arc::new(Int32Array::from(std::mem::take(&mut self.read))))
        }

        fn skip_records(&mut self, num_records: usize) -> Result<usize> {
            let end = self.rows.min(self.position + num_records as i32);
            let skipped = (end - self.position) as usize;
            self.position = end;
            Ok(skipped)
        }

        fn get_def_levels(&self) -> Option<&[i16]> {
            None
        }

        fn get_rep_levels(&self) -> Option<&[i16]> {
            None
        }
    }

    #[derive(Debug, Default)]
    struct Batches {
        kept: Mutex<HashMap<BatchKey, ArrayRef>>,
        wants: bool,
    }

    impl ArrayCache for Batches {
        fn get(&self, key: &BatchKey) -> Option<ArrayRef> {
            self.kept.lock().unwrap().get(key).cloned()
        }

        fn wants(&self, _key: &BatchKey, _rows: usize) -> bool {
            self.wants
        }

        fn offer(&self, key: &BatchKey, batch: &ArrayRef) {
            let old = self.kept.lock().unwrap().insert(*key, Arc::clone(batch));
            assert!(old.is_none(), "{key:?} was decoded twice");
        }
    }

    fn reader(cache: &Arc<Batches>, rows: i32) -> (SharedArrayReader, Arc<Mutex<usize>>) {
        let decoded = Arc::new(Mutex::new(0));
        let inner = Box::new(Numbers {
            rows,
            position: 0,
            read: vec![],
            decoded: Arc::clone(&decoded),
        });
        let shared = SharedBatches {
            cache: Arc::clone(cache) as _,
            row_group: 0,
            complete: false,
            fetched: None,
            selected: None,
        };
        let reader = SharedArrayReader::new(inner, shared, 0, rows as usize, 10);
        (reader, decoded)
    }

    #[test]
    fn a_second_read_decodes_nothing() {
        let cache = Arc::new(Batches::default());
        for expected in [25, 0] {
            let (mut reader, decoded) = reader(&cache, 25);
            let mut rows = vec![];
            for read in [10, 10, 5, 0] {
                assert_eq!(reader.read_records(10).unwrap(), read);
                let batch = reader.consume_batch().unwrap();
                rows.extend(batch.as_primitive::<Int32Type>().iter());
            }
            assert_eq!(rows, (0..25).map(number).collect::<Vec<_>>());
            assert_eq!(*decoded.lock().unwrap(), expected);
        }
    }

    #[test]
    fn a_batch_read_in_part_is_not_kept() {
        let cache = Arc::new(Batches::default());
        let (mut reader, decoded) = reader(&cache, 25);
        assert_eq!(reader.skip_records(2).unwrap(), 2);
        assert_eq!(reader.read_records(3).unwrap(), 3);
        assert_eq!(reader.consume_batch().unwrap().len(), 3);
        assert_eq!(*decoded.lock().unwrap(), 3);
        assert!(cache.kept.lock().unwrap().is_empty());
    }

    #[test]
    fn a_batch_read_in_part_is_decoded_whole_once_the_cache_wants_it() {
        let cache = Arc::new(Batches {
            wants: true,
            ..Default::default()
        });
        for decoded_rows in [10, 0] {
            let (mut reader, decoded) = reader(&cache, 25);
            assert_eq!(reader.skip_records(12).unwrap(), 12);
            assert_eq!(reader.read_records(2).unwrap(), 2);
            assert_eq!(reader.skip_records(3).unwrap(), 3);
            assert_eq!(reader.read_records(1).unwrap(), 1);
            let batch = reader.consume_batch().unwrap();
            let rows = batch.as_primitive::<Int32Type>().iter().collect::<Vec<_>>();
            assert_eq!(rows, [12, 13, 17].map(number));
            assert_eq!(*decoded.lock().unwrap(), decoded_rows);
        }
    }

    #[test]
    fn strings_are_batches_of_their_bytes() {
        let strings: ArrayRef = Arc::new(StringViewArray::from(vec![
            Some("short"),
            None,
            Some("longer than a view has room for"),
        ]));
        let expected = strings.as_string_view().clone().to_binary_view();
        let keys = UInt8Array::from(vec![0, 1, 2]);
        let packed: ArrayRef = Arc::new(DictionaryArray::new(keys, Arc::clone(&strings)));
        for batch in [&strings, &packed] {
            let same = batch_of(Arc::clone(batch), &ArrowType::Utf8View).unwrap();
            assert!(Arc::ptr_eq(&same, batch));
            let bytes = batch_of(Arc::clone(batch), &ArrowType::BinaryView).unwrap();
            let bytes = unpack(bytes).unwrap();
            assert_eq!(bytes.as_binary_view(), &expected);
            assert!(batch_of(Arc::clone(batch), &ArrowType::Int32).is_none());
        }
        // The bytes may not be a string.
        assert!(batch_of(Arc::new(expected), &ArrowType::Utf8View).is_none());
    }

    #[test]
    fn keys_are_unpacked_as_take_does() {
        let strings = |count: usize| (0..count).map(|i| format!("{i}{}", "x".repeat(i % 20)));
        let random = &mut StdRng::seed_from_u64(1);
        for count in [1, 2, 200, 256] {
            for (null_keys, null_values) in [(false, false), (true, false), (true, true)] {
                let keys: UInt8Array = (0..1000)
                    .map(|i| (!null_keys || i % 7 > 0).then(|| random.random_range(0..count) as u8))
                    .collect();
                let strings = strings(count).enumerate();
                let values: StringViewArray = strings
                    .map(|(i, string)| (!null_values || i % 5 > 0).then_some(string))
                    .collect();
                let bytes: ArrayRef = Arc::new(values.clone().to_binary_view());
                for values in [Arc::new(values) as ArrayRef, bytes] {
                    let packed = DictionaryArray::new(keys.clone(), Arc::clone(&values));
                    let packed = packed.slice(3, 900);
                    let taken = arrow_select::take::take(&values, packed.keys(), None).unwrap();
                    let unpacked = unpack(Arc::new(packed)).unwrap();
                    unpacked.to_data().validate_full().unwrap();
                    assert_eq!(&unpacked, &taken);
                }
            }
        }
    }

    #[test]
    fn any_mix_of_reads_and_skips_returns_the_selected_rows() {
        let mut rng = StdRng::seed_from_u64(7);
        for round in 0..200 {
            let rows = rng.random_range(0..64);
            // Later rounds find what the earlier ones decoded.
            let cache = Arc::new(Batches {
                wants: round % 2 == 1,
                ..Default::default()
            });
            for _ in 0..4 {
                let (mut reader, _) = reader(&cache, rows);
                let (mut position, mut expected) = (0, vec![]);
                while position < rows {
                    let asked = rng.random_range(1..24);
                    let there = asked.min(rows - position);
                    let done = if rng.random_bool(0.5) {
                        expected.extend((position..position + there).map(number));
                        reader.read_records(asked as usize)
                    } else {
                        reader.skip_records(asked as usize)
                    };
                    assert_eq!(done.unwrap(), there as usize);
                    position += there;
                    if rng.random_bool(0.3) {
                        let mut expected = std::mem::take(&mut expected);
                        let batch = if rng.random_bool(0.5) {
                            reader.consume_batch().unwrap()
                        } else {
                            let wanted = [0.0, 0.1, 0.9, 1.0][rng.random_range(0..4)];
                            let mask = (0..expected.len()).map(|_| rng.random_bool(wanted));
                            let mask = mask.collect::<Vec<_>>();
                            let mut keep = mask.iter();
                            expected.retain(|_| *keep.next().unwrap());
                            let selected = SelectedRows::new(BooleanArray::from(mask));
                            reader.consume_selected(&selected).unwrap()
                        };
                        let batch = batch.as_primitive::<Int32Type>().iter().collect::<Vec<_>>();
                        assert_eq!(batch, expected);
                    }
                }
                let batch = reader.consume_batch().unwrap();
                let batch = batch.as_primitive::<Int32Type>().iter().collect::<Vec<_>>();
                assert_eq!(batch, expected);
            }
        }
    }
}
