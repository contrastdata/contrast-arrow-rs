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

use crate::arrow::array_reader::SelectedRows;
use crate::arrow::record_reader::buffer::ValuesBuffer;
use crate::errors::{ParquetError, Result};
use arrow_array::cast::AsArray;
use arrow_array::types::UInt16Type;
use arrow_array::{Array, ArrayRef, BinaryViewArray, StringViewArray, UInt16Array};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};
use arrow_schema::DataType as ArrowType;
use std::sync::Arc;

/// A buffer of view type byte arrays that can be converted into
/// `GenericByteViewArray`
///
/// Note this does not reuse `GenericByteViewBuilder` due to the need to call `pad_nulls`
/// and reuse the existing logic for Vec in the parquet crate
#[derive(Debug, Default)]
pub struct ViewBuffer {
    pub views: Vec<u128>,
    pub buffers: Vec<Buffer>,
    /// Whether to keep the keys of dictionary encoded values rather than look their views up,
    /// as most of the values will not be wanted.
    keep_keys: bool,
    /// The values, if they are kept as keys; `views` and `buffers` are then empty.
    keys: Option<DictionaryKeys>,
}

/// Values of one dictionary, by their keys.
#[derive(Debug)]
struct DictionaryKeys {
    /// Each less than the length of `dictionary`, which is not empty.
    keys: Vec<u16>,
    dictionary: Arc<ViewBuffer>,
}

impl ViewBuffer {
    /// Create a new ViewBuffer with capacity for the specified number of views
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            views: Vec::with_capacity(capacity),
            ..Self::default()
        }
    }

    /// Keeps the keys of the dictionary encoded values read from here on, while all values are
    /// of one dictionary.
    pub fn keep_keys(&mut self) {
        self.keep_keys = true;
    }

    /// The keys to append values of `dictionary` to, if they are to be kept as such. Otherwise
    /// any keys kept have been looked up, and `views` is to be appended to.
    pub fn keys_of(&mut self, dictionary: &Arc<ViewBuffer>) -> Option<&mut Vec<u16>> {
        let same = match &self.keys {
            Some(kept) => Arc::ptr_eq(&kept.dictionary, dictionary),
            None => {
                self.keep_keys
                    && self.views.is_empty()
                    && self.buffers.is_empty()
                    && (1..=1 << 16).contains(&dictionary.views.len())
            }
        };
        if !same {
            self.look_up_keys();
            return None;
        }
        let kept = self.keys.get_or_insert_with(|| DictionaryKeys {
            keys: Vec::new(),
            dictionary: Arc::clone(dictionary),
        });
        Some(&mut kept.keys)
    }

    /// Turns any keys kept into views.
    pub fn look_up_keys(&mut self) {
        if let Some(DictionaryKeys { keys, dictionary }) = self.keys.take() {
            self.set_values(&keys, &dictionary);
        }
    }

    /// The values are those of `keys` in `dictionary`.
    fn set_values(&mut self, keys: &[u16], dictionary: &ViewBuffer) {
        let views = dictionary.views.as_slice();
        self.views.clear();
        self.views
            .extend(keys.iter().map(|&key| views[usize::from(key)]));
        self.buffers.clone_from(&dictionary.buffers);
    }

    /// Like [`Self::into_array`], but only the `selected` ones of the values. Those kept as keys
    /// are looked up after the others are gone.
    pub fn into_selected_array(
        mut self,
        null_buffer: Option<Buffer>,
        data_type: &ArrowType,
        selected: &SelectedRows,
    ) -> Result<ArrayRef> {
        let Some(DictionaryKeys { keys, dictionary }) = self.keys.take() else {
            return selected.filter(&self.into_array(null_buffer, data_type));
        };
        let nulls = null_buffer.and_then(|b| NullBuffer::from_unsliced_buffer(b, keys.len()));
        if nulls.is_none() && selected.mask().len() == keys.len() {
            self.views = look_up_selected(&keys, selected.mask().values(), &dictionary.views);
            self.buffers.clone_from(&dictionary.buffers);
            return Ok(self.array_with(None, data_type));
        }
        let keys = selected.filter(&UInt16Array::try_new(keys.into(), nulls)?)?;
        let keys = keys
            .as_primitive_opt::<UInt16Type>()
            .ok_or_else(|| general_err!("filtered dictionary keys are of another type"))?;
        self.set_values(keys.values(), &dictionary);
        Ok(self.array_with(keys.nulls().cloned(), data_type))
    }

    /// Whether the values are kept as keys, which take an eighth of the memory of views.
    pub fn holds_keys(&self) -> bool {
        self.keys.is_some()
    }

    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }

    pub fn append_block(&mut self, block: Buffer) -> u32 {
        let block_id = self.buffers.len() as u32;
        self.buffers.push(block);
        block_id
    }

    /// Converts this into an [`ArrayRef`] with the provided `data_type` and `null_buffer`
    pub fn into_array(mut self, null_buffer: Option<Buffer>, data_type: &ArrowType) -> ArrayRef {
        self.look_up_keys();
        let len = self.views.len();
        let nulls = null_buffer.and_then(|b| NullBuffer::from_unsliced_buffer(b, len));
        self.array_with(nulls, data_type)
    }

    fn array_with(self, nulls: Option<NullBuffer>, data_type: &ArrowType) -> ArrayRef {
        let views = ScalarBuffer::from(self.views);
        let buffers = self.buffers.into();
        match data_type {
            ArrowType::Utf8View => {
                // Safety: views were created correctly, and checked that the data is utf8 when building the buffer
                unsafe { Arc::new(StringViewArray::new_unchecked(views, buffers, nulls)) }
            }
            ArrowType::BinaryView => {
                // Safety: views were created correctly
                unsafe { Arc::new(BinaryViewArray::new_unchecked(views, buffers, nulls)) }
            }
            _ => panic!("Unsupported data type: {data_type}"),
        }
    }
}

/// The views of those of `keys` that are set in `mask`, which has a bit for each of them. Going by
/// the bits saves a list of the rows that they stand for.
fn look_up_selected(keys: &[u16], mask: &BooleanBuffer, views: &[u128]) -> Vec<u128> {
    debug_assert_eq!(keys.len(), mask.len());
    let mut selected = Vec::with_capacity(mask.count_set_bits());
    let words = mask.bit_chunks();
    for (keys, mut word) in keys.chunks(64).zip(words.iter_padded()) {
        if word == u64::MAX {
            selected.extend(keys.iter().map(|&key| views[usize::from(key)]));
            continue;
        }
        // The number of rows is known, which spares a check of the capacity for each.
        selected.extend((0..word.count_ones()).map(|_| {
            let key = keys[word.trailing_zeros() as usize];
            word &= word - 1;
            views[usize::from(key)]
        }));
    }
    selected
}

impl ValuesBuffer for ViewBuffer {
    fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity(capacity)
    }

    fn reserve_exact(&mut self, additional: usize) {
        match &mut self.keys {
            Some(kept) => kept.keys.reserve_exact(additional),
            // Which of the two is appended to shows once the encoding of the values does.
            None if self.keep_keys && self.views.is_empty() => {}
            None => self.views.reserve_exact(additional),
        }
    }

    fn pad_nulls(
        &mut self,
        read_offset: usize,
        values_read: usize,
        levels_read: usize,
        valid_mask: &[u8],
    ) -> Result<()> {
        match &mut self.keys {
            Some(kept) => kept
                .keys
                .pad_nulls(read_offset, values_read, levels_read, valid_mask),
            None => self
                .views
                .pad_nulls(read_offset, values_read, levels_read, valid_mask),
        }
    }
}

#[cfg(test)]
mod tests {

    use arrow::array::make_view;
    use arrow_array::Array;

    use super::*;

    #[test]
    fn test_view_buffer_empty() {
        let buffer = ViewBuffer::with_capacity(0);
        let array = buffer.into_array(None, &ArrowType::Utf8View);
        let strings = array
            .as_any()
            .downcast_ref::<arrow::array::StringViewArray>()
            .unwrap();
        assert_eq!(strings.len(), 0);
    }

    #[test]
    fn test_view_buffer_append_view() {
        let mut buffer = ViewBuffer::with_capacity(0);
        let data = b"0123456789long string to test string view";
        let string_buffer = Buffer::from(data);
        let block_id = buffer.append_block(string_buffer);

        buffer.views.push(make_view(&data[0..1], block_id, 0));
        buffer.views.push(make_view(&data[1..10], block_id, 1));
        buffer.views.push(make_view(&data[10..41], block_id, 10));

        let array = buffer.into_array(None, &ArrowType::Utf8View);
        let string_array = array
            .as_any()
            .downcast_ref::<arrow::array::StringViewArray>()
            .unwrap();
        assert_eq!(
            string_array.iter().collect::<Vec<_>>(),
            vec![
                Some("0"),
                Some("123456789"),
                Some("long string to test string view"),
            ]
        );
    }

    #[test]
    fn test_view_buffer_pad_null() {
        let mut buffer = ViewBuffer::with_capacity(0);
        let data = b"0123456789long string to test string view";
        let string_buffer = Buffer::from(data);
        let block_id = buffer.append_block(string_buffer);

        buffer.views.push(make_view(&data[0..1], block_id, 0));
        buffer.views.push(make_view(&data[1..10], block_id, 1));
        buffer.views.push(make_view(&data[10..41], block_id, 10));

        let valid = [true, false, false, true, false, false, true];
        let valid_mask = Buffer::from_iter(valid.iter().copied());

        buffer
            .pad_nulls(1, 2, valid.len() - 1, valid_mask.as_slice())
            .unwrap();

        let array = buffer.into_array(Some(valid_mask), &ArrowType::Utf8View);
        let strings = array
            .as_any()
            .downcast_ref::<arrow::array::StringViewArray>()
            .unwrap();

        assert_eq!(
            strings.iter().collect::<Vec<_>>(),
            vec![
                Some("0"),
                None,
                None,
                Some("123456789"),
                None,
                None,
                Some("long string to test string view"),
            ]
        );
    }
}
