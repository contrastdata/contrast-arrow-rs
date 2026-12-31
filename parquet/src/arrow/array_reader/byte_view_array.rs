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

use crate::arrow::array_reader::{ArrayReader, SelectedRows, read_records, skip_records};
use crate::arrow::buffer::view_buffer::ViewBuffer;
use crate::arrow::decoder::{DeltaByteArrayDecoder, DictIndexDecoder};
use crate::arrow::record_reader::GenericRecordReader;
use crate::arrow::schema::parquet_to_arrow_field;
use crate::basic::{ConvertedType, Encoding};
use crate::column::page::PageIterator;
use crate::column::reader::decoder::ColumnValueDecoder;
use crate::data_type::Int32Type;
use crate::encodings::decoding::{Decoder, DeltaBitPackDecoder};
use crate::errors::{ParquetError, Result};
use crate::schema::types::ColumnDescPtr;
use crate::util::utf8::check_valid_utf8;
use arrow_array::{ArrayRef, builder::make_view};
use arrow_buffer::Buffer;
use arrow_data::{ByteView, MAX_INLINE_VIEW_LEN};
use arrow_schema::DataType as ArrowType;
use bytes::Bytes;
use std::any::Any;
use std::sync::Arc;

/// Returns an [`ArrayReader`] that decodes the provided byte array column to view types.
///
/// `batch_size` is a hint used to pre-allocate internal buffers and avoid
/// reallocations when reading the first batch. It is not a hard capacity
/// contract: with selective null padding (`padding_threshold`), value buffers
/// are sized from the number of values actually decoded.
pub fn make_byte_view_array_reader(
    pages: Box<dyn PageIterator>,
    column_desc: ColumnDescPtr,
    arrow_type: Option<ArrowType>,
    batch_size: usize,
    padding_threshold: Option<i16>,
) -> Result<Box<dyn ArrayReader>> {
    // Check if Arrow type is specified, else create it from Parquet type
    let data_type = match arrow_type {
        Some(t) => t,
        None => match parquet_to_arrow_field(column_desc.as_ref())?.data_type() {
            ArrowType::Utf8 | ArrowType::Utf8View => ArrowType::Utf8View,
            _ => ArrowType::BinaryView,
        },
    };

    match data_type {
        ArrowType::BinaryView | ArrowType::Utf8View => {
            let mut reader = GenericRecordReader::new(column_desc, batch_size);
            if let Some(threshold) = padding_threshold {
                reader.set_padding_threshold(threshold);
            }
            Ok(Box::new(ByteViewArrayReader::new(pages, data_type, reader)))
        }

        _ => Err(general_err!(
            "invalid data type for byte array reader read to view type - {}",
            data_type
        )),
    }
}

/// An [`ArrayReader`] for variable length byte arrays
struct ByteViewArrayReader {
    data_type: ArrowType,
    pages: Box<dyn PageIterator>,
    def_levels_buffer: Option<Vec<i16>>,
    rep_levels_buffer: Option<Vec<i16>>,
    record_reader: GenericRecordReader<ViewBuffer, ByteViewArrayColumnValueDecoder>,
}

impl ByteViewArrayReader {
    fn new(
        pages: Box<dyn PageIterator>,
        data_type: ArrowType,
        record_reader: GenericRecordReader<ViewBuffer, ByteViewArrayColumnValueDecoder>,
    ) -> Self {
        Self {
            data_type,
            pages,
            def_levels_buffer: None,
            rep_levels_buffer: None,
            record_reader,
        }
    }

    /// Takes the values read and their validity, and keeps their levels.
    fn consume_values(&mut self) -> (ViewBuffer, Option<Buffer>) {
        let buffer = self.record_reader.consume_record_data();
        let null_buffer = self.record_reader.consume_compact_bitmap();
        self.def_levels_buffer = self.record_reader.consume_def_levels();
        self.rep_levels_buffer = self.record_reader.consume_rep_levels();
        self.record_reader.reset();
        (buffer, null_buffer)
    }
}

impl ArrayReader for ByteViewArrayReader {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn get_data_type(&self) -> &ArrowType {
        &self.data_type
    }

    fn read_records(&mut self, batch_size: usize) -> Result<usize> {
        read_records(&mut self.record_reader, self.pages.as_mut(), batch_size)
    }

    fn consume_batch(&mut self) -> Result<ArrayRef> {
        let (buffer, null_buffer) = self.consume_values();
        Ok(buffer.into_array(null_buffer, &self.data_type))
    }

    fn expect_selection(&mut self) {
        self.record_reader.values_mut().keep_keys();
    }

    fn holds_keys(&mut self) -> bool {
        self.record_reader.values_mut().holds_keys()
    }

    fn consume_selected(&mut self, selected: &SelectedRows) -> Result<ArrayRef> {
        let (buffer, null_buffer) = self.consume_values();
        buffer.into_selected_array(null_buffer, &self.data_type, selected)
    }

    fn skip_records(&mut self, num_records: usize) -> Result<usize> {
        skip_records(&mut self.record_reader, self.pages.as_mut(), num_records)
    }

    fn get_def_levels(&self) -> Option<&[i16]> {
        self.def_levels_buffer.as_deref()
    }

    fn get_rep_levels(&self) -> Option<&[i16]> {
        self.rep_levels_buffer.as_deref()
    }

    fn max_def_level(&self) -> i16 {
        self.record_reader.max_def_level()
    }
}

/// A [`ColumnValueDecoder`] for variable length byte arrays
struct ByteViewArrayColumnValueDecoder {
    dict: Option<Arc<ViewBuffer>>,
    decoder: Option<ByteViewArrayDecoder>,
    validate_utf8: bool,
}

impl ColumnValueDecoder for ByteViewArrayColumnValueDecoder {
    type Buffer = ViewBuffer;

    fn new(desc: &ColumnDescPtr) -> Self {
        let validate_utf8 = desc.converted_type() == ConvertedType::UTF8;
        Self {
            dict: None,
            decoder: None,
            validate_utf8,
        }
    }

    fn set_dict(
        &mut self,
        buf: Bytes,
        num_values: u32,
        encoding: Encoding,
        _is_sorted: bool,
    ) -> Result<()> {
        if !matches!(
            encoding,
            Encoding::PLAIN | Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
        ) {
            return Err(nyi_err!(
                "Invalid/Unsupported encoding type for dictionary: {}",
                encoding
            ));
        }

        let num_values = num_values as usize;
        let mut buffer = ViewBuffer::with_capacity(num_values);
        let mut decoder =
            ByteViewArrayDecoderPlain::new(buf, num_values, Some(num_values), self.validate_utf8);
        decoder.read(&mut buffer, usize::MAX)?;
        self.dict = Some(Arc::new(buffer));
        Ok(())
    }

    fn set_data(
        &mut self,
        encoding: Encoding,
        data: Bytes,
        num_levels: usize,
        num_values: Option<usize>,
    ) -> Result<()> {
        self.decoder = Some(ByteViewArrayDecoder::new(
            encoding,
            data,
            num_levels,
            num_values,
            self.validate_utf8,
        )?);
        Ok(())
    }

    fn read(&mut self, out: &mut Self::Buffer, num_values: usize) -> Result<usize> {
        let decoder = self
            .decoder
            .as_mut()
            .ok_or_else(|| general_err!("no decoder set"))?;

        decoder.read(out, num_values, self.dict.as_ref())
    }

    fn skip_values(&mut self, num_values: usize) -> Result<usize> {
        let decoder = self
            .decoder
            .as_mut()
            .ok_or_else(|| general_err!("no decoder set"))?;

        decoder.skip(num_values, self.dict.as_deref())
    }
}

/// A generic decoder from uncompressed parquet value data to [`ViewBuffer`]
pub enum ByteViewArrayDecoder {
    Plain(ByteViewArrayDecoderPlain),
    Dictionary(ByteViewArrayDecoderDictionary),
    DeltaLength(ByteViewArrayDecoderDeltaLength),
    DeltaByteArray(ByteViewArrayDecoderDelta),
}

impl ByteViewArrayDecoder {
    pub fn new(
        encoding: Encoding,
        data: Bytes,
        num_levels: usize,
        num_values: Option<usize>,
        validate_utf8: bool,
    ) -> Result<Self> {
        let decoder = match encoding {
            Encoding::PLAIN => ByteViewArrayDecoder::Plain(ByteViewArrayDecoderPlain::new(
                data,
                num_levels,
                num_values,
                validate_utf8,
            )),
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
                ByteViewArrayDecoder::Dictionary(ByteViewArrayDecoderDictionary::new(
                    data, num_levels, num_values,
                )?)
            }
            Encoding::DELTA_LENGTH_BYTE_ARRAY => ByteViewArrayDecoder::DeltaLength(
                ByteViewArrayDecoderDeltaLength::new(data, validate_utf8)?,
            ),
            Encoding::DELTA_BYTE_ARRAY => ByteViewArrayDecoder::DeltaByteArray(
                ByteViewArrayDecoderDelta::new(data, validate_utf8)?,
            ),
            _ => {
                return Err(general_err!(
                    "unsupported encoding for byte array: {}",
                    encoding
                ));
            }
        };

        Ok(decoder)
    }

    /// Read up to `len` values to `out` with the optional dictionary
    pub fn read(
        &mut self,
        out: &mut ViewBuffer,
        len: usize,
        dict: Option<&Arc<ViewBuffer>>,
    ) -> Result<usize> {
        if !matches!(self, ByteViewArrayDecoder::Dictionary(_)) {
            out.look_up_keys();
        }
        match self {
            ByteViewArrayDecoder::Plain(d) => d.read(out, len),
            ByteViewArrayDecoder::Dictionary(d) => {
                let dict = dict
                    .ok_or_else(|| general_err!("dictionary required for dictionary encoding"))?;
                match out.keys_of(dict) {
                    Some(keys) => d.read_keys(keys, dict.views.len(), len),
                    None => d.read(out, dict, len),
                }
            }
            ByteViewArrayDecoder::DeltaLength(d) => d.read(out, len),
            ByteViewArrayDecoder::DeltaByteArray(d) => d.read(out, len),
        }
    }

    /// Skip `len` values
    pub fn skip(&mut self, len: usize, dict: Option<&ViewBuffer>) -> Result<usize> {
        match self {
            ByteViewArrayDecoder::Plain(d) => d.skip(len),
            ByteViewArrayDecoder::Dictionary(d) => {
                let dict = dict
                    .ok_or_else(|| general_err!("dictionary required for dictionary encoding"))?;
                d.skip(dict, len)
            }
            ByteViewArrayDecoder::DeltaLength(d) => d.skip(len),
            ByteViewArrayDecoder::DeltaByteArray(d) => d.skip(len),
        }
    }
}

/// Decoder from [`Encoding::PLAIN`] data to [`ViewBuffer`]
pub struct ByteViewArrayDecoderPlain {
    buf: Buffer,
    offset: usize,

    validate_utf8: bool,

    /// This is a maximum as the null count is not always known, e.g. value data from
    /// a v1 data page
    max_remaining_values: usize,
}

impl ByteViewArrayDecoderPlain {
    // Keep the four length bytes and the payload, clearing the rest of an inline
    // view. Precompute the masks to avoid a variable 128-bit shift per value.
    const INLINE_MASKS: [u128; MAX_INLINE_VIEW_LEN as usize + 1] = {
        let mut masks = [0; MAX_INLINE_VIEW_LEN as usize + 1];
        let mut len = 0;
        while len < masks.len() {
            masks[len] = u128::MAX >> (8 * (MAX_INLINE_VIEW_LEN as usize - len));
            len += 1;
        }
        masks
    };

    pub fn new(
        buf: Bytes,
        num_levels: usize,
        num_values: Option<usize>,
        validate_utf8: bool,
    ) -> Self {
        Self {
            buf: Buffer::from(buf),
            offset: 0,
            max_remaining_values: num_values.unwrap_or(num_levels),
            validate_utf8,
        }
    }

    pub fn read(&mut self, output: &mut ViewBuffer, len: usize) -> Result<usize> {
        if self.validate_utf8 {
            self.read_impl::<true>(output, len)
        } else {
            self.read_impl::<false>(output, len)
        }
    }

    fn read_impl<const VALIDATE_UTF8: bool>(
        &mut self,
        output: &mut ViewBuffer,
        len: usize,
    ) -> Result<usize> {
        // avoid creating a new buffer if the last buffer is the same as the current buffer
        // This is especially useful when row-level filtering is applied, where we call lots of small `read` over the same buffer.
        let block_id = {
            if output.buffers.last().is_some_and(|x| x.ptr_eq(&self.buf)) {
                output.buffers.len() as u32 - 1
            } else {
                output.append_block(self.buf.clone())
            }
        };

        let to_read = len.min(self.max_remaining_values);

        let buf: &[u8] = self.buf.as_ref();
        let buf_len = buf.len();
        let mut end_offset = self.offset;
        let mut utf8_validation_begin = end_offset;

        output.views.reserve(to_read);

        // Safety: we reserved enough space in output.views
        // and we will only write up to to_read views / track how many views we wrote.
        // Ideally, we would use `Vec::extend` here, but this generates sub-optimal code.
        let views_ptr = output.views.as_mut_ptr().wrapping_add(output.views.len());
        for i in 0..to_read {
            let start_offset = end_offset + 4;

            if start_offset > buf_len {
                return Err(ParquetError::EOF("eof decoding byte array".into()));
            }

            // Safety: we have checked that start_offset <= buf_len
            let len = u32::from_le_bytes(
                unsafe { buf.get_unchecked(end_offset..start_offset) }
                    .try_into()
                    .unwrap(),
            );

            end_offset = start_offset + len as usize;

            if end_offset > buf_len {
                return Err(ParquetError::EOF("eof decoding byte array".into()));
            }

            if VALIDATE_UTF8 {
                // It seems you are trying to understand what's going on here, take a breath and be patient.
                // Utf-8 validation is a non-trivial task, here are some background facts:
                // (1) Validating one 2048-byte string is much faster than validating 128 of 16-byte string.
                //     As shown in https://github.com/apache/arrow-rs/pull/6009#issuecomment-2211174229
                //     Potentially because the SIMD operations favor longer strings.
                // (2) Practical strings are short, 99% of strings are smaller than 100 bytes, as shown in paper:
                //     https://www.vldb.org/pvldb/vol17/p148-zeng.pdf, Figure 5f.
                // (3) Parquet plain encoding makes utf-8 validation harder,
                //     because it stores the length of each string right before the string.
                //     This means naive utf-8 validation will be slow, because the validation need to skip the length bytes.
                //     I.e., the validation cannot validate the buffer in one pass, but instead, validate strings chunk by chunk.
                //
                // Given the above observations, the goal is to do batch validation as much as possible.
                // The key idea is that if the length is smaller than 128 (99% of the case), then the length bytes are valid utf-8, as reasoned below:
                // If the length is smaller than 128, its 4-byte encoding are [0, 0, 0, len].
                // Each of the byte is a valid ASCII character, so they are valid utf-8.
                // Since they are all smaller than 128, the won't break a utf-8 code point (won't mess with later bytes).
                //
                // The implementation keeps a water mark `utf8_validation_begin` to track the beginning of the buffer that is not validated.
                // If the length is smaller than 128, then we continue to next string.
                // If the length is larger than 128, then we validate the buffer before the length bytes, and move the water mark to the beginning of next string.
                if len >= 128 {
                    // unfortunately, the len bytes may not be valid utf8, we need to wrap up and validate everything before it.
                    check_valid_utf8(unsafe {
                        buf.get_unchecked(utf8_validation_begin..start_offset - 4)
                    })?;
                    // move the cursor to skip the len bytes.
                    utf8_validation_begin = start_offset;
                }
            }

            let view = if len > MAX_INLINE_VIEW_LEN {
                ByteView::new(len, &buf[start_offset..start_offset + 4])
                    .with_buffer_index(block_id)
                    .with_offset(start_offset as u32)
                    .as_u128()
            } else if len == 0 {
                0
            } else if let Some(word) = buf[start_offset - 4..].first_chunk::<16>() {
                // PLAIN stores the same little-endian length and payload as
                // an inline view. Clear any bytes read from following values.
                u128::from_le_bytes(*word) & Self::INLINE_MASKS[len as usize]
            } else {
                // At the end of the page there may be fewer than 16 bytes left.
                make_view(
                    &buf[start_offset..end_offset],
                    block_id,
                    start_offset as u32,
                )
            };
            // Safety: views_ptr is valid for writes, and we have reserved enough space.
            unsafe {
                views_ptr.add(i).write(view);
            }
        }

        // Safety: we have written `to_read` views to `views_ptr`
        unsafe {
            output.views.set_len(output.views.len() + to_read);
        }
        if VALIDATE_UTF8 {
            // validate values from the previously validated location up to (but not including)
            // the length of this string
            check_valid_utf8(unsafe { buf.get_unchecked(utf8_validation_begin..end_offset) })?;
        }

        self.offset = end_offset;
        self.max_remaining_values -= to_read;

        Ok(to_read)
    }

    pub fn skip(&mut self, to_skip: usize) -> Result<usize> {
        let to_skip = to_skip.min(self.max_remaining_values);
        let mut skip = 0;
        let buf: &[u8] = self.buf.as_ref();

        while self.offset < self.buf.len() && skip != to_skip {
            if self.offset + 4 > buf.len() {
                return Err(ParquetError::EOF("eof decoding byte array".into()));
            }
            let len_bytes: [u8; 4] = buf[self.offset..self.offset + 4].try_into().unwrap();
            let len = u32::from_le_bytes(len_bytes) as usize;
            skip += 1;
            self.offset = self.offset + 4 + len;
        }
        self.max_remaining_values -= skip;
        Ok(skip)
    }
}

pub struct ByteViewArrayDecoderDictionary {
    decoder: DictIndexDecoder,
}

impl ByteViewArrayDecoderDictionary {
    fn new(data: Bytes, num_levels: usize, num_values: Option<usize>) -> Result<Self> {
        Ok(Self {
            decoder: DictIndexDecoder::new(data, num_levels, num_values)?,
        })
    }

    /// Reads the next indexes from self.decoder
    /// the indexes are assumed to be indexes into `dict`
    /// the output values are written to output
    ///
    /// Assumptions / Optimization
    /// This function checks if dict.buffers() are the last buffers in `output`, and if so
    /// reuses the dictionary page buffers directly without copying data
    ///
    /// If the dictionary is empty, the buffer contains empty view.
    fn read(&mut self, output: &mut ViewBuffer, dict: &ViewBuffer, len: usize) -> Result<usize> {
        if dict.is_empty() || len == 0 {
            return Ok(0);
        }

        // Check if the last few buffer of `output`` are the same as the `dict` buffer
        // This is to avoid creating a new buffers if the same dictionary is used for multiple `read`
        let need_to_create_new_buffer = {
            if output.buffers.len() >= dict.buffers.len() {
                let offset = output.buffers.len() - dict.buffers.len();
                output.buffers[offset..]
                    .iter()
                    .zip(dict.buffers.iter())
                    .any(|(a, b)| !a.ptr_eq(b))
            } else {
                true
            }
        };

        if need_to_create_new_buffer {
            for b in &dict.buffers {
                output.buffers.push(b.clone());
            }
        }

        // Calculate the offset of the dictionary buffers in the output buffers
        // For example if the 2nd buffer in the dictionary is the 5th buffer in the output buffers,
        // then the base_buffer_idx is 5 - 2 = 3
        let base_buffer_idx = output.buffers.len() as u32 - dict.buffers.len() as u32;

        // Pre-reserve output capacity to avoid per-chunk reallocation in extend
        output.views.reserve(len);

        let rebase = |view: u128| {
            if view as u32 <= MAX_INLINE_VIEW_LEN {
                view
            } else {
                let mut view = ByteView::from(view);
                view.buffer_index += base_buffer_idx;
                view.into()
            }
        };
        // Defer the error until the batch is complete, preserving the first
        // bad key. Keep bookkeeping off the packed path and copy a whole
        // view from the selected reference on each iteration.
        #[cold]
        #[inline(never)]
        fn invalid(invalid_key: &mut Option<i32>, key: i32) -> &'static u128 {
            invalid_key.get_or_insert(key);
            &0
        }

        let dictionary = dict.views.as_slice();
        let mut invalid_key = None;
        let mut lookup = |&key: &i32| {
            *dictionary
                .get(key as usize)
                .unwrap_or_else(|| invalid(&mut invalid_key, key))
        };
        let read = self.decoder.read_runs(len, |keys, repeats| {
            if repeats > 1 {
                let view = rebase(lookup(&keys[0]));
                output.views.resize(output.views.len() + repeats, view);
            } else if base_buffer_idx == 0 {
                output.views.extend(keys.iter().map(&mut lookup));
            } else {
                output
                    .views
                    .extend(keys.iter().map(&mut lookup).map(rebase));
            }
            Ok(())
        })?;
        if let Some(key) = invalid_key {
            return Err(general_err!("invalid key={} for dictionary", key));
        }
        Ok(read)
    }

    /// Reads the next up to `len` indexes into a dictionary of `values` values, at most 65536,
    /// to `output`.
    fn read_keys(&mut self, output: &mut Vec<u16>, values: usize, len: usize) -> Result<usize> {
        if self.decoder.fits_u16() {
            let start = output.len();
            let read = self.decoder.read_u16(output, len)?;
            let keys = &output[start..];
            // The largest key shows whether any is invalid, without a branch per key.
            if let Some(key) = keys.iter().copied().max()
                && usize::from(key) >= values
            {
                return Err(general_err!("invalid key={} for dictionary", key));
            }
            return Ok(read);
        }
        output.reserve(len);
        self.decoder.read_runs(len, |keys, repeats| {
            // A negative key is a large one. Without a branch per key, as invalid ones are rare.
            let invalid = |key: i32| key as u32 as usize >= values;
            if keys.iter().fold(false, |any, &key| any | invalid(key)) {
                let key = keys.iter().find(|&&key| invalid(key)).unwrap_or(&0);
                return Err(general_err!("invalid key={} for dictionary", key));
            }
            if repeats > 1 {
                output.resize(output.len() + repeats, keys[0] as u16);
            } else {
                output.extend(keys.iter().map(|&key| key as u16));
            }
            Ok(())
        })
    }

    fn skip(&mut self, dict: &ViewBuffer, to_skip: usize) -> Result<usize> {
        if dict.is_empty() {
            return Ok(0);
        }
        self.decoder.skip(to_skip)
    }
}

/// Decoder from [`Encoding::DELTA_LENGTH_BYTE_ARRAY`] data to [`ViewBuffer`]
pub struct ByteViewArrayDecoderDeltaLength {
    lengths: Vec<i32>,
    data: Bytes,
    length_offset: usize,
    data_offset: usize,
    validate_utf8: bool,
}

impl ByteViewArrayDecoderDeltaLength {
    fn new(data: Bytes, validate_utf8: bool) -> Result<Self> {
        let mut len_decoder = DeltaBitPackDecoder::<Int32Type>::new();
        len_decoder.set_data(data.clone(), 0)?;
        let values = len_decoder.values_left();

        let mut lengths = vec![0; values];
        len_decoder.get(&mut lengths)?;

        let mut total_bytes = 0;

        for l in &lengths {
            if *l < 0 {
                return Err(ParquetError::General(
                    "negative delta length byte array length".to_string(),
                ));
            }
            total_bytes += *l as usize;
        }

        if total_bytes + len_decoder.get_offset() > data.len() {
            return Err(ParquetError::General(
                "Insufficient delta length byte array bytes".to_string(),
            ));
        }

        Ok(Self {
            lengths,
            data,
            validate_utf8,
            length_offset: 0,
            data_offset: len_decoder.get_offset(),
        })
    }

    fn read(&mut self, output: &mut ViewBuffer, len: usize) -> Result<usize> {
        let to_read = len.min(self.lengths.len() - self.length_offset);
        output.views.reserve(to_read);

        let src_lengths = &self.lengths[self.length_offset..self.length_offset + to_read];

        // Zero copy convert `bytes::Bytes` into `arrow_buffer::Buffer`
        let bytes = Buffer::from(self.data.clone());
        let block_id = output.append_block(bytes);

        let mut current_offset = self.data_offset;
        let initial_offset = current_offset;

        output.views.extend(src_lengths.iter().map(|length| {
            let len = *length as u32;
            let start_offset = current_offset;
            current_offset += len as usize;
            // # Safety
            // The length and offset are guaranteed valid by the entry check in `new`
            make_view(
                &self.data[start_offset..start_offset + len as usize],
                block_id,
                start_offset as u32,
            )
        }));

        // Delta length encoding has continuous strings, we can validate utf8 in one go
        if self.validate_utf8 {
            check_valid_utf8(&self.data[initial_offset..current_offset])?;
        }

        self.data_offset = current_offset;
        self.length_offset += to_read;

        Ok(to_read)
    }

    fn skip(&mut self, to_skip: usize) -> Result<usize> {
        let remain_values = self.lengths.len() - self.length_offset;
        let to_skip = remain_values.min(to_skip);

        let src_lengths = &self.lengths[self.length_offset..self.length_offset + to_skip];
        let total_bytes: usize = src_lengths.iter().map(|x| *x as usize).sum();

        self.data_offset += total_bytes;
        self.length_offset += to_skip;
        Ok(to_skip)
    }
}

/// Decoder from [`Encoding::DELTA_BYTE_ARRAY`] to [`ViewBuffer`]
pub struct ByteViewArrayDecoderDelta {
    decoder: DeltaByteArrayDecoder,
    validate_utf8: bool,
}

impl ByteViewArrayDecoderDelta {
    fn new(data: Bytes, validate_utf8: bool) -> Result<Self> {
        Ok(Self {
            decoder: DeltaByteArrayDecoder::new(data)?,
            validate_utf8,
        })
    }

    // Unlike other encodings, we need to copy the data.
    //
    //  DeltaByteArray data is stored using shared prefixes/suffixes,
    // which results in potentially non-contiguous
    // strings, while Arrow encodings require contiguous strings
    //
    // <https://parquet.apache.org/docs/file-format/data-pages/encodings/#delta-strings-delta_byte_array--7>

    fn read(&mut self, output: &mut ViewBuffer, len: usize) -> Result<usize> {
        let to_reserve = len.min(self.decoder.remaining());
        output.views.reserve(to_reserve);

        // array buffer only have long strings
        let mut array_buffer: Vec<u8> = Vec::with_capacity(4096);

        let buffer_id = output.buffers.len() as u32;

        // Use unsafe ptr writes instead of per-element push to avoid
        // repeated length checks. Safety: we reserved enough space above.
        let views_ptr = output.views.as_mut_ptr();
        let initial_len = output.views.len();
        let mut write_count = 0;

        let read = if !self.validate_utf8 {
            self.decoder.read(len, |bytes| {
                let offset = array_buffer.len();
                let view = make_view(bytes, buffer_id, offset as u32);
                if bytes.len() > 12 {
                    // only copy the data to buffer if the string can not be inlined.
                    array_buffer.extend_from_slice(bytes);
                }

                // Safety: views_ptr is valid for writes, we reserved enough space,
                // and write_count < to_reserve.
                unsafe {
                    views_ptr.add(initial_len + write_count).write(view);
                }
                write_count += 1;
                Ok(())
            })?
        } else {
            // utf8 validation buffer has only short strings. These short
            // strings are inlined into the views but we copy them into a
            // contiguous buffer to accelerate validation.
            let mut utf8_validation_buffer = Vec::with_capacity(4096);

            let v = self.decoder.read(len, |bytes| {
                let offset = array_buffer.len();
                let view = make_view(bytes, buffer_id, offset as u32);
                if bytes.len() > 12 {
                    // only copy the data to buffer if the string can not be inlined.
                    array_buffer.extend_from_slice(bytes);
                } else {
                    utf8_validation_buffer.extend_from_slice(bytes);
                }

                // Safety: views_ptr is valid for writes, we reserved enough space,
                // and write_count < to_reserve. Utf-8 validation is done later.
                unsafe {
                    views_ptr.add(initial_len + write_count).write(view);
                }
                write_count += 1;
                Ok(())
            })?;
            check_valid_utf8(&array_buffer)?;
            check_valid_utf8(&utf8_validation_buffer)?;
            v
        };

        // Safety: we wrote exactly `read` views via ptr writes above
        unsafe {
            output.views.set_len(initial_len + read);
        }

        let actual_block_id = output.append_block(Buffer::from_vec(array_buffer));
        assert_eq!(actual_block_id, buffer_id);
        Ok(read)
    }

    fn skip(&mut self, to_skip: usize) -> Result<usize> {
        self.decoder.skip(to_skip)
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::StringViewArray;
    use arrow_buffer::Buffer;

    use crate::{
        arrow::{
            array_reader::test_util::{byte_array_all_encodings, encode_byte_array, utf8_column},
            buffer::view_buffer::ViewBuffer,
            record_reader::buffer::ValuesBuffer,
        },
        basic::Encoding,
        column::reader::decoder::ColumnValueDecoder,
        data_type::ByteArray,
    };

    use super::*;

    #[test]
    fn dictionary_runs_across_reads_skips_and_packed_indices() {
        let long = "string held in the dictionary buffer";
        let dictionary = encode_byte_array(Encoding::PLAIN, &["short".into(), long.into()]);
        // One-bit keys: 128 ones, eight packed keys starting with zero,
        // then 128 zeros. Read and skip across both boundaries.
        let data = Bytes::from_static(&[1, 0x80, 2, 1, 3, 0xaa, 0x80, 2, 0]);
        for rebase in [false, true] {
            let mut decoder = ByteViewArrayColumnValueDecoder::new(&utf8_column());
            decoder
                .set_dict(dictionary.clone(), 2, Encoding::PLAIN, false)
                .unwrap();
            decoder
                .set_data(Encoding::RLE_DICTIONARY, data.clone(), 264, None)
                .unwrap();
            let mut output = ViewBuffer::with_capacity(0);
            if rebase {
                output.append_block(Buffer::from(b"unrelated data".as_slice()));
            }

            assert_eq!(decoder.read(&mut output, 1).unwrap(), 1);
            assert_eq!(decoder.skip_values(119).unwrap(), 119);
            assert_eq!(decoder.read(&mut output, 11).unwrap(), 11);
            assert_eq!(decoder.skip_values(3).unwrap(), 3);
            assert_eq!(decoder.read(&mut output, 200).unwrap(), 130);
            assert_eq!(decoder.read(&mut output, 1).unwrap(), 0);
            let array = output.into_array(None, &ArrowType::Utf8View);
            let strings = array.as_any().downcast_ref::<StringViewArray>().unwrap();
            let mut expected = vec![Some(long); 9];
            expected.extend([
                Some("short"),
                Some(long),
                Some("short"),
                Some("short"),
                Some(long),
            ]);
            expected.extend([Some("short"); 128]);
            assert_eq!(strings.iter().collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn first_invalid_dictionary_index_survives_a_following_run() {
        let mut decoder = ByteViewArrayColumnValueDecoder::new(&utf8_column());
        let dict = encode_byte_array(Encoding::PLAIN, &["only".into()]);
        decoder.set_dict(dict, 1, Encoding::PLAIN, false).unwrap();
        // Eight two-bit indices starting with 1, then 128 copies of 2.
        let data = Bytes::from_static(&[2, 3, 1, 0, 0x80, 2, 2]);
        decoder
            .set_data(Encoding::RLE_DICTIONARY, data, 136, Some(136))
            .unwrap();
        let mut output = ViewBuffer::with_capacity(0);
        let error = decoder.read(&mut output, 136).unwrap_err();
        assert!(error.to_string().contains("invalid key=1 for dictionary"));
    }

    #[test]
    fn invalid_repeated_dictionary_key() {
        let mut decoder = ByteViewArrayColumnValueDecoder::new(&utf8_column());
        let dict = encode_byte_array(Encoding::PLAIN, &["only".into()]);
        decoder.set_dict(dict, 1, Encoding::PLAIN, false).unwrap();
        // Repeat index 1 with only one dictionary entry.
        let data = Bytes::from_static(&[1, 0x80, 2, 1]);
        decoder
            .set_data(Encoding::RLE_DICTIONARY, data, 128, Some(128))
            .unwrap();
        let mut output = ViewBuffer::with_capacity(0);
        let error = decoder.read(&mut output, 128).unwrap_err();
        assert!(error.to_string().contains("invalid key=1 for dictionary"));
    }

    #[test]
    fn test_byte_array_string_view_decoder() {
        let (pages, encoded_dictionary) =
            byte_array_all_encodings(vec!["hello", "world", "large payload over 12 bytes", "b"]);

        let column_desc = utf8_column();
        let mut decoder = ByteViewArrayColumnValueDecoder::new(&column_desc);

        decoder
            .set_dict(encoded_dictionary, 4, Encoding::RLE_DICTIONARY, false)
            .unwrap();

        for (encoding, page) in pages {
            let mut output = ViewBuffer::with_capacity(0);
            decoder.set_data(encoding, page, 4, Some(4)).unwrap();

            assert_eq!(decoder.read(&mut output, 1).unwrap(), 1);
            assert_eq!(decoder.read(&mut output, 1).unwrap(), 1);
            assert_eq!(decoder.read(&mut output, 2).unwrap(), 2);
            assert_eq!(decoder.read(&mut output, 4).unwrap(), 0);

            assert_eq!(output.views.len(), 4);

            let valid = [false, false, true, true, false, true, true, false, false];
            let valid_buffer = Buffer::from_iter(valid.iter().copied());

            output
                .pad_nulls(0, 4, valid.len(), valid_buffer.as_slice())
                .unwrap();
            let array = output.into_array(Some(valid_buffer), &ArrowType::Utf8View);
            let strings = array.as_any().downcast_ref::<StringViewArray>().unwrap();

            assert_eq!(
                strings.iter().collect::<Vec<_>>(),
                vec![
                    None,
                    None,
                    Some("hello"),
                    Some("world"),
                    None,
                    Some("large payload over 12 bytes"),
                    Some("b"),
                    None,
                    None,
                ]
            );
        }
    }

    #[test]
    fn plain_views_match_builder_at_every_inline_length() {
        for len in 0..=13 {
            let mut data = vec![0xff]; // The page need not start at an aligned address.
            let mut expected = Vec::new();
            // The first value has more bytes after it. The last ends at the page boundary.
            for size in [len, 13, 1, 0, 12, 13, 127, 128, 257, len] {
                let bytes = vec![b'x'; size];
                data.extend_from_slice(&(size as u32).to_le_bytes());
                expected.push(make_view(&bytes, 1, (data.len() - 1) as u32));
                data.extend_from_slice(&bytes);
            }
            let page = Bytes::from(data).slice(1..);
            for validate in [true, false] {
                let mut decoder =
                    ByteViewArrayDecoderPlain::new(page.clone(), expected.len(), None, validate);
                let mut out = ViewBuffer::with_capacity(0);
                out.append_block(Buffer::from(b"other".as_slice()));
                assert_eq!(decoder.read(&mut out, 1).unwrap(), 1);
                assert_eq!(decoder.skip(2).unwrap(), 2);
                assert_eq!(
                    decoder.read(&mut out, usize::MAX).unwrap(),
                    expected.len() - 3
                );
                assert_eq!(out.views[0], expected[0]);
                assert_eq!(out.views[1..], expected[3..]);
                assert_eq!(out.buffers.len(), 2);
            }
        }
    }

    #[test]
    fn plain_view_reads_preserve_validation() {
        // There are enough bytes for a view but not the declared value.
        let mut data = vec![0; 16];
        data[0] = 13;
        let mut decoder = ByteViewArrayDecoderPlain::new(data.into(), 1, None, false);
        let mut out = ViewBuffer::with_capacity(0);
        assert!(matches!(
            decoder.read(&mut out, 1),
            Err(ParquetError::EOF(_))
        ));

        let page = Bytes::from_static(b"\x01\0\0\0\xff\x08\0\0\0abcdefgh");
        let mut strings = ByteViewArrayDecoderPlain::new(page.clone(), 2, None, true);
        assert!(strings.read(&mut out, 1).is_err());

        let mut binary = ByteViewArrayDecoderPlain::new(page, 2, None, false);
        let mut out = ViewBuffer::with_capacity(0);
        assert_eq!(binary.read(&mut out, 1).unwrap(), 1);
        assert_eq!(out.views, [make_view(&[0xff], 0, 4)]);
    }

    #[test]
    fn test_byte_view_array_plain_decoder_reuse_buffer() {
        let byte_array = vec!["hello", "world", "large payload over 12 bytes", "b"];
        let byte_array: Vec<ByteArray> = byte_array.into_iter().map(|x| x.into()).collect();
        let pages = encode_byte_array(Encoding::PLAIN, &byte_array);

        let column_desc = utf8_column();
        let mut decoder = ByteViewArrayColumnValueDecoder::new(&column_desc);

        let mut view_buffer = ViewBuffer::with_capacity(0);
        decoder.set_data(Encoding::PLAIN, pages, 4, None).unwrap();
        decoder.read(&mut view_buffer, 1).unwrap();
        decoder.read(&mut view_buffer, 1).unwrap();
        assert_eq!(view_buffer.buffers.len(), 1);

        decoder.read(&mut view_buffer, 1).unwrap();
        assert_eq!(view_buffer.buffers.len(), 1);
    }

    /// A mask selects the same rows however their pages are encoded: of one dictionary, of the
    /// dictionaries of several row groups in one batch, and of a dictionary given up for plain
    /// pages, with nulls and without.
    #[test]
    fn masks_select_values_kept_as_keys() {
        use crate::arrow::ArrowWriter;
        use crate::arrow::arrow_reader::{
            ParquetRecordBatchReaderBuilder, RowSelection, RowSelectionPolicy,
        };
        use crate::file::properties::WriterProperties;
        use arrow_array::{ArrayRef, BinaryViewArray, BooleanArray, RecordBatch};

        const ROWS: usize = 6000;
        let value = |row: usize, distinct: usize| {
            let key = (row * 7919) % distinct;
            match key % 3 {
                0 => format!("{key}"),
                1 => format!("value {key}, too long to be inlined"),
                // Another in each part of the rows.
                _ => format!("part {} of {key}", row / 1000),
            }
        };
        let nullable = |row: usize, distinct: usize| {
            // Whole pages of nulls, then every fifth.
            (!(500..1100).contains(&row) && !row.is_multiple_of(5)).then(|| value(row, distinct))
        };
        let strings = |distinct| -> ArrayRef {
            Arc::new(StringViewArray::from_iter_values(
                (0..ROWS).map(|row| value(row, distinct)),
            ))
        };
        let batch = RecordBatch::try_from_iter_with_nullable([
            ("few", strings(5), false),
            ("many", strings(5000), false),
            (
                "nulls",
                Arc::new(StringViewArray::from_iter(
                    (0..ROWS).map(|row| nullable(row, 40)),
                )) as ArrayRef,
                true,
            ),
            (
                "binary",
                Arc::new(BinaryViewArray::from_iter(
                    (0..ROWS).map(|row| nullable(row, 300).map(String::into_bytes)),
                )) as ArrayRef,
                true,
            ),
        ])
        .unwrap();
        for group_rows in [ROWS, 1500] {
            let properties = WriterProperties::builder()
                .set_max_row_group_row_count(Some(group_rows))
                .set_data_page_row_count_limit(250)
                .set_write_batch_size(50)
                // Holds the few values and those with nulls, but not the many.
                .set_dictionary_page_size_limit(16 << 10)
                .build();
            let mut file = vec![];
            let mut writer =
                ArrowWriter::try_new(&mut file, batch.schema(), Some(properties)).unwrap();
            writer.write(&batch).unwrap();
            let metadata = writer.close().unwrap();
            assert_eq!(metadata.num_row_groups(), ROWS.div_ceil(group_rows));
            let file = Bytes::from(file);
            for every in [1, 2, 13, 400] {
                for batch_size in [1, 64, 8192] {
                    let mask = BooleanArray::from_iter(
                        (0..ROWS).map(|row| Some((row * 31 + row / 700) % every == 0)),
                    );
                    let read = ParquetRecordBatchReaderBuilder::try_new(file.clone())
                        .unwrap()
                        .with_row_selection(RowSelection::from_filters(std::slice::from_ref(&mask)))
                        .with_row_selection_policy(RowSelectionPolicy::Mask)
                        .with_batch_size(batch_size)
                        .build()
                        .unwrap()
                        .collect::<Result<Vec<_>, _>>()
                        .unwrap();
                    for column in read.iter().flat_map(|batch| batch.columns()) {
                        column.to_data().validate_full().unwrap();
                    }
                    let read = arrow_select::concat::concat_batches(&batch.schema(), &read);
                    let expected = arrow_select::filter::filter_record_batch(&batch, &mask);
                    assert_eq!(
                        read.unwrap(),
                        expected.unwrap(),
                        "{group_rows} {every} {batch_size}"
                    );
                }
            }
        }
    }

    #[test]
    fn keys_are_kept_until_other_values_are_read() {
        let dictionary = |values: &[&str]| {
            let mut dictionary = ViewBuffer::with_capacity(0);
            for value in values {
                let block = dictionary.append_block(Buffer::from(value.as_bytes()));
                dictionary.views.push(make_view(value.as_bytes(), block, 0));
            }
            Arc::new(dictionary)
        };
        let page = |keys: &[u8]| {
            // Each key as a run of one, of the width of a byte.
            let runs = keys.iter().flat_map(|&key| [1 << 1, key]);
            let data = std::iter::once(8).chain(runs).collect::<Vec<u8>>();
            ByteViewArrayDecoder::new(
                Encoding::RLE_DICTIONARY,
                data.into(),
                keys.len(),
                Some(keys.len()),
                true,
            )
            .unwrap()
        };
        let first = dictionary(&["a", "the second value, not inlined"]);
        let second = dictionary(&["the third value, not inlined"]);

        let mut values = ViewBuffer::with_capacity(0);
        values.keep_keys();
        assert_eq!(page(&[1, 0]).read(&mut values, 2, Some(&first)).unwrap(), 2);
        assert_eq!(page(&[0]).read(&mut values, 1, Some(&first)).unwrap(), 1);
        assert!(values.views.is_empty());
        assert_eq!(page(&[0]).read(&mut values, 1, Some(&second)).unwrap(), 1);
        assert_eq!(values.views.len(), 4);
        let array = values.into_array(None, &ArrowType::Utf8View);
        assert_eq!(
            array.as_any().downcast_ref::<StringViewArray>().unwrap(),
            &StringViewArray::from(vec![
                "the second value, not inlined",
                "a",
                "a",
                "the third value, not inlined"
            ])
        );

        // A key past the dictionary is an error, as when it is looked up at once.
        for keep in [false, true] {
            let mut values = ViewBuffer::with_capacity(0);
            if keep {
                values.keep_keys();
            }
            let error = page(&[1, 2])
                .read(&mut values, 2, Some(&first))
                .unwrap_err();
            assert_eq!(
                error.to_string(),
                "Parquet error: invalid key=2 for dictionary"
            );
        }
    }
}
