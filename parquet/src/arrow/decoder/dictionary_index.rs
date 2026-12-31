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

use bytes::Bytes;

use crate::encodings::rle::{MAX_RLE_DICTIONARY_BIT_WIDTH, RleDecoder};
use crate::errors::{ParquetError, Result};

/// Decoder for `Encoding::RLE_DICTIONARY` indices
pub struct DictIndexDecoder {
    /// Decoder for the dictionary offsets array
    decoder: RleDecoder,

    /// We want to decode the offsets in chunks so we will maintain an internal buffer of decoded
    /// offsets
    index_buf: Box<[i32; 1024]>,
    /// Current length of `index_buf`
    index_buf_len: usize,
    /// Current offset into `index_buf`. If `index_buf_offset` == `index_buf_len` then we've consumed
    /// the entire buffer and need to decode another chunk of offsets.
    index_offset: usize,

    /// This is a maximum as the null count is not always known, e.g. value data from
    /// a v1 data page
    max_remaining_values: usize,
}

impl DictIndexDecoder {
    /// Create a new [`DictIndexDecoder`] with the provided data page, the number of levels
    /// associated with this data page, and the number of non-null values (if known)
    pub fn new(data: Bytes, num_levels: usize, num_values: Option<usize>) -> Result<Self> {
        let bit_width = *data
            .first()
            .ok_or_else(|| general_err!("dictionary index page is empty"))?;
        if bit_width > MAX_RLE_DICTIONARY_BIT_WIDTH {
            return Err(general_err!(
                "Invalid or corrupted RLE bit width {bit_width}. Max allowed is {MAX_RLE_DICTIONARY_BIT_WIDTH}"
            ));
        }
        let mut decoder = RleDecoder::new(bit_width);
        decoder.set_data(data.slice(1..))?;

        Ok(Self {
            decoder,
            index_buf: Box::new([0; 1024]),
            index_buf_len: 0,
            index_offset: 0,
            max_remaining_values: num_values.unwrap_or(num_levels),
        })
    }

    /// Read up to `len` values, returning the number of values read
    /// and calling `f` with each decoded dictionary index
    ///
    /// Will short-circuit and return on error
    #[inline(always)]
    pub fn read<F: FnMut(&[i32]) -> Result<()>>(&mut self, len: usize, mut f: F) -> Result<usize> {
        self.read_impl(len, false, |keys, _| f(keys))
    }

    /// Like [`Self::read`], but a single key can represent a repeated run.
    /// The callback receives a repeat count of one for ordinary slices.
    #[inline(always)]
    pub(crate) fn read_runs(
        &mut self,
        len: usize,
        f: impl FnMut(&[i32], usize) -> Result<()>,
    ) -> Result<usize> {
        self.read_impl(len, true, f)
    }

    /// Whether every index fits 16 bits, by the width that the page stores them in.
    pub(crate) fn fits_u16(&self) -> bool {
        self.decoder.bit_width() <= u16::BITS as u8
    }

    /// Appends up to `len` indices, which must [fit 16 bits](Self::fits_u16), to `output`,
    /// unpacking them there. Returns the number of indices read, and the largest or 0.
    pub(crate) fn read_u16(&mut self, output: &mut Vec<u16>, len: usize) -> Result<(usize, u16)> {
        let len = len.min(self.max_remaining_values);
        let start = output.len();
        output.reserve(len);

        // Indices that another kind of read left in the buffer.
        let buffered = len.min(self.index_buf_len - self.index_offset);
        let indices = &self.index_buf[self.index_offset..self.index_offset + buffered];
        output.extend(indices.iter().map(|&index| index as u16));
        self.index_offset += buffered;
        let largest = |indices: &[u16]| indices.iter().copied().max().unwrap_or(0);
        let mut most = largest(&output[start..]);

        output.resize(start + len, 0);
        let mut read = buffered;
        while read < len {
            let rest = &mut output[start + read..];
            let (repeated, count) = self.decoder.read_indices(len - read, rest)?;
            if count == 0 {
                break;
            }
            let rest = &mut rest[..count];
            // A long run has one index to compare.
            most = most.max(match repeated {
                Some(index) => {
                    rest.fill(index);
                    index
                }
                None => largest(rest),
            });
            read += count;
        }
        output.truncate(start + read);
        self.max_remaining_values -= read;
        Ok((read, most))
    }

    #[inline(always)]
    fn read_impl(
        &mut self,
        len: usize,
        preserve_runs: bool,
        mut f: impl FnMut(&[i32], usize) -> Result<()>,
    ) -> Result<usize> {
        let total_to_read = len.min(self.max_remaining_values);

        let mut values_read = 0;

        let index_buf = self.index_buf.as_mut();
        while values_read < total_to_read {
            if self.index_offset == self.index_buf_len {
                let read = if preserve_runs {
                    let (key, count) = self
                        .decoder
                        .read_indices(total_to_read - values_read, index_buf)?;
                    if let Some(key) = key {
                        f(&[key], count)?;
                        values_read += count;
                        continue;
                    }
                    count
                } else {
                    self.decoder.get_batch(index_buf)?
                };
                if read == 0 {
                    break;
                }
                self.index_buf_len = read;
                self.index_offset = 0;
            }

            let available = self.index_buf_len - self.index_offset;
            let n = available.min(total_to_read - values_read);

            f(&index_buf[self.index_offset..self.index_offset + n], 1)?;

            self.index_offset += n;
            values_read += n;
        }
        self.max_remaining_values -= values_read;

        Ok(values_read)
    }

    /// Skip up to `to_skip` values, returning the number of values skipped
    pub fn skip(&mut self, to_skip: usize) -> Result<usize> {
        let to_skip = to_skip.min(self.max_remaining_values);

        let mut values_skip = 0;
        while values_skip < to_skip {
            if self.index_offset == self.index_buf_len {
                // Instead of reloading the buffer, just skip in the decoder
                let skip = self.decoder.skip(to_skip - values_skip)?;

                if skip == 0 {
                    break;
                }

                self.max_remaining_values -= skip;
                values_skip += skip;
            } else {
                // We still have indices buffered, so skip within the buffer
                let skip = (to_skip - values_skip).min(self.index_buf_len - self.index_offset);

                self.index_offset += skip;
                self.max_remaining_values -= skip;
                values_skip += skip;
            }
        }
        Ok(values_skip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_of_16_bits_mix_with_other_reads_and_skips() {
        use crate::encodings::rle::RleEncoder;

        // Runs of one key, of 1 to 90, between keys that differ.
        let keys: Vec<u16> = (0..20_000u32)
            .map(|i| {
                if i % 300 < i / 200 {
                    7
                } else {
                    (i * 7919 % 600) as u16
                }
            })
            .collect();
        let mut encoder = RleEncoder::new(10, 1 << 16);
        keys.iter().for_each(|&key| encoder.put(u64::from(key)));
        let mut data = vec![10];
        data.extend_from_slice(&encoder.consume());
        let data = Bytes::from(data);
        for step in [1, 7, 100, 1500, 30_000] {
            let mut decoder =
                DictIndexDecoder::new(data.clone(), keys.len(), Some(keys.len())).unwrap();
            assert!(decoder.fits_u16());
            let (mut at, mut read) = (0, vec![]);
            for turn in 0.. {
                let from = read.len();
                let n = match turn % 4 {
                    0 | 2 => {
                        let (n, largest) = decoder.read_u16(&mut read, step).unwrap();
                        let expected = read[from..].iter().max();
                        assert_eq!(largest, expected.copied().unwrap_or(0));
                        n
                    }
                    // Fills the buffer of 32-bit indices and leaves some in it.
                    1 => decoder
                        .read(step, |keys| {
                            read.extend(keys.iter().map(|&key| key as u16));
                            Ok(())
                        })
                        .unwrap(),
                    _ => decoder.skip(step / 3 + 1).unwrap(),
                };
                assert_eq!(read[from..], keys[at..at + read.len() - from]);
                at += n;
                if n == 0 {
                    break;
                }
            }
            assert_eq!(at, keys.len());
        }

        // An index of more bits than 16 is not read so, whatever its value.
        let wide = DictIndexDecoder::new(Bytes::from_static(&[17, 2, 1, 0, 0]), 1, Some(1));
        assert!(!wide.unwrap().fits_u16());
    }

    #[test]
    fn read_runs_preserves_buffered_indices_and_page_limit() {
        use crate::encodings::rle::RleEncoder;

        let keys: Vec<_> = [1, 8, 31, 32, 33, 1023, 1024, 1025, 4096]
            .into_iter()
            .flat_map(|n| {
                (0..n)
                    .map(|i| (i % 7) as u64)
                    .chain(std::iter::repeat_n(7, n))
            })
            .collect();
        let mut encoder = RleEncoder::new(3, keys.len());
        encoder.put_batch(&keys);
        let mut page = vec![3];
        page.extend(encoder.consume());

        // Leave part of the last run past the declared value count.
        let len = keys.len() - 17;
        let mut decoder = DictIndexDecoder::new(page.into(), keys.len(), Some(len)).unwrap();
        let mut offset = 0;
        let mut saw_run = false;
        for n in [1, 37, 1024, 3, 1345].into_iter().cycle() {
            let mut actual = Vec::new();
            let read = decoder
                .read_runs(n, |indices, repeats| {
                    if repeats > 1 {
                        saw_run = true;
                        assert_eq!(indices.len(), 1);
                    }
                    for _ in 0..repeats {
                        actual.extend(indices.iter().map(|&i| i as u64));
                    }
                    Ok(())
                })
                .unwrap();
            assert_eq!(read, n.min(len - offset));
            assert_eq!(actual, &keys[offset..offset + read]);
            if read == 0 {
                break;
            }
            offset += read;
            let skip = decoder.skip(11).unwrap();
            assert_eq!(skip, 11.min(len - offset));
            offset += skip;
        }
        assert!(saw_run);
    }

    #[test]
    fn zero_bit_run_is_bounded_by_requested_and_remaining_values() {
        // A single-entry dictionary, 128 repeats and only 100 non-null values.
        let data = Bytes::from_static(&[0, 0x80, 2]);
        let mut decoder = DictIndexDecoder::new(data, 128, Some(100)).unwrap();
        for (requested, expected) in [(0, 0), (40, 40), (128, 60), (1, 0)] {
            let mut produced = 0;
            let read = decoder
                .read_runs(requested, |keys, repeats| {
                    assert_eq!(keys, &[0]);
                    produced += repeats;
                    Ok(())
                })
                .unwrap();
            assert_eq!((read, produced), (expected, expected));
        }
    }

    #[test]
    fn test_dict_index_decoder_empty_data() {
        let Err(err) = DictIndexDecoder::new(Bytes::new(), 0, None) else {
            panic!("expected error");
        };
        assert_eq!(
            err.to_string(),
            "Parquet error: dictionary index page is empty"
        );
    }

    #[test]
    fn test_dict_index_decoder_invalid_bit_width() {
        let data = Bytes::from_static(&[33, 0, 0, 0]);
        let Err(err) = DictIndexDecoder::new(data, 1, None) else {
            panic!("expected error");
        };
        assert_eq!(
            err.to_string(),
            "Parquet error: Invalid or corrupted RLE bit width 33. Max allowed is 32"
        );
    }
}
