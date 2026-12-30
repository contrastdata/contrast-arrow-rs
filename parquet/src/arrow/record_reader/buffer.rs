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

use crate::errors::{ParquetError, Result};

/// A buffer that supports padding with nulls
pub trait ValuesBuffer {
    /// Create a new buffer with capacity for at least `capacity` logical values
    fn with_capacity(capacity: usize) -> Self;

    /// Reserve capacity for `additional` more logical values.
    ///
    /// Callers should use this once the level decoders have determined how
    /// many output slots are actually needed for the next read.
    fn reserve_exact(&mut self, additional: usize);

    /// If a column contains nulls, more level data may be read than value data, as null
    /// values are not encoded. Therefore, first the levels data is read, the null count
    /// determined, and then the corresponding number of values read to a [`ValuesBuffer`].
    ///
    /// It is then necessary to move this values data into positions that correspond to
    /// the non-null level positions. This is what this method does.
    ///
    /// It is provided with:
    ///
    /// - `read_offset` - the offset in [`ValuesBuffer`] to start null padding from
    /// - `values_read` - the number of values read
    /// - `levels_read` - the number of levels read
    /// - `valid_mask` - a packed mask of valid levels
    ///
    /// Returns an error if the inputs are inconsistent, for example because the
    /// decoded data was corrupt. This must not panic on such input.
    fn pad_nulls(
        &mut self,
        read_offset: usize,
        values_read: usize,
        levels_read: usize,
        valid_mask: &[u8],
    ) -> Result<()>;
}

impl<T: Copy + Default> ValuesBuffer for Vec<T> {
    fn with_capacity(capacity: usize) -> Self {
        Vec::with_capacity(capacity)
    }

    fn reserve_exact(&mut self, additional: usize) {
        Vec::reserve_exact(self, additional)
    }

    fn pad_nulls(
        &mut self,
        read_offset: usize,
        values_read: usize,
        levels_read: usize,
        valid_mask: &[u8],
    ) -> Result<()> {
        self.resize(read_offset + levels_read, T::default());

        if !spread_values(self, read_offset, read_offset + values_read, valid_mask) {
            return Err(general_err!("found corrupt level data while padding nulls"));
        }
        Ok(())
    }
}

/// The average length of the runs of valid levels in a word from which they are moved whole
///
/// Moving a run takes a call of `memmove`, which a few values moved one by one do not cost.
const MIN_AVERAGE_RUN: u32 = 6;

/// Moves the values `values[start..end]`, which are dense, to those levels from `start` on
/// that are valid in `valid_mask`. What the null levels then hold is arbitrary.
///
/// Returns false if the mask does not have as many valid levels as there are values. It does not
/// look at the levels before the last null, which all have a value.
fn spread_values<T: Copy>(values: &mut [T], start: usize, end: usize, valid_mask: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if matches!(size_of::<T>(), 4 | 8)
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("popcnt")
    {
        // SAFETY: the CPU has AVX2 and POPCNT
        return unsafe { avx2::spread_values(values, start, end, valid_mask) };
    }
    // SAFETY: `spread_word` has the contract that `spread_words` keeps
    unsafe {
        spread_words(
            values,
            start,
            end,
            valid_mask,
            |values, base, end, word, valid| spread_word(values, base, end, word, valid),
        )
    }
}

/// [`spread_values`], by a function that spreads the values of a word of the mask
///
/// Always inlined, to be compiled for the CPU features of its caller
///
/// # Safety
///
/// `spread_word` must be sound where the contract of the function [`spread_word`] holds,
/// `values` has all 64 levels from `base` on, which may all be written, and `end - valid` is at
/// most `base`.
#[inline(always)]
unsafe fn spread_words<T: Copy>(
    values: &mut [T],
    start: usize,
    mut end: usize,
    valid_mask: &[u8],
    spread_word: impl Fn(&mut [T], usize, usize, u64, u32),
) -> bool {
    assert!(start <= end && end <= values.len());

    // From the last level down, so that a value is read before its place is written
    let mut levels_end = values.len();
    while levels_end > end {
        let base = (levels_end - 1) & !63;
        let mut word = mask_word(valid_mask, base / 64);
        if word == u64::MAX && levels_end - base == 64 && base >= start && end - start >= 64 {
            end -= 64;
            values.copy_within(end..end + 64, base);
            levels_end = base;
            continue;
        }

        // Only the levels to fill
        word &= u64::MAX >> (64 - (levels_end - base));
        if base < start {
            word &= u64::MAX << (start - base);
        }
        let valid = word.count_ones();
        // The values that are left must fit the levels that are left
        if valid as usize > end - start || end - valid as usize > base.max(start) {
            return false;
        }
        // This keeps the contract: every level of `word` is less than `levels_end`, thus in
        // `values`, and there are `valid` values from `start` to `end`
        if start > base || levels_end - base < 64 {
            // Not to write over levels that are not of this read
            // SAFETY: as above
            unsafe { self::spread_word(values, base, end, word, valid) };
        } else {
            spread_word(values, base, end, word, valid);
        }
        end -= valid as usize;
        if base <= start {
            return true;
        }
        levels_end = base;
    }
    levels_end == end
}

/// The `idx`th 64 bits of `mask`, where those past its end are zero
#[inline]
fn mask_word(mask: &[u8], idx: usize) -> u64 {
    let mask = mask.get(idx * 8..).unwrap_or_default();
    match mask.first_chunk() {
        Some(bytes) => u64::from_le_bytes(*bytes),
        None => {
            let mut bytes = [0; 8];
            bytes[..mask.len()].copy_from_slice(mask);
            u64::from_le_bytes(bytes)
        }
    }
}

/// Moves the `valid` values before `end` to the levels set in `word`, counted from `base`
///
/// Always inlined, to be compiled for the CPU features of its caller
///
/// # Safety
///
/// `valid` must be the number of bits set in `word`, and at most `end`. `end` must be at most
/// the length of `values`, and `base` plus the highest bit set in `word` less than it.
#[inline(always)]
unsafe fn spread_word<T: Copy>(
    values: &mut [T],
    base: usize,
    mut end: usize,
    word: u64,
    valid: u32,
) {
    let values = values.as_mut_ptr();
    let whole_runs = valid >= MIN_AVERAGE_RUN && {
        let runs = (word & !(word << 1)).count_ones();
        valid >= MIN_AVERAGE_RUN * runs
    };
    if whole_runs {
        let mut rest = word;
        while rest != 0 {
            let run_end = 64 - rest.leading_zeros();
            let run = (rest << (64 - run_end)).leading_ones();
            let run_start = run_end - run;
            end -= run as usize;
            // SAFETY: all of the run are levels of `word` and values before `end`
            unsafe {
                let to = values.add(base + run_start as usize);
                std::ptr::copy(values.add(end), to, run as usize);
            }
            rest &= (1 << run_start) - 1;
        }
    } else {
        let mut rest = word.reverse_bits();
        while rest != 0 {
            let level = 63 - rest.trailing_zeros() as usize;
            end -= 1;
            // SAFETY: a level of `word`, and a value before `end`
            unsafe { *values.add(base + level) = *values.add(end) };
            rest &= rest - 1;
        }
    }
}

/// Spreads values of 4 and 8 bytes a vector at a time, which takes the same time however the
/// nulls lie
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// Which of the values of 8 levels belongs to each of them, by the mask of those that are
    /// valid
    static VALUES_OF_LEVELS: [[u8; 8]; 256] = {
        let mut table = [[0; 8]; 256];
        let mut mask = 0;
        while mask < 256 {
            let mut value = 0;
            let mut level = 0;
            while level < 8 {
                if (mask >> level) & 1 == 1 {
                    table[mask][level] = value;
                    value += 1;
                }
                level += 1;
            }
            mask += 1;
        }
        table
    };

    /// As [`VALUES_OF_LEVELS`], for 4 levels and the two halves of each value
    static HALVES_OF_LEVELS: [[u8; 8]; 16] = {
        let mut table = [[0; 8]; 16];
        let mut mask = 0;
        while mask < 16 {
            let mut level = 0;
            while level < 4 {
                let value = VALUES_OF_LEVELS[mask][level];
                table[mask][2 * level] = 2 * value;
                table[mask][2 * level + 1] = 2 * value + 1;
                level += 1;
            }
            mask += 1;
        }
        table
    };

    /// The number of valid levels in a word up to which its values are moved one by one
    const MAX_SPARSE: u32 = 16;

    /// [`super::spread_values`] for `T` of 4 or 8 bytes
    #[target_feature(enable = "avx2,popcnt")]
    pub(super) fn spread_values<T: Copy>(
        values: &mut [T],
        start: usize,
        end: usize,
        valid_mask: &[u8],
    ) -> bool {
        assert!(matches!(size_of::<T>(), 4 | 8));
        let lanes = 32 / size_of::<T>();
        let spread_word = |values: &mut [T], base: usize, mut end: usize, word, valid| {
            if valid <= MAX_SPARSE {
                // SAFETY: the same contract
                return unsafe { super::spread_word(values, base, end, word, valid) };
            }
            let values = values.as_mut_ptr();
            for vector in (0..64 / lanes).rev() {
                let mask = (word >> (vector * lanes)) as usize & ((1 << lanes) - 1);
                end -= mask.count_ones() as usize;
                let order = match lanes {
                    8 => &VALUES_OF_LEVELS[mask],
                    _ => &HALVES_OF_LEVELS[mask],
                };
                // SAFETY: the levels are of this word, thus in `values`. The values left before
                // the word fit the levels before it, so `end` is at most the first of these
                // levels: a vector from there on is in `values` too, and the values before
                // `end` are not written.
                unsafe {
                    let order = _mm256_cvtepu8_epi32(_mm_loadl_epi64(order.as_ptr().cast()));
                    let from = _mm256_loadu_si256(values.add(end).cast());
                    let to = values.add(base + vector * lanes);
                    _mm256_storeu_si256(to.cast(), _mm256_permutevar8x32_epi32(from, order));
                }
            }
        };
        // SAFETY: the contract that `spread_word` relies on is that of `spread_words`
        unsafe { super::spread_words(values, start, end, valid_mask, spread_word) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_buffer::BooleanBuffer;
    use rand::prelude::*;

    fn pad<T: Copy + Default>(dense: &[T], valid: &[bool], read_offset: usize) -> Result<Vec<T>> {
        let mask = BooleanBuffer::from(valid);
        let mut values = dense.to_vec();
        let levels = valid.len() - read_offset;
        values.pad_nulls(
            read_offset,
            dense.len() - read_offset,
            levels,
            mask.values(),
        )?;
        Ok(values)
    }

    fn check<T: Copy + Default + PartialEq + std::fmt::Debug>(
        rng: &mut StdRng,
        value: impl Fn(usize) -> T,
    ) {
        for _ in 0..2000 {
            let read_offset = *[0, 1, 63, 64, 65, 100, 128].choose(rng).unwrap();
            let levels = rng.random_range(0..300);
            let share = *[0.0, 0.02, 0.3, 0.5, 0.9, 0.98, 1.0].choose(rng).unwrap();
            // Nulls on their own, and in runs
            let run = *[1, 1, 7, 70].choose(rng).unwrap();
            // The levels before are of earlier reads, and stay whatever their bits say
            let mut valid: Vec<_> = (0..read_offset).map(|_| rng.random()).collect();
            while valid.len() < read_offset + levels {
                let next = rng.random_bool(share);
                valid.extend(std::iter::repeat_n(next, run));
            }
            valid.truncate(read_offset + levels);

            let count = valid[read_offset..].iter().filter(|v| **v).count();
            let dense: Vec<T> = (0..read_offset + count).map(&value).collect();
            let padded = pad(&dense, &valid, read_offset).unwrap();

            assert_eq!(padded.len(), valid.len());
            assert_eq!(padded[..read_offset], dense[..read_offset]);
            let levels = (read_offset..valid.len()).filter(|level| valid[*level]);
            let read: Vec<T> = levels.map(|level| padded[level]).collect();
            assert_eq!(read, dense[read_offset..]);
        }
    }

    #[test]
    fn values_reach_their_levels() {
        let mut rng = StdRng::seed_from_u64(42);
        check(&mut rng, |i| i as u16);
        check(&mut rng, |i| i as i32);
        check(&mut rng, |i| i as i64);
        check(&mut rng, |i| ((i as u128) << 70) | i as u128);
    }

    #[test]
    fn masks_that_do_not_fit_the_values() {
        // More valid levels than values, in one word and over several
        for levels in [10, 64, 200] {
            let valid = vec![true; levels];
            assert!(pad(&[1, 2, 3], &valid, 0).is_err());
            assert!(pad(&[1, 2, 3], &valid, 2).is_err());
        }
        // Fewer
        let mut valid = vec![false; 200];
        assert!(pad(&[1, 2, 3], &valid, 0).is_err());
        valid[199] = true;
        assert!(pad(&[1, 2, 3], &valid, 0).is_err());
        // A mask that ends before the levels do
        let mut values = vec![1, 2, 3];
        assert!(values.pad_nulls(0, 3, 100, &[0b111]).is_ok());
        assert_eq!(values[..3], [1, 2, 3]);
        assert!(vec![1, 2, 3].pad_nulls(0, 3, 100, &[]).is_err());
    }
}
