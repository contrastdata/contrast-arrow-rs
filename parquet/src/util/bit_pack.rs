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

//! Vectorised bit-packing utilities

/// Macro that generates an unpack function taking the number of bits as a const generic
macro_rules! unpack_impl {
    ($t:ty, $bytes:literal, $bits:tt) => {
        pub fn unpack<const NUM_BITS: usize>(input: &[u8], output: &mut [$t; $bits]) {
            if NUM_BITS == 0 {
                for out in output {
                    *out = 0;
                }
                return;
            }

            assert!(NUM_BITS <= $bytes * 8);

            let mask = match NUM_BITS {
                $bits => <$t>::MAX,
                _ => ((1 << NUM_BITS) - 1),
            };

            assert!(input.len() >= NUM_BITS * $bytes);

            let r = |output_idx: usize| {
                <$t>::from_le_bytes(
                    input[output_idx * $bytes..output_idx * $bytes + $bytes]
                        .try_into()
                        .unwrap(),
                )
            };

            seq_macro::seq!(i in 0..$bits {
                let start_bit = i * NUM_BITS;
                let end_bit = start_bit + NUM_BITS;

                let start_bit_offset = start_bit % $bits;
                let end_bit_offset = end_bit % $bits;
                let start_byte = start_bit / $bits;
                let end_byte = end_bit / $bits;
                if start_byte != end_byte && end_bit_offset != 0 {
                    let val = r(start_byte);
                    let a = val >> start_bit_offset;
                    let val = r(end_byte);
                    let b = val << (NUM_BITS - end_bit_offset);

                    output[i] = a | (b & mask);
                } else {
                    let val = r(start_byte);
                    output[i] = (val >> start_bit_offset) & mask;
                }
            });
        }
    };
}

/// Macro that generates unpack functions that accept num_bits as a parameter
macro_rules! unpack {
    ($name:ident, $t:ty, $bytes:literal, $bits:tt) => {
        mod $name {
            unpack_impl!($t, $bytes, $bits);
        }

        /// Unpack packed `input` into `output` with a bit width of `num_bits`
        pub fn $name(input: &[u8], output: &mut [$t; $bits], num_bits: usize) {
            // This will get optimised into a jump table
            seq_macro::seq!(i in 0..=$bits {
                if i == num_bits {
                    return $name::unpack::<i>(input, output);
                }
            });
            unreachable!("invalid num_bits {}", num_bits);
        }
    };
}

unpack!(unpack8, u8, 1, 8);
unpack!(unpack16, u16, 2, 16);
unpack!(unpack32, u32, 4, 32);
unpack!(unpack64, u64, 8, 64);

/// Unpacks no groups of values, for the types that are only unpacked by the functions above.
#[inline]
pub fn no_groups<T>(_input: &[u8], _output: &mut [T], _num_bits: usize) -> usize {
    0
}

/// As [`unpack32_groups`], for values of 16 bits.
#[inline]
pub fn unpack16_groups(input: &[u8], output: &mut [u16], num_bits: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    if output.len() >= 8
        && (1..16).contains(&num_bits)
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: the CPU has AVX2.
        return unsafe { avx2::unpack_narrow_u16(input, output, num_bits) };
    }
    no_groups(input, output, num_bits)
}

/// Unpacks groups of 8 values of `num_bits` bits from the start of `input` to `output` with the
/// vector instructions of the CPU, and returns the number of values, which can be 0 and less
/// than there are.
#[inline]
pub fn unpack32_groups(input: &[u8], output: &mut [u32], num_bits: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    if output.len() >= 8
        && (1..=avx2::MAX_NARROW_BITS).contains(&num_bits)
        // Halves of values need no shift, and the compiler's own vectors widen them as fast.
        && num_bits != 16
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: the CPU has AVX2.
        return unsafe { avx2::unpack_narrow_u32(input, output, num_bits) };
    }
    no_groups(input, output, num_bits)
}

/// As [`unpack32_groups`], for values of 64 bits.
#[inline]
pub fn unpack64_groups(input: &[u8], output: &mut [u64], num_bits: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    if output.len() >= 8
        && (1..=avx2::MAX_WIDE_BITS).contains(&num_bits)
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: the CPU has AVX2.
        return unsafe {
            if num_bits <= avx2::MAX_NARROW_BITS {
                avx2::unpack_narrow_u64(input, output, num_bits)
            } else {
                avx2::unpack_wide_u64(input, output, num_bits)
            }
        };
    }
    no_groups(input, output, num_bits)
}

/// Unpacks the bytes that hold each value to a lane of a vector, and shifts each lane by the
/// bits before its value, as Arrow C++ and Lemire and Boytsov, "Decoding billions of integers
/// per second through vectorization", do. 8 values of `w` bits take `w` bytes, so each group of
/// 8 starts at a byte, and the places of its values are those of the group before.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// The most bits of a value that a lane of 4 bytes holds wherever in its first byte the
    /// value starts.
    pub(super) const MAX_NARROW_BITS: usize = 32 - 7;
    /// The same for a lane of 8 bytes.
    pub(super) const MAX_WIDE_BITS: usize = 64 - 7;

    /// The bytes read for a lane of 128 bits.
    const HALF: usize = 16;

    /// Where values that lie one after the other are found in the two halves of a vector.
    #[repr(C, align(32))]
    #[derive(Clone, Copy)]
    struct Places {
        /// The byte that each byte of the vector takes, counted from the start of its half.
        bytes: [u8; 32],
        /// The bits before the value in each lane, of 4 or 8 bytes.
        shifts: [u8; 32],
        /// The bytes of the input at which each half starts.
        starts: [usize; 2],
    }

    /// The places of the `32 / lane` values of `num_bits` bits from the `first`th on, in lanes of
    /// `lane` bytes.
    const fn places(num_bits: usize, lane: usize, first: usize) -> Places {
        let mut places = Places {
            bytes: [0; 32],
            shifts: [0; 32],
            starts: [0; 2],
        };
        let lanes = 32 / lane;
        let mut i = 0;
        while i < lanes {
            let half = i / (lanes / 2);
            if i % (lanes / 2) == 0 {
                places.starts[half] = (first + i) * num_bits / 8;
            }
            let bit = (first + i) * num_bits - places.starts[half] * 8;
            let mut byte = 0;
            while byte < lane {
                places.bytes[i * lane + byte] = (bit / 8 + byte) as u8;
                byte += 1;
            }
            places.shifts[i * lane] = (bit % 8) as u8;
            i += 1;
        }
        places
    }

    /// The places of a group of 8 values in lanes of 4 bytes, by their number of bits.
    static NARROW: [Places; MAX_NARROW_BITS + 1] = {
        let mut table = [places(0, 4, 0); MAX_NARROW_BITS + 1];
        let mut num_bits = 1;
        while num_bits <= MAX_NARROW_BITS {
            table[num_bits] = places(num_bits, 4, 0);
            num_bits += 1;
        }
        table
    };

    /// The places of the two halves of a group of 8 values in lanes of 8 bytes, by their number of
    /// bits.
    static WIDE: [[Places; 2]; MAX_WIDE_BITS + 1] = {
        let mut table = [[places(0, 8, 0); 2]; MAX_WIDE_BITS + 1];
        let mut num_bits = 1;
        while num_bits <= MAX_WIDE_BITS {
            table[num_bits] = [places(num_bits, 8, 0), places(num_bits, 8, 4)];
            num_bits += 1;
        }
        table
    };

    /// The groups of 8 values in `input` whose last vector half, `last_start` bytes after the
    /// start of the group, can be read whole.
    fn groups(input: &[u8], num_bits: usize, last_start: usize) -> usize {
        match input.len().checked_sub(last_start + HALF) {
            Some(spare) => spare / num_bits + 1,
            None => 0,
        }
    }

    impl Places {
        /// The bytes at the places after `input`, each lane's in its own.
        ///
        /// # Safety
        ///
        /// Each start plus [`HALF`] bytes must lie in the allocation `input` points to.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn load(&self, input: *const u8) -> __m256i {
            // SAFETY: the caller guarantees both reads; `Places` holds 32 bytes for the third.
            unsafe {
                let low = _mm_loadu_si128(input.add(self.starts[0]).cast());
                let high = _mm_loadu_si128(input.add(self.starts[1]).cast());
                let bytes = _mm256_load_si256(self.bytes.as_ptr().cast());
                _mm256_shuffle_epi8(_mm256_set_m128i(high, low), bytes)
            }
        }

        /// The bits to shift each lane by.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn shifts(&self) -> __m256i {
            // SAFETY: the array has 32 bytes.
            unsafe { _mm256_loadu_si256(self.shifts.as_ptr().cast()) }
        }
    }

    /// Unpacks groups of 8 values of up to [`MAX_NARROW_BITS`] bits, passes each to `store` with
    /// its index, and returns the number of values.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn unpack_narrow(
        input: &[u8],
        max_groups: usize,
        num_bits: usize,
        mut store: impl FnMut(usize, __m256i),
    ) -> usize {
        let places = &NARROW[num_bits];
        let groups = groups(input, num_bits, places.starts[1]).min(max_groups);
        let shifts = places.shifts();
        let mask = _mm256_set1_epi32((1 << num_bits) - 1);
        for group in 0..groups {
            // SAFETY: `groups` counts those whose halves lie in `input`.
            let lanes = unsafe { places.load(input.as_ptr().add(group * num_bits)) };
            store(
                group,
                _mm256_and_si256(_mm256_srlv_epi32(lanes, shifts), mask),
            );
        }
        groups * 8
    }

    /// For values of up to 16 bits.
    #[target_feature(enable = "avx2")]
    pub(super) fn unpack_narrow_u16(input: &[u8], output: &mut [u16], num_bits: usize) -> usize {
        let (output, _) = output.as_chunks_mut::<8>();
        unpack_narrow(input, output.len(), num_bits, |group, values| {
            let low = _mm256_castsi256_si128(values);
            let high = _mm256_extracti128_si256::<1>(values);
            // SAFETY: the array has 16 bytes.
            unsafe {
                _mm_storeu_si128(
                    output[group].as_mut_ptr().cast(),
                    _mm_packus_epi32(low, high),
                )
            }
        })
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn unpack_narrow_u32(input: &[u8], output: &mut [u32], num_bits: usize) -> usize {
        let (output, _) = output.as_chunks_mut::<8>();
        unpack_narrow(input, output.len(), num_bits, |group, values| {
            // SAFETY: the array has 32 bytes.
            unsafe { _mm256_storeu_si256(output[group].as_mut_ptr().cast(), values) }
        })
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn unpack_narrow_u64(input: &[u8], output: &mut [u64], num_bits: usize) -> usize {
        let (output, _) = output.as_chunks_mut::<8>();
        unpack_narrow(input, output.len(), num_bits, |group, values| {
            let low = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(values));
            let high = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(values));
            let output = output[group].as_mut_ptr();
            // SAFETY: the array has 64 bytes.
            unsafe {
                _mm256_storeu_si256(output.cast(), low);
                _mm256_storeu_si256(output.add(4).cast(), high);
            }
        })
    }

    /// Unpacks groups of 8 values of up to [`MAX_WIDE_BITS`] bits, and returns the number of
    /// values.
    #[target_feature(enable = "avx2")]
    pub(super) fn unpack_wide_u64(input: &[u8], output: &mut [u64], num_bits: usize) -> usize {
        let places = &WIDE[num_bits];
        let shifts = [places[0].shifts(), places[1].shifts()];
        let mask = _mm256_set1_epi64x((1 << num_bits) - 1);
        let (output, _) = output.as_chunks_mut::<8>();
        let groups = groups(input, num_bits, places[1].starts[1]).min(output.len());
        for (group, output) in output[..groups].iter_mut().enumerate() {
            let output = output.as_mut_ptr();
            for half in 0..2 {
                // SAFETY: `groups` counts those whose halves lie in `input`, and the output has
                // 64 bytes.
                unsafe {
                    let lanes = places[half].load(input.as_ptr().add(group * num_bits));
                    let values = _mm256_and_si256(_mm256_srlv_epi64(lanes, shifts[half]), mask);
                    _mm256_storeu_si256(output.add(half * 4).cast(), values);
                }
            }
        }
        groups * 8
    }
}

/// Macro that generates a pack function taking the number of bits as a const generic
macro_rules! pack_impl {
    ($t:ty, $bytes:literal, $bits:tt) => {
        #[inline(never)]
        pub fn pack<const NUM_BITS: usize>(input: &[$t; $bits], output: &mut [u8]) {
            if NUM_BITS == 0 {
                return;
            }

            assert!(NUM_BITS <= $bytes * 8);
            assert!(output.len() >= NUM_BITS * $bytes);

            let mask = match NUM_BITS {
                $bits => <$t>::MAX,
                _ => ((1 << NUM_BITS) - 1),
            };

            // Accumulate into locals so the packed words stay in registers. Only the
            // first NUM_BITS entries are used, `[$t; NUM_BITS]` needs generic_const_exprs
            let mut words = [0; $bits];

            seq_macro::seq!(i in 0..$bits {
                let value = input[i] & mask;

                let start_bit = i * NUM_BITS;
                let end_bit = start_bit + NUM_BITS;

                let start_bit_offset = start_bit % $bits;
                let end_bit_offset = end_bit % $bits;
                let start_word = start_bit / $bits;
                let end_word = end_bit / $bits;

                words[start_word] |= value << start_bit_offset;
                if start_word != end_word && end_bit_offset != 0 {
                    words[end_word] |= value >> (NUM_BITS - end_bit_offset);
                }
            });

            seq_macro::seq!(w in 0..$bits {
                if w < NUM_BITS {
                    output[w * $bytes..(w + 1) * $bytes].copy_from_slice(&words[w].to_le_bytes());
                }
            });
        }

        pub fn pack_blocks<const NUM_BITS: usize>(input: &[$t], output: &mut [u8]) {
            if NUM_BITS == 0 {
                return;
            }
            let block_bytes = NUM_BITS * $bytes;
            let blocks = input.len() / $bits;
            assert!(output.len() >= blocks * block_bytes);
            for (input, output) in input
                .chunks_exact($bits)
                .zip(output.chunks_exact_mut(block_bytes))
            {
                pack::<NUM_BITS>(input.try_into().unwrap(), output);
            }
        }
    };
}

/// Macro that generates pack functions that accept num_bits as a parameter
macro_rules! pack {
    ($name:ident, $blocks:ident, $t:ty, $bytes:literal, $bits:tt) => {
        mod $name {
            pack_impl!($t, $bytes, $bits);
        }

        /// Pack `input` into `output` with a bit width of `num_bits`
        ///
        /// Only the `num_bits` least significant bits of each value are written,
        /// and `output` must contain at least `num_bits * size_of::<T>()` bytes
        pub fn $name(input: &[$t; $bits], output: &mut [u8], num_bits: usize) {
            // This will get optimised into a jump table
            seq_macro::seq!(i in 0..=$bits {
                if i == num_bits {
                    return $name::pack::<i>(input, output);
                }
            });
            unreachable!("invalid num_bits {}", num_bits);
        }

        #[inline(never)]
        pub(crate) fn $blocks(input: &[$t], output: &mut [u8], num_bits: usize) {
            seq_macro::seq!(i in 0..=$bits {
                if i == num_bits {
                    return $name::pack_blocks::<i>(input, output);
                }
            });
            unreachable!("invalid num_bits {}", num_bits);
        }
    };
}

pack!(pack8, pack8_blocks, u8, 1, 8);
pack!(pack16, pack16_blocks, u16, 2, 16);
pack!(pack32, pack32_blocks, u32, 4, 32);
pack!(pack64, pack64_blocks, u64, 8, 64);

#[cfg(test)]
mod tests {
    use super::*;

    /// Groups unpack as their values one by one, for all numbers of bits, inputs that end
    /// anywhere after the values, and outputs that end within a group.
    #[test]
    fn test_unpack_groups() {
        use rand::{RngExt, SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(11);
        let bytes: Vec<u8> = (0..400).map(|_| rng.random()).collect();
        let value = |index: usize, num_bits: usize| {
            (0..num_bits).fold(0_u64, |value, bit| {
                let at = index * num_bits + bit;
                value | (u64::from((bytes[at / 8] >> (at % 8)) & 1) << bit)
            })
        };
        for num_bits in 0..=64_usize {
            for len in [0, 7, 8, 9, 16, 31, 40] {
                let packed = (len * num_bits).div_ceil(8);
                for spare in [0, 1, 7, 15, 16, 40] {
                    let input = &bytes[..packed + spare];
                    let mut wide = vec![u64::MAX; len];
                    let unpacked = unpack64_groups(input, &mut wide, num_bits);
                    assert!(unpacked.is_multiple_of(8) && unpacked <= len);
                    for (i, &wide) in wide.iter().enumerate() {
                        let expected = match i < unpacked {
                            true => value(i, num_bits),
                            false => u64::MAX,
                        };
                        assert_eq!(wide, expected, "{num_bits} bits, value {i} of {len}");
                    }

                    let mut narrow = vec![u32::MAX; len];
                    let unpacked = unpack32_groups(input, &mut narrow, num_bits);
                    assert!(unpacked.is_multiple_of(8) && unpacked <= len);
                    for (i, &narrow) in narrow.iter().enumerate() {
                        let expected = match i < unpacked {
                            true => value(i, num_bits) as u32,
                            false => u32::MAX,
                        };
                        assert_eq!(narrow, expected, "{num_bits} bits, value {i} of {len}");
                    }

                    let mut half = vec![u16::MAX; len];
                    let unpacked_half = unpack16_groups(input, &mut half, num_bits);
                    assert!(unpacked_half.is_multiple_of(8) && unpacked_half <= len);
                    for (i, &half) in half.iter().enumerate() {
                        let expected = match i < unpacked_half {
                            true => value(i, num_bits) as u16,
                            false => u16::MAX,
                        };
                        assert_eq!(half, expected, "{num_bits} bits, value {i} of {len}");
                    }

                    #[cfg(target_arch = "x86_64")]
                    if std::arch::is_x86_feature_detected!("avx2") && spare >= 16 {
                        let whole = |max| match (1..=max).contains(&num_bits) {
                            true => len / 8 * 8,
                            false => 0,
                        };
                        let expected = match num_bits {
                            16 => 0,
                            _ => whole(avx2::MAX_NARROW_BITS),
                        };
                        assert_eq!(unpacked, expected);
                        assert_eq!(unpacked_half, whole(15));
                        assert_eq!(
                            unpack64_groups(input, &mut wide, num_bits),
                            whole(avx2::MAX_WIDE_BITS)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_basic() {
        let input = [0xFF; 4096];

        for i in 0..=8 {
            let mut output = [0; 8];
            unpack8(&input, &mut output, i);
            for (idx, out) in output.iter().enumerate() {
                assert_eq!(out.trailing_ones() as usize, i, "out[{idx}] = {out}");
            }
        }

        for i in 0..=16 {
            let mut output = [0; 16];
            unpack16(&input, &mut output, i);
            for (idx, out) in output.iter().enumerate() {
                assert_eq!(out.trailing_ones() as usize, i, "out[{idx}] = {out}");
            }
        }

        for i in 0..=32 {
            let mut output = [0; 32];
            unpack32(&input, &mut output, i);
            for (idx, out) in output.iter().enumerate() {
                assert_eq!(out.trailing_ones() as usize, i, "out[{idx}] = {out}");
            }
        }

        for i in 0..=64 {
            let mut output = [0; 64];
            unpack64(&input, &mut output, i);
            for (idx, out) in output.iter().enumerate() {
                assert_eq!(out.trailing_ones() as usize, i, "out[{idx}] = {out}");
            }
        }
    }

    #[test]
    fn test_pack_all_ones() {
        // Packing all-ones values must set every bit of the packed block and
        // touch nothing beyond it
        let mut output = [0u8; 4096];

        for i in 0..=8 {
            output.fill(0);
            pack8(&[u8::MAX; 8], &mut output, i);
            assert!(output[..i].iter().all(|&b| b == u8::MAX), "num_bits = {i}");
            assert!(output[i..].iter().all(|&b| b == 0), "num_bits = {i}");
        }

        for i in 0..=16 {
            output.fill(0);
            pack16(&[u16::MAX; 16], &mut output, i);
            assert!(
                output[..2 * i].iter().all(|&b| b == u8::MAX),
                "num_bits = {i}"
            );
            assert!(output[2 * i..].iter().all(|&b| b == 0), "num_bits = {i}");
        }

        for i in 0..=32 {
            output.fill(0);
            pack32(&[u32::MAX; 32], &mut output, i);
            assert!(
                output[..4 * i].iter().all(|&b| b == u8::MAX),
                "num_bits = {i}"
            );
            assert!(output[4 * i..].iter().all(|&b| b == 0), "num_bits = {i}");
        }

        for i in 0..=64 {
            output.fill(0);
            pack64(&[u64::MAX; 64], &mut output, i);
            assert!(
                output[..8 * i].iter().all(|&b| b == u8::MAX),
                "num_bits = {i}"
            );
            assert!(output[8 * i..].iter().all(|&b| b == 0), "num_bits = {i}");
        }
    }

    #[test]
    fn test_pack_round_trip() {
        use crate::util::test_common::rand_gen::random_numbers;

        // Values are deliberately not masked, pack must ignore the high bits
        for i in 0..=8 {
            let input: [u8; 8] = random_numbers(8).try_into().unwrap();
            let mut packed = vec![0u8; i];
            pack8(&input, &mut packed, i);
            let mut output = [0; 8];
            unpack8(&packed, &mut output, i);
            let mask = ((1u16 << i) - 1) as u8;
            for (idx, (&v, &out)) in input.iter().zip(output.iter()).enumerate() {
                assert_eq!(v & mask, out, "num_bits = {i}, index = {idx}");
            }
        }

        for i in 0..=16 {
            let input: [u16; 16] = random_numbers(16).try_into().unwrap();
            let mut packed = vec![0u8; 2 * i];
            pack16(&input, &mut packed, i);
            let mut output = [0; 16];
            unpack16(&packed, &mut output, i);
            let mask = ((1u32 << i) - 1) as u16;
            for (idx, (&v, &out)) in input.iter().zip(output.iter()).enumerate() {
                assert_eq!(v & mask, out, "num_bits = {i}, index = {idx}");
            }
        }

        for i in 0..=32 {
            let input: [u32; 32] = random_numbers(32).try_into().unwrap();
            let mut packed = vec![0u8; 4 * i];
            pack32(&input, &mut packed, i);
            let mut output = [0; 32];
            unpack32(&packed, &mut output, i);
            let mask = ((1u64 << i) - 1) as u32;
            for (idx, (&v, &out)) in input.iter().zip(output.iter()).enumerate() {
                assert_eq!(v & mask, out, "num_bits = {i}, index = {idx}");
            }
        }

        for i in 0..=64 {
            let input: [u64; 64] = random_numbers(64).try_into().unwrap();
            let mut packed = vec![0u8; 8 * i];
            pack64(&input, &mut packed, i);
            let mut output = [0; 64];
            unpack64(&packed, &mut output, i);
            let mask = ((1u128 << i) - 1) as u64;
            for (idx, (&v, &out)) in input.iter().zip(output.iter()).enumerate() {
                assert_eq!(v & mask, out, "num_bits = {i}, index = {idx}");
            }
        }
    }
}
