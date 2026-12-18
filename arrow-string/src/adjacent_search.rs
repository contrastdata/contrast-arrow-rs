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

//! Substring search over values that lie one after another in a buffer.
//!
//! Searching each value on its own pays the searcher's setup and its handling
//! of a haystack's last bytes once per value, which costs about as much as the
//! search itself for values of tens of bytes. The values of an offset array lie
//! back to back, and the out-of-line values of a view array that a Parquet
//! `PLAIN` page decodes to lie in order in the page, four length bytes apart.
//! Up to 64 such values are searched as one haystack and every hit is mapped
//! back to the value it starts in. A hit that starts between two values, or
//! that runs past the end of its value, is not a match: no earlier position of
//! that value matched, and no later one can fit the needle, so the search
//! resumes at the start of the next value.

use arrow_array::{
    Array, BinaryViewArray, BooleanArray, GenericBinaryArray, GenericStringArray, OffsetSizeTrait,
    StringViewArray,
};
use arrow_buffer::{BooleanBuffer, Buffer, MutableBuffer};
use arrow_data::ByteView;
use memchr::memmem::Finder;

/// The values searched together, one word of the result.
const LANES: usize = 64;

/// The most bytes between two out-of-line values of a view array searched as
/// one haystack. A Parquet page puts four length bytes before each value, and
/// the values a view keeps inline lie between the out-of-line ones too.
const MAX_GAP: usize = 64;

/// Whether each value of `array` contains `finder`'s needle (or not, when
/// `negate`), for the arrays whose values can be searched together: views and
/// offset arrays of strings or bytes. `None` for other arrays and for an empty
/// needle, which every value contains. Not inlined, so that the per-value
/// kernels it is called from stay as small as they were.
#[inline(never)]
pub(crate) fn contains(
    array: &dyn Array,
    finder: &Finder<'_>,
    negate: bool,
) -> Option<BooleanArray> {
    if finder.needle().is_empty() {
        return None;
    }
    let any = array.as_any();
    let values = if let Some(array) = any.downcast_ref::<StringViewArray>() {
        views(array.views(), array.data_buffers(), finder)
    } else if let Some(array) = any.downcast_ref::<BinaryViewArray>() {
        views(array.views(), array.data_buffers(), finder)
    } else if let Some(array) = any.downcast_ref::<GenericStringArray<i32>>() {
        offsets(array.value_offsets(), array.value_data(), finder)
    } else if let Some(array) = any.downcast_ref::<GenericStringArray<i64>>() {
        offsets(array.value_offsets(), array.value_data(), finder)
    } else if let Some(array) = any.downcast_ref::<GenericBinaryArray<i32>>() {
        offsets(array.value_offsets(), array.value_data(), finder)
    } else {
        let array = any.downcast_ref::<GenericBinaryArray<i64>>()?;
        offsets(array.value_offsets(), array.value_data(), finder)
    };
    let values = if negate { !&values } else { values };
    Some(BooleanArray::new(values, array.logical_nulls()))
}

/// Bit `lane(k)` set for each of the `count` values `k`, the bytes
/// `start(k)..end(k)` of `haystack` in increasing order and not overlapping,
/// that contain the non-empty needle.
#[inline(always)]
fn search(
    finder: &Finder<'_>,
    haystack: &[u8],
    count: usize,
    start: impl Fn(usize) -> usize,
    end: impl Fn(usize) -> usize,
    lane: impl Fn(usize) -> usize,
) -> u64 {
    let needle = finder.needle().len();
    let last = end(count - 1);
    let mut word = 0;
    let mut k = 0;
    while k < count {
        let from = start(k);
        let Some(position) = finder.find(&haystack[from..last]) else {
            break;
        };
        let hit = from + position;
        // The hit ends by `last`, so a value ends after it.
        while end(k) <= hit {
            k += 1;
        }
        if hit >= start(k) {
            if hit + needle <= end(k) {
                word |= 1 << lane(k);
            }
            k += 1;
        }
    }
    word
}

fn offsets<O: OffsetSizeTrait>(offsets: &[O], data: &[u8], finder: &Finder<'_>) -> BooleanBuffer {
    let len = offsets.len() - 1;
    let mut words = MutableBuffer::new(len.div_ceil(LANES) * 8);
    for first in (0..len).step_by(LANES) {
        let ends = &offsets[first + 1..(first + LANES).min(len) + 1];
        let starts = &offsets[first..first + ends.len()];
        words.push(search(
            finder,
            data,
            ends.len(),
            |k| starts[k].as_usize(),
            |k| ends[k].as_usize(),
            |k| k,
        ));
    }
    BooleanBuffer::new(words.into(), 0, len)
}

fn views(views: &[u128], buffers: &[Buffer], finder: &Finder<'_>) -> BooleanBuffer {
    let needle = finder.needle().len();
    let mut words = MutableBuffer::new(views.len().div_ceil(LANES) * 8);
    let mut starts = [0usize; LANES];
    let mut ends = [0usize; LANES];
    let mut lanes = [0u8; LANES];
    // Whether the previous chunk's out-of-line values mostly followed one
    // another, as they do when decoded from a Parquet `PLAIN` page. Views
    // gathered from a dictionary or by `take` point anywhere, and searching
    // them one at a time is cheaper. Each chunk notes this for the next.
    let mut adjacent = false;
    // When nearly every value matches, each hit restarts the search at the
    // next value, so searching values together saves nothing and its
    // bookkeeping costs. After such a chunk, search the next `PROBE` chunks
    // one value at a time.
    let mut dense_until = 0;
    for (index, chunk) in views.chunks(LANES).enumerate() {
        if index < dense_until {
            words.push(one_by_one::<false>(chunk, buffers, finder).0);
            continue;
        }
        let mut word = 0;
        // Out-of-line values, and those that follow the previous one.
        let mut out_of_line = 0;
        let mut following = 0;
        if !adjacent {
            // Note whether the values follow one another only every
            // `PROBE` chunks: doing so costs more than searching them.
            (word, out_of_line, following) = if index % PROBE == 0 {
                one_by_one::<true>(chunk, buffers, finder)
            } else {
                one_by_one::<false>(chunk, buffers, finder)
            };
        } else {
            let mut lane = 0;
            while lane < chunk.len() {
                let len = chunk[lane] as u32 as usize;
                if len <= MAX_INLINE {
                    if needle <= len && finder.find(&inline(&chunk[lane])[..len]).is_some() {
                        word |= 1 << lane;
                    }
                    lane += 1;
                    continue;
                }
                // A run of out-of-line values in one buffer, each following
                // the previous one, with the inline values between them
                // checked on their own.
                let view = ByteView::from(chunk[lane]);
                let buffer = view.buffer_index;
                starts[0] = view.offset as usize;
                ends[0] = starts[0] + len;
                lanes[0] = lane as u8;
                let mut count = 1;
                lane += 1;
                while lane < chunk.len() {
                    let len = chunk[lane] as u32 as usize;
                    if len <= MAX_INLINE {
                        if needle <= len && finder.find(&inline(&chunk[lane])[..len]).is_some() {
                            word |= 1 << lane;
                        }
                        lane += 1;
                        continue;
                    }
                    let view = ByteView::from(chunk[lane]);
                    let offset = view.offset as usize;
                    if !follows(buffer, ends[count - 1], view.buffer_index, offset) {
                        break;
                    }
                    starts[count] = offset;
                    ends[count] = offset + len;
                    lanes[count] = lane as u8;
                    count += 1;
                    lane += 1;
                }
                out_of_line += count;
                following += count - 1;
                word |= search(
                    finder,
                    &buffers[buffer as usize],
                    count,
                    |k| starts[k],
                    |k| ends[k],
                    |k| usize::from(lanes[k]),
                );
            }
        }
        words.push(word);
        if adjacent && word.count_ones() as usize * 4 >= chunk.len() * 3 {
            dense_until = index + 1 + PROBE;
        }
        if adjacent || index % PROBE == 0 {
            adjacent = following * 2 >= out_of_line && out_of_line > 1;
        }
    }
    BooleanBuffer::new(words.into(), 0, views.len())
}

/// Bit `k` set for each value `k` of `chunk` that contains the needle, each
/// searched on its own, with the number of out-of-line values and of those
/// that follow the previous one when `TRACK`.
#[inline(always)]
fn one_by_one<const TRACK: bool>(
    chunk: &[u128],
    buffers: &[Buffer],
    finder: &Finder<'_>,
) -> (u64, usize, usize) {
    let needle = finder.needle().len();
    let (mut word, mut out_of_line, mut following) = (0, 0, 0);
    // The previous out-of-line value's buffer and end.
    let (mut buffer, mut end) = (u32::MAX, 0);
    for (lane, view) in chunk.iter().enumerate() {
        let len = *view as u32 as usize;
        let found = if len <= MAX_INLINE {
            needle <= len && finder.find(&inline(view)[..len]).is_some()
        } else {
            let view = ByteView::from(*view);
            let offset = view.offset as usize;
            if TRACK {
                out_of_line += 1;
                following += usize::from(follows(buffer, end, view.buffer_index, offset));
                (buffer, end) = (view.buffer_index, offset + len);
            }
            // SAFETY: an array's views lie within its buffers.
            let value = unsafe {
                buffers
                    .get_unchecked(view.buffer_index as usize)
                    .get_unchecked(offset..offset + len)
            };
            finder.find(value).is_some()
        };
        word |= u64::from(found) << lane;
    }
    (word, out_of_line, following)
}

/// Whether a value at `offset` of buffer `index` starts at most `MAX_GAP`
/// bytes after one ending at `end` of buffer `buffer`.
#[inline(always)]
fn follows(buffer: u32, end: usize, index: u32, offset: usize) -> bool {
    index == buffer && offset.wrapping_sub(end) <= MAX_GAP
}

/// How often, in chunks, values searched one at a time are checked for
/// whether they follow one another.
const PROBE: usize = 16;

/// The longest value a view keeps inline.
const MAX_INLINE: usize = 12;

/// The bytes a view keeps inline, after its length.
#[inline(always)]
fn inline(view: &u128) -> [u8; MAX_INLINE] {
    let bytes = view.to_le_bytes();
    let mut inline = [0; MAX_INLINE];
    inline.copy_from_slice(&bytes[4..]);
    inline
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::builder::make_view;
    use arrow_array::{
        ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, LargeBinaryArray, LargeStringArray,
        Scalar, StringArray, StringViewArray,
    };
    use arrow_buffer::{Buffer, NullBuffer, ScalarBuffer};

    use crate::like::{contains, like, nlike};

    /// A small generator, so the cases are the same on every run.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Text from few letters, so that needles often match, nearly match and
    /// straddle the end of a value. Some values are 97 to 103 bytes long, so
    /// their length bytes before them in a page spell `a` to `g`.
    fn values(rng: &mut Rng, count: usize) -> Vec<Option<Vec<u8>>> {
        (0..count)
            .map(|_| {
                if rng.below(10) == 0 {
                    return None;
                }
                let len = match rng.below(8) {
                    0 => 97 + rng.below(7),
                    1 => rng.below(13),
                    _ => rng.below(40),
                };
                Some((0..len).map(|_| b"abgo"[rng.below(4)]).collect())
            })
            .collect()
    }

    /// The views a Parquet `PLAIN` page decodes `values` to: each page a
    /// buffer of four length bytes before each present value, views pointing
    /// into it. A new page starts at random.
    fn plain_views(rng: &mut Rng, values: &[Option<Vec<u8>>]) -> BinaryViewArray {
        let mut buffers = vec![];
        let mut page = vec![];
        let mut views = vec![];
        for value in values {
            if !page.is_empty() && rng.below(50) == 0 {
                buffers.push(Buffer::from_vec(std::mem::take(&mut page)));
            }
            let value = value.as_deref().unwrap_or_default();
            page.extend_from_slice(&(value.len() as u32).to_le_bytes());
            views.push(make_view(value, buffers.len() as u32, page.len() as u32));
            page.extend_from_slice(value);
        }
        buffers.push(Buffer::from_vec(page));
        let nulls = NullBuffer::from_iter(values.iter().map(Option::is_some));
        BinaryViewArray::try_new(ScalarBuffer::from(views), buffers, Some(nulls)).unwrap()
    }

    fn expected(values: &[Option<Vec<u8>>], needle: &[u8], negate: bool) -> BooleanArray {
        values
            .iter()
            .map(|value| {
                value.as_ref().map(|value| {
                    let found = needle.is_empty()
                        || value.windows(needle.len()).any(|window| window == needle);
                    found != negate
                })
            })
            .collect()
    }

    /// The same values in each array type the search handles, and a view
    /// array of them in shuffled order.
    fn arrays(rng: &mut Rng, values: &[Option<Vec<u8>>]) -> Vec<(ArrayRef, Vec<Option<Vec<u8>>>)> {
        let views = plain_views(rng, values);
        let text = |value: &Option<Vec<u8>>| {
            value
                .as_ref()
                .map(|value| String::from_utf8(value.clone()).unwrap())
        };
        let strings: Vec<Option<String>> = values.iter().map(text).collect();
        let mut order: Vec<usize> = (0..values.len()).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let shuffled_views = BinaryViewArray::try_new(
            order.iter().map(|&i| views.views()[i]).collect(),
            views.data_buffers().to_vec(),
            Some(NullBuffer::from_iter(
                order.iter().map(|&i| values[i].is_some()),
            )),
        )
        .unwrap();
        let shuffled = order.iter().map(|&i| values[i].clone()).collect();
        let bytes = || values.iter().map(|value| value.as_deref());
        vec![
            (
                Arc::new(unsafe { views.clone().to_string_view_unchecked() }) as ArrayRef,
                values.to_vec(),
            ),
            (Arc::new(views), values.to_vec()),
            (Arc::new(shuffled_views), shuffled),
            (Arc::new(BinaryArray::from_iter(bytes())), values.to_vec()),
            (
                Arc::new(LargeBinaryArray::from_iter(bytes())),
                values.to_vec(),
            ),
            (
                Arc::new(StringArray::from(strings.clone())),
                values.to_vec(),
            ),
            (Arc::new(LargeStringArray::from(strings)), values.to_vec()),
        ]
    }

    fn needle_scalar(array: &ArrayRef, needle: &[u8]) -> Scalar<ArrayRef> {
        let text = std::str::from_utf8(needle).unwrap();
        Scalar::new(match array.data_type() {
            arrow_schema::DataType::Utf8View => {
                Arc::new(StringViewArray::from(vec![text])) as ArrayRef
            }
            arrow_schema::DataType::BinaryView => Arc::new(BinaryViewArray::from(vec![needle])),
            arrow_schema::DataType::Binary => Arc::new(BinaryArray::from(vec![needle])),
            arrow_schema::DataType::LargeBinary => Arc::new(LargeBinaryArray::from(vec![needle])),
            arrow_schema::DataType::Utf8 => Arc::new(StringArray::from(vec![text])),
            arrow_schema::DataType::LargeUtf8 => Arc::new(LargeStringArray::from(vec![text])),
            other => panic!("{other}"),
        })
    }

    fn check(array: &ArrayRef, values: &[Option<Vec<u8>>], needle: &[u8]) {
        let found = contains(array, &needle_scalar(array, needle)).unwrap();
        assert_eq!(
            found,
            expected(values, needle, false),
            "{} {:?}",
            array.data_type(),
            needle
        );
        if array.data_type().is_string() || *array.data_type() == arrow_schema::DataType::Utf8View {
            let mut pattern = b"%".to_vec();
            pattern.extend_from_slice(needle);
            pattern.push(b'%');
            let pattern = needle_scalar(array, &pattern);
            assert_eq!(
                like(array, &pattern).unwrap(),
                expected(values, needle, false)
            );
            assert_eq!(
                nlike(array, &pattern).unwrap(),
                expected(values, needle, true)
            );
        }
    }

    #[test]
    fn searching_values_together_finds_what_searching_each_finds() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let rounds = if cfg!(miri) { 1 } else { 40 };
        for round in 0..rounds {
            // Long enough for chunks that switch between the two searches.
            let count = if round % 4 == 0 && !cfg!(miri) {
                1100
            } else {
                rng.below(300)
            };
            let values = values(&mut rng, count);
            for (array, values) in arrays(&mut rng, &values) {
                for _ in 0..if cfg!(miri) { 1 } else { 6 } {
                    let len = 1 + rng.below(14);
                    let needle: Vec<u8> = (0..len).map(|_| b"abgo"[rng.below(4)]).collect();
                    check(&array, &values, &needle);
                    let offset = rng.below(values.len() + 1);
                    let length = rng.below(values.len() - offset + 1);
                    check(
                        &array.slice(offset, length),
                        &values[offset..offset + length],
                        &needle,
                    );
                }
                check(&array, &values, b"");
            }
        }
    }

    #[test]
    fn a_hit_across_values_or_in_their_lengths_is_no_match() {
        // `b` (98) is the first length byte of a 98-byte value.
        let long = vec![b'o'; 98];
        let values: Vec<Option<Vec<u8>>> = vec![
            Some(b"xxxxxxxxxxxxxxxxgoo".to_vec()),
            Some(b"glexxxxxxxxxxxxxxxxx".to_vec()),
            Some(long.clone()),
            Some(b"xxxxxxxxxxxxxxxxxxxxxgoogle".to_vec()),
            Some(long),
            Some(b"google".to_vec()),
            Some(b"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxb".to_vec()),
        ];
        let views: ArrayRef = Arc::new(plain_views(&mut Rng(1), &values));
        for needle in [&b"google"[..], b"oogle", b"b", b"ob", b"goo", b"x", b"xg"] {
            check(&views, &values, needle);
        }
        let found = contains(&views, &needle_scalar(&views, b"google")).unwrap();
        assert_eq!(
            found,
            BooleanArray::from(vec![false, false, false, true, false, true, false])
        );
    }
}
