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

use arrow_buffer::Buffer;
use arrow_schema::ArrowError;

/// The maximum number of bytes that can be stored inline in a byte view.
///
/// See [`ByteView`] and [`GenericByteViewArray`] for more information on the
/// layout of the views.
///
/// [`GenericByteViewArray`]: https://docs.rs/arrow/latest/arrow/array/struct.GenericByteViewArray.html
pub const MAX_INLINE_VIEW_LEN: u32 = 12;

/// Helper to access views of [`GenericByteViewArray`] (`StringViewArray` and
/// `BinaryViewArray`) where the length is greater than 12 bytes.
///
/// See Also:
/// * [`GenericByteViewArray`] for more information on the layout of the views.
/// * [`validate_binary_view`] and [`validate_string_view`] to validate
///
/// # Example: Create a new u128 view
///
/// ```rust
/// # use arrow_data::ByteView;;
/// // Create a view for a string of length 20
/// // first four bytes are "Rust"
/// // stored in buffer 3
/// // at offset 42
/// let prefix = "Rust";
/// let view = ByteView::new(20, prefix.as_bytes())
///   .with_buffer_index(3)
///   .with_offset(42);
///
/// // create the final u128
/// let v = view.as_u128();
/// assert_eq!(v, 0x2a000000037473755200000014);
/// ```
///
/// # Example: decode a `u128` into its constituent fields
/// ```rust
/// # use arrow_data::ByteView;
/// // Convert a u128 to a ByteView
/// // See validate_{string,binary}_view functions to validate
/// let v = ByteView::from(0x2a000000037473755200000014);
///
/// assert_eq!(v.length, 20);
/// assert_eq!(v.prefix, 0x74737552);
/// assert_eq!(v.buffer_index, 3);
/// assert_eq!(v.offset, 42);
/// ```
///
/// [`GenericByteViewArray`]: https://docs.rs/arrow/latest/arrow/array/struct.GenericByteViewArray.html
#[derive(Debug, Copy, Clone, Default)]
#[repr(C)]
pub struct ByteView {
    /// The length of the string/bytes.
    pub length: u32,
    /// First 4 bytes of string/bytes data.
    pub prefix: u32,
    /// The buffer index.
    pub buffer_index: u32,
    /// The offset into the buffer.
    pub offset: u32,
}

impl ByteView {
    /// Construct a [`ByteView`] for data `length` of bytes with the specified prefix.
    ///
    /// See example on [`ByteView`] docs
    ///
    /// Notes:
    /// * the length should always be greater than [`MAX_INLINE_VIEW_LEN`]
    ///   (Data less than 12 bytes is stored as an inline view)
    /// * buffer and offset are set to `0`
    ///
    /// # Panics
    /// If the prefix is not exactly 4 bytes
    #[inline]
    pub fn new(length: u32, prefix: &[u8]) -> Self {
        debug_assert!(length > MAX_INLINE_VIEW_LEN);
        Self {
            length,
            prefix: u32::from_le_bytes(prefix.try_into().unwrap()),
            buffer_index: 0,
            offset: 0,
        }
    }

    /// Set the [`Self::buffer_index`] field
    #[inline]
    pub fn with_buffer_index(mut self, buffer_index: u32) -> Self {
        self.buffer_index = buffer_index;
        self
    }

    /// Set the [`Self::offset`] field
    #[inline]
    pub fn with_offset(mut self, offset: u32) -> Self {
        self.offset = offset;
        self
    }

    #[inline(always)]
    /// Convert `ByteView` to `u128` by concatenating the fields
    pub fn as_u128(self) -> u128 {
        (self.length as u128)
            | ((self.prefix as u128) << 32)
            | ((self.buffer_index as u128) << 64)
            | ((self.offset as u128) << 96)
    }
}

impl From<u128> for ByteView {
    #[inline]
    fn from(value: u128) -> Self {
        Self {
            length: value as u32,
            prefix: (value >> 32) as u32,
            buffer_index: (value >> 64) as u32,
            offset: (value >> 96) as u32,
        }
    }
}

impl From<ByteView> for u128 {
    #[inline]
    fn from(value: ByteView) -> Self {
        value.as_u128()
    }
}

/// Validates the combination of `views` and `buffers` is a valid BinaryView
pub fn validate_binary_view(views: &[u128], buffers: &[Buffer]) -> Result<(), ArrowError> {
    validate_view_impl(views, buffers, |_, _, _| Ok(()), |_, _, _, _| Ok(()))
}

/// Validates the combination of `views` and `buffers` is a valid StringView
pub fn validate_string_view(views: &[u128], buffers: &[Buffer]) -> Result<(), ArrowError> {
    /// The high bits of the bytes of an inline view: none is set if they are ASCII.
    const NOT_ASCII: u128 = 0x80808080_80808080_80808080_00000000;

    let texts = valid_texts(views, buffers);
    validate_view_impl(
        views,
        buffers,
        |idx, view, b| match view & NOT_ASCII {
            0 => Ok(()),
            _ => validate_string(idx, b),
        },
        |idx, buffer, start, b| match texts.get(buffer) {
            Some(Some(text))
                if text.is_char_boundary(start) && text.is_char_boundary(start + b.len()) =>
            {
                Ok(())
            }
            _ => validate_string(idx, b),
        },
    )
}

/// Validates the bytes of the view at `idx` by themselves.
#[inline(never)]
fn validate_string(idx: usize, b: &[u8]) -> Result<(), ArrowError> {
    if simdutf8::basic::from_utf8(b).is_ok() {
        return Ok(());
    }
    // Says where the bytes are not valid
    std::str::from_utf8(b).map_err(|e| {
        ArrowError::InvalidArgumentError(format!("Encountered non-UTF-8 data at index {idx}: {e}"))
    })?;
    Ok(())
}

/// The fewest views whose buffers are looked at as a whole.
const MIN_VIEWS: usize = 8;

/// The text of each of `buffers` that is worth validating whole, and valid.
///
/// Validating a buffer at once is much faster than one string of it after another. It is done if
/// the views read at least half as many bytes of the buffer as it has: they may also read few of
/// a large one. `None` says nothing of the strings, as other bytes of the buffer may be what is
/// not valid. The result is empty if there are too few views for this to pay.
fn valid_texts<'a>(views: &[u128], buffers: &'a [Buffer]) -> Vec<Option<&'a str>> {
    if buffers.is_empty() || views.len() < MIN_VIEWS {
        return vec![];
    }
    let mut read = vec![0; buffers.len()];
    for view in views {
        let len = *view as u32;
        if len > MAX_INLINE_VIEW_LEN
            && let Some(read) = read.get_mut(ByteView::from(*view).buffer_index as usize)
        {
            *read += len as usize;
        }
    }
    let worth = buffers.iter().zip(read);
    worth
        .map(|(buffer, read)| {
            (read >= buffer.len() / 2)
                .then(|| simdutf8::basic::from_utf8(buffer).ok())
                .flatten()
        })
        .collect()
}

/// Calls `inline` with the index, view and bytes of each inline view, and `long` with the index
/// of each other view, the buffer it is in, where it starts there, and its bytes.
fn validate_view_impl<I, L>(
    views: &[u128],
    buffers: &[Buffer],
    inline: I,
    long: L,
) -> Result<(), ArrowError>
where
    I: Fn(usize, u128, &[u8]) -> Result<(), ArrowError>,
    L: Fn(usize, usize, usize, &[u8]) -> Result<(), ArrowError>,
{
    for (idx, v) in views.iter().enumerate() {
        let len = *v as u32;
        if len <= MAX_INLINE_VIEW_LEN {
            if len < MAX_INLINE_VIEW_LEN && (v >> (32 + len * 8)) != 0 {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "View at index {idx} contained non-zero padding for string of length {len}",
                )));
            }
            inline(idx, *v, &v.to_le_bytes()[4..4 + len as usize])?;
        } else {
            let view = ByteView::from(*v);
            let data = buffers.get(view.buffer_index as usize).ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "Invalid buffer index at {idx}: got index {} but only has {} buffers",
                    view.buffer_index,
                    buffers.len()
                ))
            })?;

            let start = view.offset as usize;
            let end = start + len as usize;
            let b = data.get(start..end).ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "Invalid buffer slice at {idx}: got {start}..{end} but buffer {} has length {}",
                    view.buffer_index,
                    data.len()
                ))
            })?;

            if !b.starts_with(&view.prefix.to_le_bytes()) {
                return Err(ArrowError::InvalidArgumentError(
                    "Mismatch between embedded prefix and data".to_string(),
                ));
            }

            long(idx, view.buffer_index as usize, start, b)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(bytes: &[u8], buffer_index: u32, range: std::ops::Range<usize>) -> u128 {
        let bytes = &bytes[range.clone()];
        if bytes.len() <= MAX_INLINE_VIEW_LEN as usize {
            let mut view = [0; 16];
            view[0] = bytes.len() as u8;
            view[4..4 + bytes.len()].copy_from_slice(bytes);
            return u128::from_le_bytes(view);
        }
        ByteView::new(bytes.len() as u32, &bytes[..4])
            .with_buffer_index(buffer_index)
            .with_offset(range.start as u32)
            .into()
    }

    #[test]
    fn validate_strings_of_a_buffer_read_whole() {
        let text = "Aйц漢🙀".repeat(20);
        let half = text.len() / 2;
        let other = Buffer::from(b"\xff not read by any view");
        let validate = |bytes: &[u8], middle: usize| {
            let views = [
                view(bytes, 1, 0..middle),
                view(bytes, 1, middle..bytes.len()),
            ];
            let buffers = [other.clone(), Buffer::from(bytes)];
            let few = validate_string_view(&views, &buffers);
            // Enough views to look at the buffer as a whole
            let many = validate_string_view(&views.repeat(MIN_VIEWS), &buffers);
            assert_eq!(few.is_ok(), many.is_ok());
            many
        };
        for i in 0..text.len() {
            // Strings that end within a character
            assert_eq!(
                validate(text.as_bytes(), i).is_ok(),
                text.is_char_boundary(i)
            );
            // A byte that is not valid, in one string of the two
            let mut bytes = text.clone().into_bytes();
            bytes[i] = 0xff;
            let error = validate(&bytes, half).unwrap_err().to_string();
            let index = (i >= half) as usize;
            assert!(
                error.contains(&format!("non-UTF-8 data at index {index}:")),
                "{error}"
            );
        }
    }

    #[test]
    fn validate_inline_strings() {
        let text = "aй漢🙀z";
        for end in 0..=text.len() {
            let views = [view(b"abc", 0, 0..3), view(text.as_bytes(), 0, 0..end)];
            let valid = validate_string_view(&views, &[]);
            assert_eq!(valid.is_ok(), text.is_char_boundary(end), "{end}");
            validate_binary_view(&views, &[]).unwrap();
        }
    }

    #[test]
    fn validate_strings_beside_bytes_that_no_view_reads() {
        let mut bytes = "a string of some length".repeat(4).into_bytes();
        bytes.push(0xff);
        let end = bytes.len();
        let buffers = [Buffer::from(bytes.as_slice())];
        // Read once, and often enough to look at the buffer as a whole
        for repeats in [1, MIN_VIEWS] {
            let mut views = vec![view(&bytes, 0, 0..end - 1); repeats];
            validate_string_view(&views, &buffers).unwrap();
            views.push(view(&bytes, 0, 1..end));
            validate_string_view(&views, &buffers).unwrap_err();
        }
        // A view of a buffer that there is not
        validate_string_view(&[view(&bytes, 1, 0..20)], &buffers).unwrap_err();
    }
}
