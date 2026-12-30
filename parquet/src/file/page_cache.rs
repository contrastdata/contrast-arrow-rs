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

//! A cache of the decompressed pages of one file.

use std::fmt::Debug;
#[cfg(feature = "arrow")]
use std::sync::Arc;

#[cfg(feature = "arrow")]
use arrow_array::ArrayRef;
use bytes::Bytes;

/// Decompressed pages of one Parquet file, kept by the caller so that a later read of a page
/// does not decompress it again.
///
/// A page is known by the offset in the file of its compressed bytes (after its header). Its
/// decompressed bytes are what a reader decompresses them to: for a v2 data page, the
/// repetition and definition levels, then the decompressed values. The cache must give a page
/// only for the file, at the version, whose bytes the reader reads.
///
/// Pages of uncompressed or encrypted column chunks are neither asked for nor offered.
pub trait PageCache: Send + Sync + Debug {
    /// The decompressed bytes of the page whose compressed bytes start at `offset`, asked for
    /// right before the reader would decompress them.
    fn get(&self, offset: u64) -> Option<Bytes>;

    /// Offers the decompressed bytes `page` of the page whose compressed bytes start at `offset`,
    /// right after decompressing them; the cache may keep them or not.
    fn offer(&self, offset: u64, page: &Bytes);

    /// Offers a newly decompressed page and returns the same bytes for the decoder.
    ///
    /// A cache with its own memory accounting can take ownership of the allocation,
    /// sharing its buffer with the decoder even if the entry is evicted during the read.
    /// Implementations must preserve the contents and length, including any level bytes.
    /// The default forwards the page to [`Self::offer`] without copying it.
    fn offer_owned(&self, offset: u64, page: Vec<u8>) -> Bytes {
        let page = Bytes::from(page);
        self.offer(offset, &page);
        page
    }

    /// The decoded batches of the file, if the caller keeps those as well.
    #[cfg(feature = "arrow")]
    fn arrays(&self) -> Option<Arc<dyn ArrayCache>> {
        None
    }
}

/// A run of rows of one leaf column that an [`ArrayCache`] keeps: the `batch`-th `batch_size`
/// rows of the column in its row group, or what is left of them at its end.
#[cfg(feature = "arrow")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BatchKey {
    /// The row group's position in the file.
    pub row_group: usize,
    /// The leaf column's position in the file's schema.
    pub column: usize,
    /// The rows of a batch.
    pub batch_size: usize,
    /// The batch's position in the row group.
    pub batch: usize,
}

/// Decoded batches of the leaf columns of one Parquet file, kept by the caller so that a later
/// read of the same rows neither decompresses nor decodes them again.
///
/// The cache must give a batch only for the file, at the version, whose bytes the reader reads.
/// A reader ignores a batch of another data type or length than it would decode, but takes a
/// dictionary with `UInt8` keys in place of its values, and strings in place of bytes.
#[cfg(feature = "arrow")]
pub trait ArrayCache: Send + Sync + Debug {
    /// The batch under `key`.
    fn get(&self, key: &BatchKey) -> Option<ArrayRef>;

    /// The batches under `keys`, in their order, if the cache has them all. If not, the reader
    /// asks for each of them once more as it gets there, so a cache that keeps count of what is
    /// read should count none of them here.
    fn get_all(&self, keys: &[BatchKey]) -> Option<Vec<ArrayRef>> {
        keys.iter().map(|key| self.get(key)).collect()
    }

    /// Whether to decode all of the batch under `key`, which the cache does not have, and offer
    /// it, although only `rows` of its rows are read now. Asked once per read of the batch.
    ///
    /// `whole_chunk` tells that the file has no offset index of the column, so that a reader has to
    /// fetch its whole chunk for these rows, now or once to learn where its pages are: next to
    /// that, decoding the batch now costs little.
    fn wants(&self, _key: &BatchKey, _rows: usize, _whole_chunk: bool) -> bool {
        false
    }

    /// Whether [`Self::wants`] is about to say yes to the same question. The reader asks this
    /// before it fetches the pages of the rows it reads, so as to fetch all pages of such a batch:
    /// it can only decode the batch whole if it has them. This is not a read of the batch.
    fn will_want(&self, _key: &BatchKey, _rows: usize, _whole_chunk: bool) -> bool {
        false
    }

    /// Offers the batch under `key`, right after decoding all of its rows; the cache may keep it
    /// or not.
    fn offer(&self, key: &BatchKey, batch: &ArrayRef);
}
