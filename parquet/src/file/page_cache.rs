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
}
