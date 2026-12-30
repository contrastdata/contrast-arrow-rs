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

//! Page locations of column chunks that the file has no offset index of, learned as they are read

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crate::file::metadata::RowGroupMetaData;
use crate::file::metadata::memory::HeapSize;
use crate::file::page_index::offset_index::OffsetIndexMetaData;

/// The column chunks of which locations were learned in this process.
static LEARNED: AtomicU64 = AtomicU64::new(0);

/// The page locations of the column chunks of a file that readers have learned, shared by the
/// clones of its metadata. Empty until [`Self::enable`].
#[derive(Debug, Clone, Default)]
pub(crate) struct LearnedPages(Arc<OnceLock<Chunks>>);

#[derive(Debug)]
struct Chunks {
    /// The column chunks of a row group.
    columns: usize,
    /// What is known of each column chunk, by row group and column: `Some(None)` of one whose
    /// pages do not tell the rows they hold.
    chunks: Box<[OnceLock<Option<OffsetIndexMetaData>>]>,
}

impl LearnedPages {
    /// Keep the locations that readers learn of the pages of `row_groups`.
    pub(crate) fn enable(&self, row_groups: &[RowGroupMetaData]) {
        self.0.get_or_init(|| {
            let columns = row_groups.iter().map(|group| group.num_columns()).max();
            let columns = columns.unwrap_or(0);
            let chunks = columns * row_groups.len();
            Chunks {
                columns,
                chunks: std::iter::repeat_with(OnceLock::new).take(chunks).collect(),
            }
        });
    }

    fn chunk(
        &self,
        row_group_idx: usize,
        column_idx: usize,
    ) -> Option<&OnceLock<Option<OffsetIndexMetaData>>> {
        let chunks = self.0.get().filter(|chunks| column_idx < chunks.columns)?;
        chunks
            .chunks
            .get(row_group_idx * chunks.columns + column_idx)
    }

    /// Whether a reader that holds this column chunk whole should learn its pages.
    pub(crate) fn wants(&self, row_group_idx: usize, column_idx: usize) -> bool {
        self.chunk(row_group_idx, column_idx)
            .is_some_and(|chunk| chunk.get().is_none())
    }

    /// Keep the offset index made of a column chunk, or that none can be made.
    pub(crate) fn put(
        &self,
        row_group_idx: usize,
        column_idx: usize,
        offset_index: Option<OffsetIndexMetaData>,
    ) {
        if let Some(chunk) = self.chunk(row_group_idx, column_idx)
            && chunk.set(offset_index).is_ok()
        {
            LEARNED.fetch_add(1, Ordering::Release);
        }
    }

    pub(crate) fn offset_index(
        &self,
        row_group_idx: usize,
        column_idx: usize,
    ) -> Option<&OffsetIndexMetaData> {
        self.chunk(row_group_idx, column_idx)?.get()?.as_ref()
    }

    /// Whether the pages of a column chunk of the row group are known.
    pub(crate) fn any(&self, row_group_idx: usize) -> bool {
        let Some(chunks) = self.0.get() else {
            return false;
        };
        let first = row_group_idx * chunks.columns;
        chunks
            .chunks
            .get(first..first + chunks.columns)
            .is_some_and(|chunks| {
                chunks
                    .iter()
                    .any(|chunk| matches!(chunk.get(), Some(Some(_))))
            })
    }

    /// The column chunks of which locations were learned in this process.
    pub(crate) fn count() -> u64 {
        LEARNED.load(Ordering::Acquire)
    }
}

impl HeapSize for LearnedPages {
    fn heap_size(&self) -> usize {
        // The `Arc`'s counts and what they are of.
        let shared = 2 * size_of::<usize>() + size_of::<OnceLock<Chunks>>();
        let chunks = self.0.get().map_or(0, |chunks| {
            let known = chunks.chunks.iter().filter_map(|chunk| chunk.get());
            size_of_val(&*chunks.chunks) + known.flatten().map(HeapSize::heap_size).sum::<usize>()
        });
        shared + chunks
    }
}
