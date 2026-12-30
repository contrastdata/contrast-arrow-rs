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

use arrow_array::cast::AsArray;
use arrow_array::types::ByteViewType;
use arrow_array::{Array, ArrayRef, GenericByteViewArray};
use arrow_schema::DataType;
use std::collections::HashMap;

/// Starting row ID for this batch
///
/// The `BatchID` is used to identify batches of rows within a row group.
///
/// The row_index in the id are relative to the rows being read from the
/// underlying column reader (which might already have a RowSelection applied)
///
/// The `BatchID` for any particular row is `row_index / batch_size`. The
/// integer division ensures that rows in the same batch share the same
/// the BatchID which can be calculated quickly from the row index
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct BatchID {
    pub val: usize,
}

/// Cache key that uniquely identifies a batch within a row group
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheKey {
    /// Column index in the row group
    pub column_idx: usize,
    /// Starting row ID for this batch
    pub batch_id: BatchID,
}

/// The most that [`size_of`] charges for `array`, which takes no look at its values.
fn most_size_of(array: &dyn Array) -> usize {
    match array.data_type() {
        DataType::Utf8View => views_size(array.as_string_view(), usize::MAX),
        DataType::BinaryView => views_size(array.as_binary_view(), usize::MAX),
        _ => array.get_array_memory_size(),
    }
}

/// What a batch counts for in the cache.
///
/// Arrays of views share their buffers with those of other batches, so each counts for the bytes
/// that its views are of, though at most for its buffers: values that repeat share their bytes.
fn size_of(array: &dyn Array) -> usize {
    match array.data_type() {
        DataType::Utf8View => {
            let array = array.as_string_view();
            views_size(array, array.total_buffer_bytes_used())
        }
        DataType::BinaryView => {
            let array = array.as_binary_view();
            views_size(array, array.total_buffer_bytes_used())
        }
        _ => array.get_array_memory_size(),
    }
}

fn views_size<T: ByteViewType>(array: &GenericByteViewArray<T>, used: usize) -> usize {
    let buffers = array.data_buffers().iter().map(|buffer| buffer.len()).sum();
    array.len() * 16 + used.min(buffers) + std::mem::size_of_val(array)
}

#[derive(Debug)]
struct CacheEntry {
    array: ArrayRef,
    /// What the batch counts for. Kept, as sizing an array of views walks each of them.
    size: usize,
    /// Whether `size` is [`size_of`] the array, rather than [`most_size_of`] it.
    sized: bool,
}

/// Row group cache that stores decoded arrow arrays at batch granularity
///
/// This cache is designed to avoid duplicate decoding when the same column
/// appears in both filter predicates and output projection.
#[derive(Debug)]
pub struct RowGroupCache {
    /// Batches and their admission charges, keyed by column and batch ID.
    cache: HashMap<CacheKey, CacheEntry>,
    /// Cache granularity
    batch_size: usize,
    /// Maximum cache size in bytes
    max_cache_bytes: usize,
    /// Current cache size in bytes
    current_cache_size: usize,
    /// The number of batches that are not sized
    unsized_batches: usize,
}

impl RowGroupCache {
    /// Creates a new empty row group cache
    pub fn new(batch_size: usize, max_cache_bytes: usize) -> Self {
        Self {
            cache: HashMap::new(),
            batch_size,
            max_cache_bytes,
            current_cache_size: 0,
            unsized_batches: 0,
        }
    }

    /// Sizes the batches that count for the most they can.
    fn size_batches(&mut self) {
        if self.unsized_batches == 0 {
            return;
        }
        for entry in self.cache.values_mut().filter(|entry| !entry.sized) {
            let size = size_of(&entry.array);
            self.current_cache_size -= entry.size - size;
            entry.size = size;
            entry.sized = true;
        }
        self.unsized_batches = 0;
    }

    /// Inserts an array into the cache for the given column and starting row ID
    /// Returns true if the array was inserted, false if it would exceed the cache size limit
    pub fn insert(&mut self, column_idx: usize, batch_id: BatchID, array: ArrayRef) -> bool {
        // Sizing an array of views reads all of them, which the caller may never do, and which
        // takes longer than to find them kept by a cache of batches. It is only done once what
        // the batches can take at most does not fit.
        let mut size = most_size_of(&array);
        let mut sized = false;
        if self.current_cache_size.saturating_add(size) > self.max_cache_bytes {
            self.size_batches();
            size = size_of(&array);
            sized = true;
            if self.current_cache_size.saturating_add(size) > self.max_cache_bytes {
                return false; // Cache is full, don't insert
            }
        }

        let key = CacheKey {
            column_idx,
            batch_id,
        };

        let existing = self.cache.insert(key, CacheEntry { array, size, sized });
        assert!(existing.is_none());
        self.current_cache_size += size;
        self.unsized_batches += usize::from(!sized);
        true
    }

    /// Retrieves a cached array for the given column and row ID
    /// Returns None if not found in cache
    pub fn get(&self, column_idx: usize, batch_id: BatchID) -> Option<ArrayRef> {
        let key = CacheKey {
            column_idx,
            batch_id,
        };
        self.cache.get(&key).map(|entry| entry.array.clone())
    }

    /// Gets the batch size for this cache
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Removes a cached array for the given column and row ID
    /// Returns true if the entry was found and removed, false otherwise
    pub fn remove(&mut self, column_idx: usize, batch_id: BatchID) -> bool {
        let key = CacheKey {
            column_idx,
            batch_id,
        };
        if let Some(entry) = self.cache.remove(&key) {
            self.current_cache_size -= entry.size;
            self.unsized_batches -= usize::from(!entry.sized);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{ArrayRef, Int32Array, StringViewArray};
    use std::sync::Arc;

    #[test]
    fn test_cache_basic_operations() {
        let mut cache = RowGroupCache::new(1000, usize::MAX);

        // Create test array
        let array: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5]));

        // Test insert and get
        let batch_id = BatchID { val: 0 };
        assert!(cache.insert(0, batch_id, array.clone()));
        let retrieved = cache.get(0, batch_id);
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().len(), 5);

        // Test miss
        let miss = cache.get(1, batch_id);
        assert!(miss.is_none());

        // Test different row_id
        let miss = cache.get(0, BatchID { val: 1000 });
        assert!(miss.is_none());
    }

    #[test]
    fn eviction_restores_the_charge_for_string_views() {
        let array: ArrayRef = Arc::new(StringViewArray::from(vec![
            Some("short"),
            None,
            Some("a value stored out of line"),
        ]));
        let size = size_of(&array);
        let mut cache = RowGroupCache::new(3, size);
        let first = BatchID { val: 0 };
        let next = BatchID { val: 1 };
        assert!(cache.insert(0, first, array.clone()));
        assert!(!cache.insert(0, next, array.clone()));
        assert!(cache.remove(0, first));
        assert_eq!(cache.current_cache_size, 0);
        assert!(cache.insert(0, next, array));
        assert_eq!(cache.current_cache_size, size);
    }

    #[test]
    fn batches_that_share_buffers_are_sized_once_they_may_not_fit() {
        let value = |i: usize| format!("a value of row {i:04} stored out of line");
        let whole = StringViewArray::from_iter_values((0..1000).map(value));
        let views = |batch: usize| Arc::new(whole.slice(batch * 100, 100)) as ArrayRef;
        let used = 100 * value(0).len();
        let size = size_of(&views(0));
        assert_eq!(size, 1600 + used + std::mem::size_of::<StringViewArray>());
        let most = most_size_of(&views(0));
        assert_eq!(most, size + 9 * used);

        // As many batches fit as if each was sized.
        let mut cache = RowGroupCache::new(100, 5 * size);
        let mut kept = 0;
        while kept < 10 && cache.insert(0, BatchID { val: kept }, views(kept)) {
            kept += 1;
        }
        assert_eq!(kept, 5);
        assert_eq!(cache.current_cache_size, 5 * size);
        for val in 0..5 {
            assert!(cache.remove(0, BatchID { val }));
        }
        assert_eq!((cache.current_cache_size, cache.unsized_batches), (0, 0));

        // Where all surely fit, none is.
        let mut cache = RowGroupCache::new(100, 10 * most);
        assert!((0..10).all(|val| cache.insert(0, BatchID { val }, views(val))));
        assert_eq!(cache.unsized_batches, 10);
    }

    #[test]
    fn test_cache_remove() {
        let mut cache = RowGroupCache::new(1000, usize::MAX);

        // Create test arrays
        let array1: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        let array2: ArrayRef = Arc::new(Int32Array::from(vec![4, 5, 6]));

        // Insert arrays
        assert!(cache.insert(0, BatchID { val: 0 }, array1.clone()));
        assert!(cache.insert(0, BatchID { val: 1000 }, array2.clone()));
        assert!(cache.insert(1, BatchID { val: 0 }, array1.clone()));

        // Verify they're there
        assert!(cache.get(0, BatchID { val: 0 }).is_some());
        assert!(cache.get(0, BatchID { val: 1000 }).is_some());
        assert!(cache.get(1, BatchID { val: 0 }).is_some());

        // Remove one entry
        let removed = cache.remove(0, BatchID { val: 0 });
        assert!(removed);
        assert!(cache.get(0, BatchID { val: 0 }).is_none());

        // Other entries should still be there
        assert!(cache.get(0, BatchID { val: 1000 }).is_some());
        assert!(cache.get(1, BatchID { val: 0 }).is_some());

        // Try to remove non-existent entry
        let not_removed = cache.remove(0, BatchID { val: 0 });
        assert!(!not_removed);

        // Remove remaining entries
        assert!(cache.remove(0, BatchID { val: 1000 }));
        assert!(cache.remove(1, BatchID { val: 0 }));

        // Cache should be empty
        assert!(cache.get(0, BatchID { val: 1000 }).is_none());
        assert!(cache.get(1, BatchID { val: 0 }).is_none());
    }
}
