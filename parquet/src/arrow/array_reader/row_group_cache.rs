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

use arrow_array::{Array, ArrayRef};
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

/// The bytes that `array` takes, or more: string views share their buffers with
/// those of other batches, which this charges to each of them.
fn retained_size(array: &ArrayRef) -> usize {
    match array.data_type() {
        DataType::Utf8View => {
            use arrow_array::cast::AsArray;
            let array = array.as_string_view();
            let buffers = array.data_buffers().iter().map(|b| b.len()).sum::<usize>();
            array.len() * 16 + buffers + std::mem::size_of_val(array)
        }
        _ => array.get_array_memory_size(),
    }
}

/// As [`retained_size`], but charges string views at most the bytes of their
/// own strings. This walks every view.
fn counted_size(array: &ArrayRef) -> usize {
    let retained = retained_size(array);
    match array.data_type() {
        DataType::Utf8View => {
            use arrow_array::cast::AsArray;
            let array = array.as_string_view();
            let used =
                array.len() * 16 + array.total_buffer_bytes_used() + std::mem::size_of_val(array);
            used.min(retained)
        }
        _ => retained,
    }
}

#[derive(Debug)]
struct CacheEntry {
    array: ArrayRef,
    // The bytes charged for the batch, which its eviction gives back.
    size: usize,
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
    /// Whether batches are charged their [`counted_size`]. Counting the strings
    /// of every batch costs as much as a cheap predicate, so batches are charged
    /// their [`retained_size`] until those charges reach the limit.
    counted: bool,
}

impl RowGroupCache {
    /// Creates a new empty row group cache
    pub fn new(batch_size: usize, max_cache_bytes: usize) -> Self {
        Self {
            cache: HashMap::new(),
            batch_size,
            max_cache_bytes,
            current_cache_size: 0,
            counted: false,
        }
    }

    /// Inserts an array into the cache for the given column and starting row ID
    /// Returns true if the array was inserted, false if it would exceed the cache size limit
    pub fn insert(&mut self, column_idx: usize, batch_id: BatchID, array: ArrayRef) -> bool {
        let mut array_size = if self.counted {
            counted_size(&array)
        } else {
            retained_size(&array)
        };

        // Check if adding this array would exceed the cache size limit
        if !self.counted && self.current_cache_size + array_size > self.max_cache_bytes {
            self.count();
            array_size = counted_size(&array);
        }
        if self.current_cache_size + array_size > self.max_cache_bytes {
            return false; // Cache is full, don't insert
        }

        let key = CacheKey {
            column_idx,
            batch_id,
        };

        let existing = self.cache.insert(
            key,
            CacheEntry {
                array,
                size: array_size,
            },
        );
        assert!(existing.is_none());
        self.current_cache_size += array_size;
        true
    }

    /// Charges the batches held, and those to come, their [`counted_size`].
    fn count(&mut self) {
        self.counted = true;
        self.current_cache_size = 0;
        for entry in self.cache.values_mut() {
            entry.size = counted_size(&entry.array);
            self.current_cache_size += entry.size;
        }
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
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{ArrayRef, Int32Array};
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
        use arrow_array::StringViewArray;
        let array: ArrayRef = Arc::new(StringViewArray::from(vec![
            Some("short"),
            None,
            Some("a value stored out of line"),
        ]));
        let size = counted_size(&array);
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
    fn strings_are_counted_once_their_shared_buffers_reach_the_limit() {
        use arrow_array::StringViewArray;
        let strings =
            StringViewArray::from_iter_values((0..30).map(|i| format!("out of line {i:02}")));
        let batches: Vec<ArrayRef> = (0..3)
            .map(|i| Arc::new(strings.slice(10 * i, 10)) as ArrayRef)
            .collect();
        let counted: Vec<usize> = batches.iter().map(counted_size).collect();
        let retained = retained_size(&batches[0]);
        assert!(counted[0] < retained);

        // Two batches fit by their strings, not by the buffer that they share.
        let limit = counted[0] + counted[1];
        assert!(retained <= limit && limit < 2 * retained);
        let mut cache = RowGroupCache::new(10, limit);
        let id = |val| BatchID { val };
        assert!(cache.insert(0, id(0), batches[0].clone()));
        assert_eq!((cache.counted, cache.current_cache_size), (false, retained));
        assert!(cache.insert(0, id(1), batches[1].clone()));
        assert_eq!((cache.counted, cache.current_cache_size), (true, limit));
        assert!(!cache.insert(0, id(2), batches[2].clone()));
        assert!(cache.remove(0, id(0)));
        assert_eq!(cache.current_cache_size, counted[1]);
        assert!(cache.insert(0, id(2), batches[2].clone()));
        assert_eq!(cache.current_cache_size, counted[1] + counted[2]);
    }

    #[test]
    fn repeated_strings_are_charged_no_more_than_their_buffers() {
        use arrow_array::StringViewArray;
        use arrow_array::builder::StringViewBuilder;
        let mut builder = StringViewBuilder::new().with_deduplicate_strings();
        (0..100).for_each(|_| builder.append_value("a value stored out of line"));
        let strings: StringViewArray = builder.finish();
        assert!(strings.total_buffer_bytes_used() > 26);
        let array: ArrayRef = Arc::new(strings);
        assert_eq!(counted_size(&array), retained_size(&array));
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
