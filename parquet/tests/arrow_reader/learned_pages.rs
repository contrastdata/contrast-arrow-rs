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

//! Tests of page locations learned as column chunks are read
//! ([`ParquetMetaData::learn_page_locations`])

use std::ops::Range;
use std::sync::Arc;

use arrow_array::builder::{Int32Builder, ListBuilder};
use arrow_array::{ArrayRef, Int32Array, RecordBatch, StringArray};
use arrow_select::concat::concat_batches;
use bytes::Bytes;
use parquet::DecodeResult;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
use parquet::arrow::push_decoder::{ParquetPushDecoder, ParquetPushDecoderBuilder};
use parquet::basic::Compression;
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader};
use parquet::file::properties::{WriterProperties, WriterVersion};

const ROWS: usize = 5_000;
const GROUPS: usize = 2;
/// The leaf column of the lists.
const LIST: usize = 3;

/// Numbers, strings of a dictionary with nulls, strings of none, and lists, in two row groups
/// with pages of at most 300 rows that end at different rows for each column.
fn file(version: WriterVersion, compression: Compression) -> Bytes {
    let rows = 0..ROWS * GROUPS;
    let numbers = Int32Array::from_iter_values(rows.clone().map(|row| row as i32));
    let names = rows
        .clone()
        .map(|row| (row % 7 != 0).then(|| format!("name {}", row % 11)));
    let texts = rows
        .clone()
        .map(|row| format!("{row} {}", "x".repeat(row % 50)));
    let mut lists = ListBuilder::new(Int32Builder::new());
    for row in rows {
        lists.append_value((0..row % 4).map(|item| Some(item as i32)));
    }
    let batch = RecordBatch::try_from_iter([
        ("number", Arc::new(numbers) as ArrayRef),
        ("name", Arc::new(StringArray::from_iter(names))),
        ("text", Arc::new(StringArray::from_iter_values(texts))),
        ("list", Arc::new(lists.finish())),
    ])
    .unwrap();
    let properties = WriterProperties::builder()
        .set_writer_version(version)
        .set_compression(compression)
        .set_max_row_group_row_count(Some(ROWS))
        .set_data_page_row_count_limit(300)
        .set_data_page_size_limit(4_000)
        .set_write_batch_size(50)
        .set_column_dictionary_enabled("text".into(), false)
        .build();
    let mut bytes = vec![];
    let mut writer = ArrowWriter::try_new(&mut bytes, batch.schema(), Some(properties)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    bytes.into()
}

fn metadata(file: &Bytes, policy: PageIndexPolicy) -> Arc<ParquetMetaData> {
    let reader = ParquetMetaDataReader::new().with_page_index_policy(policy);
    Arc::new(reader.parse_and_finish(file).unwrap())
}

/// What `decoder` reads of `file`, and the ranges it asked for.
fn read(file: &Bytes, mut decoder: ParquetPushDecoder) -> (RecordBatch, Vec<Range<u64>>) {
    let (mut batches, mut asked) = (vec![], vec![]);
    loop {
        match decoder.try_decode().unwrap() {
            DecodeResult::NeedsData(ranges) => {
                let slice =
                    |range: &Range<u64>| file.slice(range.start as usize..range.end as usize);
                let data = ranges.iter().map(slice).collect();
                asked.extend(ranges.iter().cloned());
                decoder.push_ranges(ranges, data).unwrap();
            }
            DecodeResult::Data(batch) => batches.push(batch),
            DecodeResult::Finished => break,
        }
    }
    let schema = batches[0].schema();
    (concat_batches(&schema, &batches).unwrap(), asked)
}

/// Reads the rows of `selectors`, or all rows.
fn read_rows(
    file: &Bytes,
    metadata: &Arc<ParquetMetaData>,
    selectors: Option<&[RowSelector]>,
) -> (RecordBatch, Vec<Range<u64>>) {
    let mut decoder = ParquetPushDecoderBuilder::try_new_decoder(Arc::clone(metadata)).unwrap();
    if let Some(selectors) = selectors {
        decoder = decoder.with_row_selection(RowSelection::from(selectors.to_vec()));
    }
    read(file, decoder.build().unwrap())
}

fn length(ranges: &[Range<u64>]) -> u64 {
    ranges.iter().map(|range| range.end - range.start).sum()
}

#[test]
fn learned_locations_are_those_of_the_offset_index() {
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        for compression in [Compression::UNCOMPRESSED, Compression::SNAPPY] {
            let file = file(version, compression);
            let indexed = metadata(&file, PageIndexPolicy::Required);
            let learning = metadata(&file, PageIndexPolicy::Skip);
            learning.learn_page_locations();
            assert!(learning.offset_index(0, 0).is_none());
            // A clone learns for all.
            let clone = Arc::new(ParquetMetaData::clone(&learning));
            let before = ParquetMetaData::learned_column_chunks();
            let empty = learning.memory_size();
            read_rows(&file, &clone, None);
            assert!(ParquetMetaData::learned_column_chunks() >= before + 8);
            assert!(learning.memory_size() > empty);
            assert!(learning.page_index().is_none());
            for row_group in 0..GROUPS {
                for column in 0..=LIST {
                    let learned = learning.offset_index(row_group, column);
                    // A v1 page does not tell how many lists its items are of.
                    if column == LIST && version == WriterVersion::PARQUET_1_0 {
                        assert!(learned.is_none());
                        continue;
                    }
                    let index = indexed.offset_index(row_group, column).unwrap();
                    assert!(index.page_locations().len() > 10);
                    assert_eq!(learned.unwrap().page_locations(), index.page_locations());
                }
            }
        }
    }
}

#[test]
fn rows_are_read_from_learned_pages_as_from_indexed_ones() {
    let selectors = [
        RowSelector::skip(1_234),
        RowSelector::select(70),
        RowSelector::skip(2_000),
        RowSelector::select(1),
        RowSelector::skip(3_000),
        RowSelector::select(1_000),
    ];
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let file = file(version, Compression::SNAPPY);
        let indexed = metadata(&file, PageIndexPolicy::Required);
        let plain = metadata(&file, PageIndexPolicy::Skip);
        let learning = metadata(&file, PageIndexPolicy::Skip);
        learning.learn_page_locations();

        let (rows, whole) = read_rows(&file, &plain, Some(&selectors));
        assert_eq!(rows.num_rows(), 1_071);
        let (indexed_rows, indexed_ranges) = read_rows(&file, &indexed, Some(&selectors));
        assert_eq!(indexed_rows, rows);
        // The first read fetches the chunks whole and learns their pages.
        let (first_rows, first) = read_rows(&file, &learning, Some(&selectors));
        assert_eq!((&first_rows, &first), (&rows, &whole));
        let (second_rows, second) = read_rows(&file, &learning, Some(&selectors));
        assert_eq!(second_rows, rows);
        assert!(length(&second) < length(&whole));
        if version == WriterVersion::PARQUET_2_0 {
            assert_eq!(second, indexed_ranges);
        }
        // Metadata that does not learn reads as before.
        assert!(plain.offset_index(0, 0).is_none());
        assert_eq!(read_rows(&file, &plain, Some(&selectors)).1, whole);
    }
}
