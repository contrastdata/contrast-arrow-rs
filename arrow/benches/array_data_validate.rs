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

#[macro_use]
extern crate criterion;
use criterion::Criterion;

use arrow::{array::*, buffer::Buffer, datatypes::DataType};

fn create_binary_array_data(length: i32) -> ArrayData {
    let value_buffer = Buffer::from_iter(0_i32..length);
    let offsets_buffer = Buffer::from_iter(0_i32..length + 1);
    ArrayData::try_new(
        DataType::Binary,
        length as usize,
        None,
        0,
        vec![offsets_buffer, value_buffer],
        vec![],
    )
    .unwrap()
}

fn validate_utf8_array(arr: &ArrayData) {
    arr.validate_values().unwrap();
}

fn validate_benchmark(c: &mut Criterion) {
    //Binary Array
    c.bench_function("validate_binary_array_data 20000", |b| {
        b.iter(|| create_binary_array_data(20000))
    });

    //Utf8 Array
    let str_arr = StringArray::from(vec!["test"; 20000]).to_data();
    c.bench_function("validate_utf8_array_data 20000", |b| {
        b.iter(|| validate_utf8_array(&str_arr))
    });

    // Strings long enough to span SIMD blocks, in ASCII and in two bytes per letter
    for (name, string) in [
        (
            "ascii",
            "https://example.com/catalogue/item?id=1234567&from=search",
        ),
        ("cyrillic", "купить билеты на поезд москва санкт-петербург"),
    ] {
        let str_arr = StringArray::from(vec![string; 20000]).to_data();
        c.bench_function(&format!("validate_utf8_array_data {name} 20000"), |b| {
            b.iter(|| validate_utf8_array(&str_arr))
        });
        // As few strings as a dictionary of a small batch has
        let str_arr = StringArray::from(vec![string; 8]).to_data();
        c.bench_function(&format!("validate_utf8_array_data {name} 8"), |b| {
            b.iter(|| validate_utf8_array(&str_arr))
        });
        // Views of strings that follow each other in one buffer, or of one string of a large one
        let str_arr = StringArray::from(vec![string; 20000]);
        let views = StringViewArray::from(&str_arr);
        for (kind, views) in [("all", views.slice(0, 20000)), ("one", views.slice(0, 1))] {
            let data = views.to_data();
            c.bench_function(
                &format!("validate_utf8_view_array_data {name} {kind}"),
                |b| b.iter(|| validate_utf8_array(&data)),
            );
        }
    }
    let data = StringViewArray::from(vec!["test"; 20000]).to_data();
    c.bench_function("validate_utf8_view_array_data inline", |b| {
        b.iter(|| validate_utf8_array(&data))
    });

    let byte_array = BinaryArray::from_iter_values(std::iter::repeat_n(b"test", 20000));
    c.bench_function("byte_array_to_string_array 20000", |b| {
        b.iter(|| StringArray::from(BinaryArray::from(byte_array.to_data())))
    });
}

criterion_group!(benches, validate_benchmark);
criterion_main!(benches);
