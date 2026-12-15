//! # dsml-data
//!
//! Data engineering layer of DSML: secure, limit-checked readers, a small typed
//! DataFrame, schema validation, the Dataset Doctor, leakage detection,
//! resampling (SMOTE, random over/under-sampling) and synthetic datasets.

pub mod arrow_ipc;
pub mod csv;
pub mod datasets;
pub mod doctor;
pub mod frame;
pub mod hdf5;
pub mod jsonl;
pub mod leakage;
pub mod orc;
pub mod parquet;
pub mod resample;
pub mod schema;
pub mod split;

pub use arrow_ipc::{
    read_arrow_file, read_arrow_ipc, write_arrow_file, write_arrow_ipc, ArrowFormat,
};
pub use csv::{read_csv, read_csv_str, write_csv, CsvChunks, CsvOptions};
pub use frame::{Column, DataFrame};
pub use hdf5::{read_hdf5, Hdf5Dataset, Hdf5File};
pub use orc::{read_orc, read_orc_file};
pub use parquet::{
    read_parquet, read_parquet_file, write_parquet, write_parquet_file, write_parquet_grouped,
    ParquetCodec, ParquetRowGroups,
};
pub use schema::{ColumnRule, Schema};
