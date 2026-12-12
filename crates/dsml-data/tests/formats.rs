//! Read files written by reference implementations (pyarrow, h5py). Generate them with
//! `python scripts/formats.py <dir>` and run with `DSML_FORMAT_DIR=<dir>`; without the
//! variable these tests do nothing.

use dsml_core::Json;
use dsml_data::{read_parquet, Column, DataFrame};
use std::path::PathBuf;

fn dir() -> Option<PathBuf> {
    match std::env::var("DSML_FORMAT_DIR") {
        Ok(d) => Some(PathBuf::from(d)),
        Err(_) => {
            eprintln!("DSML_FORMAT_DIR not set; skipping");
            None
        }
    }
}

fn expected(d: &std::path::Path, name: &str) -> Json {
    Json::parse(&std::fs::read_to_string(d.join(name)).unwrap()).unwrap()
}

/// Compare a column with a JSON array (numbers, strings, booleans or nulls).
fn check(df: &DataFrame, name: &str, want: &Json, what: &str) {
    let col = df
        .column(name)
        .unwrap_or_else(|_| panic!("{what}: missing column {name}; have {:?}", df.names()));
    let want = want.as_array().unwrap();
    assert_eq!(col.len(), want.len(), "{what}: {name} length");
    match col {
        Column::Numeric(v) => {
            for (i, (g, w)) in v.iter().zip(want).enumerate() {
                let w = match w {
                    Json::Null => f64::NAN,
                    Json::Bool(b) => f64::from(u8::from(*b)),
                    _ => w.as_f64().unwrap(),
                };
                assert!(
                    (g.is_nan() && w.is_nan()) || (g - w).abs() <= 1e-6 * (1.0 + w.abs()),
                    "{what}: {name}[{i}] = {g}, want {w}"
                );
            }
        }
        Column::Categorical(v) => {
            for (i, (g, w)) in v.iter().zip(want).enumerate() {
                assert_eq!(g.as_deref(), w.as_str(), "{what}: {name}[{i}]");
            }
        }
    }
}

const FLAT: [&str; 6] = ["i32", "i64", "f64", "f32", "s", "b"];

#[test]
fn parquet_codecs_page_versions_and_encodings() {
    let Some(d) = dir() else { return };
    let exp = expected(&d, "flat.json");
    let mut files: Vec<String> = vec![];
    for codec in ["none", "snappy", "gzip", "zstd", "lz4", "brotli"] {
        for v in [1, 2] {
            files.push(format!("flat_{codec}_v{v}.parquet"));
        }
    }
    files.push("delta.parquet".into());
    for f in &files {
        let df =
            read_parquet(&std::fs::read(d.join(f)).unwrap()).unwrap_or_else(|e| panic!("{f}: {e}"));
        for c in FLAT {
            check(&df, c, exp.get(c).unwrap(), f);
        }
    }
    let df = read_parquet(&std::fs::read(d.join("dlba.parquet")).unwrap()).unwrap();
    check(&df, "s", exp.get("s").unwrap(), "dlba");
}

#[test]
fn parquet_int96_and_nested() {
    let Some(d) = dir() else { return };
    let df = read_parquet(&std::fs::read(d.join("int96.parquet")).unwrap()).unwrap();
    check(&df, "t", &expected(&d, "int96.json"), "int96");
    let df = read_parquet(&std::fs::read(d.join("nested.parquet")).unwrap()).unwrap();
    let exp = expected(&d, "nested_expected.json");
    assert_eq!(df.names(), ["id", "pt.x", "pt.y", "tags", "vals"]);
    for c in df.names() {
        check(&df, c, exp.get(c).unwrap(), "nested");
    }
}

#[test]
fn orc_every_codec() {
    let Some(d) = dir() else { return };
    let exp = expected(&d, "flat.json");
    for codec in ["uncompressed", "zlib", "snappy", "lz4", "zstd"] {
        let f = format!("flat_{codec}.orc");
        let df = dsml_data::read_orc(&std::fs::read(d.join(&f)).unwrap())
            .unwrap_or_else(|e| panic!("{f}: {e}"));
        for c in FLAT {
            check(&df, c, exp.get(c).unwrap(), &f);
        }
    }
}

#[test]
fn orc_rich_types_and_integer_encodings() {
    let Some(d) = dir() else { return };
    let exp = expected(&d, "rich.json");
    let df = dsml_data::read_orc(&std::fs::read(d.join("rich.orc")).unwrap()).unwrap();
    for name in exp.as_object().unwrap().keys() {
        check(&df, name, exp.get(name).unwrap(), "rich.orc");
    }
}

#[test]
fn hdf5_every_dataset_matches_h5py() {
    let Some(d) = dir() else { return };
    for stem in [
        "data_earliest",
        "data_latest",
        "more_earliest",
        "more_latest",
    ] {
        let f = dsml_data::Hdf5File::open(d.join(format!("{stem}.h5"))).unwrap();
        let exp = expected(&d, &format!("{stem}.json"));
        let mut listed = f.datasets().unwrap();
        listed.sort();
        let mut want: Vec<String> = exp.as_object().unwrap().keys().cloned().collect();
        want.sort();
        assert_eq!(listed, want, "{stem}: dataset list");
        for (path, e) in exp.as_object().unwrap() {
            let ds = f
                .read(path)
                .unwrap_or_else(|err| panic!("{stem}{path}: {err}"));
            let shape: Vec<usize> = e
                .get("shape")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as usize)
                .collect();
            assert_eq!(ds.shape, shape, "{stem}{path}: shape");
            let want = e.req_vec_f64("data").unwrap();
            assert_eq!(ds.data, want, "{stem}{path}: values");
        }
    }
}

#[test]
fn arrow_compressed_and_nested() {
    let Some(d) = dir() else { return };
    let exp = expected(&d, "flat.json");
    for f in ["flat_lz4.arrow", "flat_zstd.arrow"] {
        let df = dsml_data::read_arrow_ipc(&std::fs::read(d.join(f)).unwrap())
            .unwrap_or_else(|e| panic!("{f}: {e}"));
        for c in FLAT {
            check(&df, c, exp.get(c).unwrap(), f);
        }
    }
    let exp = expected(&d, "nested_expected.json");
    for f in ["nested.arrow", "nested_zstd.arrows"] {
        let df = dsml_data::read_arrow_ipc(&std::fs::read(d.join(f)).unwrap())
            .unwrap_or_else(|e| panic!("{f}: {e}"));
        assert_eq!(df.names(), ["id", "pt.x", "pt.y", "tags", "vals"]);
        for c in df.names() {
            check(&df, c, exp.get(c).unwrap(), f);
        }
    }
}
