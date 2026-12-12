//! Writes Parquet and Arrow IPC files when `DSML_INTEROP_DIR` is set, so CI can read them back
//! with pyarrow (see `.github/workflows/ci.yml`, job `interop`). Without the variable this test
//! does nothing.

use dsml_data::{write_arrow_ipc, write_parquet, ArrowFormat, Column, DataFrame, ParquetCodec};

#[test]
fn export_for_external_readers() {
    let Ok(dir) = std::env::var("DSML_INTEROP_DIR") else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    let n = 1000;
    let x: Vec<f64> = (0..n)
        .map(|i| if i % 7 == 3 { f64::NAN } else { i as f64 * 0.5 })
        .collect();
    let c: Vec<Option<String>> = (0..n)
        .map(|i| {
            if i % 11 == 5 {
                None
            } else {
                Some(["red", "green", "blue"][i % 3].to_string())
            }
        })
        .collect();
    let df = DataFrame::from_columns(vec![
        ("x".into(), Column::Numeric(x)),
        ("colour".into(), Column::Categorical(c)),
    ])
    .unwrap();
    for (codec, name) in [
        (ParquetCodec::Uncompressed, "plain"),
        (ParquetCodec::Snappy, "snappy"),
        (ParquetCodec::Gzip, "gzip"),
    ] {
        std::fs::write(
            dir.join(format!("dsml_{name}.parquet")),
            write_parquet(&df, codec).unwrap(),
        )
        .unwrap();
    }
    std::fs::write(
        dir.join("dsml.arrow"),
        write_arrow_ipc(&df, ArrowFormat::File).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("dsml.arrows"),
        write_arrow_ipc(&df, ArrowFormat::Stream).unwrap(),
    )
    .unwrap();
}

/// Reads files written by pyarrow (`scripts/interop.py write-reference`) when
/// `DSML_INTEROP_REF_DIR` is set.
#[test]
fn import_reference_files() {
    let Ok(dir) = std::env::var("DSML_INTEROP_REF_DIR") else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    let n = 1000;
    let check = |df: &DataFrame, what: &str| {
        assert_eq!(df.nrows(), n, "{what}");
        let num = |name: &str| df.column(name).unwrap().as_numeric().unwrap().to_vec();
        let (x, k, i32c, flag, f) = (num("x"), num("k"), num("i32"), num("flag"), num("f"));
        let colour = df
            .column("colour")
            .unwrap()
            .as_categorical()
            .unwrap()
            .to_vec();
        for i in 0..n {
            if i % 7 == 3 {
                assert!(x[i].is_nan(), "{what} x[{i}]");
            } else {
                assert_eq!(x[i], i as f64 * 0.5, "{what} x[{i}]");
            }
            assert_eq!(k[i], i as f64);
            assert_eq!(i32c[i], i as f64 - 500.0);
            assert_eq!(flag[i], if i % 2 == 0 { 1.0 } else { 0.0 });
            assert_eq!(f[i], i as f64 * 0.25);
            let want = if i % 11 == 5 {
                None
            } else {
                Some(["red", "green", "blue"][i % 3].to_string())
            };
            assert_eq!(colour[i], want, "{what} colour[{i}]");
        }
    };
    for name in [
        "ref_snappy_dict",
        "ref_v2_gzip",
        "ref_plain",
        "ref_multi_rg",
    ] {
        let df = dsml_data::read_parquet_file(dir.join(format!("{name}.parquet")))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        check(&df, name);
    }
    for name in ["ref.arrow", "ref.arrows"] {
        let df =
            dsml_data::read_arrow_file(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        check(&df, name);
    }
}
