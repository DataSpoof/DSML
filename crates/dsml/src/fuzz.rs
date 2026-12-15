//! Fuzzing entry points shared by the stable smoke test (`tests/fuzz_smoke.rs`) and the
//! coverage-guided `cargo fuzz` targets in `fuzz/`.
//!
//! Every target feeds arbitrary bytes to one parser of untrusted input. A target may
//! return an error for malformed data, but it must never panic, hang or allocate without
//! bound; the decompressors are given an explicit output limit.

use std::collections::BTreeMap;

/// Output limit handed to the decompressors (16 MiB).
const LIMIT: usize = 16 << 20;

/// Names of all fuzz targets, in a stable order.
pub const TARGETS: &[&str] = &[
    "inflate",
    "zlib",
    "gzip",
    "snappy",
    "lz4_block",
    "lz4_frame",
    "zstd",
    "brotli",
    "json",
    "csv",
    "jsonl",
    "parquet",
    "arrow",
    "orc",
    "npy",
    "safetensors",
    "gguf",
    "torch",
    "onnx",
    "dsmf",
    "hf_tokenizer",
    "png",
    "jpeg",
    "wav",
    "flac",
    "mp3",
    "vorbis",
];

/// Runs one target on `data`. Errors are expected for malformed input and ignored;
/// panics are bugs. Returns `false` for an unknown target name.
pub fn run(target: &str, data: &[u8]) -> bool {
    use dsml_core::compress as c;
    let text = || String::from_utf8_lossy(data);
    match target {
        "inflate" => drop(c::inflate_raw(data, LIMIT)),
        "zlib" => drop(c::zlib_decompress(data, LIMIT)),
        "gzip" => drop(c::gzip_decompress(data, LIMIT)),
        "snappy" => drop(c::snappy_decompress(data, LIMIT)),
        "lz4_block" => drop(c::lz4::lz4_block_decompress(data, LIMIT)),
        "lz4_frame" => drop(c::lz4::lz4_frame_decompress(data, LIMIT)),
        "zstd" => drop(c::zstd_decompress(data, LIMIT)),
        "brotli" => drop(c::brotli_decompress(data, LIMIT)),
        "json" => drop(dsml_core::json::Json::parse(&text())),
        "csv" => drop(dsml_data::read_csv_str(
            &text(),
            &dsml_data::CsvOptions::default(),
        )),
        "jsonl" => drop(dsml_data::jsonl::read_jsonl(data, 10_000)),
        "parquet" => drop(dsml_data::parquet::read_parquet(data)),
        "arrow" => drop(dsml_data::arrow_ipc::read_arrow_ipc(data)),
        "orc" => drop(dsml_data::read_orc(data)),
        "npy" => drop(dsml_serialization::npy::from_npy(data)),
        "safetensors" => drop(dsml_serialization::safetensors::load(data)),
        "gguf" => drop(dsml_serialization::gguf::read_gguf(data)),
        "torch" => drop(dsml_serialization::torch::load_torch(data)),
        "onnx" => drop(dsml_serialization::onnx_runtime::OnnxModel::from_bytes(
            data,
        )),
        "dsmf" => drop(dsml_serialization::ModelArtifact::from_bytes(data)),
        "hf_tokenizer" => drop(dsml_nlp::hf_tokenizer::HfTokenizer::from_json(&text())),
        "png" => drop(dsml_vision::decode_png(data)),
        "jpeg" => drop(dsml_vision::decode_jpeg(data)),
        "wav" => drop(dsml_audio::wav::read_wav(data)),
        "flac" => drop(dsml_audio::flac::read_flac(data)),
        "mp3" => drop(dsml_audio::mp3::read_mp3(data)),
        "vorbis" => drop(dsml_audio::vorbis::read_vorbis(data)),
        _ => return false,
    }
    true
}

/// Small valid inputs for a target, used as mutation seeds (and as the initial corpus for
/// `cargo fuzz`). Formats without a DSML writer get hand-made headers.
pub fn seeds(target: &str) -> Vec<Vec<u8>> {
    use dsml_core::compress as c;
    let payload: Vec<u8> = b"DSML fuzz seed: the quick brown fox jumps over the lazy dog. "
        .iter()
        .cycle()
        .take(600)
        .copied()
        .collect();
    let frame = || {
        dsml_data::DataFrame::from_columns(vec![
            (
                "x".to_string(),
                dsml_data::Column::Numeric(vec![1.0, 2.5, f64::NAN, -4.0]),
            ),
            (
                "label".to_string(),
                dsml_data::Column::Categorical(vec![
                    Some("a".into()),
                    None,
                    Some("b".into()),
                    Some("a".into()),
                ]),
            ),
        ])
        .expect("frame")
    };
    let audio = || dsml_audio::wav::Audio {
        sample_rate: 8000,
        channels: 1,
        samples: (0..800).map(|i| (i as f32 * 0.07).sin() * 0.5).collect(),
    };
    let image = || {
        dsml_vision::Image::from_fn(12, 9, 3, |x, y, ch| {
            ((x * 7 + y * 3 + ch) % 11) as f32 / 10.0
        })
    };
    let matrix = || dsml_core::Matrix::from_fn(3, 4, |i, j| (i * 4 + j) as f64 * 0.5);
    let ok = |r: dsml_core::Result<Vec<u8>>| r.into_iter().collect::<Vec<_>>();
    match target {
        "inflate" => vec![c::deflate_raw(&payload)],
        "zlib" => vec![c::zlib_compress(&payload)],
        "gzip" => vec![c::gzip_compress(&payload)],
        "snappy" => vec![c::snappy_compress(&payload)],
        "lz4_block" => vec![c::lz4::lz4_block_compress(&payload)],
        "lz4_frame" => vec![c::lz4::lz4_frame_compress(&payload)],
        "zstd" => vec![c::zstd_compress(&payload)],
        "brotli" => vec![vec![0x0b, 0x02, 0x80, b'h', b'i', 0x03]],
        "json" => vec![br#"{"a":[1,2.5e3,-0.1,true,null],"b":{"c":"\u00e9\n"}}"#.to_vec()],
        "csv" => vec![b"x,label\n1,a\n2.5,\n,b\n-4,a\n".to_vec()],
        "jsonl" => vec![b"{\"x\":1,\"label\":\"a\"}\n{\"x\":2.5,\"label\":null}\n".to_vec()],
        "parquet" => [
            dsml_data::parquet::ParquetCodec::Uncompressed,
            dsml_data::parquet::ParquetCodec::Snappy,
            dsml_data::parquet::ParquetCodec::Gzip,
        ]
        .into_iter()
        .flat_map(|codec| ok(dsml_data::parquet::write_parquet(&frame(), codec)))
        .collect(),
        "arrow" => [
            dsml_data::arrow_ipc::ArrowFormat::File,
            dsml_data::arrow_ipc::ArrowFormat::Stream,
        ]
        .into_iter()
        .flat_map(|f| ok(dsml_data::arrow_ipc::write_arrow_ipc(&frame(), f)))
        .collect(),
        "orc" => vec![b"ORC\x00\x00\x00\x00\x00\x08\x00\x00\x03ORC".to_vec()],
        "npy" => vec![dsml_serialization::npy::to_npy(&matrix())],
        "safetensors" => {
            let mut t = BTreeMap::new();
            t.insert("w".to_string(), (vec![2, 3], vec![1.0f32, -2.0, 3.5, 0.0, 1e-3, 7.0]));
            let mut meta = BTreeMap::new();
            meta.insert("format".to_string(), "pt".to_string());
            vec![dsml_serialization::safetensors::save(&t, &meta)]
        }
        "gguf" => {
            use dsml_serialization::gguf::{write_gguf, GgmlType, GgufValue};
            let mut meta = BTreeMap::new();
            meta.insert("general.name".to_string(), GgufValue::Str("seed".into()));
            let mut t = BTreeMap::new();
            let w: Vec<f32> = (0..64).map(|i| (i as f32 * 0.3).sin()).collect();
            t.insert("f32".to_string(), (vec![2, 32], w.clone(), GgmlType::F32));
            t.insert("q8".to_string(), (vec![2, 32], w.clone(), GgmlType::Q8_0));
            t.insert("q4".to_string(), (vec![2, 32], w, GgmlType::Q4_0));
            ok(write_gguf(&meta, &t))
        }
        // a zip whose data.pkl is a protocol-2 pickle of an empty dict
        "torch" => vec![b"PK\x03\x04\x14\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x00\x04\x00\x00\x00\x10\x00\x00\x00archive/data.pkl\x80\x02}.".to_vec()],
        "onnx" => {
            let mut est = dsml_learn::linear::LinearRegression::default();
            let x = dsml_core::Matrix::from_fn(6, 2, |i, j| (i + j) as f64);
            let y: Vec<f64> = (0..6).map(|i| i as f64).collect();
            let fitted = dsml_core::Estimator::fit(&mut est, &x, &y).is_ok();
            if fitted {
                ok(crate::onnx::export_onnx(&est))
            } else {
                vec![]
            }
        }
        "dsmf" => {
            let mut a = dsml_serialization::ModelArtifact::new("Seed", 1);
            a.put_vec("coef", &[1.5, -2.0]);
            a.put_matrix("w", &matrix());
            vec![a.to_bytes()]
        }
        "hf_tokenizer" => vec![br#"{"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#.to_vec()],
        "png" => [8u8, 16]
            .into_iter()
            .flat_map(|d| ok(dsml_vision::encode_png(&image(), d)))
            .collect(),
        "jpeg" => ok(dsml_vision::encode_jpeg(&image(), 80)),
        "wav" => vec![dsml_audio::wav::write_wav_pcm16(&audio())],
        "flac" => ok(dsml_audio::flac::write_flac(&audio(), 16)),
        "mp3" => vec![vec![0xff, 0xfb, 0x90, 0x64, 0, 0, 0, 0]],
        "vorbis" => vec![b"OggS\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x1e\x01vorbis".to_vec()],
        _ => vec![],
    }
}
