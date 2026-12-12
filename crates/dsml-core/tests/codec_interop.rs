//! Decode streams written by the reference implementations (via pyarrow's codecs).
//! Generate them with `python scripts/formats.py <dir>` and set `DSML_FORMAT_DIR=<dir>`.

use dsml_core::compress::{brotli_decompress, lz4_frame_decompress, zstd_decompress};

#[test]
fn reference_codec_streams() {
    let Ok(dir) = std::env::var("DSML_FORMAT_DIR") else {
        eprintln!("DSML_FORMAT_DIR not set; skipping");
        return;
    };
    let dir = std::path::Path::new(&dir);
    let text = std::fs::read(dir.join("text.bin")).unwrap();
    type Dec = fn(&[u8], usize) -> dsml_core::Result<Vec<u8>>;
    let decoders: [(&str, Dec); 3] = [
        ("zstd", zstd_decompress),
        ("lz4", lz4_frame_decompress),
        ("brotli", brotli_decompress),
    ];
    for (ext, dec) in decoders {
        let c = std::fs::read(dir.join(format!("text.{ext}"))).unwrap();
        let got = dec(&c, 1 << 26).unwrap_or_else(|e| panic!("{ext}: {e}"));
        assert!(got == text, "{ext}: decoded text differs");
        let r = std::fs::read(dir.join(format!("rand.{ext}"))).unwrap();
        assert_eq!(dec(&r, 1 << 26).unwrap().len(), 70_000, "{ext} random");
        assert!(dec(&c, text.len() - 1).is_err(), "{ext} limit");
    }
}

/// Many inputs and compression levels from the reference encoders (`fuzz/<i>.raw` and
/// `fuzz/<i>.{brotli,zstd,lz4}`).
#[test]
fn reference_codec_fuzz_corpus() {
    let Ok(dir) = std::env::var("DSML_FORMAT_DIR") else {
        return;
    };
    let dir = std::path::Path::new(&dir).join("fuzz");
    type Dec = fn(&[u8], usize) -> dsml_core::Result<Vec<u8>>;
    let decoders: [(&str, Dec); 3] = [
        ("zstd", zstd_decompress),
        ("lz4", lz4_frame_decompress),
        ("brotli", brotli_decompress),
    ];
    let mut bad = vec![];
    let mut n = 0;
    for i in 0.. {
        let Ok(raw) = std::fs::read(dir.join(format!("{i}.raw"))) else {
            break;
        };
        for (ext, dec) in decoders {
            let c = std::fs::read(dir.join(format!("{i}.{ext}"))).unwrap();
            match dec(&c, 1 << 26) {
                Ok(o) if o == raw => n += 1,
                Ok(_) => bad.push(format!("{i}.{ext}: output differs")),
                Err(e) => bad.push(format!("{i}.{ext}: {e}")),
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    eprintln!("{n} streams decoded");
}
