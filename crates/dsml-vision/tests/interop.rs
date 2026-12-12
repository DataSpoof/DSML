//! Writes DSML-encoded PNG/JPEG files when `DSML_INTEROP_DIR` is set, so an external reference
//! decoder (CI uses Pillow) can check them. Without the variable this test does nothing.

use dsml_vision::{encode_jpeg, encode_png, Image};

#[test]
fn export_for_external_decoders() {
    let Ok(dir) = std::env::var("DSML_INTEROP_DIR") else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    let img = Image::from_fn(33, 17, 4, |x, y, c| {
        ((x * 7 + y * 13 + c * 60) % 256) as f32 / 255.0
    });
    std::fs::write(dir.join("dsml_rgba8.png"), encode_png(&img, 8).unwrap()).unwrap();
    std::fs::write(dir.join("dsml_rgba16.png"), encode_png(&img, 16).unwrap()).unwrap();
    let smooth = Image::from_fn(33, 17, 3, |x, y, c| {
        0.5 + 0.4 * ((x as f32 * 0.2 + c as f32).sin() * (y as f32 * 0.1).cos())
    });
    std::fs::write(dir.join("dsml_q90.jpg"), encode_jpeg(&smooth, 90).unwrap()).unwrap();
    let raw: Vec<f32> = smooth
        .data
        .iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round())
        .collect();
    std::fs::write(
        dir.join("dsml_q90.expected"),
        raw.iter().map(|&v| v as u8).collect::<Vec<u8>>(),
    )
    .unwrap();
}

/// Reads files written by Pillow (`scripts/interop.py write-reference`) when
/// `DSML_INTEROP_REF_DIR` is set.
#[test]
fn import_reference_files() {
    let Ok(dir) = std::env::var("DSML_INTEROP_REF_DIR") else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    let read = |n: &str| std::fs::read(dir.join(n)).unwrap();
    let (w, h) = (19, 11);
    let rgba = dsml_vision::decode_png(&read("ref_rgba.png")).unwrap();
    assert_eq!((rgba.width, rgba.height, rgba.channels), (w, h, 4));
    for y in 0..h {
        for x in 0..w {
            for c in 0..4 {
                assert_eq!(
                    (rgba.get(x, y, c) * 255.0).round() as usize,
                    (x * 7 + y * 13 + c * 60) % 256
                );
            }
        }
    }
    let g = dsml_vision::decode_png(&read("ref_gray16.png")).unwrap();
    assert_eq!(g.channels, 1);
    for y in 0..h {
        for x in 0..w {
            assert_eq!(
                (g.get(x, y, 0) * 65535.0).round() as usize,
                (x * 3001 + y * 977) % 65536
            );
        }
    }
    let p = dsml_vision::decode_png(&read("ref_palette.png")).unwrap();
    assert_eq!(p.channels, 4);
    assert_eq!(p.get(3, 0, 3), 0.0); // index 3 is transparent
    assert_eq!(
        (p.get(0, 0, 0), p.get(1, 0, 1), p.get(2, 0, 2)),
        (1.0, 1.0, 1.0)
    );
    // Progressive JPEG: 4:2:0 decodes; 4:4:4 matches Pillow's pixels to within rounding.
    let p = dsml_vision::decode_jpeg(&read("ref_progressive.jpg")).unwrap();
    assert_eq!(p.channels, 3);
    let p = dsml_vision::decode_jpeg(&read("ref_progressive444.jpg")).unwrap();
    let want = read("ref_progressive444.jpg.rgb");
    assert_eq!(want.len(), p.width * p.height * 3);
    let mut max = 0f32;
    for y in 0..p.height {
        for x in 0..p.width {
            for c in 0..3 {
                let w = want[(y * p.width + x) * 3 + c] as f32;
                max = max.max((p.get(x, y, c) * 255.0 - w).abs());
            }
        }
    }
    assert!(max <= 3.0, "progressive JPEG differs from Pillow by {max}");
}
