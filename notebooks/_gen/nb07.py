from nblib import md, py, rs, main

# Synthetic detection scenes: dark noisy RGB images with 1-2 squares, red = class 0, blue = class 1.
SCENE = r'''
use dsml::core::Rng;
use dsml::vision::Image;
use dsml::vision::detect::BBox;

fn scene(rng: &mut Rng) -> (Image, Vec<BBox>) {
    let mut im = Image::from_fn(32, 32, 3, |_, _, _| 0.1 + 0.05 * rng.normal() as f32);
    let mut boxes: Vec<BBox> = vec![];
    let n = 1 + rng.gen_range(2);
    let mut tries = 0;
    while boxes.len() < n && tries < 50 {
        tries += 1;
        let sz = 6 + rng.gen_range(6);
        let (x, y) = (rng.gen_range(32 - sz), rng.gen_range(32 - sz));
        let b = BBox { x1: x as f32, y1: y as f32, x2: (x + sz) as f32, y2: (y + sz) as f32, score: 1.0, class: rng.gen_range(2) };
        if boxes.iter().any(|o| dsml::vision::detect::iou(o, &b) > 0.0) { continue; }
        for yy in y..y + sz { for xx in x..x + sz { im.set(xx, yy, if b.class == 0 { 0 } else { 2 }, 0.9); } }
        boxes.push(b);
    }
    (im, boxes)
}
'''

cells = [
    md("""## 1. Images, filters and features
`Image` stores `f32` pixels (height × width × channels). Filters, edges, thresholds, corners and
HOG features are plain functions."""),
    rs(r'''
use dsml::vision::{Image, filter, features, detect};

// a test picture: two bright shapes on a gradient
let img = Image::from_fn(64, 64, 1, |x, y, _| {
    let disk = ((x as f32 - 20.0).powi(2) + (y as f32 - 22.0).powi(2)).sqrt() < 10.0;
    let rect = (38..56).contains(&x) && (30..52).contains(&y);
    if disk || rect { 0.9 } else { 0.1 + 0.002 * x as f32 }
});
let blurred = filter::gaussian_blur(&img, 1.5);
let (_, _, edges) = filter::sobel(&blurred);
let t = filter::otsu_threshold(&blurred);
let bin = filter::threshold(&blurred, t);
let (labels, count) = detect::connected_components(&bin);
let boxes = detect::component_boxes(&labels, 64, count);
let corners = features::harris_corners(&img, 0.05, 1.0, 0.1);
let hog = features::hog(&img, 8, 9);
println!("Otsu threshold {t:.3}; {count} objects; boxes {:?}", boxes.iter().map(|b| (b.x1, b.y1, b.x2, b.y2)).collect::<Vec<_>>());
println!("{} Harris corners, HOG descriptor of length {}", corners.len(), hog.len());
nb::emit("img", &img.data);
nb::emit("edges", &edges.data);
nb::emit("bin", &bin.data);
nb::emit("corners", &corners.iter().map(|c| (c.0, c.1)).collect::<Vec<_>>());
'''),
    py(r'''
fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
ax[0].imshow(np.array(rs["img"]).reshape(64, 64), cmap="gray"); ax[0].set_title("input + Harris corners")
c = np.array(rs["corners"]); ax[0].scatter(c[:, 0], c[:, 1], s=12, c="r")
ax[1].imshow(np.array(rs["edges"]).reshape(64, 64), cmap="magma"); ax[1].set_title("Sobel edges")
ax[2].imshow(np.array(rs["bin"]).reshape(64, 64), cmap="gray"); ax[2].set_title("Otsu threshold")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()
'''),
    md("""## 2. Image codecs and augmentation
PNG and baseline JPEG encoders and decoders are pure Rust (decoders limit the pixel count, so a
malicious header cannot allocate unbounded memory)."""),
    rs(r'''
use dsml::core::Rng;
use dsml::vision::{Image, png, jpeg, augment::Augment};

let img = Image::from_fn(48, 48, 3, |x, y, c| match c { 0 => x as f32 / 47.0, 1 => y as f32 / 47.0, _ => 0.5 });
let p = png::encode_png(&img, 8)?;
let back = png::decode_png(&p)?;
let max_err = img.data.iter().zip(&back.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
println!("PNG: {} bytes, max error after round trip {max_err:.4} (8-bit quantisation)", p.len());
for q in [95u8, 75, 30] {
    let j = jpeg::encode_jpeg(&img, q)?;
    let d = jpeg::decode_jpeg(&j)?;
    let mse = img.data.iter().zip(&d.data).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / img.data.len() as f32;
    println!("JPEG quality {q:>2}: {:>5} bytes, PSNR {:.1} dB", j.len(), -10.0 * mse.log10());
}
std::fs::create_dir_all(".nbdata")?;
std::fs::write(".nbdata/gradient.png", &p)?;
let aug = Augment::default();
let mut rng = Rng::new(0);
let samples: Vec<Vec<f32>> = (0..4).map(|_| aug.apply(&img, &mut rng).data).collect();
nb::emit("aug", &samples);
'''),
    py(r'''
try:
    from PIL import Image as PILImage
    print("Pillow reads the DSML PNG:", PILImage.open(".nbdata/gradient.png").size)
except ImportError:
    pass
fig, ax = plt.subplots(1, 4, figsize=(9, 2.4))
for a, s in zip(ax, rs["aug"]):
    a.imshow(np.clip(np.array(s).reshape(48, 48, 3), 0, 1)); a.axis("off")
plt.suptitle("random augmentations"); plt.show()
'''),
    md("""## 3. Image classification with a CNN
`CnnClassifier` is a small convolutional network with a train/predict API."""),
    rs(r'''
use dsml::core::Rng;
use dsml::vision::{Image, cnn::CnnClassifier};

// three classes: a horizontal bar, a vertical bar, or a square
let mut rng = Rng::new(0);
let mut make = |n: usize| {
    let mut imgs = vec![]; let mut ys = vec![];
    for i in 0..n {
        let k = i % 3; let o = 2 + rng.gen_range(8);
        let mut noise = Rng::new(i as u64 * 7 + 1);
        imgs.push(Image::from_fn(16, 16, 1, |x, y, _| {
            let on = match k { 0 => (o..o + 3).contains(&y), 1 => (o..o + 3).contains(&x), _ => (o..o + 6).contains(&x) && (o..o + 6).contains(&y) };
            (if on { 0.8 } else { 0.1 }) + 0.1 * noise.normal() as f32
        }));
        ys.push(k);
    }
    (imgs, ys)
};
let (xtr, ytr) = make(300);
let (xte, yte) = make(90);
let mut cnn = CnnClassifier::new(1, 16, 3, 8, 0);
let losses = cnn.fit(&xtr, &ytr, 15, 32, 3e-3, 0)?;
let pred = cnn.predict(&xte)?;
let acc = pred.iter().zip(&yte).filter(|(a, b)| a == b).count() as f32 / yte.len() as f32;
println!("loss {:.3} -> {:.3}; test accuracy {acc:.3}", losses[0], losses.last().unwrap());
'''),
    md("""## 4. Object detection: a YOLO-style grid detector and a DETR-style set predictor
Both are trained from scratch on synthetic scenes (red squares = class 0, blue = class 1).
The grid detector needs non-maximum suppression; DETR matches predictions to objects with the
Hungarian algorithm during training and needs no NMS. DETR-style set prediction learns more slowly than the grid detector, so
with the same short CPU training budget it reaches a lower mAP here."""),
    rs(SCENE + r'''
use dsml::vision::yolo::{GridDetector, DetectorTrainConfig, mean_average_precision};

let mut rng = Rng::new(4);
let (imgs, boxes): (Vec<Image>, Vec<Vec<BBox>>) = (0..200).map(|_| scene(&mut rng)).unzip();
let mut det = GridDetector::new(3, 32, 2, 8, 0)?;
let t = std::time::Instant::now();
let h = det.fit(&imgs[..170], &boxes[..170], &DetectorTrainConfig { epochs: 30, ..Default::default() })?;
let preds = det.predict(&imgs[170..], 0.5, 0.5)?;
println!("grid detector: trained in {:.1}s, loss {:.3} -> {:.3}", t.elapsed().as_secs_f32(), h[0], h.last().unwrap());
println!("mAP@0.5 on 30 held-out images: {:.3}", mean_average_precision(&preds, &boxes[170..], 2, 0.5));
let show = |b: &Vec<BBox>| b.iter().map(|b| vec![b.x1, b.y1, b.x2, b.y2, b.class as f32, b.score]).collect::<Vec<_>>();
nb::emit("imgs", &imgs[170..176].iter().map(|i| i.data.clone()).collect::<Vec<_>>());
nb::emit("pred", &preds[..6].iter().map(show).collect::<Vec<_>>());
'''),
    py(r'''
import matplotlib.patches as patches
fig, ax = plt.subplots(1, 6, figsize=(12, 2.4))
for a, im, bs in zip(ax, rs["imgs"], rs["pred"]):
    a.imshow(np.clip(np.array(im).reshape(32, 32, 3), 0, 1)); a.axis("off")
    for x1, y1, x2, y2, c, s in bs:
        a.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="yellow" if c == 0 else "lime", lw=1.5))
plt.suptitle("grid detector predictions (yellow = class 0, green = class 1)"); plt.show()
'''),
    rs(SCENE + r'''
use dsml::vision::detr::{Detr, DetrConfig};
use dsml::vision::yolo::mean_average_precision;

let mut rng = Rng::new(4);
let (imgs, boxes): (Vec<Image>, Vec<Vec<BBox>>) = (0..200).map(|_| scene(&mut rng)).unzip();
let mut detr = Detr::new(3, 32, 2, 6, 32, 4, 0)?;
let t = std::time::Instant::now();
let h = detr.fit(&imgs[..170], &boxes[..170], &DetrConfig::default())?;
let preds = detr.predict(&imgs[170..], 0.5)?;
println!("DETR: trained in {:.1}s, loss {:.3} -> {:.3}", t.elapsed().as_secs_f32(), h[0], h.last().unwrap());
println!("mAP@0.5 without NMS: {:.3}", mean_average_precision(&preds, &boxes[170..], 2, 0.5));
let cost = vec![4.0, 1.0, 3.0, 2.0, 0.0, 5.0, 3.0, 2.0, 2.0];
println!("Hungarian assignment of a 3x3 cost matrix: {:?}", dsml::vision::detr::linear_sum_assignment(&cost, 3, 3)?);
'''),
    md("""## 5. Segmentation: semantic (U-Net) and instance
The instance segmenter predicts a class per pixel plus a centre heat-map and offsets, so it can
separate touching objects of the same class."""),
    rs(r'''
use dsml::core::Rng;
use dsml::vision::{Image, unet::{UNet, mean_iou}};

// class 1 = disks, class 2 = squares, 0 = background
let mut rng = Rng::new(0);
let mut make = |n: usize| {
    let mut imgs = vec![]; let mut masks = vec![];
    for _ in 0..n {
        let (cx, cy, r) = (6 + rng.gen_range(12), 6 + rng.gen_range(12), 3 + rng.gen_range(3));
        let (sx, sy) = (rng.gen_range(18), rng.gen_range(18));
        let mut mask = vec![0usize; 24 * 24];
        for y in 0..24 { for x in 0..24 {
            if (sx..sx + 6).contains(&x) && (sy..sy + 6).contains(&y) { mask[y * 24 + x] = 2; }
            if ((x as f32 - cx as f32).powi(2) + (y as f32 - cy as f32).powi(2)).sqrt() < r as f32 { mask[y * 24 + x] = 1; }
        }}
        let mut nz = Rng::new(rng.gen_range(1 << 30) as u64);
        imgs.push(Image::from_fn(24, 24, 1, |x, y, _| [0.1, 0.9, 0.5][mask[y * 24 + x]] + 0.08 * nz.normal() as f32));
        masks.push(mask);
    }
    (imgs, masks)
};
let (xtr, mtr) = make(120);
let (xte, mte) = make(20);
let mut unet = UNet::new(1, 24, 3, 8, 0)?;
let losses = unet.fit(&xtr, &mtr, 15, 16, 5e-3, 0)?;
let pred = unet.predict(&xte)?;
println!("U-Net loss {:.3} -> {:.3}; mean IoU on held-out images {:.3}", losses[0], losses.last().unwrap(), mean_iou(&pred, &mte, 3));
nb::emit("seg_img", &xte[0].data);
nb::emit("seg_true", &mte[0]);
nb::emit("seg_pred", &pred[0]);
'''),
    py(r'''
fig, ax = plt.subplots(1, 3, figsize=(8, 2.8))
for a, k, t in zip(ax, ["seg_img", "seg_true", "seg_pred"], ["image", "true mask", "U-Net prediction"]):
    a.imshow(np.array(rs[k]).reshape(24, 24), cmap="gray" if k == "seg_img" else "viridis"); a.set_title(t); a.axis("off")
plt.show()
'''),
    rs(r'''
use dsml::core::Rng;
use dsml::vision::Image;
use dsml::vision::instance::{InstanceSegmenter, InstanceConfig, InstanceTarget, mask_average_precision};

// 2-3 squares that may touch; brightness encodes the class (0.9 = class 0, 0.5 = class 1)
fn scene(rng: &mut Rng) -> (Image, InstanceTarget) {
    let n = 24;
    let mut ids = vec![0usize; n * n];
    let mut classes = vec![];
    let mut rects: Vec<(usize, usize, usize)> = vec![];
    let want = 2 + rng.gen_range(2);
    let mut tries = 0;
    while classes.len() < want && tries < 100 {
        tries += 1;
        let sz = 6 + rng.gen_range(3);
        let (x, y) = (rng.gen_range(n - sz), rng.gen_range(n - sz));
        if rects.iter().any(|&(ox, oy, os)| x < ox + os && ox < x + sz && y < oy + os && oy < y + sz) { continue; }
        rects.push((x, y, sz));
        classes.push(rng.gen_range(2));
        let id = classes.len();
        for yy in y..y + sz { for xx in x..x + sz { ids[yy * n + xx] = id; } }
    }
    let im = Image::from_fn(n, n, 1, |x, y, _| {
        let v = match ids[y * n + x] { 0 => 0.1, id if classes[id - 1] == 0 => 0.9, _ => 0.5 };
        v + 0.05 * rng.normal() as f32
    });
    (im, InstanceTarget { ids, classes })
}
let mut rng = Rng::new(21);
let (imgs, tg): (Vec<Image>, Vec<InstanceTarget>) = (0..180).map(|_| scene(&mut rng)).unzip();
let (xtr, ttr, xte, tte) = (&imgs[..150], &tg[..150], &imgs[150..], &tg[150..]);
let mut seg = InstanceSegmenter::new(1, 24, 2, 8, 0)?;
let t = std::time::Instant::now();
let losses = seg.fit(xtr, ttr, &InstanceConfig::default())?;
let pred = seg.predict(xte)?;
println!("trained in {:.1}s, loss {:.3} -> {:.3}", t.elapsed().as_secs_f32(), losses[0], losses.last().unwrap());
println!("instances found in the first test image: {} (truth: {})", pred[0].len(), tte[0].classes.len());
println!("mask AP@0.5: {:.3}", mask_average_precision(&pred, tte, 2, 0.5));
let mut lab = vec![0usize; 24 * 24];
for (k, inst) in pred[0].iter().enumerate() { for (i, &m) in inst.mask.iter().enumerate() { if m { lab[i] = k + 1; } } }
nb::emit("inst_img", &xte[0].data);
nb::emit("inst_pred", &lab);
'''),
    py(r'''
fig, ax = plt.subplots(1, 2, figsize=(5.5, 2.8))
ax[0].imshow(np.array(rs["inst_img"]).reshape(24, 24), cmap="gray"); ax[0].set_title("test image")
ax[1].imshow(np.array(rs["inst_pred"]).reshape(24, 24), cmap="tab10", vmin=0, vmax=9); ax[1].set_title("predicted instances")
for a in ax: a.axis("off")
plt.show()
'''),
]

main("07_vision", "Computer vision",
     """`dsml::vision`: images and filters, features, PNG/JPEG codecs, augmentation, CNN classification,
YOLO-style and DETR-style detection, U-Net semantic segmentation and instance segmentation. All
models are trained from scratch on small synthetic images so that the notebook runs on a CPU.""", cells)
