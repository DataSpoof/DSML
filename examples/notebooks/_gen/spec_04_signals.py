"""Computer vision, audio, reinforcement learning."""
from common import book, fill, md, py, rs

VI, AU, RL = "15_vision", "16_audio", "18_reinforcement_learning"
P = "use dsml::prelude::*;\n"
ROWS = 'let rows = |im: &Image| im.data.chunks(im.width).map(|r| r.to_vec()).collect::<Vec<_>>(); // grey image -> table, for plotting\n'


def photo(name, grey=True, var="img"):
    return 'let %s = decode_png(&std::fs::read("../data/%s.png")?)?%s;\n' % (var, name, ".to_grayscale()" if grey else "")


SHOW = '''
keys = @KEYS@; fig, ax = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.6))
for a, (k, t) in zip(np.atleast_1d(ax), keys): a.imshow(rs[k], cmap="gray"); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.show()'''


def show(**k):
    return py(fill(SHOW, KEYS=repr([(a, b) for a, b in k.items()])))


# ================================ 15 vision ================================
book(VI, "gaussian_blur", "Gaussian blur", "dsml::vision::filter::gaussian_blur", "Replaces every pixel by a weighted average of its surroundings; near pixels count most. It removes noise and fine detail.", "you prepare an image for edge detection or thresholding.", "you must keep sharp edges.", "camera",
     [md("## Remove noise, lose detail"), rs(P + "use dsml::vision::{filter::gaussian_blur, png::decode_png, Image};\nuse dsml::evaluation::generative::psnr;\n\n" + photo("camera") + ROWS + '''let mut rng = Rng::new(0);
let noisy = Image::from_fn(img.width, img.height, 1, |x, y, _| (img.get(x, y, 0) + 0.12 * rng.normal() as f32).clamp(0.0, 1.0));
let f = |im: &Image| im.data.iter().map(|&v| v as f64).collect::<Vec<f64>>();
println!("noisy photo: {:.1} dB (higher = closer to the original)", psnr(&f(&img), &f(&noisy), 1.0));
let mut q = vec![];
for sigma in [0.5, 0.8, 1.2, 2.0, 3.0, 5.0] { let v = psnr(&f(&img), &f(&gaussian_blur(&noisy, sigma)), 1.0); println!("blur {sigma}: {v:.1} dB"); q.push((sigma, v)); }
nb::emit("noisy", &rows(&noisy)); nb::emit("some", &rows(&gaussian_blur(&noisy, 1.2))); nb::emit("much", &rows(&gaussian_blur(&noisy, 5.0))); nb::emit("q", &q);'''),
      show(noisy="noise added by us", some="blur 1.2", much="blur 5: noise gone, detail too"), py('''
s, v = zip(*rs["q"]); plt.figure(figsize=(5, 2.8)); plt.plot(s, v, "o-"); plt.xlabel("blur (sigma)"); plt.ylabel("quality in dB"); plt.title("There is a best amount"); plt.tight_layout(); plt.show()''')],
     ["Double the noise. Does the best blur grow?", "Subtract a blurred copy from the original and add the difference back: this sharpens the photo."], [("sigma", "Width of the blur in pixels.")])
book(VI, "sobel_edges", "Sobel edge detection", "dsml::vision::filter::sobel", "Measures how fast brightness changes horizontally and vertically. Large changes are edges.", "you need outlines or the direction of edges.", "the image is noisy: blur it first.", "camera",
     [md("## Find the outlines"), rs(P + "use dsml::vision::{filter::{gaussian_blur, otsu_threshold, sobel, threshold}, png::decode_png, Image};\n\n" + photo("camera") + ROWS + '''let (gx, gy, mag) = sobel(&gaussian_blur(&img, 1.0));
let top = mag.data.iter().cloned().fold(0.0, f32::max);
let scaled = Image::from_fn(mag.width, mag.height, 1, |x, y, _| mag.get(x, y, 0) / top);
let edges = threshold(&scaled, otsu_threshold(&scaled));
println!("{:.1}% of the pixels lie on an edge", 100.0 * edges.data.iter().sum::<f32>() / edges.data.len() as f32);
nb::emit("gx", &rows(&gx)); nb::emit("gy", &rows(&gy)); nb::emit("mag", &rows(&mag)); nb::emit("edges", &rows(&edges));'''), show(gx="left-right change", gy="up-down change", mag="strength", edges="edges")],
     ["Remove the blur. How many edge pixels are noise?", "Compute the edge direction with `atan2(gy, gx)` and use it as a colour."])
book(VI, "otsu_threshold", "Otsu's threshold", "dsml::vision::filter::{otsu_threshold, threshold}", "Splits an image into dark and bright by choosing the cut that makes both groups as uniform as possible.", "objects and background differ clearly in brightness.", "the lighting is uneven, as here. We show a simple cure.", "coins",
     [md("## Separate coins from background"), rs(P + "use dsml::vision::{filter::{gaussian_blur, otsu_threshold, threshold}, png::decode_png, Image};\n\n" + photo("coins") + ROWS + '''let t = otsu_threshold(&img);
println!("Otsu picks {t:.2} on the raw photo");
let naive = threshold(&img, t);
// the background is brighter at the top left: estimate it with a very wide blur and subtract it
let light = gaussian_blur(&img, 32.0);
let flat = gaussian_blur(&Image::from_fn(img.width, img.height, 1, |x, y, _| (img.get(x, y, 0) - light.get(x, y, 0) + 0.5).clamp(0.0, 1.0)), 2.0);
let fixed = threshold(&flat, otsu_threshold(&flat));
let hist = |im: &Image| { let mut h = vec![0; 64]; for v in &im.data { h[((v * 64.0) as usize).min(63)] += 1; } h };
nb::emit("t", &t); nb::emit("t2", &otsu_threshold(&flat)); nb::emit("h1", &hist(&img)); nb::emit("h2", &hist(&flat));
nb::emit("naive", &rows(&naive)); nb::emit("light", &rows(&light)); nb::emit("fixed", &rows(&fixed));'''), show(naive="raw photo, one cut", light="estimated lighting", fixed="after correcting the light"), py('''
fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
for a, h, t, n in zip(ax, ["h1", "h2"], ["t", "t2"], ["raw", "corrected"]): a.bar(np.arange(64) / 64, rs[h], width=1 / 64); a.axvline(rs[t], color="#c44e52"); a.set_title(n + ": red = Otsu's cut")
plt.tight_layout(); plt.show()''')],
     ["In the corrected histogram the two hills are easier to tell apart. Try blur widths of 8 and 80 for the lighting.", "Threshold the cell photo."])
COINS = '''// 1. remove uneven light, 2. threshold, 3. label connected areas, 4. drop specks
let photo = decode_png(&std::fs::read("../data/coins.png")?)?.to_grayscale().resize(192, 152);
let (w, h) = (photo.width, photo.height);
let light = gaussian_blur(&photo, 16.0);
let flat = gaussian_blur(&Image::from_fn(w, h, 1, |x, y, _| (photo.get(x, y, 0) - light.get(x, y, 0) + 0.5).clamp(0.0, 1.0)), 1.2);
let bin = threshold(&flat, otsu_threshold(&flat));
let (labels, count) = connected_components(&bin);
let coins: Vec<(usize, BBox)> = component_boxes(&labels, w, count).into_iter().enumerate().map(|(i, b)| (i + 1, b)).filter(|(_, b)| b.area() > 120.0).collect();
'''
CU = "filter::{gaussian_blur, otsu_threshold, threshold}, png::decode_png, Image"
book(VI, "connected_components", "Connected components", "dsml::vision::detect::{connected_components, component_boxes}", "Gives every separate white area of a black-and-white image its own number, so that you can count and measure objects.", "objects do not touch each other.", "objects overlap: they are counted as one.", "coins",
     [md("## Count and measure the coins"), rs(P + "use dsml::vision::{detect::{component_boxes, connected_components, BBox}, " + CU + "};\n\n" + COINS + ROWS + '''println!("{count} white areas, {} of them large enough to be coins", coins.len());
let mut size: Vec<(usize, usize)> = coins.iter().map(|(id, _)| (labels.iter().filter(|l| *l == id).count(), *id)).collect();
size.sort();
println!("smallest coin {} pixels, largest {} pixels", size[0].0, size[size.len() - 1].0);
nb::emit("photo", &rows(&photo)); nb::emit("labels", &labels.chunks(w).map(|r| r.to_vec()).collect::<Vec<_>>());
nb::emit("boxes", &coins.iter().map(|(_, b)| (b.x1, b.y1, b.x2, b.y2)).collect::<Vec<_>>()); nb::emit("sizes", &size.iter().map(|s| s.0).collect::<Vec<_>>());'''), py('''
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9)); l = np.array(rs["labels"], float); l[l == 0] = np.nan
ax[0].imshow(rs["photo"], cmap="gray"); [ax[0].add_patch(plt.Rectangle((a, b), c - a, d - b, fill=False, color="#ff7f0e", lw=1.5)) for a, b, c, d in rs["boxes"]]; ax[1].imshow(l, cmap="tab20"); ax[1].set_title("one colour per area"); ax[2].bar(range(len(rs["sizes"])), rs["sizes"]); ax[2].set_title("coin sizes in pixels")
for a in ax[:2]: a.axis("off")
plt.tight_layout(); plt.show()''')],
     ["Skip step 1. How many \"coins\" do you get?", "Estimate the diameter of each coin from its area."])
book(VI, "histogram_equalization", "Histogram equalisation", "dsml::vision::filter::equalize_histogram", "Spreads brightness values so that all grey levels are used about equally. Hidden detail in dark or flat regions becomes visible.", "an image looks flat or too dark.", "brightness itself is a measurement, or noise must not be amplified.", "retina",
     [md("## Bring out the blood vessels"), rs(P + "use dsml::vision::{filter::equalize_histogram, png::decode_png, Image};\n\n" + photo("retina", grey=False) + ROWS + '''// vessels stand out best in the green channel
let green = Image::from_fn(img.width, img.height, 1, |x, y, _| img.get(x, y, 1));
let eq = equalize_histogram(&green);
let spread = |im: &Image| { let v: Vec<f64> = im.data.iter().map(|&v| v as f64).collect(); dsml::numerical::stats::std_dev(&v, 0) };
println!("contrast (standard deviation): {:.3} before, {:.3} after", spread(&green), spread(&eq));
let hist = |im: &Image| { let mut h = vec![0; 64]; for v in &im.data { h[((v * 64.0) as usize).min(63)] += 1; } h };
nb::emit("green", &rows(&green)); nb::emit("eq", &rows(&eq)); nb::emit("h1", &hist(&green)); nb::emit("h2", &hist(&eq));'''), show(green="green channel", eq="equalised"), py('''
fig, ax = plt.subplots(1, 2, figsize=(9, 2.6)); ax[0].bar(range(64), rs["h1"]); ax[0].set_title("before"); ax[1].bar(range(64), rs["h2"]); ax[1].set_title("after"); plt.tight_layout(); plt.show()''')],
     ["Equalise the red channel. Why is it less useful?", "Apply it to the cell photo and look at the background."])
book(VI, "harris_corners", "Harris corner detector", "dsml::vision::features::harris_corners", "Finds points where the image changes in *every* direction. Unlike edges, such points can be recognised again in another photo.", "you match, stitch or track images.", "the scale changes a lot between the images.", "camera",
     [md("## Points worth remembering"), rs(P + "use dsml::vision::{features::harris_corners, png::decode_png, Image};\n\n" + photo("camera") + ROWS + '''let corners = harris_corners(&img, 0.05, 1.5, 0.02);
println!("{} corners, the strongest at x = {}, y = {}", corners.len(), corners[0].0, corners[0].1);
// a good corner survives small changes: darken the photo, shift it by 7 pixels, and look for the same points
let moved = Image::from_fn(img.width - 7, img.height, 1, |x, y, _| 0.7 * img.get(x + 7, y, 0) + 0.1);
let again: std::collections::HashSet<(usize, usize)> = harris_corners(&moved, 0.05, 1.5, 0.02).iter().map(|c| (c.0 + 7, c.1)).collect();
println!("found again after shifting and darkening: {} of {}", corners.iter().filter(|c| again.contains(&(c.0, c.1))).count(), corners.len());
nb::emit("img", &rows(&img)); nb::emit("c", &corners);'''), py('''
x, y, r = zip(*rs["c"]); plt.figure(figsize=(6, 6)); plt.imshow(rs["img"], cmap="gray"); plt.scatter(x, y, s=20, facecolors="none", edgecolors="#ff7f0e"); plt.axis("off"); plt.tight_layout(); plt.show()''')],
     ["Raise the threshold to 0.2. Which corners remain?", "Rotate the photo by 90 degrees with `rotate90`. Are the same points found?"], [("k", "Larger values reject edges more strictly (0.04 to 0.06)."), ("sigma", "Size of the neighbourhood."), ("rel_thresh", "Keep corners at least this strong compared with the best one.")])
TEX = '''// cut patches from three photos: the left part for training, the right part for testing
let size = @S@;
let (mut train, mut test, mut ytr, mut yte) = (vec![], vec![], vec![], vec![]);
let mut rng = Rng::new(0);
for (label, name) in ["brick", "grass", "gravel"].iter().enumerate() {
    let img = decode_png(&std::fs::read(format!("../data/{name}.png"))?)?.to_grayscale();
    for i in 0..@N@ {
        let y = rng.gen_range(img.height - size);
        if i % 4 == 3 { test.push(img.crop(160 + rng.gen_range(96 - size), y, size, size)?); yte.push(label); }
        else { train.push(img.crop(rng.gen_range(160 - size), y, size, size)?); ytr.push(label); }
    }
}
'''
book(VI, "hog_features", "HOG features", "dsml::vision::features::hog", "Describes an image by the directions of its edges, counted in small cells. Lighting and colour hardly matter, shape does.", "you have few images and want strong features without deep learning.", "you have thousands of labelled images: a CNN learns better features.", "textures",
     [md("## Recognise materials from edge directions"), rs(P + "use dsml::vision::{features::hog, png::decode_png};\n\n" + fill(TEX, S=64, N=160) + '''let table = |v: &[dsml::vision::Image], f: &dyn Fn(&dsml::vision::Image) -> Vec<f64>| Matrix::from_rows(v.iter().map(|i| f(i)).collect());
let lab = |v: &[usize]| v.iter().map(|&l| l as f64).collect::<Vec<f64>>();
let pixels = |i: &dsml::vision::Image| i.data.iter().map(|&v| v as f64).collect::<Vec<f64>>();
let edges = |i: &dsml::vision::Image| hog(i, 16, 9).iter().map(|&v| v as f64).collect::<Vec<f64>>();
// the same test patches in weaker light
let dark: Vec<dsml::vision::Image> = test.iter().map(|i| { let mut d = i.clone(); d.data.iter_mut().for_each(|v| *v *= 0.6); d }).collect();
let methods: [(&str, &dyn Fn(&dsml::vision::Image) -> Vec<f64>); 2] = [("raw pixels", &pixels), ("HOG", &edges)];
for (name, f) in methods {
    let a = table(&train, f)?;
    let mut m = dsml::make_estimator("SVC", &Params::new())?;
    m.fit(&a, &lab(&ytr))?;
    println!("{name:<11} {:>4} numbers per patch, accuracy {:.2} in the same light, {:.2} in weaker light", a.ncols(), m.score(&table(&test, f)?, &lab(&yte))?, m.score(&table(&dark, f)?, &lab(&yte))?);
}
// the average edge directions of each material
let mut avg = vec![vec![0.0f32; 9]; 3];
for (im, &l) in train.iter().zip(&ytr) { for (i, v) in hog(im, 16, 9).iter().enumerate() { avg[l][i % 9] += v; } }
nb::emit("avg", &avg);'''), py('''
a = np.array(rs["avg"]); a = a / a.sum(1, keepdims=True); d = np.arange(9) * 20
for r, n in zip(a, ["brick", "grass", "gravel"]): plt.plot(d, r, "o-", label=n)
plt.xlabel("edge direction bin (degrees)"); plt.ylabel("share"); plt.legend(); plt.title("Brick walls have two dominant directions"); plt.tight_layout(); plt.show()''')],
     ["Raw pixels do very well in the same light, because the three photos differ in brightness. Why do they fail in weaker light?", "Rotate the test patches by 90 degrees. What happens to HOG?"], [("cell", "Cell size in pixels."), ("bins", "Number of directions.")])
book(VI, "non_maximum_suppression", "Non-maximum suppression (NMS)", "dsml::vision::detect::nms", "Object detectors usually report the same object many times. NMS keeps the most confident box and removes those that overlap it too much.", "a detector gives overlapping boxes.", "objects really do overlap, as in a dense crowd.", "coins",
     [md("## From many boxes to one per coin\n\nWe slide a template over the photo: a bright disc on a dark ground, compared by correlation. Every coin triggers many windows."), rs(P + "use dsml::vision::{detect::{nms, BBox}, filter::gaussian_blur, png::decode_png, Image};\n\n" + '''let photo = decode_png(&std::fs::read("../data/coins.png")?)?.to_grayscale().resize(192, 152);
let img = gaussian_blur(&photo, 1.0);
let mut boxes = vec![];
for d in [20usize, 25, 31] {
    let r = d as f32 / 2.0;
    let disc: Vec<f32> = (0..d * d).map(|i| { let (x, y) = ((i % d) as f32 + 0.5 - r, (i / d) as f32 + 0.5 - r); if (x * x + y * y).sqrt() < 0.8 * r { 1.0 } else { 0.0 } }).collect();
    let m = disc.iter().sum::<f32>() / disc.len() as f32;
    let sd = disc.iter().map(|v| (v - m).powi(2)).sum::<f32>().sqrt();
    for y in 0..img.height - d { for x in 0..img.width - d {
        let v: Vec<f32> = (0..d * d).map(|i| img.get(x + i % d, y + i / d, 0)).collect();
        let a = v.iter().sum::<f32>() / v.len() as f32;
        let s = v.iter().map(|q| (q - a).powi(2)).sum::<f32>().sqrt().max(1e-6);
        let score = v.iter().zip(&disc).map(|(q, t)| (q - a) * (t - m)).sum::<f32>() / (s * sd);
        if score > 0.62 { let mut b = BBox::new(x as f32, y as f32, (x + d) as f32, (y + d) as f32); b.score = score; boxes.push(b); }
    } }
}
let keep = nms(&boxes, 0.15);
println!("{} raw boxes, {} after suppression (the photo shows 24 coins)", boxes.len(), keep.len());
let t = |v: Vec<&BBox>| v.iter().map(|b| (b.x1, b.y1, b.x2, b.y2, b.score)).collect::<Vec<_>>();
nb::emit("img", &photo.data.chunks(192).map(|r| r.to_vec()).collect::<Vec<_>>()); nb::emit("raw", &t(boxes.iter().step_by(4).collect())); nb::emit("kept", &t(keep.iter().map(|&i| &boxes[i]).collect()));'''), py('''
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
for a, k, t in zip(ax, ["raw", "kept"], ["before (every 4th box)", "after"]):
    a.imshow(rs["img"], cmap="gray"); a.set_title(t); a.axis("off"); [a.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, color="#ff7f0e", lw=1.2)) for b in rs[k]]
plt.tight_layout(); plt.show()''')],
     ["Raise the overlap limit from 0.15 to 0.6. What appears?", "Which coins are missed, and which template size would find them?"], [("iou_thresh", "Largest allowed overlap (0 to 1) between two kept boxes.")])
book(VI, "convolutional_neural_network", "Convolutional neural network (CNN)", "dsml::vision::cnn::CnnClassifier", "Learns small filters that slide over the image, first for edges, then for patterns made of edges. The same filter works everywhere in the picture.", "you classify images and have at least some hundred examples per class.", "you have only a handful of images: use HOG or a pretrained network.", "textures",
     [md("## Tell brick, grass and gravel apart"), rs(P + "use dsml::vision::{cnn::CnnClassifier, png::decode_png};\n\n" + fill(TEX, S=32, N=240) + '''let mut cnn = CnnClassifier::new(1, size, 3, 8, 0);
let loss = cnn.fit(&train, &ytr, 12, 32, 3e-3, 0)?;
let pred = cnn.predict(&test)?;
println!("loss {:.3} -> {:.3}", loss[0], loss[loss.len() - 1]);
println!("accuracy on {} patches from an unseen part of the photos: {:.3}", test.len(), pred.iter().zip(&yte).filter(|(a, b)| a == b).count() as f64 / yte.len() as f64);
nb::emit("loss", &loss);
let pick: Vec<usize> = (0..8).map(|i| i * test.len() / 8).collect();
nb::emit("show", &pick.iter().map(|&i| test[i].data.chunks(size).map(|r| r.to_vec()).collect::<Vec<_>>()).collect::<Vec<_>>()); nb::emit("names", &pick.iter().map(|&i| ["brick", "grass", "gravel"][pred[i]]).collect::<Vec<_>>());'''), py('''
fig, ax = plt.subplots(1, 8, figsize=(13, 2))
for a, im, n in zip(ax, rs["show"], rs["names"]): a.imshow(im, cmap="gray", vmin=0, vmax=1); a.set_title(n); a.axis("off")
plt.figure(figsize=(5, 2.6)); plt.plot(rs["loss"], "o-"); plt.xlabel("epoch"); plt.ylabel("loss"); plt.tight_layout(); plt.show()''')],
     ["Train on 40 patches per class. Which wins now, HOG or the CNN?", "Our test patches come from the same photo as the training patches. Why is that easier than a new brick wall?"], [("width", "Number of filters in the first layer."), ("epochs", "Passes over the images."), ("lr", "Step size.")])
CROPS = COINS + '''// training windows come from the left two thirds of the photo, test windows from the right third
let mut rng = Rng::new(0);
let spots: Vec<(usize, usize)> = (0..@N@).map(|_| (rng.gen_range(65), rng.gen_range(89))).collect();
let test_spots: Vec<(usize, usize)> = [0, 29, 58, 88].iter().map(|&y| (128, y)).collect();
let window = |s: &(usize, usize)| photo.crop(s.0, s.1, 64, 64);
'''
BOXES = '''// boxes of the coins whose centre lies in the window
let boxes_in = |s: &(usize, usize)| -> Vec<BBox> {
    let (ox, oy) = (s.0 as f32, s.1 as f32);
    coins.iter().map(|c| c.1).filter(|b| { let (cx, cy) = ((b.x1 + b.x2) / 2.0 - ox, (b.y1 + b.y2) / 2.0 - oy); (2.0..62.0).contains(&cx) && (2.0..62.0).contains(&cy) })
        .map(|b| BBox { x1: (b.x1 - ox).max(0.0), y1: (b.y1 - oy).max(0.0), x2: (b.x2 - ox).min(64.0), y2: (b.y2 - oy).min(64.0), score: 1.0, class: 0 }).collect()
};
'''
NOTE = "**About the labels:** nobody outlined these coins by hand. We take the outlines from the classical pipeline in the *Connected components* notebook, so the network learns to imitate that pipeline. Windows from the left two thirds of the photo are for training, windows from the right third for testing.\n\n"
DPLOT = '''
fig, ax = plt.subplots(1, 4, figsize=(13, 3.5))
for a, im, t, p in zip(ax, rs["img"], rs["truth"], rs["pred"]):
    a.imshow(im, cmap="gray"); a.axis("off")
    for b in t: a.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, color="white", ls=":", lw=1.5))
    for b in p: a.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, color="#ff7f0e", lw=2)); a.text(b[0], b[1] - 1, f"{b[4]:.2f}", color="#ff7f0e", fontsize=8)
fig.suptitle("Unseen part of the photo. Dotted: label. Orange: prediction"); plt.tight_layout(); plt.show()
plt.figure(figsize=(5, 2.4)); plt.plot(rs["loss"]); plt.xlabel("epoch"); plt.ylabel("loss"); plt.tight_layout(); plt.show()'''
DEMIT = '''let t = |v: &Vec<Vec<BBox>>| v.iter().map(|b| b.iter().map(|b| (b.x1, b.y1, b.x2, b.y2, b.score)).collect::<Vec<_>>()).collect::<Vec<_>>();
nb::emit("img", &test.iter().map(|i| i.data.chunks(64).map(|r| r.to_vec()).collect::<Vec<_>>()).collect::<Vec<_>>()); nb::emit("truth", &t(&truth)); nb::emit("pred", &t(&pred)); nb::emit("loss", &loss);'''
book(VI, "grid_detector", "Grid object detector (YOLO style)", "dsml::vision::yolo::GridDetector", "Divides the image into a grid. Every cell says whether an object's centre lies in it, and where the box is. One pass, so it is fast.", "you need the position of objects in real time.", "many tiny objects share a grid cell.", "coins",
     [md("## Detect coins\n\n" + NOTE), rs(P + "use dsml::vision::{detect::{component_boxes, connected_components, BBox}, " + CU + ", yolo::{mean_average_precision, DetectorTrainConfig, GridDetector}};\n\n" + fill(CROPS, N=240) + BOXES + '''let train: Vec<Image> = spots.iter().map(window).collect::<Result<_>>()?;
let boxes: Vec<Vec<BBox>> = spots.iter().map(boxes_in).collect();
let test: Vec<Image> = test_spots.iter().map(window).collect::<Result<_>>()?;
let truth: Vec<Vec<BBox>> = test_spots.iter().map(boxes_in).collect();
let mut det = GridDetector::new(1, 64, 1, 8, 0)?;
let loss = det.fit(&train, &boxes, &DetectorTrainConfig { epochs: 30, batch_size: 16, lr: 3e-3, flip: true, seed: 0, ..Default::default() })?;
let pred = det.predict(&test, 0.5, 0.3)?;
println!("loss {:.2} -> {:.2}", loss[0], loss[loss.len() - 1]);
println!("{} coins in the test windows, {} boxes predicted", truth.iter().map(|v| v.len()).sum::<usize>(), pred.iter().map(|v| v.len()).sum::<usize>());
println!("average precision at 50% overlap: {:.2} (1 is perfect)", mean_average_precision(&det.predict(&test, 0.05, 0.3)?, &truth, 1, 0.5));
''' + DEMIT), py(DPLOT)],
     ["The big coins on the right are rare in the training part. Are their boxes less accurate?", "Train with 40 windows."], [("conf", "Smallest confidence to report."), ("iou_thresh", "Overlap limit for removing duplicates."), ("box_weight", "Importance of exact boxes in training.")])
book(VI, "detr", "DETR (detection transformer)", "dsml::vision::detr::Detr", "Asks a fixed number of learned *queries* \"what do you see?\" and matches their answers one to one with the real objects while training. It needs no duplicate removal.", "you want a detector without hand-made rules and have time to train.", "you have little data or time: it learns more slowly than a grid detector.", "coins",
     [md("## Detect coins with a transformer\n\n" + NOTE + "Transformers get slow on large images, so we shrink each window to 32 × 32 pixels."), rs(P + "use dsml::vision::{detect::{component_boxes, connected_components, BBox}, " + CU + ", detr::{Detr, DetrConfig}, yolo::mean_average_precision};\n\n" + fill(CROPS, N=240) + BOXES + '''let small = |s: &(usize, usize)| -> Result<Image> { Ok(window(s)?.resize(32, 32)) };
let halved = |s: &(usize, usize)| -> Vec<BBox> { boxes_in(s).iter().map(|b| BBox { x1: b.x1 / 2.0, y1: b.y1 / 2.0, x2: b.x2 / 2.0, y2: b.y2 / 2.0, score: 1.0, class: 0 }).collect() };
let train: Vec<Image> = spots.iter().map(small).collect::<Result<_>>()?;
let boxes: Vec<Vec<BBox>> = spots.iter().map(halved).collect();
let test: Vec<Image> = test_spots.iter().map(small).collect::<Result<_>>()?;
let truth: Vec<Vec<BBox>> = test_spots.iter().map(halved).collect();
let mut det = Detr::new(1, 32, 1, 8, 32, 4, 0)?;
let loss = det.fit(&train, &boxes, &DetrConfig { epochs: 60, batch_size: 16, lr: 2e-3, flip: true, seed: 0, ..Default::default() })?;
let pred = det.predict(&test, 0.5)?;
println!("loss {:.2} -> {:.2}", loss[0], loss[loss.len() - 1]);
println!("{} coins in the test windows, {} boxes predicted", truth.iter().map(|v| v.len()).sum::<usize>(), pred.iter().map(|v| v.len()).sum::<usize>());
println!("average precision at 50% overlap: {:.2} (1 is perfect)", mean_average_precision(&det.predict(&test, 0.05)?, &truth, 1, 0.5));
''' + DEMIT.replace("chunks(64)", "chunks(32)")), py(DPLOT)],
     ["Compare precision and training time with the grid detector.", "Each window shows at most six or seven coins. What happens with only 4 queries?"], [("n_queries", "Largest number of objects per image."), ("dim / heads", "Size of the transformer."), ("no_object_weight", "Weight of the answer \"nothing here\".")])
book(VI, "unet_segmentation", "U-Net segmentation", "dsml::vision::unet::UNet", "Labels every single pixel. The network first shrinks the image to understand it, then enlarges it again, with shortcuts that bring back fine detail.", "you need exact outlines, as in medical images.", "boxes are enough: they are much cheaper to label.", "coins",
     [md("## Coin or background, pixel by pixel\n\n" + NOTE), rs(P + "use dsml::vision::{detect::{component_boxes, connected_components, BBox}, " + CU + ", unet::{mean_iou, UNet}};\n\n" + fill(CROPS, N=80) + '''let mask = |s: &(usize, usize)| -> Vec<usize> { (0..64 * 64).map(|i| { let l = labels[(s.1 + i / 64) * w + s.0 + i % 64]; coins.iter().any(|c| c.0 == l) as usize }).collect() };
let train: Vec<Image> = spots.iter().map(window).collect::<Result<_>>()?;
let test: Vec<Image> = test_spots.iter().map(window).collect::<Result<_>>()?;
let truth: Vec<Vec<usize>> = test_spots.iter().map(mask).collect();
let mut net = UNet::new(1, 64, 2, 6, 0)?;
let loss = net.fit(&train, &spots.iter().map(mask).collect::<Vec<_>>(), 10, 8, 5e-3, 0)?;
let pred = net.predict(&test)?;
println!("loss {:.3} -> {:.3}", loss[0], loss[loss.len() - 1]);
println!("overlap of predicted and labelled areas (mean IoU): {:.3} (1 is perfect)", mean_iou(&pred, &truth, 2));
let sq = |v: &Vec<Vec<usize>>| v.iter().map(|m| m.chunks(64).map(|r| r.to_vec()).collect::<Vec<_>>()).collect::<Vec<_>>();
nb::emit("img", &test.iter().map(|i| i.data.chunks(64).map(|r| r.to_vec()).collect::<Vec<_>>()).collect::<Vec<_>>()); nb::emit("truth", &sq(&truth)); nb::emit("pred", &sq(&pred));'''), py('''
fig, ax = plt.subplots(3, 4, figsize=(10, 7.4))
for j in range(4):
    for i, k in enumerate(["img", "truth", "pred"]): ax[i, j].imshow(rs[k][j], cmap="gray"); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
for i, t in enumerate(["photo", "label", "U-Net"]): ax[i, 0].set_ylabel(t)
plt.tight_layout(); plt.show()''')],
     ["Where are the mistakes: at the borders or inside the coins?", "The network never saw the lighting correction. How does it cope with the uneven background?"], [("width", "Channels in the first layer."), ("size", "Side of the square images, a multiple of 4."), ("epochs", "Passes over the images.")])
book(VI, "instance_segmentation", "Instance segmentation", "dsml::vision::instance::InstanceSegmenter", "Finds each object *and* its exact outline. The network predicts object centres and, for every pixel, the direction to its centre; pixels that point to the same centre form one object.", "you must count or measure objects separately.", "it is enough to know which pixels belong to any object (U-Net).", "coins",
     [md("## One mask per coin\n\n" + NOTE), rs(P + "use dsml::vision::{detect::{component_boxes, connected_components, BBox}, " + CU + ", instance::{mask_average_precision, InstanceConfig, InstanceSegmenter, InstanceTarget}};\n\n" + fill(CROPS, N=160) + '''let target = |s: &(usize, usize)| -> InstanceTarget {
    let mut map = std::collections::BTreeMap::new();
    let ids: Vec<usize> = (0..64 * 64).map(|i| { let l = labels[(s.1 + i / 64) * w + s.0 + i % 64]; if coins.iter().any(|c| c.0 == l) { let n = map.len() + 1; *map.entry(l).or_insert(n) } else { 0 } }).collect();
    InstanceTarget { ids, classes: vec![0; map.len()] }
};
let train: Vec<Image> = spots.iter().map(window).collect::<Result<_>>()?;
let test: Vec<Image> = test_spots.iter().map(window).collect::<Result<_>>()?;
let truth: Vec<InstanceTarget> = test_spots.iter().map(target).collect();
let mut net = InstanceSegmenter::new(1, 64, 1, 8, 0)?;
let loss = net.fit(&train, &spots.iter().map(target).collect::<Vec<_>>(), &InstanceConfig { epochs: 20, batch_size: 8, lr: 5e-3, flip: true, seed: 0, ..Default::default() })?;
let mut pred = net.predict(&test)?;
let ap = mask_average_precision(&pred, &truth, 1, 0.5);
pred.iter_mut().for_each(|p| p.retain(|o| o.score > 0.5)); // keep only confident finds
println!("loss {:.2} -> {:.2}", loss[0], loss[loss.len() - 1]);
for (i, p) in pred.iter().enumerate() { println!("window {i}: {} coins labelled, {} found", truth[i].classes.len(), p.len()); }
println!("mask average precision at 50% overlap: {:.2}", ap);
let map: Vec<Vec<Vec<usize>>> = pred.iter().map(|p| { let mut m = vec![0; 64 * 64]; for (k, inst) in p.iter().enumerate() { for (j, on) in inst.mask.iter().enumerate() { if *on { m[j] = k + 1; } } } m.chunks(64).map(|r| r.to_vec()).collect() }).collect();
nb::emit("img", &test.iter().map(|i| i.data.chunks(64).map(|r| r.to_vec()).collect::<Vec<_>>()).collect::<Vec<_>>()); nb::emit("map", &map);'''), py('''
fig, ax = plt.subplots(1, 4, figsize=(13, 3.5))
for a, im, m in zip(ax, rs["img"], rs["map"]): m = np.array(m, float); m[m == 0] = np.nan; a.imshow(im, cmap="gray"); a.imshow(m, cmap="tab10", alpha=0.5, vmin=1, vmax=10); a.axis("off")
fig.suptitle("One colour per coin found"); plt.tight_layout(); plt.show()''')],
     ["Coins cut by the edge of the window are hard. Why?", "Lower `center_threshold`. Do you find more coins or more mistakes?"], [("center_threshold", "How sure a centre must be."), ("min_pixels", "Ignore smaller objects."), ("offset_weight", "Importance of the pixel directions.")])
book(VI, "image_augmentation", "Image augmentation", "dsml::vision::augment::Augment", "Creates changed copies of training images: flipped, turned, cropped, brighter. The network learns that these changes do not alter what the picture shows.", "you have few images.", "a change alters the meaning: a mirrored *b* is a *d*.", "cat",
     [md("## One cat, many photos"), rs(P + "use dsml::vision::{augment::Augment, png::decode_png, Image};\n\n" + photo("cat", grey=False) + '''let small = img.crop(45, 0, 180, 180)?.resize(90, 90);
let aug = Augment { hflip_p: 0.5, max_rotate: 20.0, crop_scale: 0.7, brightness: 0.25, contrast: 0.3, noise_std: 0.03, cutout: 0.25, ..Default::default() };
let mut rng = Rng::new(1);
let rgb = |im: &Image| (0..im.height).map(|y| (0..im.width).map(|x| (0..3).map(|c| (im.get(x, y, c).clamp(0.0, 1.0) * 255.0) as u8).collect::<Vec<_>>()).collect::<Vec<_>>()).collect::<Vec<_>>();
let mut all = vec![rgb(&small)];
for _ in 0..9 { all.push(rgb(&aug.apply(&small, &mut rng))); }
println!("1 photo became {} training examples", all.len());
nb::emit("all", &all);'''), py('''
fig, ax = plt.subplots(2, 5, figsize=(11, 4.6))
for i, (a, im) in enumerate(zip(ax.ravel(), rs["all"])): a.imshow(np.array(im, dtype=np.uint8)); a.axis("off"); a.set_title("original" if i == 0 else "")
plt.tight_layout(); plt.show()''')],
     ["Which of these changes would be wrong for the digits data?", "Set `cnn.augment = Some(aug)` in the CNN notebook and train on 40 patches per class."], [("hflip_p", "Chance of a mirror image."), ("max_rotate", "Largest turn in degrees."), ("crop_scale", "Smallest share of the image to keep."), ("cutout", "Size of the blanked square.")])

# ================================ 16 audio ================================
VOICE = '''let clip = |f: &str| -> Result<Vec<f32>> { 
    let x = read_wav(&std::fs::read(format!("../data/speech/{f}.wav"))?)?.to_mono();
    let peak = x.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
    Ok(x.iter().map(|v| 0.9 * v / peak).collect()) // same loudness for everybody: Theo's microphone was very quiet
};
'''
AUSE = P + "use dsml::audio::{@U@, wav::read_wav};\n\n"
book(AU, "log_mel_spectrogram", "Log-mel spectrogram", "dsml::audio::features::{log_mel_spectrogram, MelConfig}", "Turns sound into a picture: time from left to right, pitch from bottom to top, brightness for loudness. The pitch axis is spaced the way we hear.", "you feed sound to a neural network.", "you need to turn the picture back into sound: some information is lost.", "speech",
     [md("## See the digits"), rs(fill(AUSE, U="features::{log_mel_spectrogram, MelConfig}") + VOICE + '''let cfg = MelConfig::speech(8000);
println!("window {} samples, step {} samples, {} pitch bands", cfg.n_fft, cfg.hop, cfg.n_mels);
for f in ["1_jackson_0", "1_theo_0", "7_jackson_0", "7_theo_0"] {
    let m = log_mel_spectrogram(&clip(f)?, &cfg);
    println!("{f}: {} time steps x {} bands", m.len(), m[0].len());
    nb::emit(f, &m);
}'''), py('''
fig, ax = plt.subplots(1, 4, figsize=(14, 3))
for a, (f, t) in zip(ax, [("1_jackson_0", "one, Jackson"), ("1_theo_0", "one, Theo"), ("7_jackson_0", "seven, Jackson"), ("7_theo_0", "seven, Theo")]): a.imshow(np.array(rs[f]).T, origin="lower", aspect="auto", cmap="magma"); a.set_title(t); a.set_xlabel("time step")
ax[0].set_ylabel("pitch band"); plt.tight_layout(); plt.show()''')],
     ["*Seven* starts with a hiss. Where do you see it?", "Halve the step size `hop`. What changes?"], [("n_fft", "Window length: long gives fine pitch, short gives fine timing."), ("hop", "Step between windows."), ("n_mels", "Number of pitch bands.")])
book(AU, "mfcc", "MFCC features", "dsml::audio::features::mfcc", "Compresses each moment of sound into about 13 numbers that describe the shape of the mouth more than the pitch of the voice. It was the standard for speech recognition for decades.", "you classify speech with little data.", "you train a large neural network (use the log-mel picture), or pitch matters.", "speech",
     [md("## Recognise digits\n\nWe describe each recording by the averages of its MFCCs in five equal stretches of time and give that to a support vector machine. Takes 0–5 are for training, 6–7 for testing; then we try a speaker the model never heard."),
      rs(fill(AUSE, U="features::{mfcc, MelConfig}") + VOICE + '''let cfg = MelConfig::speech(8000);
let speakers = ["jackson", "theo", "nicolas"];
let (mut x, mut y, mut who, mut take) = (vec![], vec![], vec![], vec![]);
for d in 0..10 { for (s, name) in speakers.iter().enumerate() { for t in 0..8 {
    let m = mfcc(&clip(&format!("{d}_{name}_{t}"))?, &cfg, 13);
    let mut row = vec![];
    for part in 0..5 { let (a, b) = (part * m.len() / 5, ((part + 1) * m.len() / 5).max(part * m.len() / 5 + 1)); for k in 0..13 { row.push(m[a..b].iter().map(|f| f[k] as f64).sum::<f64>() / (b - a) as f64); } }
    x.push(row); y.push(d as f64); who.push(s); take.push(t);
} } }
let x = Matrix::from_rows(x)?;
let test = |name: &str, tr: Vec<usize>, te: Vec<usize>| -> Result<(String, f64)> {
    let pick = |r: &[usize]| r.iter().map(|&i| y[i]).collect::<Vec<f64>>();
    let mut m = Pipeline::new(dsml::make_estimator("SVC", &params!{"c" => 10.0})?).step("scale", Box::new(dsml::learn::preprocessing::StandardScaler::new()));
    m.fit(&x.select_rows(&tr), &pick(&tr))?;
    let a = m.score(&x.select_rows(&te), &pick(&te))?;
    println!("{name:<32} accuracy {a:.2} on {} recordings", te.len());
    Ok((name.to_string(), a))
};
let all = 0..y.len();
let mut out = vec![test("known speakers, new takes", all.clone().filter(|&i| take[i] < 6).collect(), all.clone().filter(|&i| take[i] >= 6).collect())?];
for s in 0..3 { out.push(test(&format!("never heard {} before", speakers[s]), all.clone().filter(|&i| who[i] != s).collect(), all.clone().filter(|&i| who[i] == s).collect())?); }
nb::emit("out", &out); nb::emit("m", &mfcc(&clip("3_theo_0")?, &cfg, 13));'''), py('''
fig, ax = plt.subplots(1, 2, figsize=(12, 3)); n, a = zip(*rs["out"]); ax[0].barh(n, a); ax[0].axvline(0.1, ls="--", color="k"); ax[0].invert_yaxis(); ax[0].set_xlabel("accuracy (dashed = guessing)"); ax[1].imshow(np.array(rs["m"]).T[1:], aspect="auto", origin="lower", cmap="coolwarm"); ax[1].set_title("MFCCs of a spoken three"); ax[1].set_xlabel("time step"); plt.tight_layout(); plt.show()''')],
     ["New speakers are much harder. How many speakers would you record for a real product?", "Add `deltas`, which describe how the MFCCs change over time."], [("n_mfcc", "How many numbers to keep, usually 13."), ("cfg", "Window and band settings.")])
book(AU, "pitch_estimation", "Pitch estimation", "dsml::audio::dsp::estimate_pitch", "Finds how fast a voice vibrates by looking for the time shift at which the sound best matches itself.", "one voice or instrument sounds at a time.", "several notes sound together, or the sound is a hiss.", "speech",
     [md("## Who has the lowest voice?"), rs(fill(AUSE, U="dsp::estimate_pitch") + VOICE + '''let mut out = vec![];
for name in ["jackson", "theo", "nicolas"] {
    let mut all = vec![];
    for d in 0..10 { for t in 0..8 {
        let x = clip(&format!("{d}_{name}_{t}"))?;
        for w in x.chunks(400).filter(|w| w.len() == 400) { // 50 ms pieces
            let loud = (w.iter().map(|v| v * v).sum::<f32>() / 400.0).sqrt();
            if loud > 0.03 { if let Some(p) = estimate_pitch(w, 8000, 60.0, 350.0) { all.push(p as f64); } }
        }
    } }
    println!("{name:<8} typical pitch {:.0} Hz (middle half: {:.0} to {:.0}), from {} pieces", dsml::numerical::stats::median(&all), dsml::numerical::stats::quantile(&all, 0.25), dsml::numerical::stats::quantile(&all, 0.75), all.len());
    out.push((name.to_string(), all));
}
nb::emit("out", &out);'''), py('''
for n, p in rs["out"]: plt.hist(p, np.arange(60, 351, 10), histtype="step", lw=2, density=True, label=n)
plt.xlabel("pitch (Hz)"); plt.legend(); plt.tight_layout(); plt.show()''')],
     ["Small bumps at double or half the pitch are typical mistakes. Can you see any?", "Plot the pitch over time for one word. Does the voice fall at the end?"], [("fmin / fmax", "Range in which to search.")])
book(AU, "voice_activity_detection", "Voice activity detection", "dsml::audio::dsp::voice_activity", "Marks where somebody speaks, by comparing the loudness of each short piece with the background noise (the quietest tenth of the recording).", "you cut pauses or save bandwidth.", "the background is loud.", "speech",
     [md("## Find the words in a recording\n\nWe join four recordings with half a second of near silence in between."), rs(fill(AUSE, U="dsp::voice_activity") + VOICE + '''let mut rng = Rng::new(0);
let mut quiet = |n: usize| (0..n).map(|_| 0.002 * rng.normal() as f32).collect::<Vec<f32>>();
let mut x = quiet(4000);
for f in ["4_theo_0", "0_theo_1", "9_theo_2", "2_theo_3"] { x.extend(clip(f)?); x.extend(quiet(4000)); }
let (frame, hop) = (200, 80); // 25 ms windows, every 10 ms
let on = voice_activity(&x, frame, hop, 15.0); // 15 dB louder than the background
// merge neighbouring active pieces into words, bridging gaps below 150 ms
let mut words: Vec<(usize, usize)> = vec![];
for (i, _) in on.iter().enumerate().filter(|(_, v)| **v) { match words.last_mut() { Some(w) if i - w.1 < 15 => w.1 = i, _ => words.push((i, i)) } }
for (a, b) in &words { println!("speech from {:.2} s to {:.2} s", (a * hop) as f64 / 8000.0, (b * hop + frame) as f64 / 8000.0); }
println!("{} words found, {:.0}% of the recording is speech", words.len(), 100.0 * on.iter().filter(|v| **v).count() as f64 / on.len() as f64);
nb::emit("x", &x.iter().step_by(4).cloned().collect::<Vec<_>>()); nb::emit("w", &words.iter().map(|(a, b)| ((a * hop) as f64 / 8000.0, (b * hop + frame) as f64 / 8000.0)).collect::<Vec<_>>());'''), py('''
plt.figure(figsize=(11, 2.8)); plt.plot(np.arange(len(rs["x"])) * 4 / 8000, rs["x"], lw=0.5)
for a, b in rs["w"]: plt.axvspan(a, b, alpha=0.25, color="#dd8452")
plt.xlabel("seconds"); plt.title("Shaded: speech"); plt.tight_layout(); plt.show()''')],
     ["Make the background ten times louder. When does the method fail?", "Set the limit to 35 dB. Which soft sounds are lost?"], [("frame / hop", "Window length and step in samples."), ("threshold_db", "How far above the background noise a piece must be to count as speech.")])
book(AU, "resampling", "Resampling", "dsml::audio::dsp::resample", "Changes the number of samples per second. Before lowering the rate it removes tones that would no longer fit, because they would come back as false low tones (*aliasing*).", "a model expects another rate, or you want smaller files.", "you hope to regain lost quality: going up adds no new detail.", "speech",
     [md("## Halve the rate, with and without care"), rs(fill(AUSE, U="{dsp::resample, spectral::{power_spectrogram, Window}}") + VOICE + '''let x = clip("6_theo_3")?; // "six" is full of high hiss
let good = resample(&x, 8000, 4000);
let naive: Vec<f32> = x.iter().step_by(2).cloned().collect(); // just drop every second sample
println!("{} samples at 8 kHz -> {} samples at 4 kHz", x.len(), good.len());
let db = |s: &[f32], n: usize| power_spectrogram(s, n, n / 4, Window::Hann).iter().map(|f| f.iter().map(|p| 10.0 * (p + 1e-9).log10()).collect::<Vec<f32>>()).collect::<Vec<_>>();
let hiss = |s: &[f32]| { let p = power_spectrogram(s, 128, 32, Window::Hann); p.iter().flatten().sum::<f32>() };
println!("the careless version has {:.0}% more energy: these are false tones", 100.0 * (hiss(&naive) / hiss(&good) - 1.0));
nb::emit("x", &db(&x, 256)); nb::emit("good", &db(&good, 128)); nb::emit("naive", &db(&naive, 128));'''), py('''
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
for a, k, t, f in zip(ax, ["x", "good", "naive"], ["original, 8 kHz", "resample(), 4 kHz", "every second sample"], [4, 2, 2]): a.imshow(np.array(rs[k]).T, origin="lower", aspect="auto", cmap="magma", vmin=-60, vmax=20, extent=[0, 1, 0, f]); a.set_title(t); a.set_ylabel("kHz")
plt.tight_layout(); plt.show()''')],
     ["In the right picture the hiss of *six* folds down to low pitch. Can you spot it?", "Go from 8 to 16 kHz. What is in the upper half of the picture?"], [("from / to", "Old and new samples per second.")])
book(AU, "ctc_speech_recognition", "Speech recognition with CTC", "dsml::audio::ctc::CtcRecognizer", "Learns to write down what is said without being told *when* each word occurs. CTC adds up all possible timings of the right answer.", "you have recordings with transcripts but no timing.", "you have only minutes of speech and want to recognise free text: use a pretrained model.", "speech",
     [md("## Transcribe spoken digit strings\n\nWe join three recordings into \"phone numbers\". Takes 0–5 build the training strings, takes 6–7 the test strings, so every test recording is new."),
      rs(fill(AUSE, U="{ctc::{label_error_rate, recognizer_features, CtcRecognizer}, features::MelConfig}") + VOICE + '''let cfg = MelConfig::speech(8000);
let mut rng = Rng::new(0);
let mut make = |n: usize, takes: std::ops::Range<usize>| -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<usize>>)> {
    let (mut feats, mut labels) = (vec![], vec![]);
    for _ in 0..n {
        let who = ["jackson", "theo", "nicolas"][rng.gen_range(3)];
        let digits: Vec<usize> = (0..3).map(|_| rng.gen_range(10)).collect();
        let mut x = vec![];
        for d in &digits { x.extend(clip(&format!("{d}_{who}_{}", takes.start + rng.gen_range(takes.len())))?); }
        feats.push(recognizer_features(&x, &cfg));
        labels.push(digits);
    }
    Ok((feats, labels))
};
let (train, ytr) = make(600, 0..6)?;
let (test, yte) = make(60, 6..8)?;
let mut net = CtcRecognizer::new(train[0][0].len(), 10, 64, 0)?; // it adds an 11th class, "nothing", itself
let loss = net.fit(&train, &ytr, 20, 16, 3e-3, 0)?;
let pred: Vec<Vec<usize>> = test.iter().map(|f| net.transcribe(f, 8)).collect::<Result<_>>()?;
println!("loss {:.2} -> {:.2}", loss[0], loss[loss.len() - 1]);
let text = |v: &[usize]| v.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" ");
for i in 0..5 { println!("said {}   heard {}", text(&yte[i]), text(&pred[i])); }
println!("digit error rate on new recordings: {:.1}%", 100.0 * label_error_rate(&pred, &yte));
let lp = net.log_probs(&test[0])?;
nb::emit("p", &lp.chunks(11).map(|r| r.iter().map(|v| v.exp()).collect::<Vec<_>>()).collect::<Vec<_>>()); nb::emit("said", &text(&yte[0]));'''), py('''
p = np.array(rs["p"]).T; plt.figure(figsize=(10, 3)); plt.imshow(p, aspect="auto", origin="lower", cmap="Blues"); plt.yticks(range(11), ["(none)"] + list(range(10))); plt.xlabel("time step"); plt.title(f"What the network hears over time. Said: {rs['said']}"); plt.tight_layout(); plt.show()''')],
     ["Train on Jackson and Theo only and test on Nicolas.", "Ask for five digits in a row without retraining. Does it generalise?"], [("hidden", "Size of the network."), ("beam", "Alternatives followed while decoding."), ("epochs", "Passes over the recordings.")])

# ================================ 18 reinforcement learning ================================
GRID = '''// a map from a real photo: a small robot must cross the museum table without touching a coin
let photo = decode_png(&std::fs::read("../data/coins.png")?)?.to_grayscale().resize(192, 152);
let light = gaussian_blur(&photo, 16.0);
let flat = gaussian_blur(&Image::from_fn(192, 152, 1, |x, y, _| (photo.get(x, y, 0) - light.get(x, y, 0) + 0.5).clamp(0.0, 1.0)), 1.2);
let bin = threshold(&flat, otsu_threshold(&flat));
let (gw, gh, c) = (16, 12, 10); // 16 x 12 squares of 10 pixels
let covered = |s: usize| { let mut n = 0.0; for a in 0..c { for b in 0..c { n += bin.get(s % gw * c + a, s / gw * c + b, 0); } } n > 50.0 };
let pits: Vec<usize> = (0..gw * gh).filter(|&s| covered(s)).collect();
let mut env = GridWorld::new(gw, gh, pits.clone());
let walk = |env: &GridWorld, policy: &[usize]| { // follow the learned policy from the start
    let (mut s, mut path) = (0, vec![0]);
    while !env.is_terminal(s) && path.len() < 100 { s = env.transition(s, policy[s]).0; path.push(s); }
    path
};
'''
GRIDU = P + "use dsml::rl::{@U@};\nuse dsml::vision::{filter::{gaussian_blur, otsu_threshold, threshold}, png::decode_png, Image};\n\n" + GRID
GEMIT = '''let path = walk(&env, &policy);
println!("route: {} steps, {}", path.len() - 1, if *path.last().unwrap() == env.goal() { "reaches the goal" } else { "does NOT reach the goal" });
nb::emit("photo", &(0..120).map(|y| (0..160).map(|x| photo.get(x, y, 0)).collect::<Vec<_>>()).collect::<Vec<_>>());
nb::emit("pits", &pits); nb::emit("policy", &policy); nb::emit("path", &path); nb::emit("value", &value);'''
GPLOT = '''
v = np.array(rs["value"], float); v[rs["pits"]] = np.nan; fig, ax = plt.subplots(1, 2, figsize=(13, 4.6)); X, Y = np.meshgrid(np.arange(16), np.arange(12)); X, Y = X.ravel() * 10 + 5, Y.ravel() * 10 + 5
ax[0].imshow(rs["photo"], cmap="gray"); ax[0].plot(X[rs["path"]], Y[rs["path"]], color="#ff7f0e", lw=3); ax[0].set_title("learned route"); ax[1].imshow(v.reshape(12, 16), cmap="viridis", extent=[0, 160, 120, 0]); ax[1].set_title("value of each square, and the best move")
d = np.array([[0, -1], [1, 0], [0, 1], [-1, 0]])[rs["policy"]]; ok = np.array([i not in set(rs["pits"]) for i in range(192)]); ax[1].quiver(X[ok], Y[ok], d[ok, 0], -d[ok, 1], color="white", scale=32, width=0.003)
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()'''
CURVE = '''
r = np.array(rs["returns"]); k = @K@; plt.figure(figsize=(8, 3)); plt.plot(r, color="lightgrey"); plt.plot(np.arange(k - 1, len(r)), np.convolve(r, np.ones(k) / k, "valid"), label=f"average of {k}"); plt.xlabel("episode"); plt.ylabel("total reward"); plt.legend(); plt.tight_layout(); plt.show()'''
MAPNOTE = "## Cross the table\n\nThe photo is divided into 16 × 12 squares. Squares covered by a coin are pits: −1 and the episode ends. Reaching the bottom-right square gives +1, and every step costs 0.01."
for slug, title, api, what, good, bad, imp, code, st, tr in [
    ("value_iteration", "Value iteration", "rl::dp::value_iteration", "Computes how good every square is by repeatedly looking one step ahead, until nothing changes. The best move is then obvious.", "you know the rules of the world exactly and it is small.", "you do not know what an action will do (use Q-learning).", "dp::value_iteration", "let (value, policy) = value_iteration(&env, 0.97, 1e-6, 1000);\nenv.max_steps = 200;\n", [("gamma", "How much future rewards count (0 to 1)."), ("tol", "Stop when values change less than this.")], ["Set `gamma` to 0.8. What happens to the values far from the goal?", "Check that policy iteration gives the same route length."]),
    ("policy_iteration", "Policy iteration", "rl::dp::policy_iteration", "Starts with any plan, works out exactly how good it is, improves it everywhere, and repeats. It usually needs only a few rounds.", "you know the rules and the world is small.", "you do not know the rules.", "dp::policy_iteration", "let (value, policy) = policy_iteration(&env, 0.97, 100);\nenv.max_steps = 200;\n", [("gamma", "How much future rewards count."), ("max_iter", "Largest number of rounds.")], ["Limit `max_iter` to 1, 2, 3… How early is the route already the best one?", "When would you prefer value iteration?"]),
]:
    book(RL, slug, title, "dsml::" + api, what, good, bad, "coins", [md(MAPNOTE), rs(fill(GRIDU, U=imp + ", env::GridWorld") + code + GEMIT), py(GPLOT)], tr, st)
CFG = {"QLearning": "let cfg = TdConfig { episodes: 6000, alpha: 0.2, gamma: 0.97, eps_start: 1.0, eps_end: 0.05 };\n",
       "Sarsa": '''// SARSA counts its own random moves as part of the plan. With many of them, walking past coins looks too dangerous.
for (start, end) in [(1.0, 0.05), (0.1, 0.01)] {
    let c = TdConfig { episodes: 6000, alpha: @A@, gamma: 0.97, eps_start: start, eps_end: end };
    let (q, _) = train_td(&mut env.clone(), TdAlgo::Sarsa, &c, 0);
    let path = walk(&env, &greedy_policy(&q));
    println!("random moves from {:.0}% down to {:.0}%: {}", 100.0 * start, 100.0 * end, if *path.last().unwrap() == env.goal() { "crosses the table" } else { "learns to stay where it is safe" });
}
let cfg = TdConfig { episodes: 6000, alpha: @A@, gamma: 0.97, eps_start: 0.1, eps_end: 0.01 };
'''.replace("@A@", "0.1")}
for slug, title, algo, what, good, bad, tr in [
    ("q_learning", "Q-learning", "QLearning", "Learns by trial and error how good each action is in each situation. After every step it compares its old estimate with what really happened. It always learns about the *best* plan, even while it experiments.", "the world is small and its rules are unknown.", "there are too many situations for a table (use DQN).", ["Plot the learning curve for a learning rate of 0.05 and of 0.9.", "How often does the agent fall into a pit during training? Would that be acceptable for a real robot?"]),
    ("sarsa", "SARSA", "Sarsa", "Like Q-learning, but it learns about the plan it *actually follows*, including its own random experiments. It therefore keeps a safer distance from danger while it learns.", "mistakes during training are costly.", "you want the theoretically best plan as fast as possible.", ["Compare the route with Q-learning. Does SARSA keep farther away from the coins?", "Find the largest exploration rate at which SARSA still dares to cross."]),
]:
    book(RL, slug, title, "dsml::rl::tabular::{train_td, TdAlgo::%s}" % algo, what, good, bad, "coins", [md(MAPNOTE + "\n\nThe agent does not know the map. It has to discover it by moving around."), rs(fill(GRIDU, U="env::GridWorld, tabular::{greedy_policy, train_td, TdAlgo, TdConfig}") + ('''env.max_steps = 200;
@CFG@let (q, returns) = train_td(&mut env, TdAlgo::%s, &cfg, 0);
let avg = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
println!("average reward: first 200 episodes {:.2}, last 200 episodes {:.2}", avg(&returns[..200]), avg(&returns[returns.len() - 200..]));
let policy = greedy_policy(&q);
let value: Vec<f32> = q.iter().map(|a| a.iter().cloned().fold(f32::MIN, f32::max)).collect();
nb::emit("returns", &returns);
''' % algo).replace("@CFG@", CFG[algo]) + GEMIT), py(GPLOT), py(fill(CURVE, K=100))], tr, [("alpha", "Learning rate: how far to move towards new evidence."), ("gamma", "How much future rewards count."), ("eps_start / eps_end", "Share of random actions at the beginning and at the end."), ("episodes", "Number of attempts.")])
book(RL, "dyna_q", "Dyna-Q", "dsml::rl::model_based::dyna_q", "Q-learning with a memory. It remembers what happened after each move and *replays* remembered moves between real steps, so it needs far fewer real attempts.", "real experience is slow or expensive.", "the world keeps changing: the memory becomes wrong.", "coins",
     [md(MAPNOTE + "\n\nHow many attempts does the agent need with and without replaying?"), rs(fill(GRIDU, U="env::GridWorld, model_based::{dyna_q, DynaConfig}") + '''env.max_steps = 200;
let mut out = vec![];
let mut best = vec![];
for planning in [0, 5, 50] {
    let cfg = DynaConfig { alpha: 0.2, gamma: 0.97, epsilon: 0.1, episodes: 600, planning_steps: planning };
    let (q, returns) = dyna_q(&mut env.clone(), &cfg, 0);
    let good = returns.windows(20).position(|w| w.iter().sum::<f32>() / 20.0 > 0.3).map(|i| (i + 20).to_string()).unwrap_or("more than 600".into());
    println!("{planning:>2} replayed moves per real move: average reward above 0.3 after {good} attempts");
    out.push((planning, returns));
    best = q;
}
let policy = dsml::rl::tabular::greedy_policy(&best);
let value: Vec<f32> = best.iter().map(|a| a.iter().cloned().fold(f32::MIN, f32::max)).collect();
nb::emit("out", &out);
''' + GEMIT), py('''
plt.figure(figsize=(8, 3))
for p, r in rs["out"]: plt.plot(np.convolve(r, np.ones(30) / 30, "valid"), label=f"{p} replayed moves")
plt.xlabel("attempt"); plt.ylabel("reward (average of 30)"); plt.legend(); plt.tight_layout(); plt.show()'''), py(GPLOT)],
     ["Try 200 replayed moves. Do you still gain?", "What would go wrong if somebody moved a coin after 300 attempts?"], [("planning_steps", "Replayed moves per real move."), ("epsilon", "Share of random actions."), ("alpha", "Learning rate.")])
for slug, title, strat, what, good, bad, st, tr in [
    ("bandit_epsilon_greedy", "Bandits: epsilon-greedy", "EpsilonGreedy(0.1)", "Picks the option that looks best so far, but tries a random one now and then.", "you want the simplest thing that works.", "every wrong try is expensive: it never stops experimenting.", [("epsilon", "Share of random tries.")], ["Compare epsilon 0.01, 0.1 and 0.5.", "Why does the regret grow in a straight line in the long run?"]),
    ("bandit_ucb1", "Bandits: UCB1", "Ucb1", "Gives every option a bonus for being little explored, then picks the highest total. It is optimistic about what it does not know.", "you want guarantees and no settings to tune.", "there are many options and little time: its bonus is generous, so it explores a lot.", [], ["UCB1 looks slow here. Run 100,000 checks: does it catch up?", "Which option would UCB1 try most often at the start?"]),
    ("bandit_thompson_sampling", "Bandits: Thompson sampling", "Thompson", "Keeps a belief about every option, draws one random guess from each belief, and picks the highest. Uncertain options get chances, bad ones fade away.", "you run online experiments such as headline tests.", "rewards arrive very late or change over time.", [], ["Run it with ten seeds. How much does the result vary?", "Add a new keyword halfway through. How would you start its belief?"]),
]:
    book(RL, slug, title, "dsml::rl::bandit::{run_bandit, Strategy::%s}" % strat.split("(")[0], what, good, bad, "sms", [md("## Which keyword catches the most spam?\n\nAn inspector may check one message at a time and wants to find as much spam as possible. For each check, they choose a keyword and get a random message that contains it. The success rates below come from the real data; the inspector does not know them.\n\n**Regret** is the number of catches lost compared with always using the best keyword."),
        rs(P + "use dsml::rl::{bandit::{run_bandit, Strategy}, env::Bandit};\n\n" + '''let raw = std::fs::read_to_string("../data/sms_spam.tsv")?;
let sms: Vec<(bool, String)> = raw.lines().filter_map(|l| l.split_once('\\t')).map(|(l, t)| (l == "spam", t.to_lowercase())).collect();
let words = ["love", "call", "free", "text", "win", "today"];
let probs: Vec<f64> = words.iter().map(|w| { let m: Vec<bool> = sms.iter().filter(|(_, t)| t.split(|c: char| !c.is_alphanumeric()).any(|x| x == *w)).map(|(s, _)| *s).collect(); m.iter().filter(|s| **s).count() as f64 / m.len() as f64 }).collect();
for (w, p) in words.iter().zip(&probs) { println!("{w:<6} {:.0}%% of the messages are spam", 100.0 * p); }
let bandit = Bandit { probs: probs.clone() };
let steps = 3000;
let average = |s: Strategy| { let mut a = vec![0.0; steps]; for seed in 0..50 { for (x, r) in a.iter_mut().zip(run_bandit(&bandit, s, steps, seed)) { *x += r / 50.0; } } a };
let mine = average(Strategy::%s);
let blind = bandit.best() - probs.iter().sum::<f64>() / probs.len() as f64;
println!("catches lost in {steps} checks: {:.0}; choosing at random would lose {:.0}", mine[steps - 1], blind * steps as f64);
nb::emit("this", &mine); nb::emit("random", &(0..steps).map(|i| blind * i as f64).collect::<Vec<_>>());
nb::emit("others", &[("epsilon-greedy", Strategy::EpsilonGreedy(0.1)), ("UCB1", Strategy::Ucb1), ("Thompson", Strategy::Thompson)].map(|(n, s)| (n.to_string(), average(s))).to_vec());''' % strat), py('''
plt.figure(figsize=(8, 3.6)); plt.plot(rs["random"], "k:", label="random choice")
for n, r in rs["others"]: plt.plot(r, color="lightgrey"); plt.text(3010, r[-1], n, color="grey", va="center")
plt.plot(rs["this"], lw=2.5, color="#c44e52", label="this notebook"); plt.ylim(0, 1.6 * max(r[-1] for _, r in rs["others"])); plt.xlabel("checks"); plt.ylabel("catches lost (average of 50 runs)"); plt.legend(loc="upper left"); plt.tight_layout(); plt.show()''')], tr, st)
CART = P + "use dsml::rl::{@U@, env::{rollout, CartPole}};\n\n" + '''let mut rng = Rng::new(0);
let score = |act: &dyn Fn(&[f32]) -> usize, rng: &mut Rng| (0..20).map(|_| rollout(&mut CartPole::default(), |o| act(o), rng)).sum::<f32>() / 20.0;
println!("random moves keep the pole up for {:.0} steps", { let mut r2 = Rng::new(9); (0..50).map(|_| rollout(&mut CartPole::default(), |_| r2.gen_range(2), &mut rng)).sum::<f32>() / 50.0 });
let start = std::time::Instant::now();
@TRAIN@
println!("trained in {:.0} s", start.elapsed().as_secs_f32());
println!("after training: {:.0} steps on average over 20 games (the limit is {})", score(&|o| @ACT@, &mut rng), CartPole::default().max_steps);
nb::emit("returns", &returns);'''
CARTN = "## Balance a pole on a cart\n\nPush left or right so that the pole does not fall. Every step upright earns 1 point. The agent sees position, speed, angle and angular speed."
for slug, title, api, what, good, bad, imp, train, act, st, tr in [
    ("reinforce", "REINFORCE (policy gradient)", "rl::policy_gradient::Reinforce", "Plays whole games and then makes the moves of good games more likely and those of bad games less likely.", "you want the simplest policy method, for learning.", "you care about efficiency: its learning signal is very noisy.", "policy_gradient::Reinforce", "let mut agent = Reinforce::new(4, 2, 32, 5e-3, 0);\nlet mut env = CartPole::default();\nlet returns: Vec<f32> = (0..500).map(|_| agent.train_episode(&mut env, &mut rng)).collect();", "agent.act_greedy(o)", [("lr", "Step size."), ("gamma", "How much future rewards count."), ("entropy_coef", "Encourages variety in the moves.")], ["Change the seed. How different are the learning curves?", "Set `entropy_coef` to 0."]),
    ("dqn", "Deep Q-network (DQN)", "rl::dqn::Dqn", "Q-learning with a neural network instead of a table. It stores past moves and learns from random samples of them, and it compares itself with a slightly older copy, so that it does not chase its own tail.", "there are many situations but only a few possible actions.", "actions are continuous (use SAC).", "dqn::{Dqn, DqnConfig}", "let mut agent = Dqn::new(4, 2, DqnConfig::default(), 0);\nlet mut env = CartPole::default();\nlet returns: Vec<f32> = (0..350).map(|_| agent.train_episode(&mut env, &mut rng)).collect();", "agent.act_greedy(o)", [("buffer", "How many past moves to remember."), ("target_sync", "How often to refresh the older copy."), ("eps_decay_steps", "How quickly to stop experimenting."), ("batch_size", "Moves per learning step.")], ["Set `target_sync` to 1. Does learning become unstable?", "Shrink the memory to 200 moves."]),
    ("a2c", "Advantage actor–critic (A2C)", "rl::actor_critic::A2c", "Two networks work together: the actor chooses moves, the critic judges situations. The actor learns from \"better or worse than expected\" instead of the raw score, which is far less noisy.", "you can play many games quickly.", "samples are expensive: it uses each move only once.", "actor_critic::{A2c, Collector}", "let mut agent = A2c::new(4, 2, 64, 1e-3, 0);\nlet mut games = Collector::new(CartPole::default(), &mut rng);\nlet returns = agent.learn(&mut games, 200_000, &mut rng);", "agent.net.act_greedy(o)", [("n_steps", "Moves between two updates."), ("gae_lambda", "Balance between noise and bias."), ("entropy_coef", "Encourages variety.")], ["PPO gets there with 80,000 steps. How far does A2C get with that many?", "Raise the learning rate to 0.02."]),
    ("ppo", "Proximal policy optimisation (PPO)", "rl::actor_critic::Ppo", "Actor–critic with a safety belt: it reuses each batch of games several times but refuses to change its behaviour too much at once. It is sturdy and widely used.", "you need a dependable default.", "samples are extremely expensive (look at SAC or model-based methods).", "actor_critic::{Collector, Ppo}", "let mut agent = Ppo::new(4, 2, 64, 3e-3, 0);\nlet mut games = Collector::new(CartPole::default(), &mut rng);\nlet returns = agent.learn(&mut games, 80_000, &mut rng);", "agent.net.act_greedy(o)", [("clip", "Largest allowed change per update."), ("epochs", "How often to reuse each batch."), ("n_steps", "Moves per batch.")], ["Set `clip` to 10, which switches the safety belt off.", "How few steps are enough to solve the task?"]),
]:
    book(RL, slug, title, "dsml::" + api, what, good, bad, "simulator", [md(CARTN), rs(fill(CART, U=imp, TRAIN=train, ACT=act)), py(fill(CURVE, K=20))], tr, st)
CONT = "## Hold a weight at the centre\n\nA small weight on a line is pushed left or right with adjustable force. The reward is minus the distance from the centre, so 0 is perfect and more negative is worse."
book(RL, "soft_actor_critic", "Soft actor–critic (SAC)", "dsml::rl::continuous::Sac", "Learns smooth, adjustable actions and is rewarded for staying a little unpredictable, which keeps it exploring. It reuses old experience, so it needs fewer samples than PPO.", "actions are continuous: steering, force, dosage.", "actions are a few buttons.", "simulator",
     [md(CONT), rs(P + '''use dsml::rl::continuous::{rollout_continuous, ContinuousEnv, PointMass, Sac, SacConfig};

let mut rng = Rng::new(0);
let mut agent = Sac::new(1, 1, SacConfig { warmup: 300, ..Default::default() }, 1);
let test = |a: &Sac, rng: &mut Rng| (0..20).map(|_| rollout_continuous(&mut PointMass::default(), |o| a.act_deterministic(o), rng)).sum::<f32>() / 20.0;
println!("before training: total reward {:.2}", test(&agent, &mut rng));
let mut returns = vec![];
for part in 1..=6 {
    agent.learn(&mut PointMass::default(), 500, &mut rng);
    let r = test(&agent, &mut rng);
    println!("after {:>4} steps: {r:.2}", part * 500);
    returns.push((part * 500, r));
}
let mut env = PointMass::default();
let mut obs = env.reset(&mut rng);
let mut path = vec![(obs[0], 0.0)];
loop { let a = agent.act_deterministic(&obs); let s = env.step(&a, &mut rng); path.push((s.obs[0], a[0])); if s.done { break; } obs = s.obs; }
nb::emit("returns", &returns); nb::emit("path", &path);'''), py('''
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2)); ax[0].plot(*zip(*rs["returns"]), "o-"); ax[0].set_xlabel("training steps"); ax[0].set_ylabel("total reward"); p, a = zip(*rs["path"]); ax[1].plot(p, label="position"); ax[1].step(range(len(a)), a, label="push"); ax[1].axhline(0, color="k", lw=0.7); ax[1].legend(); ax[1].set_xlabel("step"); plt.tight_layout(); plt.show()''')],
     ["Swap in the harder `Pendulum` and train longer.", "Turn `auto_alpha` off and set `init_alpha` to 1. What does too much randomness do?"], [("warmup", "Random steps before learning starts."), ("tau", "Speed at which the reference copy follows."), ("auto_alpha", "Adjust the amount of randomness automatically.")])
book(RL, "model_based_planning", "Model-based control with CEM planning", "dsml::rl::model_based::{mbrl, CemPlanner, PolyDynamics}", "First learns how the world reacts, then plans inside that learned model: it imagines hundreds of action sequences, keeps the best, and refines them. Only the first action is carried out before it plans again.", "real trials are precious and the world is fairly regular.", "the world is hard to predict: plans then exploit errors of the model.", "simulator",
     [md(CONT + "\n\nWatch how few real games are needed: eight random ones to learn the rules, then planning."), rs(P + '''use dsml::rl::{continuous::PointMass, model_based::{mbrl, CemPlanner, MbrlConfig, PolyDynamics}};

let mut planner = CemPlanner::default();
planner.horizon = 8; // look 8 steps ahead
planner.population = 100;
let cfg = MbrlConfig { random_episodes: 8, mpc_episodes: 6, explore_std: 0.0, planner };
let mut model = PolyDynamics::new(1e-4);
let reward = |_: &[f32], _: &[f32], next: &[f32]| -next[0].abs();
let (returns, data) = mbrl(&mut PointMass::default(), &mut model, &cfg, Some(&reward), 3);
println!("{} real steps in total", data.len());
println!("error of the learned model, one step ahead: {:.1e}", model.obs_mse(&data));
let mut random = vec![0.0f32];
for t in &data { *random.last_mut().unwrap() += t.reward; if t.done && random.len() < 8 { random.push(0.0); } else if t.done { break; } }
println!("random games: {:.1} on average; planned games: {:.1}", random.iter().sum::<f32>() / 8.0, returns.iter().sum::<f32>() / returns.len() as f32);
nb::emit("random", &random); nb::emit("planned", &returns);'''), py('''
a, b = rs["random"], rs["planned"]; plt.figure(figsize=(8, 3)); plt.bar(range(len(a)), a, color="lightgrey", label="random"); plt.bar(range(len(a), len(a) + len(b)), b, color="#c44e52", label="planned"); plt.xlabel("game"); plt.ylabel("total reward (0 = perfect)"); plt.legend(); plt.tight_layout(); plt.show()''')],
     ["Give it only one random game.", "Look 1 step ahead instead of 8."], [("horizon", "Steps to look ahead."), ("population", "Plans imagined per round."), ("elites", "Plans that survive a round."), ("random_episodes", "Real games used to learn the rules.")])
