from nblib import md, py, rs, main

cells = [
    md("""## 1. A CLIP-style dual encoder
Two encoders map "images" (here: noisy feature vectors for a colour and a shape) and captions
(hashed text features) into one embedding space, trained with the symmetric contrastive (InfoNCE)
loss. The trained model is used for cross-modal retrieval and zero-shot classification with
prompts it never saw during training."""),
    rs(r'''
use dsml::core::Rng;
use dsml::multimodal::contrastive::DualEncoder;
use dsml::multimodal::text::hash_features;
use dsml::multimodal::retrieval::{cosine_matrix, recall_at_k, mean_reciprocal_rank};

let colours = ["red", "green", "blue", "yellow"];
let shapes = ["circle", "square", "triangle"];
let mut rng = Rng::new(0);
let (mut img, mut txt, mut colour_of) = (vec![], vec![], vec![]);
for i in 0..360 {
    let (c, s) = (i % 4, (i / 4) % 3);
    let mut f = [0.0f32; 7];
    f[c] = 1.0;
    f[4 + s] = 1.0;
    img.extend(f.iter().map(|v| v + 0.1 * rng.normal() as f32));
    txt.extend(hash_features(&format!("a photo of a {} {}", colours[c], shapes[s]), 64));
    colour_of.push(c);
}
let mut model = DualEncoder::new(7, 64, 64, 16, 1);
let losses = model.fit(&img, &txt, 40, 32, 3e-3, 2)?;
println!("contrastive loss {:.3} -> {:.3}", losses[0], losses.last().unwrap());

// retrieval among the 12 distinct colour/shape concepts
let (ea, eb) = (model.embed_a(&img[..12 * 7])?, model.embed_b(&txt[..12 * 64])?);
let sim = cosine_matrix(&ea, &eb, 16);
println!("image -> caption retrieval: recall@1 {:.2}, recall@3 {:.2}, MRR {:.2}", recall_at_k(&sim, 1), recall_at_k(&sim, 3), mean_reciprocal_rank(&sim));

// zero-shot colour classification with new prompt wording
let prompts: Vec<String> = colours.iter().map(|c| format!("something {c}")).collect();
let prompt_refs: Vec<&str> = prompts.iter().map(|s| s.as_str()).collect();
let (pred, _) = model.zero_shot(&img, &prompt_refs)?;
let acc = pred.iter().zip(&colour_of).filter(|(a, b)| a == b).count() as f32 / pred.len() as f32;
println!("zero-shot colour accuracy with prompts like {:?}: {acc:.3} (chance 0.25)", prompts[0]);
nb::emit("sim", &sim);
nb::emit("loss", &losses);
'''),
    py(r'''
labels = [f"{c} {s}" for s in ["circle", "square", "triangle"] for c in ["red", "green", "blue", "yellow"]]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(rs["loss"]); ax[0].set_xlabel("epoch"); ax[0].set_title("InfoNCE loss")
im = ax[1].imshow(rs["sim"], cmap="viridis"); ax[1].set_title("image/caption cosine similarity")
ax[1].set_yticks(range(12)); ax[1].set_yticklabels(labels, fontsize=7); ax[1].set_xticks([])
plt.colorbar(im); plt.tight_layout(); plt.show()
'''),
    md("""## 2. Early and late fusion
Two "modalities" each see one of the two factors that decide the label. Early fusion concatenates features before one
model; late fusion averages the probabilities of one model per modality."""),
    rs(r'''
use dsml::core::{Estimator, Matrix};
use dsml::multimodal::fusion::{early_fusion, late_fusion};
use dsml::learn::linear::LogisticRegression;

// the label depends on two hidden factors; modality A sees one of them, modality B the other
let mut rng = dsml::core::Rng::new(3);
let (u, v): (Vec<f64>, Vec<f64>) = (0..1200).map(|_| (rng.normal(), rng.normal())).unzip();
let y: Vec<f64> = u.iter().zip(&v).map(|(a, b)| (a + b > 0.0) as u8 as f64).collect();
let a = Matrix::from_fn(1200, 4, |i, j| u[i] * (1.0 + j as f64 * 0.2) + 0.8 * rng.normal());
let b = Matrix::from_fn(1200, 4, |i, j| v[i] * (1.0 + j as f64 * 0.2) + 0.8 * rng.normal());
let (tr, te): (Vec<usize>, Vec<usize>) = ((0..900).collect(), (900..1200).collect());
let fit_score = |m: &Matrix| -> dsml::core::Result<(f64, Matrix)> {
    let mut clf = LogisticRegression::default();
    clf.fit(&m.select_rows(&tr), &tr.iter().map(|&i| y[i]).collect::<Vec<_>>())?;
    let yt: Vec<f64> = te.iter().map(|&i| y[i]).collect();
    Ok((clf.score(&m.select_rows(&te), &yt)?, clf.predict_proba(&m.select_rows(&te))?))
};
let (sa, pa) = fit_score(&a)?;
let (sb, pb) = fit_score(&b)?;
let (se, _) = fit_score(&early_fusion(&[&a, &b])?)?;
let fused = late_fusion(&[&pa, &pb], &[0.5, 0.5])?;
let late_pred: Vec<f64> = (0..fused.nrows()).map(|i| if fused.get(i, 1) > fused.get(i, 0) { 1.0 } else { 0.0 }).collect();
let sl = late_pred.iter().zip(&te).filter(|(p, &i)| **p == y[i]).count() as f64 / te.len() as f64;
println!("modality A only {sa:.3} | modality B only {sb:.3} | early fusion {se:.3} | late fusion {sl:.3}");
'''),
]

main("14_multimodal", "Multimodal learning",
     """`dsml::multimodal`: CLIP-style contrastive dual encoders, cross-modal retrieval metrics, zero-shot
classification, and early/late fusion.""", cells)
