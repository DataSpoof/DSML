from nblib import md, py, rs, main

cells = [
    md("""## 1. VAE, GAN and diffusion on 2-D data
All three models learn the two-moons distribution. Their samples are compared with the real data
using the Fréchet distance (the statistic behind FID; lower is better).

The VAE uses a unit-variance Gaussian likelihood. On data of this scale the KL term then dominates
and the posterior collapses (with `beta = 1` its samples score worse than plain noise), so the
cells set `beta = 0.03`, which is the same as assuming smaller observation noise."""),
    rs(r'''
use dsml::core::Matrix;
use dsml::generative::{vae::Vae, gan::Gan, diffusion::Ddpm};
use dsml::evaluation::generative::frechet_distance;

let (x, _) = dsml::data::datasets::make_moons(1000, 0.05, 0);
let data: Vec<f32> = x.as_slice().iter().map(|&v| v as f32).collect();
let to_m = |s: &[f32]| Matrix::from_vec(s.len() / 2, 2, s.iter().map(|&v| v as f64).collect()).unwrap();
let n = 600;

let t = std::time::Instant::now();
let mut vae = Vae::new(2, 64, 2, 0);
vae.beta = 0.03; // see the note above
let vl = vae.fit(&data, 200, 64, 3e-3, 0)?;
let vs = vae.sample(n, 1)?;
println!("VAE  trained in {:>5.1}s, loss {:.3} -> {:.3}", t.elapsed().as_secs_f32(), vl[0], vl.last().unwrap());

let t = std::time::Instant::now();
let mut gan = Gan::new(2, 8, 64, 0);
let gh = gan.fit(&data, 3000, 64, 1e-3, 0)?;
let gs = gan.sample(n, 1);
println!("GAN  trained in {:>5.1}s, final D loss {:.3}, G loss {:.3}", t.elapsed().as_secs_f32(), gh.d_loss.last().unwrap(), gh.g_loss.last().unwrap());

let t = std::time::Instant::now();
let mut ddpm = Ddpm::new(2, 128, 100, 0);
let dl = ddpm.fit(&data, 4000, 128, 2e-3, 0)?;
let ds = ddpm.sample(n, 1);
println!("DDPM trained in {:>5.1}s, loss {:.3} -> {:.3}", t.elapsed().as_secs_f32(), dl[0], dl.last().unwrap());

let real = to_m(&data[..2 * n]);
let noise: Vec<f32> = { let mut r = dsml::core::Rng::new(3); (0..2 * n).map(|_| r.normal() as f32).collect() };
for (name, s) in [("Gaussian noise (baseline)", &noise), ("VAE", &vs), ("GAN", &gs), ("DDPM", &ds)] {
    println!("Fréchet distance to the real data, {name:<26} {:.4}", frechet_distance(&real, &to_m(s))?);
}
nb::emit("real", &data[..2 * n]);
nb::emit("vae", &vs);
nb::emit("gan", &gs);
nb::emit("ddpm", &ds);
'''),
    py(r'''
fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), sharex=True, sharey=True)
for a, k in zip(ax, ["real", "vae", "gan", "ddpm"]):
    p = np.array(rs[k]).reshape(-1, 2)
    a.scatter(p[:, 0], p[:, 1], s=3, alpha=0.6); a.set_title(k.upper() if k != "real" else "real data")
ax[0].set_xlim(-1.5, 2.5); ax[0].set_ylim(-1, 1.5); plt.tight_layout(); plt.show()
'''),
    md("""## 2. The VAE latent space
The encoder maps points to a 2-D latent space; decoding a straight line in latent space walks
along the data manifold."""),
    rs(r'''
use dsml::generative::vae::Vae;
let (x, y) = dsml::data::datasets::make_moons(800, 0.05, 0);
let data: Vec<f32> = x.as_slice().iter().map(|&v| v as f32).collect();
let mut vae = Vae::new(2, 64, 2, 0);
vae.beta = 0.03; // see the note above
vae.fit(&data, 200, 64, 3e-3, 0)?;
let z: Vec<Vec<f32>> = data.chunks(2).map(|p| vae.encode(p)).collect::<Result<_, _>>()?;
let path: Vec<Vec<f32>> = (0..20).map(|i| { let t = -2.0 + 4.0 * i as f32 / 19.0; vae.decode(&[t, 0.0]) }).collect::<Result<_, _>>()?;
nb::emit("z", &z);
nb::emit("labels", &y);
nb::emit("path", &path);
println!("encoded {} points", z.len());
'''),
    py(r'''
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
z = np.array(rs["z"]); ax[0].scatter(z[:, 0], z[:, 1], c=rs["labels"], s=4, cmap="coolwarm"); ax[0].set_title("latent codes (colour = moon)")
p = np.array(rs["path"]); ax[1].plot(p[:, 0], p[:, 1], "o-"); ax[1].set_title("decoded line z1 in [-2, 2], z2 = 0")
plt.tight_layout(); plt.show()
'''),
    md("## 3. Image-quality metrics and an n-gram language model"),
    rs(r'''
use dsml::evaluation::generative::{psnr, ssim};
use dsml::generative::ngram::NGramLm;

let clean: Vec<f64> = (0..256).map(|i| ((i % 16) as f64 / 15.0 * 3.0).sin().abs()).collect();
let mut rng = dsml::core::Rng::new(0);
for sigma in [0.01, 0.05, 0.2] {
    let noisy: Vec<f64> = clean.iter().map(|v| v + sigma * rng.normal()).collect();
    println!("noise {sigma:<5} PSNR {:>5.1} dB  SSIM {:.3}", psnr(&clean, &noisy, 1.0), ssim(&clean, &noisy, 1.0));
}

let text = "the cat sat on the mat . the dog sat on the rug . the cat chased the dog . a dog chased a cat .";
let sents: Vec<Vec<String>> = text.split(" . ").map(|s| s.split(' ').map(String::from).collect()).collect();
let mut lm = NGramLm::new(2);
lm.fit(&sents);
println!("P(sat | cat) = {:.3}, P(rug | the) = {:.3}", lm.prob(&["cat".into()], "sat"), lm.prob(&["the".into()], "rug"));
println!("perplexity on the training text {:.2}", lm.perplexity(&sents));
for seed in 0..3 { println!("sample: {}", lm.generate(&["the".to_string()], 7, 1.0, seed)?.join(" ")); }
'''),
]

main("09_generative", "Generative models",
     """`dsml::generative`: variational autoencoders, GANs, denoising diffusion (DDPM) and n-gram language
models, with generative-model metrics from `dsml::evaluation::generative`.""", cells)
