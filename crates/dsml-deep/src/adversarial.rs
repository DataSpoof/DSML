//! Gradient attacks on neural networks, training against them, and backdoor detection.
//!
//! * [`fgsm`] and [`pgd`] change inputs within ±ε to make a network fail (Goodfellow et al. 2015; Madry et
//!   al. 2018). [`robust_accuracy`] measures how well a network holds up.
//! * [`train_step`] trains on attacked inputs, the most dependable defence known.
//! * [`find_backdoors`] searches for a small patch that sends every input to one class
//!   (Neural Cleanse, Wang et al. 2019).
//!
//! Good accuracy under PGD shows resistance to this attack, not to every attack. Several
//! restarts and more steps make the test stricter.
//!
//! `forward` maps parameters and a batch of inputs `[n, ...]` to logits `[n, classes]`.

use crate::optim::{Adam, Optimizer};
use crate::params::{Bound, ParamStore};
use dsml_core::{DsmlError, Result, Rng};
use dsml_tensor::{Tape, Tensor, Var};

/// How far and how hard to attack.
#[derive(Clone, Copy, Debug)]
pub struct Attack {
    /// Largest change of any input value.
    pub epsilon: f32,
    pub steps: usize,
    /// Change per step; 2.5·ε/steps is customary.
    pub step_size: f32,
    /// Independent random starting points; the most damaging result per example counts.
    pub restarts: usize,
    /// Valid range of input values.
    pub range: (f32, f32),
}

impl Attack {
    /// 20 steps and one random start, for inputs between 0 and 1.
    pub fn new(epsilon: f32) -> Self {
        Attack {
            epsilon,
            steps: 20,
            step_size: 2.5 * epsilon / 20.0,
            restarts: 1,
            range: (0.0, 1.0),
        }
    }
    fn check(&self, x: &Tensor, y: &[usize]) -> Result<()> {
        if !(self.epsilon >= 0.0 && self.epsilon.is_finite() && self.range.0 < self.range.1) {
            return Err(DsmlError::invalid("epsilon or the value range is invalid"));
        }
        if x.shape.first() != Some(&y.len()) || y.is_empty() {
            return Err(DsmlError::shape(
                "attack",
                y.len(),
                x.shape.first().copied().unwrap_or(0),
            ));
        }
        Ok(())
    }
}

/// Gradient of the loss with respect to the inputs.
fn input_gradient<F>(ps: &ParamStore, forward: &F, x: &Tensor, y: &[usize]) -> Tensor
where
    F: for<'t> Fn(&Bound<'t>, Var<'t>) -> Var<'t>,
{
    let tape = Tape::new();
    let p = ps.bind_frozen(&tape);
    let v = tape.leaf(x.clone());
    let g = tape.backward(forward(&p, v).cross_entropy(y, None));
    g.get(v).cloned().unwrap_or_else(|| Tensor::zeros(&x.shape))
}

fn logits<F>(ps: &ParamStore, forward: &F, x: &Tensor) -> Tensor
where
    F: for<'t> Fn(&Bound<'t>, Var<'t>) -> Var<'t>,
{
    let tape = Tape::new();
    let p = ps.bind_frozen(&tape);
    forward(&p, tape.constant(x.clone())).value()
}

/// Move `x` along the sign of `g`, staying within ε of `origin` and in the valid range.
fn step(x: &mut Tensor, origin: &Tensor, g: &Tensor, size: f32, a: &Attack) {
    for ((v, o), g) in x.data.iter_mut().zip(&origin.data).zip(&g.data) {
        let s = if *g == 0.0 { 0.0 } else { g.signum() };
        *v = (*v + size * s)
            .clamp(o - a.epsilon, o + a.epsilon)
            .clamp(a.range.0, a.range.1);
    }
}

/// Fast gradient sign method: one step of size ε.
pub fn fgsm<F>(ps: &ParamStore, forward: F, x: &Tensor, y: &[usize], a: &Attack) -> Result<Tensor>
where
    F: for<'t> Fn(&Bound<'t>, Var<'t>) -> Var<'t>,
{
    a.check(x, y)?;
    let g = input_gradient(ps, &forward, x, y);
    let mut out = x.clone();
    step(&mut out, x, &g, a.epsilon, a);
    Ok(out)
}

/// Projected gradient descent: many small steps from random starting points. Returns, for every
/// example, the attempt that fooled the network, or else the last one.
pub fn pgd<F>(
    ps: &ParamStore,
    forward: F,
    x: &Tensor,
    y: &[usize],
    a: &Attack,
    rng: &mut Rng,
) -> Result<Tensor>
where
    F: for<'t> Fn(&Bound<'t>, Var<'t>) -> Var<'t>,
{
    a.check(x, y)?;
    let width = x.numel() / y.len();
    let mut best = x.clone();
    let mut fooled = vec![false; y.len()];
    for _ in 0..a.restarts.max(1) {
        let mut adv = x.clone();
        for v in &mut adv.data {
            let shift = rng.uniform(-1.0, 1.0) as f32 * a.epsilon;
            *v = (*v + shift).clamp(a.range.0, a.range.1);
        }
        for _ in 0..a.steps {
            let g = input_gradient(ps, &forward, &adv, y);
            step(&mut adv, x, &g, a.step_size, a);
        }
        let pred = logits(ps, &forward, &adv).argmax_last();
        for i in 0..y.len() {
            if !fooled[i] {
                fooled[i] = pred[i] != y[i];
                let at = i * width..(i + 1) * width;
                best.data[at.clone()].copy_from_slice(&adv.data[at]);
            }
        }
    }
    Ok(best)
}

/// Accuracy on clean inputs and on inputs attacked with [`pgd`].
pub fn robust_accuracy<F>(
    ps: &ParamStore,
    forward: F,
    x: &Tensor,
    y: &[usize],
    a: &Attack,
    rng: &mut Rng,
) -> Result<(f64, f64)>
where
    F: for<'t> Fn(&Bound<'t>, Var<'t>) -> Var<'t>,
{
    let score = |x: &Tensor| {
        let p = logits(ps, &forward, x).argmax_last();
        p.iter().zip(y).filter(|(a, b)| a == b).count() as f64 / y.len() as f64
    };
    a.check(x, y)?;
    let clean = score(x);
    // examples that are wrong already count as wrong under attack
    let right = logits(ps, &forward, x).argmax_last();
    let adv = logits(ps, &forward, &pgd(ps, &forward, x, y, a, rng)?).argmax_last();
    let robust = (0..y.len())
        .filter(|&i| right[i] == y[i] && adv[i] == y[i])
        .count();
    Ok((clean, robust as f64 / y.len() as f64))
}

/// One optimiser step on the attacked version of a batch (adversarial training). Returns the loss.
pub fn train_step<F>(
    ps: &mut ParamStore,
    opt: &mut dyn Optimizer,
    forward: F,
    x: &Tensor,
    y: &[usize],
    a: &Attack,
    rng: &mut Rng,
) -> Result<f32>
where
    F: for<'t> Fn(&Bound<'t>, Var<'t>) -> Var<'t>,
{
    let adv = pgd(ps, &forward, x, y, a, rng)?;
    let tape = Tape::new();
    let p = ps.bind(&tape);
    let loss = forward(&p, tape.constant(adv)).cross_entropy(y, None);
    let value = loss.item();
    opt.step(ps, &p.grads(&tape.backward(loss)));
    Ok(value)
}

/// What [`find_backdoors`] found for one class.
#[derive(Clone, Debug)]
pub struct Trigger {
    pub class: usize,
    /// Size of the smallest patch that sends (almost) every input to this class: the sum of its mask,
    /// where 1 means that one input value is replaced completely.
    pub size: f64,
    /// Share of the inputs that the patch sends to this class.
    pub success: f64,
    /// How many robust standard deviations the patch is smaller than the typical one.
    pub anomaly: f64,
    /// A patch this much smaller than those of the other classes suggests a backdoor.
    pub suspicious: bool,
    pub mask: Vec<f32>,
    pub pattern: Vec<f32>,
}

/// Look for backdoors with a sample of clean inputs `x` (`[n, ...]`, values in `range`). For every class
/// it searches for the smallest patch that turns all inputs into that class. A backdoor is a
/// shortcut, so its class needs a much smaller patch than the others.
///
/// It needs at least four classes to know what is normal, and misses triggers that are not much smaller
/// than an honest change of class: large ones, or any trigger when the inputs themselves are tiny.
pub fn find_backdoors<F>(
    ps: &ParamStore,
    forward: F,
    x: &Tensor,
    classes: usize,
    range: (f32, f32),
    steps: usize,
) -> Result<Vec<Trigger>>
where
    F: for<'t> Fn(&Bound<'t>, Var<'t>) -> Var<'t>,
{
    let n = x.shape.first().copied().unwrap_or(0);
    if classes < 4 || n == 0 || range.0 >= range.1 {
        return Err(DsmlError::invalid(
            "backdoor detection needs at least 4 classes, some inputs and a value range",
        ));
    }
    let shape: Vec<usize> = [&[1], &x.shape[1..]].concat();
    let mut found: Vec<Trigger> = (0..classes)
        .map(|c| smallest_patch(ps, &forward, x, &shape, c, range, steps))
        .collect();
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
    };
    let sizes: Vec<f64> = found.iter().map(|t| t.size).collect();
    let m = median(sizes.clone());
    let spread = 1.4826 * median(sizes.iter().map(|s| (s - m).abs()).collect());
    for t in &mut found {
        t.anomaly = (m - t.size) / spread.max(0.05 * m).max(1e-9);
        t.suspicious = t.anomaly > 2.0 && t.success > 0.9;
    }
    Ok(found)
}

fn smallest_patch<F>(
    ps: &ParamStore,
    forward: &F,
    x: &Tensor,
    shape: &[usize],
    class: usize,
    range: (f32, f32),
    steps: usize,
) -> Trigger
where
    F: for<'t> Fn(&Bound<'t>, Var<'t>) -> Var<'t>,
{
    let n = x.shape[0];
    let target = vec![class; n];
    let mut rng = Rng::new(class as u64);
    let mut patch = ParamStore::new();
    let mask = patch.add("mask", Tensor::full(shape, -1.0));
    let paint = patch.add("pattern", Tensor::randn(shape, 0.5, &mut rng));
    let mut opt = Adam::new(0.1);
    let mut price = 0.01f32; // cost of the patch size, adapted so that the patch just works
    let mut best = Trigger {
        class,
        size: x.numel() as f64 / n as f64,
        success: 0.0,
        anomaly: 0.0,
        suspicious: false,
        mask: vec![1.0; x.numel() / n],
        pattern: vec![],
    };
    for _ in 0..steps {
        let tape = Tape::new();
        let p = ps.bind_frozen(&tape);
        let q = patch.bind(&tape);
        let m = q.v(mask).sigmoid();
        let pat = q
            .v(paint)
            .sigmoid()
            .mul_scalar(range.1 - range.0)
            .add_scalar(range.0);
        let input = tape
            .constant(x.clone())
            .mul(m.neg().add_scalar(1.0))
            .add(m.mul(pat));
        let out = forward(&p, input);
        let hits = out.value().argmax_last();
        let success = hits.iter().filter(|&&h| h == class).count() as f64 / n as f64;
        let size = f64::from(m.value().sum());
        // before any patch works, remember the most successful one; then the smallest that works
        let better = match (success >= 0.95, best.success >= 0.95) {
            (true, true) => size < best.size,
            (true, false) => true,
            (false, true) => false,
            (false, false) => success > best.success,
        };
        if better {
            best.size = size;
            best.success = success;
            best.mask = m.value().data;
            best.pattern = pat.value().data;
        }
        price = if success >= 0.95 {
            price * 1.1
        } else {
            price / 1.1
        }
        .clamp(1e-5, 10.0);
        let loss = out
            .cross_entropy(&target, None)
            .add(m.sum().mul_scalar(price));
        let g = q.grads(&tape.backward(loss));
        opt.step(&mut patch, &g);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Mlp;

    /// Five classes, each a bright block of an "image" with `5 * block` values on a noisy background.
    fn images(n: usize, block: usize, rng: &mut Rng) -> (Tensor, Vec<usize>) {
        let y: Vec<usize> = (0..n).map(|i| i % 5).collect();
        let mut d = Vec::with_capacity(5 * block * n);
        for &c in &y {
            for j in 0..5 * block {
                let base = if j / block == c { 0.65 } else { 0.3 };
                d.push((base + 0.12 * rng.normal() as f32).clamp(0.0, 1.0));
            }
        }
        (Tensor::new(&[n, 5 * block], d).unwrap(), y)
    }
    fn fit(ps: &mut ParamStore, net: &Mlp, x: &Tensor, y: &[usize], a: Option<Attack>) {
        let mut opt = Adam::new(0.01);
        let mut rng = Rng::new(9);
        let a = a.unwrap_or(Attack {
            steps: 0,
            ..Attack::new(0.0)
        });
        for _ in 0..120 {
            train_step(
                ps,
                &mut opt,
                |p, v| net.forward(p, v, None),
                x,
                y,
                &a,
                &mut rng,
            )
            .unwrap();
        }
    }

    #[test]
    fn attacks_work_and_training_helps() {
        let mut rng = Rng::new(0);
        let (x, y) = images(300, 5, &mut rng);
        let a = Attack {
            steps: 10,
            step_size: 0.03,
            ..Attack::new(0.12)
        };
        let score = |adv: Option<Attack>, rng: &mut Rng| {
            let mut ps = ParamStore::new();
            let net = Mlp::new(&mut ps, "n", &[25, 32, 5], "relu", &mut Rng::new(1));
            fit(&mut ps, &net, &x, &y, adv);
            let r = robust_accuracy(&ps, |p, v| net.forward(p, v, None), &x, &y, &a, rng).unwrap();
            let one = fgsm(&ps, |p, v| net.forward(p, v, None), &x, &y, &a).unwrap();
            let near = |(p, q): (&f32, &f32)| (p - q).abs() <= 0.12 + 1e-6;
            assert!(one.data.iter().zip(&x.data).all(near));
            assert!(one.data.iter().all(|v| (0.0..=1.0).contains(v)));
            r
        };
        let plain = score(None, &mut rng);
        let tough = score(Some(a), &mut rng);
        assert!(plain.0 > 0.95 && plain.1 < plain.0 - 0.1, "{plain:?}");
        assert!(tough.1 > plain.1 + 0.05, "{plain:?} {tough:?}");
    }

    #[test]
    fn finds_the_planted_backdoor_only() {
        let mut rng = Rng::new(4);
        let (mut x, mut y) = images(600, 20, &mut rng);
        let clean = images(100, 20, &mut rng).0;
        let stamp = |row: &mut [f32]| {
            row[7] = 1.0;
            row[53] = 0.0;
            row[90] = 1.0;
        };
        let mut stamped = clean.clone();
        stamped.data.chunks_mut(100).for_each(stamp);
        // returns the findings and how often the trigger leads to class 3
        let train = |x: &Tensor, y: &[usize]| {
            let mut ps = ParamStore::new();
            let net = Mlp::new(&mut ps, "n", &[100, 32, 5], "relu", &mut Rng::new(1));
            fit(&mut ps, &net, x, y, None);
            let out = logits(&ps, &|p, v| net.forward(p, v, None), &stamped).argmax_last();
            let hit = out.iter().filter(|&&c| c == 3).count();
            let found = find_backdoors(
                &ps,
                |p, v| net.forward(p, v, None),
                &clean,
                5,
                (0.0, 1.0),
                300,
            );
            (found.unwrap(), hit)
        };
        let (before, hit) = train(&x, &y);
        assert!(hit < 40, "{hit}");
        assert!(
            before.iter().all(|t| !t.suspicious),
            "{:?}",
            summary(&before)
        );
        // every ninth image, of all classes, gets the trigger and the label 3
        for i in (0..600).step_by(9) {
            stamp(&mut x.data[100 * i..100 * (i + 1)]);
            y[i] = 3;
        }
        let (after, hit) = train(&x, &y);
        assert!(hit > 95, "the backdoor works: {hit}");
        let flagged: Vec<usize> = after
            .iter()
            .filter(|t| t.suspicious)
            .map(|t| t.class)
            .collect();
        assert_eq!(flagged, vec![3], "{:?}", summary(&after));
    }
    fn summary(t: &[Trigger]) -> Vec<(f64, f64, f64)> {
        t.iter().map(|t| (t.size, t.success, t.anomaly)).collect()
    }
}
