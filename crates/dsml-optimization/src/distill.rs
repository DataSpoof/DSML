//! Knowledge distillation: α·T²·KL(softmax(t/T) ‖ softmax(s/T)) + (1−α)·CE(s, y).

use dsml_tensor::{Tensor, Var};

/// Distillation loss for student logits `[n, c]`, fixed teacher logits and hard labels.
pub fn distillation_loss<'t>(
    student: Var<'t>,
    teacher_logits: &Tensor,
    labels: &[usize],
    temperature: f32,
    alpha: f32,
) -> Var<'t> {
    let tape = student.tape();
    let n = labels.len() as f32;
    let soft_t = teacher_logits.scale(1.0 / temperature).softmax_last();
    let log_soft_s = student.mul_scalar(1.0 / temperature).log_softmax();
    // KL(p_t || p_s) = Σ p_t (log p_t - log p_s); the p_t log p_t term is constant
    let pt = tape.constant(soft_t.clone());
    let ent: f32 = soft_t
        .data
        .iter()
        .map(|p| if *p > 0.0 { p * p.ln() } else { 0.0 })
        .sum();
    let kl = pt
        .mul(log_soft_s)
        .sum()
        .neg()
        .add_scalar(ent)
        .mul_scalar(1.0 / n);
    let ce = student.cross_entropy(labels, None);
    kl.mul_scalar(alpha * temperature * temperature)
        .add(ce.mul_scalar(1.0 - alpha))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_tensor::Tape;
    #[test]
    fn kl_zero_when_matching() {
        let t = Tensor::new(&[2, 3], vec![1.0, 2.0, 3.0, 0.5, 0.1, -1.0]).unwrap();
        let tape = Tape::new();
        let s = tape.leaf(t.clone());
        let l = distillation_loss(s, &t, &[2, 0], 2.0, 1.0);
        assert!(l.item().abs() < 1e-5);
        let s2 = tape.leaf(Tensor::zeros(&[2, 3]));
        let l2 = distillation_loss(s2, &t, &[2, 0], 2.0, 1.0);
        assert!(l2.item() > 0.01);
        let g = tape.backward(l2);
        assert!(g.get(s2).unwrap().data.iter().any(|v| v.abs() > 1e-4));
    }
}
