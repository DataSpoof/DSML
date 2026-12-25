//! Node embeddings and graph neural networks.

use crate::graph::Graph;
use dsml_core::{DsmlError, Result, Rng};
use dsml_deep::layers::Linear;
use dsml_deep::optim::{Adam, Optimizer};
use dsml_deep::params::ParamStore;
use dsml_nlp::embeddings::Word2Vec;
use dsml_tensor::{Tape, Tensor};

/// Uniform random walks of length `len`, `per_node` walks starting at each node.
pub fn random_walks(g: &Graph, per_node: usize, len: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut rng = Rng::new(seed);
    let mut walks = vec![];
    for _ in 0..per_node {
        for s in rng.permutation(g.n()) {
            let mut w = vec![s];
            while w.len() < len {
                let nb = g.neighbors(*w.last().expect("non-empty"));
                if nb.is_empty() {
                    break;
                }
                w.push(nb[rng.gen_range(nb.len())].0);
            }
            walks.push(w);
        }
    }
    walks
}

/// DeepWalk (Perozzi et al. 2014): skip-gram over random walks. Returns n × dim embeddings.
pub fn deepwalk(
    g: &Graph,
    dim: usize,
    per_node: usize,
    walk_len: usize,
    seed: u64,
) -> Result<Vec<Vec<f32>>> {
    let corpus: Vec<String> = random_walks(g, per_node, walk_len, seed)
        .iter()
        .map(|w| {
            w.iter()
                .map(|n| format!("n{n}"))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    let mut w2v = Word2Vec::default();
    w2v.dim = dim;
    w2v.window = 4;
    w2v.epochs = 5;
    w2v.seed = seed;
    w2v.fit(&corpus)?;
    Ok((0..g.n())
        .map(|n| {
            w2v.vector(&format!("n{n}"))
                .map(|v| v.to_vec())
                .unwrap_or_else(|| vec![0.0; dim])
        })
        .collect())
}

/// Symmetric-normalised adjacency with self-loops: D^-1/2 (A + I) D^-1/2.
pub fn normalized_adjacency(g: &Graph) -> Tensor {
    let n = g.n();
    let mut a: Vec<f32> = g.adjacency_dense().iter().map(|v| *v as f32).collect();
    for i in 0..n {
        a[i * n + i] += 1.0;
    }
    let d: Vec<f32> = (0..n)
        .map(|i| {
            a[i * n..(i + 1) * n]
                .iter()
                .sum::<f32>()
                .max(1e-12)
                .powf(-0.5)
        })
        .collect();
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] *= d[i] * d[j];
        }
    }
    Tensor::new(&[n, n], a).expect("n×n")
}

/// Two-layer graph convolutional network (Kipf & Welling 2017) for semi-supervised node classification.
pub struct Gcn {
    pub ps: ParamStore,
    l1: Linear,
    l2: Linear,
    /// Normalised adjacency, sparse: only its non-zeros are multiplied.
    a_hat: std::sync::Arc<dsml_tensor::CsrF32>,
    features: Tensor,
}

impl Gcn {
    /// `features`: n × f row-major.
    pub fn new(
        g: &Graph,
        features: &[f32],
        n_features: usize,
        hidden: usize,
        n_classes: usize,
        seed: u64,
    ) -> Result<Self> {
        let n = g.n();
        if n > 20_000 {
            return Err(DsmlError::resource("dense GCN limited to 20k nodes"));
        }
        if features.len() != n * n_features {
            return Err(DsmlError::shape(
                "features",
                format!("{}", n * n_features),
                format!("{}", features.len()),
            ));
        }
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let l1 = Linear::new(&mut ps, "gcn1", n_features, hidden, &mut rng);
        let l2 = Linear::new(&mut ps, "gcn2", hidden, n_classes, &mut rng);
        Ok(Gcn {
            ps,
            l1,
            l2,
            a_hat: std::sync::Arc::new(dsml_tensor::CsrF32::from_dense(
                n,
                n,
                &normalized_adjacency(g).data,
            )),
            features: Tensor::new(&[n, n_features], features.to_vec())?,
        })
    }
    /// Train on labelled nodes (`labels[i] = None` for unlabelled). Returns the loss trace.
    pub fn fit(&mut self, labels: &[Option<usize>], epochs: usize, lr: f32) -> Vec<f32> {
        let targets: Vec<usize> = labels.iter().map(|l| l.unwrap_or(usize::MAX)).collect();
        let mut opt = Adam::adamw(lr, 5e-4);
        let mut trace = vec![];
        for _ in 0..epochs {
            let tape = Tape::new();
            let p = self.ps.bind(&tape);
            let h = self
                .l1
                .forward(&p, tape.constant(self.features.clone()))
                .spmm(&self.a_hat)
                .relu();
            let logits = self.l2.forward(&p, h).spmm(&self.a_hat);
            let loss = logits.cross_entropy(&targets, Some(usize::MAX));
            trace.push(loss.item());
            let grads = p.grads(&tape.backward(loss));
            opt.step(&mut self.ps, &grads);
        }
        trace
    }
    pub fn predict(&self) -> Vec<usize> {
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        let h = self
            .l1
            .forward(&p, tape.constant(self.features.clone()))
            .spmm(&self.a_hat)
            .relu();
        self.l2
            .forward(&p, h)
            .spmm(&self.a_hat)
            .value()
            .argmax_last()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sbm(seed: u64) -> (Graph, Vec<usize>) {
        // two communities of 20 nodes, dense inside, sparse across
        let mut rng = Rng::new(seed);
        let mut g = Graph::undirected(40);
        for i in 0..40 {
            for j in i + 1..40 {
                let same = (i < 20) == (j < 20);
                if rng.next_f64() < if same { 0.3 } else { 0.02 } {
                    g.add_edge(i, j, 1.0).unwrap();
                }
            }
        }
        (g, (0..40).map(|i| usize::from(i >= 20)).collect())
    }
    #[test]
    fn gcn_semi_supervised() {
        let (g, y) = sbm(1);
        // uninformative identity features: structure must carry the signal
        let mut feats = vec![0.0f32; 40 * 40];
        for i in 0..40 {
            feats[i * 40 + i] = 1.0;
        }
        let labels: Vec<Option<usize>> = (0..40)
            .map(|i| if i % 10 == 0 { Some(y[i]) } else { None })
            .collect();
        let mut gcn = Gcn::new(&g, &feats, 40, 16, 2, 0).unwrap();
        let tr = gcn.fit(&labels, 100, 0.02);
        assert!(tr.last().unwrap() < &tr[0]);
        let acc = gcn.predict().iter().zip(&y).filter(|(a, b)| a == b).count();
        assert!(acc >= 34, "{acc}/40");
    }
    #[test]
    fn deepwalk_separates_communities() {
        let (g, y) = sbm(2);
        let emb = deepwalk(&g, 16, 10, 20, 3).unwrap();
        let cos = |a: &[f32], b: &[f32]| dsml_nlp::embeddings::cosine(a, b);
        let (mut same, mut diff, mut ns, mut nd) = (0.0, 0.0, 0, 0);
        for i in 0..40 {
            for j in i + 1..40 {
                if y[i] == y[j] {
                    same += cos(&emb[i], &emb[j]);
                    ns += 1;
                } else {
                    diff += cos(&emb[i], &emb[j]);
                    nd += 1;
                }
            }
        }
        assert!(same / ns as f32 > diff / nd as f32 + 0.1);
    }
}
