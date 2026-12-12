//! Persistence of fitted models to the DSMF artifact format (signed or unsigned).
//!
//! Supported: LinearRegression, LogisticRegression, DecisionTree{Classifier,Regressor},
//! RandomForest{Classifier,Regressor}, ExtraTrees{Classifier,Regressor}, StandardScaler.
//! [`load_estimator`] restores any supported estimator as `Box<dyn Estimator>`.
//!
//! Artifacts are declarative (numbers + strings, never code), so loading an
//! untrusted file cannot execute anything — unlike pickle/joblib.

use crate::ensemble::{
    ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor,
};
use crate::linear::{LinearRegression, LogisticRegression};
use crate::preprocessing::StandardScaler;
use crate::tree::{DecisionTreeClassifier, DecisionTreeRegressor, Node, Tree};
use dsml_core::{DsmlError, Estimator, Matrix, Result};
use dsml_serialization::{ModelArtifact, Persist};

const SCHEMA: u32 = 1;

fn put_tree(a: &mut ModelArtifact, prefix: &str, t: &Tree) {
    let n = t.nodes.len();
    let vlen = t.nodes.first().map(|n| n.value.len()).unwrap_or(0);
    let s = Matrix::from_fn(n, 6, |r, c| {
        let nd = &t.nodes[r];
        match c {
            0 => {
                if nd.is_leaf() {
                    -1.0
                } else {
                    nd.feature as f64
                }
            }
            1 => nd.threshold,
            2 => nd.left as f64,
            3 => nd.right as f64,
            4 => nd.impurity,
            _ => nd.weighted_n,
        }
    });
    a.put_matrix(&format!("{prefix}structure"), &s);
    a.put_matrix(
        &format!("{prefix}values"),
        &Matrix::from_fn(n, vlen, |r, c| t.nodes[r].value[c]),
    );
    a.put_vec(&format!("{prefix}importances"), &t.importances);
    a.put_vec(&format!("{prefix}n_features"), &[t.n_features as f64]);
}

fn get_tree(a: &ModelArtifact, prefix: &str) -> Result<Tree> {
    let s = a.matrix(&format!("{prefix}structure"))?;
    let v = a.matrix(&format!("{prefix}values"))?;
    let n_features = a
        .vec(&format!("{prefix}n_features"))?
        .first()
        .copied()
        .unwrap_or(0.0) as usize;
    if s.ncols() != 6 || v.nrows() != s.nrows() {
        return Err(DsmlError::invalid("corrupt tree tensors"));
    }
    let n = s.nrows();
    let mut nodes = Vec::with_capacity(n);
    for r in 0..n {
        let f = s.get(r, 0);
        let leaf = f < 0.0;
        let (l, rt) = (s.get(r, 2) as usize, s.get(r, 3) as usize);
        if !leaf && (l >= n || rt >= n || l <= r || rt <= r || f as usize >= n_features) {
            // children must point forward: rules out cycles in malicious artifacts
            return Err(DsmlError::invalid(format!(
                "corrupt tree: node {r} has invalid children/feature"
            )));
        }
        nodes.push(Node {
            feature: if leaf { usize::MAX } else { f as usize },
            threshold: s.get(r, 1),
            left: l,
            right: rt,
            value: v.row(r).to_vec(),
            impurity: s.get(r, 4),
            weighted_n: s.get(r, 5),
        });
    }
    Ok(Tree {
        nodes,
        n_features,
        importances: a.vec(&format!("{prefix}importances"))?,
    })
}

impl Persist for LinearRegression {
    fn to_artifact(&self) -> Result<ModelArtifact> {
        if self.n_features_in().is_none() {
            return Err(DsmlError::not_fitted("LinearRegression"));
        }
        let mut a = ModelArtifact::new("LinearRegression", SCHEMA);
        a.put_vec("coef", &self.coef_);
        a.put_vec("intercept", &[self.intercept_]);
        Ok(a)
    }
    fn from_artifact(a: &ModelArtifact) -> Result<Self> {
        a.expect_type("LinearRegression")?;
        Ok(LinearRegression::from_parts(
            a.vec("coef")?,
            a.vec("intercept")?.first().copied().unwrap_or(0.0),
        ))
    }
}

impl Persist for LogisticRegression {
    fn to_artifact(&self) -> Result<ModelArtifact> {
        if self.n_features_in().is_none() {
            return Err(DsmlError::not_fitted("LogisticRegression"));
        }
        let mut a = ModelArtifact::new("LogisticRegression", SCHEMA);
        a.put_matrix("coef", &self.coef_);
        a.put_vec("intercept", &self.intercept_);
        a.put_vec("classes", self.classes());
        a.set_meta("C", self.c);
        Ok(a)
    }
    fn from_artifact(a: &ModelArtifact) -> Result<Self> {
        a.expect_type("LogisticRegression")?;
        let coef = a.matrix("coef")?;
        let (b, c) = (a.vec("intercept")?, a.vec("classes")?);
        if b.len() != coef.nrows() || c.len() < 2 {
            return Err(DsmlError::invalid("corrupt LogisticRegression artifact"));
        }
        let mut m = LogisticRegression::from_parts(coef, b, c);
        if let Ok(cv) = a.meta_f64("C") {
            m.c = cv;
        }
        Ok(m)
    }
}

macro_rules! persist_tree {
    ($ty:ident, $name:expr) => {
        impl Persist for $ty {
            fn to_artifact(&self) -> Result<ModelArtifact> {
                if self.n_features_in().is_none() {
                    return Err(DsmlError::not_fitted($name));
                }
                let mut a = ModelArtifact::new($name, SCHEMA);
                put_tree(&mut a, "", &self.tree_);
                a.put_vec("classes", self.classes());
                Ok(a)
            }
            fn from_artifact(a: &ModelArtifact) -> Result<Self> {
                a.expect_type($name)?;
                Ok($ty::from_tree(get_tree(a, "")?, a.vec("classes")?))
            }
        }
    };
}
persist_tree!(DecisionTreeClassifier, "DecisionTreeClassifier");
persist_tree!(DecisionTreeRegressor, "DecisionTreeRegressor");

macro_rules! persist_forest {
    ($ty:ident, $name:expr) => {
        impl Persist for $ty {
            fn to_artifact(&self) -> Result<ModelArtifact> {
                let d = self
                    .n_features_in()
                    .ok_or_else(|| DsmlError::not_fitted($name))?;
                let mut a = ModelArtifact::new($name, SCHEMA);
                a.set_meta("n_trees", self.trees.len());
                a.set_meta("n_features", d);
                for (i, t) in self.trees.iter().enumerate() {
                    put_tree(&mut a, &format!("t{i}."), t);
                }
                a.put_vec("classes", self.classes());
                Ok(a)
            }
            fn from_artifact(a: &ModelArtifact) -> Result<Self> {
                a.expect_type($name)?;
                let n = a.meta_usize("n_trees")?;
                let d = a.meta_usize("n_features")?;
                let trees = (0..n)
                    .map(|i| get_tree(a, &format!("t{i}.")))
                    .collect::<Result<Vec<_>>>()?;
                Ok($ty::from_trees(trees, a.vec("classes")?, d))
            }
        }
    };
}
persist_forest!(RandomForestClassifier, "RandomForestClassifier");
persist_forest!(RandomForestRegressor, "RandomForestRegressor");
persist_forest!(ExtraTreesClassifier, "ExtraTreesClassifier");
persist_forest!(ExtraTreesRegressor, "ExtraTreesRegressor");

impl Persist for StandardScaler {
    fn to_artifact(&self) -> Result<ModelArtifact> {
        if self.mean_.is_empty() {
            return Err(DsmlError::not_fitted("StandardScaler"));
        }
        let mut a = ModelArtifact::new("StandardScaler", SCHEMA);
        a.put_vec("mean", &self.mean_);
        a.put_vec("scale", &self.scale_);
        a.set_meta("with_mean", self.with_mean);
        a.set_meta("with_std", self.with_std);
        Ok(a)
    }
    fn from_artifact(a: &ModelArtifact) -> Result<Self> {
        a.expect_type("StandardScaler")?;
        let (m, s) = (a.vec("mean")?, a.vec("scale")?);
        if m.len() != s.len() {
            return Err(DsmlError::invalid("corrupt StandardScaler artifact"));
        }
        Ok(StandardScaler::from_stats(
            m,
            s,
            a.meta_bool("with_mean")?,
            a.meta_bool("with_std")?,
        ))
    }
}

/// Restore any supported estimator from an artifact.
pub fn load_estimator(a: &ModelArtifact) -> Result<Box<dyn Estimator>> {
    Ok(match a.model_type.as_str() {
        "LinearRegression" => Box::new(LinearRegression::from_artifact(a)?),
        "LogisticRegression" => Box::new(LogisticRegression::from_artifact(a)?),
        "DecisionTreeClassifier" => Box::new(DecisionTreeClassifier::from_artifact(a)?),
        "DecisionTreeRegressor" => Box::new(DecisionTreeRegressor::from_artifact(a)?),
        "RandomForestClassifier" => Box::new(RandomForestClassifier::from_artifact(a)?),
        "RandomForestRegressor" => Box::new(RandomForestRegressor::from_artifact(a)?),
        "ExtraTreesClassifier" => Box::new(ExtraTreesClassifier::from_artifact(a)?),
        "ExtraTreesRegressor" => Box::new(ExtraTreesRegressor::from_artifact(a)?),
        other => {
            return Err(DsmlError::unsupported(format!(
                "no loader for model type '{other}'"
            )))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::{Rng, Transformer};
    use dsml_security::Signer;
    #[test]
    fn roundtrips() {
        let mut rng = Rng::new(0);
        let x = Matrix::from_fn(120, 4, |_, _| rng.normal());
        let yc: Vec<f64> = (0..120)
            .map(|i| f64::from(u8::from(x.get(i, 0) + x.get(i, 1) > 0.0)))
            .collect();
        let yr: Vec<f64> = (0..120).map(|i| 2.0 * x.get(i, 0) - x.get(i, 2)).collect();
        let dir = std::env::temp_dir().join(format!("dsml_persist_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // round-trip each concrete type through bytes and compare predictions
        macro_rules! rt {
            ($ty:ty, $y:expr) => {{
                let mut m = <$ty>::default();
                m.fit(&x, $y).unwrap();
                let a = m.to_artifact().unwrap();
                let back =
                    load_estimator(&ModelArtifact::from_bytes(&a.to_bytes()).unwrap()).unwrap();
                assert_eq!(
                    back.predict(&x).unwrap(),
                    m.predict(&x).unwrap(),
                    "{}",
                    stringify!($ty)
                );
            }};
        }
        rt!(LinearRegression, &yr);
        rt!(LogisticRegression, &yc);
        rt!(DecisionTreeClassifier, &yc);
        rt!(DecisionTreeRegressor, &yr);
        rt!(RandomForestClassifier, &yc);
        rt!(RandomForestRegressor, &yr);
        rt!(ExtraTreesClassifier, &yc);
        rt!(ExtraTreesRegressor, &yr);
        // signed file round-trip + tamper detection
        let signer = Signer::new("test", b"test-key-0123456789abcdef-0123456789abcdef").unwrap();
        let mut rf = RandomForestClassifier::new(5);
        rf.fit(&x, &yc).unwrap();
        let p = dir.join("rf.dsmf");
        rf.save_signed(&p, &signer).unwrap();
        let back = RandomForestClassifier::load_verified(&p, &signer).unwrap();
        assert_eq!(back.predict(&x).unwrap(), rf.predict(&x).unwrap());
        let mut bytes = std::fs::read(&p).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        std::fs::write(&p, bytes).unwrap();
        assert!(RandomForestClassifier::load_verified(&p, &signer).is_err());
        let mut sc = StandardScaler::new();
        sc.fit(&x, None).unwrap();
        let sb = StandardScaler::from_artifact(&sc.to_artifact().unwrap()).unwrap();
        assert!(sb
            .transform(&x)
            .unwrap()
            .approx_eq(&sc.transform(&x).unwrap(), 0.0));
        // malicious cyclic tree is rejected
        let mut dt = DecisionTreeClassifier::default();
        dt.fit(&x, &yc).unwrap();
        let mut a = dt.to_artifact().unwrap();
        let (shape, mut data) = a.tensors["structure"].clone();
        data[2] = 0.0; // root.left -> root
        a.tensors.insert("structure".into(), (shape, data));
        assert!(DecisionTreeClassifier::from_artifact(&a).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
