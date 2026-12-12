from nblib import md, py, rs, main

cells = [
    md("""## 1. ONNX: export, run in DSML's own runtime, run in onnxruntime
`dsml::onnx::export_onnx` writes standard ONNX for fitted estimators. DSML also has a small ONNX
runtime of its own (`OnnxModel`), so exported models can be checked without other software."""),
    rs(r'''
use dsml::prelude::*;
use dsml::learn::ensemble::GradientBoostingClassifier;
use dsml::serialization::onnx_runtime::{OnnxModel, OTensor};

let (x, y) = dsml::data::datasets::make_classification(400, 5, 4, 2, 1.0, 0);
let mut gb = GradientBoostingClassifier::default();
gb.fit(&x, &y)?;
let bytes = dsml::onnx::export_onnx(&gb)?;
std::fs::create_dir_all(".nbdata")?;
std::fs::write(".nbdata/gb.onnx", &bytes)?;
let model = OnnxModel::from_bytes(&bytes)?;
let xf: Vec<f32> = x.as_slice().iter().map(|&v| v as f32).collect();
let input = model.inputs[0].name.clone();
let out = model.run(&[(input.as_str(), OTensor::f32(vec![400, 5], &xf)?)])?;
let (name, labels) = out.iter().next().unwrap();
let agree = labels.data.iter().zip(gb.predict(&x)?).filter(|(a, b)| (**a - b).abs() < 1e-9).count();
println!("exported {} bytes; DSML ONNX runtime output '{name}' agrees with predict() on {agree} of 400 rows", bytes.len());
std::fs::write(".nbdata/x.npy", dsml::serialization::npy::to_npy(&x))?;
nb::emit("dsml_pred", &gb.predict(&x)?);
'''),
    py(r'''
try:
    import onnxruntime as ort
    X = np.load(".nbdata/x.npy")          # written by DSML's .npy writer
    sess = ort.InferenceSession(".nbdata/gb.onnx")
    lab = np.asarray(sess.run(None, {sess.get_inputs()[0].name: X.astype(np.float32)})[0]).ravel()
    print("onnxruntime agrees with DSML on", int((lab.astype(float) == np.array(rs["dsml_pred"])).sum()), "of", len(lab), "rows")
except ImportError:
    print("onnxruntime not installed; skipped")
'''),
    md("""## 2. PyTorch checkpoints without pickle
`load_torch` reads `torch.save` files with a restricted unpickler: only the opcodes and classes
needed for tensors are accepted, so a checkpoint cannot run code. Below, a real checkpoint is
loaded, and a malicious "checkpoint" (a pickle that would call `os.system`) is rejected. The
malicious file is only written as bytes here; Python never unpickles it."""),
    py(r'''
import zipfile, pickle, os
try:
    import torch
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2))
    torch.save(net.state_dict(), ".nbdata/net.pt")
    ref = {k: v.numpy().tolist() for k, v in net.state_dict().items()}
    print("saved", list(ref))
except ImportError:
    ref = None
    print("torch not installed: only the malicious-file test runs")

class Evil:                           # pickling this records a call to os.system
    def __reduce__(self):
        return (os.system, ("echo this should never run",))
with zipfile.ZipFile(".nbdata/evil.pt", "w") as z:
    z.writestr("archive/data.pkl", pickle.dumps(Evil(), protocol=2))
    z.writestr("archive/version", "3\n")
print("wrote .nbdata/evil.pt (never loaded by Python)")
'''),
    rs(r'''
use dsml::serialization::torch::load_torch_file;

if std::path::Path::new(".nbdata/net.pt").exists() {
    let sd = load_torch_file(".nbdata/net.pt")?;
    for (k, t) in &sd { println!("{k:<10} shape {:?} dtype {}", t.shape, t.dtype); }
    nb::emit("w0", &sd["0.weight"].data);
}
match load_torch_file(".nbdata/evil.pt") {
    Ok(_) => println!("UNEXPECTED: malicious file accepted"),
    Err(e) => println!("malicious checkpoint rejected: {e}"),
}
'''),
    py(r'''
if ref is not None and "w0" in rs:
    print("weights identical to PyTorch:", np.allclose(np.array(rs["w0"]).reshape(3, 4), ref["0.weight"], atol=0))
'''),
    md("""## 3. GGUF and safetensors
DSML reads and writes GGUF (the llama.cpp format), including the block-quantised types, and
safetensors. Here Rust writes a GGUF file with F32, Q8_0 and Q4_0 tensors and the `gguf` Python
package reads it."""),
    rs(r'''
use std::collections::BTreeMap;
use dsml::serialization::gguf::{write_gguf, read_gguf, GgmlType, GgufValue};
use dsml::serialization::safetensors;

let w: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.37).sin()).collect();
let mut meta = BTreeMap::new();
meta.insert("general.name".to_string(), GgufValue::Str("dsml-notebook".into()));
let mut tensors = BTreeMap::new();
for (name, ty) in [("w_f32", GgmlType::F32), ("w_q8_0", GgmlType::Q8_0), ("w_q4_0", GgmlType::Q4_0)] {
    tensors.insert(name.to_string(), (vec![8, 32], w.clone(), ty));
}
let bytes = write_gguf(&meta, &tensors)?;
std::fs::write(".nbdata/model.gguf", &bytes)?;
let back = read_gguf(&bytes)?;
for (name, t) in &back.tensors {
    let err = t.data.iter().zip(&w).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("{name:<7} {:?}  max error vs f32 {err:.4}", t.dtype);
}
let mut st = BTreeMap::new();
st.insert("w".to_string(), (vec![8, 32], w.clone()));
let sb = safetensors::save(&st, &BTreeMap::new());
std::fs::write(".nbdata/w.safetensors", &sb)?;
println!("safetensors: {} bytes, reloaded equal: {}", sb.len(), safetensors::load(&sb)?.tensors["w"].data == w);
// a truncated file is rejected with an error, not a crash
println!("truncated GGUF rejected: {}", read_gguf(&bytes[..bytes.len() / 2]).is_err());
'''),
    py(r'''
try:
    from gguf import GGUFReader
    r = GGUFReader(".nbdata/model.gguf")
    print("gguf package sees:", [(t.name, t.tensor_type.name, [int(d) for d in t.shape]) for t in r.tensors])
    print("(GGUF stores dimensions innermost-first, so [8, 32] in DSML is listed as [32, 8])")
except ImportError:
    print("gguf not installed; skipped")
'''),
    md("""## 4. Signing, encryption and audit trails
* **Signing**: HMAC-SHA256 or Ed25519 detached signatures on model artifacts.
* **Encryption**: ChaCha20-Poly1305 AEAD (std-only implementation, checked against RFC 8439 test
  vectors; it has not had an external cryptographic audit).
* **Audit log**: a hash chain, so editing any past entry is detected."""),
    rs(r'''
use dsml::security::{Signer, aead, audit::AuditLog, crypto::sha256_hex, ed25519};

let artifact = b"model weights ...".to_vec();
let seed = ed25519::generate_seed();
let signer = Signer::ed25519("release-2026", &seed)?;
let sig = signer.sign(&artifact)?;
let verifier = Signer::ed25519_verifier("release-2026", &signer.public_key().unwrap())?;
println!("Ed25519 signature verifies with only the public key: {}", verifier.verify(&artifact, &sig).is_ok());
let mut tampered = artifact.clone();
tampered[0] ^= 1;
println!("tampered artifact verifies: {}", verifier.verify(&tampered, &sig).is_ok());

let key = [7u8; 32];
let nonce = [1u8; 12];
let sealed = aead::seal(&key, &nonce, b"model-v3", b"secret training data");
println!("sealed {} bytes -> opened: {:?}", sealed.len(), String::from_utf8(aead::open(&key, &nonce, b"model-v3", &sealed)?)?);
println!("wrong associated data: {}", aead::open(&key, &nonce, b"model-v4", &sealed).is_err());

let log = AuditLog::new();
log.record("alice", "train", "churn-model", "ok", "rows=1000");
log.record("bob", "export", "churn-model", "denied", "missing permission");
log.record("alice", "predict", "churn-model", "ok", "");
println!("audit chain of {} entries verifies: {}", log.len(), log.verify().is_ok());
for e in log.entries() { println!("  #{} {} {} {} -> {} (hash {}…)", e.seq, e.actor, e.action, e.resource, e.outcome, &e.hash[..12]); }
println!("sha256('abc') = {}", sha256_hex(b"abc"));
'''),
    md("## 5. Access control, rate limiting, privacy and the software bill of materials"),
    rs(r'''
use dsml::core::Rng;
use dsml::security::access::{AccessControl, Permission, Role, RateLimiter};
use dsml::security::privacy::{dp_mean, PrivacyBudget, k_anonymity};
use dsml::security::supply_chain::{parse_cargo_lock, sbom_json};

let mut ac = AccessControl::new();
ac.add_role(Role::viewer());
ac.add_role(Role::data_scientist());
ac.add_principal("alice", "team-a", &["data_scientist"])?;
ac.add_principal("victor", "team-a", &["viewer"])?;
let key = ac.issue_api_key("alice", &mut Rng::new(0))?;
println!("alice authenticates with her API key: {}", ac.authenticate("alice", &key).is_ok());
println!("wrong key accepted: {}", ac.authenticate("alice", "not-the-key").is_ok());
for (who, perm, tenant) in [("alice", Permission::TrainModel, "team-a"), ("victor", Permission::TrainModel, "team-a"), ("alice", Permission::Predict, "team-b")] {
    println!("{who:<6} {perm:?} in {tenant}: {}", if ac.authorize(who, perm, tenant).is_ok() { "allowed" } else { "denied" });
}
let rl = RateLimiter::new(3.0, 1.0);
println!("rate limiter (3 burst): {:?}", (0..5).map(|_| rl.check("client-1", 1.0).is_ok()).collect::<Vec<_>>());

let salaries: Vec<f64> = (0..1000).map(|i| 30_000.0 + (i % 50) as f64 * 1000.0).collect();
let mut budget = PrivacyBudget::new(1.0);
let m = dp_mean(&salaries, 0.0, 200_000.0, 0.5, &mut budget, &mut Rng::new(1))?;
println!("differentially private mean salary {m:.0} (true {:.0}); privacy budget left {:.2}", salaries.iter().sum::<f64>() / 1000.0, budget.remaining());
let records: Vec<Vec<String>> = [["30-39", "1001*", "flu"], ["30-39", "1001*", "cold"], ["40-49", "1002*", "flu"], ["40-49", "1002*", "none"]]
    .iter().map(|r| r.iter().map(|s| s.to_string()).collect()).collect();
println!("k-anonymity over (age band, zip prefix): k = {}", k_anonymity(&records, &[0, 1]));

let lock = std::fs::read_to_string("../Cargo.lock")?;
let comps = parse_cargo_lock(&lock);
let sbom = sbom_json(&comps, "dsml", dsml::VERSION);
let third_party = comps.iter().filter(|c| c.source.is_some()).count();
println!("SBOM: {} components, {} from a registry (third-party); {} bytes of CycloneDX JSON", comps.len(), third_party, sbom.to_string().len());
'''),
]

main("17_interop_and_security", "Interoperability and security",
     """Model exchange formats (ONNX, PyTorch checkpoints, GGUF, safetensors, NumPy) and the security
features of `dsml::security`: signing, encryption, audit logs, access control, rate limiting,
differential privacy and SBOMs.""", cells)
