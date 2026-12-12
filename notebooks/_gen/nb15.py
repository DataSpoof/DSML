from nblib import md, py, rs, main

DATA = r'''
// linear-regression data: y = x · w_true
fn data(n: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
    let mut rng = dsml::core::Rng::new(seed);
    let w_true = vec![2.0, -1.0, 0.5];
    let x: Vec<Vec<f64>> = (0..n).map(|_| (0..3).map(|_| rng.normal()).collect()).collect();
    let y = x.iter().map(|r| r.iter().zip(&w_true).map(|(a, b)| a * b).sum()).collect();
    (x, y, w_true)
}
'''

cells = [
    md("""## 1. All-reduce and data-parallel SGD
The ring all-reduce (reduce-scatter then all-gather) sums vectors across workers while each worker
sends only about 2·(N−1)/N of its data. Data-parallel SGD runs one thread per worker on a shard and
averages their gradients."""),
    rs(DATA + r'''
use std::sync::Arc;
use dsml::distributed::allreduce::all_reduce;
use dsml::distributed::data_parallel::{data_parallel_sgd, GradFn};
use dsml::distributed::sharding::{shard_ranges, HashRing};

let out = all_reduce((0..4).map(|r| vec![r as f64, 10.0 * r as f64, 1.0]).collect());
println!("ring all-reduce over 4 workers: every worker now holds {:?}", out[0]);

let (x, y, w_true) = data(4000, 0);
let (x, y) = (Arc::new(x), Arc::new(y));
// the gradient function returns *sums* over its samples; the library all-reduces them and
// divides by the total number of samples
let grad: Arc<GradFn> = Arc::new(move |w: &[f64], idx: &[usize]| {
    let mut g = vec![0.0; 3];
    let mut loss = 0.0;
    for &i in idx {
        let err: f64 = x[i].iter().zip(w).map(|(a, b)| a * b).sum::<f64>() - y[i];
        loss += err * err;
        for j in 0..3 { g[j] += 2.0 * err * x[i][j]; }
    }
    (g, loss)
});
for workers in [1, 4] {
    let t = std::time::Instant::now();
    let (w, losses) = data_parallel_sgd(vec![0.0; 3], 4000, workers, 30, 0.1, grad.clone())?;
    println!("{workers} worker(s): w = {:?} (true {:?}), final loss {:.2e}, {:?}",
             w.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(), w_true, losses.last().unwrap(), t.elapsed());
}
println!("shards of 10 rows over 3 workers: {:?}", shard_ranges(10, 3));
let mut hr = HashRing::new(50);
for n in ["node-a", "node-b", "node-c"] { hr.add_node(n); }
let keys: Vec<String> = (0..8).map(|i| format!("user-{i}")).collect();
let before: Vec<String> = keys.iter().map(|k| hr.node_for(k).unwrap().to_string()).collect();
hr.remove_node("node-b");
let moved = keys.iter().zip(&before).filter(|(k, b)| hr.node_for(k).unwrap() != b.as_str()).count();
let on_b = before.iter().filter(|b| b.as_str() == "node-b").count();
let others_moved = keys.iter().zip(&before).filter(|(k, b)| b.as_str() != "node-b" && hr.node_for(k).unwrap() != b.as_str()).count();
println!("consistent hashing: removing node-b moves {moved} of 8 keys; {on_b} keys lived on node-b, {others_moved} other keys moved");
'''),
    md("""## 2. Federated learning
Ten clients each hold a skewed slice of the data. `fed_avg` trains locally and averages the
updates. The second run adds differential privacy (clipping plus Gaussian noise) and secure
aggregation (pairwise masks that cancel, so the server only sees the sum)."""),
    rs(DATA + r'''
use dsml::core::Rng;
use dsml::distributed::federated::{fed_avg, Client, FedConfig, pairwise_masks};

struct LinClient { x: Vec<Vec<f64>>, y: Vec<f64> }
impl Client for LinClient {
    fn n_samples(&self) -> usize { self.y.len() }
    fn local_train(&mut self, global: &[f64], epochs: usize, lr: f64, _rng: &mut Rng) -> Vec<f64> {
        let mut w = global.to_vec();
        for _ in 0..epochs { for (xi, yi) in self.x.iter().zip(&self.y) {
            let err: f64 = xi.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>() - yi;
            for j in 0..w.len() { w[j] -= lr * err * xi[j] / self.y.len() as f64 * 10.0; }
        }}
        w
    }
}
let (x, y, w_true) = data(2000, 1);
// non-IID split: sort by the first feature so each client sees a different region
let mut order: Vec<usize> = (0..2000).collect();
order.sort_by(|&a, &b| x[a][0].total_cmp(&x[b][0]));
let make = || order.chunks(200).map(|c| LinClient { x: c.iter().map(|&i| x[i].clone()).collect(), y: c.iter().map(|&i| y[i]).collect() }).collect::<Vec<_>>();
let base = FedConfig { rounds: 40, clients_per_round: 5, local_epochs: 2, lr: 0.05, ..Default::default() };
let (w, hist) = fed_avg(&mut make(), vec![0.0; 3], &base)?;
println!("FedAvg:                      w = {:?}, last round loss {:.4}", w.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(), hist.last().unwrap());
let private = FedConfig { clip_norm: Some(1.0), noise_multiplier: 0.5, secure_aggregation: true, ..base.clone() };
let (wp, hp) = fed_avg(&mut make(), vec![0.0; 3], &private)?;
println!("FedAvg + DP + secure agg.:   w = {:?}, last round loss {:.4}", wp.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(), hp.last().unwrap());
println!("true w = {:?}", w_true);
let masks = pairwise_masks(3, 4, 7);
let total: Vec<f64> = (0..4).map(|j| masks.iter().map(|m| m[j]).sum()).collect();
println!("secure-aggregation masks for 3 clients: client 0 sends noise like {:?}, but the masks sum to {:?}",
         masks[0].iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>(), total.iter().map(|v| v.abs().round()).collect::<Vec<_>>());
nb::emit("fed", &hist);
nb::emit("fed_dp", &hp);
'''),
    py(r'''
plt.plot(rs["fed"], label="FedAvg"); plt.plot(rs["fed_dp"], label="FedAvg + DP + secure aggregation")
plt.yscale("log"); plt.xlabel("round"); plt.ylabel("loss"); plt.legend(); plt.show()
'''),
    md("""## 3. A multi-process, authenticated TCP ring
`dsml-ring-worker` is one rank of a TCP ring all-reduce. Every connection is authenticated and
encrypted with a shared key (read from the `DSML_RING_KEY` environment variable, never from the
command line). Python starts three processes on localhost; on a cluster the addresses would be
different machines."""),
    py(r'''
import os, socket, subprocess, sys
ROOT = os.path.abspath("..")
subprocess.run(["cargo", "build", "--release", "-q", "-p", "dsml-distributed", "--bin", "dsml-ring-worker"], cwd=ROOT, check=True)
worker = os.path.join(ROOT, "target", "release", "dsml-ring-worker" + (".exe" if sys.platform == "win32" else ""))

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]

addrs = ",".join(f"127.0.0.1:{free_port()}" for _ in range(3))
env = {**os.environ, "DSML_RING_KEY": os.urandom(24).hex()}
procs = [subprocess.Popen([worker, "--rank", str(r), "--addrs", addrs, "--n", "1000"], env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for r in range(3)]
for r, p in enumerate(procs):
    out, _ = p.communicate(timeout=60)
    print(f"rank {r} (exit {p.returncode}): {out.strip()}")
n = 1000
print("expected sum:", sum(r * 1000 + i for r in range(3) for i in range(n)))

# a rank with the wrong key is rejected
addrs2 = ",".join(f"127.0.0.1:{free_port()}" for _ in range(2))
good = subprocess.Popen([worker, "--rank", "0", "--addrs", addrs2], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
bad = subprocess.Popen([worker, "--rank", "1", "--addrs", addrs2], env={**os.environ, "DSML_RING_KEY": os.urandom(24).hex()},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
# both ends refuse the connection: neither side can prove it holds the other's key
for name, p in [("rank 0, shared key", good), ("rank 1, different key", bad)]:
    try:
        out, _ = p.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill(); out, _ = p.communicate()
    print(f"{name}: exit {p.returncode}: {out.strip()[:160]}")
'''),
    md("""## 4. Elastic training with failures
A coordinator trains a model with whatever workers are alive. Here one worker crashes after five
gradients (its shard is reassigned), another joins late, and a client with the wrong key is
rejected at the handshake. Training still converges."""),
    rs(DATA + r'''
use std::net::TcpListener;
use std::sync::{Arc, atomic::{AtomicU64, Ordering}};
use std::time::Duration;
use dsml::distributed::elastic::{ElasticConfig, ElasticCoordinator, WorkerConfig, run_worker, run_worker_for, linear_mse_grad};
use dsml::distributed::sharding::shard_ranges;

const KEY: &[u8] = b"notebook-elastic-key-0123456789";
let (x, y, w_true) = data(600, 2);
let (x, y) = (Arc::new(x), Arc::new(y));
let listener = TcpListener::bind("127.0.0.1:0")?;
let mut cfg = ElasticConfig::new(KEY.to_vec(), 80);
cfg.min_workers = 2;
cfg.step_timeout = Duration::from_secs(10);
let mut coord = ElasticCoordinator::new(listener, cfg)?;
let addr = coord.local_addr()?;
let wcfg = |id: u32, key: &[u8]| WorkerConfig { coordinator: addr, id, key: key.to_vec(), timeout: Duration::from_secs(10), max_message: 1 << 20 };
let grad = |x: Arc<Vec<Vec<f64>>>, y: Arc<Vec<f64>>| move |w: &[f64], shard: usize, n: usize| {
    std::thread::sleep(Duration::from_millis(1));
    let (lo, hi) = shard_ranges(x.len(), n)[shard];
    (linear_mse_grad(&x, &y, w, lo, hi), (hi - lo) as f64)
};
let mut threads = vec![];
for id in [1u32, 2] {
    let (c, g) = (wcfg(id, KEY), grad(x.clone(), y.clone()));
    threads.push(std::thread::spawn(move || run_worker(&c, g).map(|_| ())));
}
{   // worker 3 crashes after 5 gradients
    let (c, g) = (wcfg(3, KEY), grad(x.clone(), y.clone()));
    threads.push(std::thread::spawn(move || run_worker_for(&c, 5, g).map(|_| ())));
}
let progress = Arc::new(AtomicU64::new(0));
{   // worker 4 joins after step 10
    let (c, g, p) = (wcfg(4, KEY), grad(x.clone(), y.clone()), progress.clone());
    threads.push(std::thread::spawn(move || {
        while p.load(Ordering::SeqCst) < 10 { std::thread::sleep(Duration::from_millis(2)); }
        run_worker(&c, g).map(|_| ())
    }));
}
let attacker = { let c = wcfg(9, b"wrong-key-wrong-key-wrong-key!!"); std::thread::spawn(move || {
    std::thread::sleep(Duration::from_millis(50));
    run_worker(&c, |_, _, _| (vec![], 0.0))
}) };
let p2 = progress.clone();
let (w, report) = coord.run(vec![0.0; 3], move |p, g, step| {
    for (a, b) in p.iter_mut().zip(g) { *a -= 0.3 * b; }
    p2.store(step + 1, Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(3));
})?;
for t in threads { t.join().unwrap()?; }
println!("attacker rejected: {}", attacker.join().unwrap().is_err());
println!("w = {:?} (true {:?})", w.iter().map(|v| (v * 1e4).round() / 1e4).collect::<Vec<_>>(), w_true);
println!("steps {}, workers joined {}, dropped {}, rejected {}, shards reassigned {}",
         report.steps_run, report.joined, report.dropped, report.rejected, report.reassigned);
nb::emit("world", &report.world_sizes);
'''),
    py(r'''
plt.step(range(len(rs["world"])), rs["world"], where="post"); plt.xlabel("step"); plt.ylabel("live workers")
plt.title("elastic training: crash, then a late joiner"); plt.yticks(range(0, 5)); plt.show()
'''),
]

main("15_distributed", "Distributed and federated training",
     """`dsml::distributed`: ring all-reduce, data-parallel SGD, sharding and consistent hashing, federated
averaging with differential privacy and secure aggregation, an authenticated multi-process TCP ring,
and elastic training that tolerates crashes and late joiners. MPI and NCCL back-ends are not
implemented.""", cells)
