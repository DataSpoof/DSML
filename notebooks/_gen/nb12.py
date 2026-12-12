from nblib import md, py, rs, main

# A "two communities" graph: two dense groups of 15 nodes joined by a few bridge edges.
SBM = r'''
fn two_communities(seed: u64) -> dsml::graph::Graph {
    let mut rng = dsml::core::Rng::new(seed);
    let mut g = dsml::graph::Graph::undirected(30);
    for u in 0..30 { for v in u + 1..30 {
        let same = (u < 15) == (v < 15);
        if rng.next_f64() < if same { 0.35 } else { 0.02 } { g.add_edge(u, v, 1.0).unwrap(); }
    }}
    g
}
'''

cells = [
    md("## 1. Shortest paths, spanning trees and traversal"),
    rs(r'''
use dsml::graph::Graph;
use dsml::graph::paths::{dijkstra, path_to, astar, bellman_ford};
use dsml::graph::algo::minimum_spanning_tree;

// a small road network: (from, to, km)
let roads = "0 1 7\n0 2 9\n0 5 14\n1 2 10\n1 3 15\n2 3 11\n2 5 2\n3 4 6\n4 5 9";
let g = Graph::parse_edge_list(roads, false)?;
println!("{} nodes, {} edges", g.n(), g.n_edges());
let (dist, prev) = dijkstra(&g, 0)?;
println!("Dijkstra distances from 0: {:?}", dist);
println!("shortest path 0 -> 4: {:?}", path_to(&prev, 0, 4));
println!("A* (zero heuristic) 0 -> 4: {:?}", astar(&g, 0, 4, |_| 0.0));
println!("Bellman-Ford agrees: {}", bellman_ford(&g, 0)? == dist);
let (tree, w) = minimum_spanning_tree(&g);
println!("minimum spanning tree weight {w}: {:?}", tree);
println!("BFS order {:?}, DFS order {:?}", g.bfs(0), g.dfs(0));
let dag = Graph::from_edges(5, true, &[(0, 1, 1.0), (0, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0), (3, 4, 1.0)])?;
println!("topological order of a DAG: {:?}", dag.topological_sort()?);
'''),
    md("## 2. Centrality and communities"),
    rs(SBM + r'''
use dsml::graph::algo::{pagerank, betweenness_centrality, clustering_coefficient};
use dsml::graph::community::{louvain, label_propagation, modularity};

let g = two_communities(1);
let truth: Vec<usize> = (0..30).map(|i| (i >= 15) as usize).collect();
let lv = louvain(&g, 0);
let lp = label_propagation(&g, 100, 0);
let agree = |a: &[usize]| { let s = a.iter().zip(&truth).filter(|(x, y)| (**x == a[0]) == (**y == truth[0])).count(); s.max(30 - s) };
println!("{} edges; modularity of the true split {:.3}", g.n_edges(), modularity(&g, &truth));
println!("Louvain:           {} communities, modularity {:.3}, {} of 30 nodes grouped correctly", lv.iter().max().unwrap() + 1, modularity(&g, &lv), agree(&lv));
println!("label propagation: {} communities, modularity {:.3}", lp.iter().collect::<std::collections::BTreeSet<_>>().len(), modularity(&g, &lp));
let pr = pagerank(&g, 0.85, 1e-10, 100);
let bc = betweenness_centrality(&g);
let top = |v: &[f64]| { let mut i: Vec<usize> = (0..v.len()).collect(); i.sort_by(|a, b| v[*b].total_cmp(&v[*a])); i[..3].to_vec() };
println!("top PageRank nodes {:?}; top betweenness nodes {:?}", top(&pr), top(&bc));
println!("mean clustering coefficient {:.3}", clustering_coefficient(&g).iter().sum::<f64>() / 30.0);
nb::emit("edges", &g.edges().iter().map(|e| (e.0, e.1)).collect::<Vec<_>>());
nb::emit("louvain", &lv);
nb::emit("pagerank", &pr);
'''),
    py(r'''
# a simple spring layout in NumPy for drawing
E = np.array(rs["edges"]); n = 30
rng = np.random.default_rng(0); P = rng.normal(size=(n, 2))
for _ in range(300):
    D = P[:, None] - P[None]; d = np.linalg.norm(D, axis=-1) + 1e-9
    F = (D / d[..., None] ** 3).sum(1) * 0.05
    for a, b in E: F[a] -= (P[a] - P[b]) * 0.05; F[b] -= (P[b] - P[a]) * 0.05
    P += np.clip(F, -0.2, 0.2)
plt.figure(figsize=(5, 4))
for a, b in E: plt.plot(*P[[a, b]].T, c="gray", lw=0.4)
plt.scatter(P[:, 0], P[:, 1], c=rs["louvain"], s=2000 * np.array(rs["pagerank"]), cmap="Set1", zorder=3)
plt.title("Louvain communities (size = PageRank)"); plt.axis("off"); plt.show()
'''),
    md("""## 3. Node embeddings, link prediction and a graph neural network
DeepWalk learns node vectors from random walks. The GCN classifies nodes when only two
labels (one per community) are known."""),
    rs(SBM + r'''
use dsml::graph::embed::{deepwalk, Gcn};
use dsml::graph::link::{predict_links, adamic_adar};

let g = two_communities(1);
let emb = deepwalk(&g, 16, 10, 20, 0)?;
let cos = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() / (a.iter().map(|x| x * x).sum::<f32>().sqrt() * b.iter().map(|x| x * x).sum::<f32>().sqrt());
let (mut same, mut diff) = (vec![], vec![]);
for u in 0..30 { for v in u + 1..30 { if (u < 15) == (v < 15) { same.push(cos(&emb[u], &emb[v])) } else { diff.push(cos(&emb[u], &emb[v])) } } }
let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
println!("DeepWalk: mean cosine within a community {:.3}, across communities {:.3}", mean(&same), mean(&diff));

let links = predict_links(&g, 5, adamic_adar);
println!("top predicted new links (Adamic-Adar): {:?}", links.iter().map(|l| (l.0, l.1)).collect::<Vec<_>>());
println!("of these, {} join nodes of the same community", links.iter().filter(|l| (l.0 < 15) == (l.1 < 15)).count());

// GCN with identity features: only node 0 (community 0) and node 29 (community 1) are labelled
let feats: Vec<f32> = (0..30 * 30).map(|i| if i / 30 == i % 30 { 1.0 } else { 0.0 }).collect();
let mut labels = vec![None; 30];
labels[0] = Some(0); labels[29] = Some(1);
let mut gcn = Gcn::new(&g, &feats, 30, 16, 2, 0)?;
let loss = gcn.fit(&labels, 100, 0.01);
let pred = gcn.predict();
let correct = (0..30).filter(|&i| pred[i] == (i >= 15) as usize).count();
println!("GCN with 2 labelled nodes: loss {:.3} -> {:.4}, {correct} of 30 nodes classified correctly", loss[0], loss.last().unwrap());
'''),
]

main("12_graphs", "Graphs",
     """`dsml::graph`: graph structures, traversal, shortest paths, spanning trees, centrality, community
detection, link prediction, DeepWalk embeddings and graph convolutional networks.""", cells)
