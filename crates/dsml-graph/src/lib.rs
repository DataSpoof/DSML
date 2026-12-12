//! # dsml-graph
//!
//! * [`graph`] — weighted (un)directed graph, edge-list I/O, BFS/DFS, connected components, topological sort
//! * [`paths`] — Dijkstra, A*, Bellman–Ford, Floyd–Warshall
//! * [`algo`] — minimum spanning tree (Kruskal), PageRank, degree / closeness / betweenness centrality, clustering coefficient
//! * [`community`] — label propagation, Louvain modularity optimisation, modularity score
//! * [`embed`] — DeepWalk node embeddings, graph convolutional network (GCN) node classifier
//! * [`link`] — link-prediction scores (common neighbours, Jaccard, Adamic–Adar, preferential attachment)

pub mod algo;
pub mod community;
pub mod embed;
pub mod graph;
pub mod link;
pub mod paths;

pub use graph::Graph;
