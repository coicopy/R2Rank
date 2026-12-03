# Pancreatic cancer RNA network and evaluation data

R2Rank uses a fixed heterogeneous network of 3,164 RNAs (643 lncRNAs, 168 miRNAs, and 2,353 mRNAs) and 77,258 undirected edges. The processed network is based on the [HATZFS pancreatic cancer network](https://github.com/HongJieTongXue/HATZFS/tree/master/data/PAAD_network). The files here provide the exact node ordering, graph and subgraphs used in R2Rank.

| File | Contents |
| --- | --- |
| [network_nodes.csv](network_nodes.csv) | One row per RNA. The zero-based compact_id identifies the same RNA throughout the network, ranking and benchmark. Other columns give the original global ID, RNA type, within-type ID and RNA name. |
| [network_edges.csv](network_edges.csv) | One row per undirected edge. Both endpoints are compact node IDs from network_nodes.csv. |
| [subgraph_memberships.csv](subgraph_memberships.csv) | The 698 fixed training subgraphs, each with 50 distinct nodes. local_index records each node's position within the subgraph. |
| [network.npz](network.npz) | NumPy archive containing the full adjacency matrix, the type-aligned and original subgraph orders, subgraph adjacency matrices and the compact-to-original node mapping. |
| [known_biomarkers.csv](known_biomarkers.csv) | Evaluation labels for all 3,164 network RNAs. known_label = 1 identifies one of 941 reference RNAs. A zero indicates that the RNA is absent from this reference set. |

The [final R2Rank ranking](../results/R2Rank_full_ranking.csv) lists all network RNAs. To check the reported retrieval counts, sort by rank in ascending order, take the first 100, 200 or 500 rows, and count the RNAs with known_label = 1. The expected counts are 82, 147 and 239, respectively.

The nine comparator rankings are available in the original [HATZFS Top1000.csv](https://github.com/HongJieTongXue/HATZFS/blob/master/data/Top1000.csv). The SHA-256 of the published CSV used here is 2f313b4b1d9cb71087eb717548a8a467330040908d8cd4e1cfb42f91fdda3c7a. For the common-network comparison, retain names present in network_nodes.csv in their original order before applying each ranking cutoff.

The full replay command described in the repository README additionally requires the matching model and analysis archive. The files in this directory alone are sufficient to inspect the graph and check the top-ranked reference hits against the supplied final ranking.
