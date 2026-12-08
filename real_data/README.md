# Empirical network inputs

Each file is a single undirected, unweighted topology. The header records the number of vertices. Each remaining line contains two zero-based vertex indices and an empty edge-attribute dictionary.

| Setting | Input topology | Nodes | Edges |
| --- | --- | ---: | ---: |
| EUpower217 | [graph_EUpower.txt](graph_EUpower.txt) | 217 | 320 |
| USAir97 | [graph_USAir97_0.txt](graph_USAir97_0.txt) | 332 | 2,126 |

**EUpower217.** The western European subgraph was reconstructed from the 2002 winter off-peak case of the Zhou–Bialek model. All vertices in the selected region (model areas 1 and 2) were retained. Internal connections were converted to undirected edges and parallel edges were merged. The resulting graph is connected. Its node and edge counts, assortativity, mean path length and clustering agree with the values reported by Zeng and Liu at their published precision. Earlier commits contain a 213-node, 316-edge file under the same filename. Table 2 uses the 217-node graph linked above. [Zhou and Bialek (2005)](https://doi.org/10.1109/TPWRS.2005.846178) · [Zeng and Liu (2012)](https://doi.org/10.1103/PhysRevE.85.066130)

**USAir97.** The 332 vertices represent airports and the edges represent routes. The file preserves the vertex indices and edge order used for the published evaluations. [Network Data Repository](https://networkrepository.com/)

The [USAir97 designs](rewired/USAir97) and [EUpower217 designs](rewired/EUpower217) contain the seven hypothetical rewired networks for each empirical input. Each file keeps the vertex indices of its input. The filenames use the optimization method labels from the paper. The study archives contain the 56 measured largest-component curves for each network.

Run `python reproduce.py` in the study container to check that rewiring preserves each vertex’s degree and rebuild the empirical results in Table 2 from the measured curves and construction scores. The empirical node-removal orders are held in the authors’ local archive.
