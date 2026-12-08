# Cross-attack robustness of degree-preserving network designs

The study evaluates each original network and seven rewired designs under seven node-removal protocols. The [BA500 robustness matrix](results/R_mean.csv) gives the 56 means plotted in Fig. 4(a). Each cell averages 50 independent input networks.

For individual network scores, attack-rank changes, optimization times, BA500 candidate swaps and the Appendix C statistical tables, see the [detailed experimental data](results/detailed_data/README.md).

## Reproduce the paper

To rebuild the figures and tables on Linux x86-64, clone the repository and build the Docker image. The image uses Python 3.7.12, installs the [CPU dependencies](environment/requirements-cpu.txt) and compiles FINDER. The trained checkpoint is included. The root-level `requirements.txt` belongs to the earlier GPU demo.

```bash
git clone --depth 1 https://github.com/DuneArrakis/Cross_Attack_Robustness.git
cd Cross_Attack_Robustness
docker build --platform linux/amd64 -t cross-attack-paper .
mkdir -p work
docker run --platform linux/amd64 --rm --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -v "$PWD/work:/work/work" cross-attack-paper \
  python reproduce.py
```

With rootless Docker, omit `--user "$(id -u):$(id -g)"` from the examples. The default container user already maps to the account that owns `work/`.

If downloads from PyPI stall, select a mirror with the `PIP_INDEX_URL` build argument. This example uses the Tencent Cloud mirror.

```bash
docker build --platform linux/amd64 \
  --build-arg PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple \
  -t cross-attack-paper .
```

The script rebuilds the figures and tables from the archived curves and writes them to `work/figures/`. To replay all 16,800 synthetic dismantling curves from the original and rewired graphs and their node-removal orders, add `--replay-orders`.

| Manuscript | Output under `work/` | Source |
| --- | --- | --- |
| Table 1 | CPU time per attack evaluation (ms) | [Recorded times on one original Barabási–Albert network](reproduction/diagnostics/timing/graph_0_timings.csv), 500 nodes, three attachments per new node |
| Fig. 3 | `figures/curves.pdf` | BA500 curves averaged on a common removal grid, displayed through 50% removal |
| Fig. 4 | `figures/matrix.pdf`, `BA_N500/R_mean.csv`, `BA_N500/defense_ranking.csv` | Raw curves, one design mean per input, paired input resampling |
| Figs. 5 and B.1 | `figures/topology.pdf`, `figures/topology_uncertainty.pdf` | Rewired and original BA500 edge lists |
| Figs. 6–7 | `figures/feedback.pdf`, `figures/exchange.pdf` | Measured trajectories, candidate statistics and the selected BA30 exchange |
| Fig. 8 | `figures/onion.pdf` | Curves for HDA, DomiRank, Wu–Holme and Modified Onion on 50 matched BA500 degree sequences |
| Table 2 | `figures/design_rows.tex` | Seven-attack means for the original graph, seven optimization targets and two direct constructions. Synthetic cells give the mean and sample SD across networks. The two direct constructions on each empirical degree sequence give the mean and sample SD across 50 realizations |
| Appendix A | `figures/original_rows.tex`, `figures/timing_rows.tex` | Original-network scores and test-attack ranks before and after rewiring (Table A.1), plus CPU time for initial and candidate evaluations (Table A.2) |
| Appendix C, Tables C.1–C.5 | Five LaTeX tables in `figures/`, plus `cross_attack_summary.csv` and `paired_comparisons.csv` in each setting directory | [Browse the 13 statistical tables and field guide](results/detailed_data/appendix_c) or [download them together](results/appendix_c_statistics.zip) |

To print the Table 1 medians from the recorded process CPU times, run `python -m run.analysis.benchmark_attacks` in the repository root. To repeat the timings on the archived input, run the command below with the paper image. Each method has one warm-up and seven timed evaluations on BA500 `graph_0`. Each evaluation computes the full dismantling curve, including parameter selection for DomiRank. The repeat writes the individual observations to `work/table1/graph_0_timings.csv` and prints the medians for your machine.

```bash
docker run --platform linux/amd64 --rm --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -v "$PWD/work:/work/work" cross-attack-paper \
  python -m run.analysis.benchmark_attacks --rerun
```

For every setting, `R_mean.csv` gives the underlying scores for Table A.1. Each row fixes the design. Sorting the test attacks by increasing robustness across that row, before rounding, gives their effectiveness ranks.

The script compares all Fig. 4 cells, design means and bootstrap endpoints with the published numerical records. It checks the Table 2 and Appendix A LaTeX rows and recomputes all 512 original/optimized robustness summaries and 1,470 synthetic-network paired comparisons in Appendix C from the scored curves. The input network is the resampling unit for the 10,000 bootstrap draws (seed 20261014). For a graph with `N` nodes, each archived curve gives `LCC(q)/N` in the column named `R`. The scalar robustness is the sum of that column over `q = 1, …, N` divided by `N`.

Section 3.2 compares HDA and DomiRank under the five other test attacks. Their means are in `work/BA_N500/five_common_attacks.csv`. The [common-candidate data](reproduction/diagnostics/feedback/README.md) show how the seven objectives scored the same BA500 swaps.

## Repeat the optimization

This example repeats the HDA optimization on BA100 input `graph_0` and tests the original and rewired graphs under all seven attacks. It compares the final topology and all 14 robustness scores with the published run.

```bash
docker run --platform linux/amd64 --rm --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -v "$PWD/work:/work/work" cross-attack-paper \
  python reproduce.py --check-example
```

For a full synthetic setting, extract the paper inputs and run its configuration in the same mounted directory. For example, the following repeats all 50 BA500 networks with the original search budgets.

```bash
docker run --platform linux/amd64 --rm --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -v "$PWD/work:/work/work" cross-attack-paper sh -c \
  'python reproduce.py --extract-inputs BA_N500 && python -m run pipeline --config reproduction/configs/BA_N500.json'
```

Each [synthetic configuration](reproduction/configs) records its graph-generation seed, optimization and evaluation seed bases, annealing schedule and method options. Each archive contains the actual task seeds. The machine-readable [settings table](reproduction/settings.json) lists all eight settings. CPU hours in Appendix A were measured on the original runs and will depend on the host during a rerun.

## Direct constructions in Fig. 8 and Table 2

Each file below contains 700 full curves, one for each combination of two designs, 50 input networks and seven test attacks. The `lcc_counts` array stores integer largest-component sizes from zero removals through the last node. Its axes are design, input network, test attack and removal count. The first three axes have labels in the same file. The keys `onion` and `backbone_rank_a3` identify Wu–Holme and Modified Onion. Fig. 8 plots the first half of the BA500 mean curves. Table 2 uses every removal step after the initial state.

[BA100](reproduction/diagnostics/onion/BA100_construction_curves.npz) · [BA300](reproduction/diagnostics/onion/BA300_construction_curves.npz) · [BA500](reproduction/diagnostics/onion/BA500_construction_curves.npz) · [BA1000](reproduction/diagnostics/onion/BA1000_construction_curves.npz) · [ER500](reproduction/diagnostics/onion/ER500_construction_curves.npz) · [WS500](reproduction/diagnostics/onion/WS500_construction_curves.npz)

The [synthetic scores](reproduction/diagnostics/onion/tables/per_graph_scores.csv) give the two construction rows of Table 2 at the input-network level. The [empirical scores](reproduction/diagnostics/onion/empirical_construction_scores.csv) give the results for each realization. For each observed degree sequence (USAir97 and EUpower217), Wu–Holme and Modified Onion each have 50 independent realizations, labeled `seed_000` through `seed_049`. Table 2 averages the seven attack scores within each realization, then reports the mean and sample standard deviation of those 50 averages.

The [200 empirical construction records](reproduction/diagnostics/onion/empirical_onion_50_runs.csv) also give the numeric seed, initial largest-component size, number of unpaired edge ends after initial pairing, and seven-attack mean (`R7`) for both methods. The [Wu–Holme pairing records](reproduction/diagnostics/onion/empirical_wu_holme_pairing.csv) give the seed for each empirical realization, the number of edge ends still unpaired after the initial pairing stage, and the size of the largest component in the completed graph before any node removals. The final reshuffling step pairs the remaining edge ends and preserves the input degree sequence.

The [construction seeds](reproduction/diagnostics/onion/ring_seeds.csv) cover Modified Onion and an archived random-order control on all 300 synthetic inputs. For each input the degree-ordered and random rings use the same starting degree sequence and seed. The [constructor](run/optimization/onion_ring.py) reserves the ring and leaf edges before pairing the remaining stubs with the degree-layer preference used in the paper.

The following command builds both variants for one input, checks their graph files against the original measurements, and writes the edge lists under `work/rings/`. Choose any setting and instance listed in the seed table.

```bash
docker run --platform linux/amd64 --rm --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -v "$PWD/work:/work/work" cross-attack-paper \
  python reproduce.py --check-rings BA_N100 graph_0
```

## Data and method names

- The six [synthetic archives](reproduction/archives) contain 300 original graphs, 2,100 optimized graphs, all 16,800 removal orders and curves, the evaluation records and search summaries. Each ZIP covers one setting.
- USAir97 and EUpower217 each contribute one empirical observation. Their ZIPs supply all 56 measured curves, evaluation records, search summaries and timing totals per setting. The [input files and provenance](real_data/README.md) identify the 217-node, 320-edge EUpower graph used in Table 2.
- The [diagnostic data](reproduction/diagnostics) include BA500 per-network feedback, bootstrap draws, BA30 before/after evidence, and per-network construction scores. The figures retain the paper’s labels. `Zheng` in the raw records and configuration denotes SRA.
- The historical root scripts (`generate.py`, `curve_repeat.py` and related scripts) and their [four-method example](results/legacy_demo) belong to the earlier demonstration. The paper workflow uses `reproduce.py` and `python -m run`. [Implementation credits](reproduction/attribution.md).
