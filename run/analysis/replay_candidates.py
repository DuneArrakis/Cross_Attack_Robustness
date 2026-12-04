"""Rebuild the Fig. 6 candidate records from the original BA500 scores and seeds."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import io
import math
from pathlib import Path
import random
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from ..config import PROJECT_ROOT
from ..datasets.io import load_graph
from ..optimization.sa import random_edge_reconnect
from ..reproducibility import derive_seed

NETWORKS = PROJECT_ROOT / 'reproduction/archives/BA_N500.zip'
DETAILS = PROJECT_ROOT / 'results/detailed_data'


def layer_total(graph, layers):
    """Sum the largest number of degree-k vertices joined through degrees <= k."""
    neighbors = graph.get_adjlist()
    parent = list(range(graph.vcount()))
    size = [1] * len(parent)
    active = [False] * len(parent)

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    total = 0
    for vertices in layers:
        for v in vertices:
            active[v] = True
        for v in vertices:
            for w in neighbors[v]:
                if not active[w]:
                    continue
                a, b = root(v), root(w)
                if a != b:
                    if size[a] < size[b]:
                        a, b = b, a
                    parent[b] = a
                    size[a] += size[b]
        total += max(Counter(root(v) for v in vertices).values())
    return total


def graph_from_archive(archive, name, temporary):
    path = temporary / Path(name).name
    path.write_bytes(archive.read(name))
    return load_graph(path)


def read_timing_log(path, row):
    """Extract the two replay fields directly from a native BA500 timings.csv."""
    shape = (int(row['iterations']), int(row['N_per_iter']))
    scores = np.empty(shape, dtype=np.float64)
    changed = np.empty(shape, dtype=bool)
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        baseline, initial = next(reader), next(reader)
        if (baseline['stage'] != 'baseline' or initial['stage'] != 'sa_initial'
                or initial['instance_id'] != row['instance_id'] or initial['attack'] != row['target']
                or float(initial['R']) != float(row['initial_R'])):
            raise ValueError('Timing log does not match the selected BA500 search')
        for i, j in np.ndindex(shape):
            event = next(reader)
            if (event['stage'] != 'sa_candidate' or event['status'] != 'ok'
                    or int(event['iteration']) != i + 1 or int(event['candidate']) != j + 1
                    or event['proposal_changed'] not in ('True', 'False')):
                raise ValueError('Invalid proposal in timing log at {}, {}'.format(i + 1, j + 1))
            scores[i, j] = float(event['R'])
            changed[i, j] = event['proposal_changed'] == 'True'
        final = next(reader)
        if (final['stage'] != 'postcheck' or float(final['R']) != float(row['best_R'])
                or next(reader, None) is not None):
            raise ValueError('Timing log does not end at the recorded search outcome')
    return scores, changed


def rebuild(row, scores, changed, graph, final_graph):
    steps, batch = int(row['iterations']), int(row['N_per_iter'])
    if scores.shape != (steps, batch) or changed.shape != scores.shape:
        raise ValueError('Proposal log shape differs from the original search')
    seed = int(row['optimization_seed'])
    pairing = row['swap_pairing']
    rng = random.Random(derive_seed(seed, 'acceptance'))
    temperature = float(row['T_max'])
    cooling = float(row['alpha'])
    degree_groups = defaultdict(list)
    for v, degree in enumerate(graph.degree()):
        degree_groups[degree].append(v)
    layers = [degree_groups[k] for k in sorted(degree_groups)]
    n = graph.vcount()
    current_score = best_score = float(row['initial_R'])
    current_layer = best_layer = layer_total(graph, layers)
    best_graph = graph
    # Keep the logged floats for acceptance: two equal integer areas can round differently.
    candidate_area = np.rint(scores * n**2).astype(np.uint32)
    if not np.allclose(candidate_area, scores * n**2, rtol=0, atol=1e-6):
        raise ValueError('Logged score does not correspond to an integer component area')
    candidate_layer = np.empty(scores.shape, dtype=np.uint16)
    decision_area = np.empty_like(candidate_area)
    decision_layer = np.empty_like(candidate_layer)
    accepted = np.zeros(scores.shape, dtype=bool)
    current_areas = np.empty(steps + 1, dtype=np.uint32)
    current_layers = np.empty(steps + 1, dtype=np.uint16)
    best_areas = np.empty_like(current_areas)
    best_layers = np.empty_like(current_layers)
    best_areas[0] = current_areas[0] = round(current_score * n**2)
    best_layers[0] = current_layers[0] = current_layer

    for i in range(steps):
        # All proposals in an iteration start from the same graph.
        base = graph
        for j in range(batch):
            candidate = base.copy()
            proposal_rng = random.Random(derive_seed(seed, i + 1, j + 1))
            valid = random_edge_reconnect(candidate, proposal_rng, pairing=pairing)
            if valid != changed[i, j]:
                raise ValueError('Swap status differs at iteration {}, proposal {}'.format(i + 1, j + 1))
            layer = layer_total(candidate, layers) if valid else current_layers[i]
            score = float(scores[i, j])
            candidate_layer[i, j] = layer
            decision_layer[i, j] = current_layer
            decision_area[i, j] = round(current_score * n**2)
            delta = score - current_score
            if delta > 0 or rng.random() < math.exp(delta / temperature):
                accepted[i, j] = True
                graph, current_score, current_layer = candidate, score, layer
                if score - best_score > 1e-10:
                    best_graph, best_score, best_layer = candidate, score, layer
        current_areas[i + 1] = round(current_score * n**2)
        current_layers[i + 1] = current_layer
        best_areas[i + 1] = round(best_score * n**2)
        best_layers[i + 1] = best_layer
        temperature *= cooling

    if (best_graph.get_edgelist() != final_graph.get_edgelist()
            or best_score != float(row['best_R']) or accepted.sum() != int(row['accepted'])):
        raise ValueError('Replay differs from the recorded search outcome')
    return dict(base_sum_S=current_layers[:-1], base_sum_LCC=current_areas[:-1],
                candidate_sum_S=candidate_layer, candidate_sum_LCC=candidate_area,
                decision_sum_S=decision_layer, decision_sum_LCC=decision_area,
                valid_swap=changed, accepted=accepted, current_sum_S=current_layers,
                current_sum_LCC=current_areas, best_sum_S=best_layers, best_sum_LCC=best_areas)


def replay(job):
    row, output, timings = job
    instance, target = row['instance_id'], row['target']
    method = 'SRA' if target == 'Zheng' else target
    entry = instance + '/' + method + '.npz'
    with ZipFile(NETWORKS) as archive, TemporaryDirectory() as scratch:
        graph = graph_from_archive(archive, 'inputs/' + instance + '.txt', Path(scratch))
        final = graph_from_archive(archive, 'graphs/{}/Optimized_{}.txt'.format(instance, target), Path(scratch))
    if timings:
        scores, changed = read_timing_log(timings, row)
    else:
        with ZipFile(DETAILS / 'BA500_proposal_logs.zip') as logs:
            with np.load(io.BytesIO(logs.read(entry)), allow_pickle=False) as source:
                scores, changed = source['R'], source['proposal_changed']
    records = rebuild(row, scores, changed, graph, final)

    # Open the published records only after all twelve arrays have been reconstructed.
    with ZipFile(DETAILS / 'BA500_candidates.zip') as archive:
        with np.load(io.BytesIO(archive.read(entry)), allow_pickle=False) as reference:
            if set(records) != set(reference.files):
                raise ValueError('Candidate fields differ for ' + entry)
            for field, array in records.items():
                if not np.array_equal(array, reference[field]):
                    raise ValueError('Reconstructed field differs: {} {}'.format(entry, field))

    dest = output / entry
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=str(dest.parent), delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            np.savez_compressed(temp, **records)
        except BaseException:
            temp_path.unlink()
            raise
    temp_path.replace(dest)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument('--all', action='store_true', help='replay all 350 BA500 searches')
    select.add_argument('--one', nargs=2, metavar=('INSTANCE', 'METHOD'), help='for example, graph_0 HDA')
    parser.add_argument('--timings', type=Path, help='read the native timings.csv for the search selected with --one')
    parser.add_argument('--workers', type=int, default=1, help='number of independent searches to run at once')
    parser.add_argument('--out', type=Path, default=PROJECT_ROOT / 'work/rebuilt_candidates')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.timings and not args.one:
        parser.error('--timings needs one search selected with --one')
    with ZipFile(NETWORKS) as archive:
        rows = list(csv.DictReader(io.TextIOWrapper(archive.open('sa_summary.csv'))))
    if args.one:
        instance, method = args.one
        target = 'Zheng' if method == 'SRA' else method
        rows = [r for r in rows if r['instance_id'] == instance and r['target'] == target]
        if len(rows) != 1:
            parser.error('unknown BA500 instance or method')
    jobs = [(r, args.out, args.timings) for r in rows]
    if args.workers == 1:
        for job in jobs:
            print(replay(job), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for entry in pool.map(replay, jobs):
                print(entry, flush=True)
    print('Rebuilt and verified {} BA500 trajectories.'.format(len(jobs)))


if __name__ == '__main__':
    main()
