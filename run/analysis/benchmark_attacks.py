"""Print the Table 1 CPU times or repeat the benchmark on the archived BA500 graph."""
import argparse
import csv
import io
import json
import math
import os
import random
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from run.reproducibility import THREAD_ENVIRONMENT

ROOT = Path(__file__).resolve().parents[2]
METHODS = ('HDA', 'CI', 'EI', 'CoreHD', 'FINDER', 'DomiRank', 'SRA')
RECORDED = ROOT / 'reproduction/diagnostics/timing/graph_0_timings.csv'


def rerun(work):
    # Apply the paper's CPU settings before loading numerical libraries or FINDER.
    os.environ.update(THREAD_ENVIRONMENT)
    from run.datasets.io import load_graph
    from run.experiments.timing import measure_attack, require_success

    config = json.loads((ROOT / 'reproduction/configs/BA_N500.json').read_text())
    with ZipFile(ROOT / 'reproduction/archives/BA_N500.zip') as archive:
        path = archive.extract('inputs/graph_0.txt', work)
        with archive.open('evaluations.csv') as stream:
            originals = {row['attack']: row for row in csv.DictReader(io.TextIOWrapper(stream))
                         if row['instance_id'] == 'graph_0' and row['design'] == 'Original'}

    graph = load_graph(path)
    rng = random.Random(101)
    rows = []
    for repeat in range(8):
        methods = list(METHODS)
        if repeat:
            rng.shuffle(methods)
        for method in methods:
            key = 'Zheng' if method == 'SRA' else method
            reference = originals[key]
            seed = int(reference['attack_seed'])
            result, timing = measure_attack(graph, key, config['attack_options'].get(key, {}),
                                            stage='evaluation', attack_seed=seed)
            require_success(result, timing)
            if not math.isclose(result.robustness, float(reference['R']), rel_tol=0, abs_tol=1e-12):
                raise ValueError('Archived robustness score differs for ' + method)
            rows.append(dict(instance_id='graph_0', design='Original', method=method,
                             round=repeat, warmup=int(repeat == 0),
                             process_cpu_seconds=timing['cpu_seconds'], wall_seconds=timing['wall_seconds'],
                             R=result.robustness, archived_R=reference['R'], attack_seed=seed,
                             n_attack_rollouts=timing['n_attack_rollouts']))

    output = work / 'graph_0_timings.csv'
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rerun', action='store_true', help='measure fresh times in the paper environment')
    args = parser.parse_args()
    path = rerun(ROOT / 'work/table1') if args.rerun else RECORDED
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    print('Method   Median process CPU time (ms)')
    for method in METHODS:
        runs = [row for row in rows if row['method'] == method and row['warmup'] == '0']
        if sorted(int(row['round']) for row in runs) != list(range(1, 8)):
            raise ValueError('Expected seven timed runs for ' + method)
        print('{:<8} {:>6,.0f}'.format(method, 1000 * median(float(row['process_cpu_seconds']) for row in runs)))


if __name__ == '__main__':
    main()
