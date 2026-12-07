"""Small-map parameter screening; preserves existing controller files."""
import os
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import json
import random
from pathlib import Path
from benchmark_robustness import run, OPPONENTS, original_class, CASES
from ast_destroyer import AstDestroyer, decode, BEST_GENES

CASES.update({'intermediate': (900, 700, 10), 'small_moderate': (800, 600, 15)})

VALUES = {'plan_h': [1.25, 1.5, 2.0], 'margin': [0, 5, 10, 15],
          'w_threat': [.1, .3, .5], 'esc_temp': [.2, .3, .5],
          'keep_aim': [.1, .2, .5]}

def factory(overrides):
    def create():
        c = AstDestroyer()
        c.p.update(overrides)
        return c
    return create

_original = None

def init_worker(ref):
    global _original
    _original = original_class(ref)

def play(task):
    name, overrides, case, opp, seed = task
    cls = _original if name == 'V0' else factory(overrides)
    row = run([cls, OPPONENTS[opp]], case, seed, bool(seed % 2))[0]
    return dict(config=name, overrides=json.dumps(overrides, sort_keys=True),
                case=case, opponent=opp, seed=seed, reverse=bool(seed % 2), **row)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games', type=int, default=3)
    p.add_argument('--start', type=int, default=9001)
    p.add_argument('--cases', nargs='+', choices=CASES, default=['small','intermediate','small_moderate'])
    p.add_argument('--opponents', nargs='+', choices=OPPONENTS, default=['test'])
    p.add_argument('--output', default='v4_screen.csv')
    p.add_argument('--config', type=Path, help='JSON object of overrides to validate against V0 and V1')
    p.add_argument('--combine', action='store_true', help='Screen selected combinations plus V0 and V1')
    p.add_argument('--ref', default='9adb557')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--resume', action='store_true', help='Append missing games to an existing CSV from the same experiment')
    a = p.parse_args()
    if a.workers < 1: p.error('workers must be positive')
    if a.games < 1: p.error('games must be positive')
    configs = {'V1': {}, 'V3': {'esc_temp': .3, 'w_threat': .1}}
    if a.config and a.combine: p.error('choose --config or --combine')
    if a.config:
        overrides = json.loads(a.config.read_text())
        if not isinstance(overrides, dict) or not set(overrides) <= set(VALUES): p.error('invalid override keys')
        from ast_destroyer import GENE_SPEC
        bounds = {n:(lo,hi) for n,lo,hi in GENE_SPEC}
        for k,v in overrides.items():
            if not isinstance(v,(int,float)) or not bounds[k][0] <= v <= bounds[k][1]: p.error(f'invalid value for {k}')
        configs['V3'] = overrides
    elif a.combine:
        configs.update({
            'escape_03': {'esc_temp': .3},
            'escape_02': {'esc_temp': .2},
            'horizon_2': {'plan_h': 2.0},
            'escape_aim': {'esc_temp': .3, 'keep_aim': .2},
            'escape_threat': {'esc_temp': .3, 'w_threat': .1},
            'horizon_escape': {'plan_h': 2.0, 'esc_temp': .3},
            'horizon_escape_aim': {'plan_h': 2.0, 'esc_temp': .3, 'keep_aim': .2},
            'escape_aim_threat': {'esc_temp': .2, 'keep_aim': .2, 'w_threat': .1},
        })
    else:
        configs.update({f'{k}={v}':{k:v} for k,vs in VALUES.items() for v in vs})
    configs['V0'] = {}
    results = {k: [] for k in configs}
    tasks = []
    for case in a.cases:
        for opp in a.opponents:
            for seed in range(a.start, a.start+a.games):
                order = list(configs)
                random.Random(seed).shuffle(order)
                tasks.extend((name, configs[name], case, opp, seed) for name in order)
    def key(r):
        return (r['config'], r['case'], r['opponent'], int(r['seed']))
    expected = {(n,c,o,s): v for n,v,c,o,s in tasks}
    seen = set()
    path = Path(a.output)
    fields = None
    if a.resume:
        with path.open(newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            for r in reader:
                k = key(r)
                if k not in expected or k in seen or json.loads(r['overrides']) != expected[k] or r['reverse'] != str(bool(k[3]%2)):
                    raise ValueError(f'Incompatible or duplicate resume row: {k}')
                for col in ('hits','shots','bullets_hit','deaths','eliminated','opponent_hits','win','tie'):
                    r[col] = int(r[col])
                for col in ('accuracy','sim_time','wall_seconds'):
                    r[col] = float(r[col])
                seen.add(k)
                results[k[0]].append(r)
    pending = [t for t in tasks if (t[0],t[2],t[3],t[4]) not in seen]
    print(f'{len(seen)} completed; {len(pending)} remaining; {a.workers} workers', flush=True)
    start = time.perf_counter()
    with path.open('a' if a.resume else 'x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields) if fields else None
        if pending:
            with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker, initargs=(a.ref,)) as pool:
                futures = [pool.submit(play,t) for t in pending]
                for i, future in enumerate(as_completed(futures), 1):
                    record = future.result()
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(record)); writer.writeheader()
                    writer.writerow(record); f.flush()
                    results[record['config']].append(record)
                    elapsed = time.perf_counter()-start
                    print(f'{len(seen)+i}/{len(tasks)} | {record["case"]} {record["seed"]} {record["config"]} | ETA {(elapsed/i*(len(pending)-i))/60:.1f} min', flush=True)
    print(f'Elapsed: {(time.perf_counter()-start)/60:.2f} min')
    def metrics(rows):
        return (sum(r['win'] for r in rows), -sum(r['eliminated'] for r in rows), sum(r['hits'] for r in rows))
    print('\nRanking: wins by hits, then fewer eliminations, then total hits')
    for name,rows in sorted(results.items(),key=lambda kv:metrics(kv[1]),reverse=True):
        wins,neg_elim,hits=metrics(rows)
        print(f'{name:20s} wins={wins}/{len(rows)} eliminated={-neg_elim} hits={hits} deaths={sum(r["deaths"] for r in rows)} accuracy={sum(r["bullets_hit"] for r in rows)/max(1,sum(r["shots"] for r in rows)):.2%}')
        for case in a.cases:
            subset=[r for r in rows if r['case']==case]
            w,e,h=metrics(subset)
            print(f'  {case}: wins={w}/{len(subset)} eliminated={-e} hits={h}')
        # Do not automatically select a winner: inspect scenario-specific tradeoffs.
    print('Saved',a.output)

if __name__=='__main__': main()
