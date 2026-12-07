"""Small-map parameter screening; preserves existing controller files."""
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
    a = p.parse_args()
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
    factories = {k:factory(v) for k,v in configs.items()}
    factories['V0'] = original_class(a.ref)
    results = {k:[] for k in factories}
    print('V1 defaults:', {k:decode(BEST_GENES)[k] for k in VALUES}, flush=True)
    with open(a.output,'x',newline='',encoding='utf-8') as f:
        writer = None
        for case in a.cases:
            for opp in a.opponents:
                for seed in range(a.start,a.start+a.games):
                    order = list(factories)
                    random.Random(seed).shuffle(order)
                    for name in order:
                        row = run([factories[name],OPPONENTS[opp]],case,seed,bool(seed%2))[0]
                        record = dict(config=name, overrides=json.dumps(configs.get(name,{}),sort_keys=True),case=case,opponent=opp,seed=seed,reverse=bool(seed%2),**row)
                        if writer is None:
                            writer=csv.DictWriter(f,fieldnames=list(record)); writer.writeheader()
                        writer.writerow(record); f.flush()
                        results[name].append(record)
                    print(f'{case}/{opp} seed {seed} complete ({len(order)} games)',flush=True)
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
