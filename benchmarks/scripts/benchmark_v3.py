"""Paired Kessler benchmarks. Run from the project root; no Git changes."""
import argparse
import contextlib
import csv
import io
import random
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path
import numpy as np
from kesslergame import Scenario, TrainerEnvironment, GraphicsType
from ast_destroyer import AstDestroyer as V1Controller

def AstDestroyer():
    controller = V1Controller()
    controller.p.update({
        "esc_temp": 0.3,
        "w_threat": 0.1
    })
    return controller
from test_controller import TestController
from scott_dick_controller import ScottDickController
from dion_controller import DionController

CASES = {
    'standard': (1000, 800, 10), 'small': (800, 600, 10),
    'large': (1600, 1200, 10), 'sparse': (1000, 800, 5),
    'dense': (1000, 800, 20), 'stress': (800, 600, 20),
}
OPPONENTS = {'test': TestController, 'scott': ScottDickController, 'dion': DionController}


def original_class(ref):
    source = subprocess.check_output(['git', 'show', f'{ref}:ast_destroyer.py'])
    module = types.ModuleType('original_ast_destroyer')
    module.__file__ = str(Path('ast_destroyer.py').resolve())
    sys.modules[module.__name__] = module
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
    return module.AstDestroyer


def run(classes, case, seed, reverse=False):
    w, h, n = CASES[case]
    random.seed(seed)
    np.random.seed(seed)
    controllers = [cls() for cls in classes]
    if reverse:
        controllers.reverse()
    scenario = Scenario(name=f'{case}-{seed}', num_asteroids=n,
        ship_states=[{'position': (.4*w, .5*h), 'angle': 90, 'lives': 3, 'team': 1, 'mines_remaining': 3},
                     {'position': (.4*w, .75*h), 'angle': 90, 'lives': 3, 'team': 2, 'mines_remaining': 3}],
        map_size=(w,h), time_limit=60, ammo_limit_multiplier=0,
        stop_if_no_ammo=False, seed=seed)
    game = TrainerEnvironment(settings={'perf_tracker': True, 'graphics_type': GraphicsType.NoGraphics,
        'realtime_multiplier': 0, 'graphics_obj': None, 'frequency': 30})
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        score, _ = game.run(scenario=scenario, controllers=controllers)
    wall = time.perf_counter()-start
    teams = list(score.teams)
    if reverse:
        teams.reverse()
    rows = []
    for t, other in [(teams[0], teams[1]), (teams[1], teams[0])]:
        rows.append(dict(hits=t.asteroids_hit, shots=t.shots_fired, bullets_hit=t.bullets_hit,
            accuracy=t.accuracy, deaths=t.deaths, eliminated=int(t.deaths>=3),
            opponent_hits=other.asteroids_hit, win=int(t.asteroids_hit>other.asteroids_hit),
            tie=int(t.asteroids_hit==other.asteroids_hit), sim_time=score.sim_time,
            stop=score.stop_reason.name, wall_seconds=wall))
    return rows


def summarize(pairs):
    a,b=zip(*pairs)
    delta=[y['hits']-x['hits'] for x,y in pairs]
    rng=random.Random(12345)
    boot=sorted(statistics.mean(rng.choices(delta,k=len(delta))) for _ in range(5000))
    print(f'Pairs: {len(pairs)} | improved/tied/worse: {sum(d>0 for d in delta)}/{delta.count(0)}/{sum(d<0 for d in delta)}')
    print(f'Mean paired hit change: {statistics.mean(delta):+.2f}; descriptive bootstrap 95% CI [{boot[125]:.2f}, {boot[4874]:.2f}]')
    for name,rows in [('original',a),('modified',b)]:
        hits=[r['hits'] for r in rows]
        shots=sum(r['shots'] for r in rows)
        acc=sum(r['bullets_hit'] for r in rows)/max(shots,1)
        print(f'{name}: hits={sum(hits)}, median={statistics.median(hits)}, min={min(hits)}, '
              f'deaths={sum(r["deaths"] for r in rows)}, eliminated={sum(r["eliminated"] for r in rows)}, '
              f'wins_by_hits={sum(r["win"] for r in rows)}, accuracy={acc:.2%}')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--ref',default='9adb557')
    p.add_argument('--games',type=int,default=10,help='seeds per case/opponent')
    p.add_argument('--start',type=int,default=1001)
    p.add_argument('--cases',nargs='+',choices=CASES,default=['standard'])
    p.add_argument('--opponents',nargs='+',choices=OPPONENTS,default=['test'])
    p.add_argument('--head-to-head',action='store_true')
    p.add_argument('--output',default='robustness_results.csv')
    args=p.parse_args()
    if args.games<1: p.error('--games must be positive')
    original=original_class(args.ref)
    writer=None
    with open(args.output,'x',newline='',encoding='utf-8') as f:
        def save(row):
            nonlocal writer
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); f.flush()
        for case in args.cases:
            for opp in (['head-to-head'] if args.head_to_head else args.opponents):
                pairs=[]
                for seed in range(args.start,args.start+args.games):
                    if args.head_to_head:
                        for reverse in (False,True):
                            a,b=run([original,AstDestroyer],case,seed,reverse)
                            for version,row in [('original',a),('modified',b)]:
                                save(dict(case=case,opponent=opp,seed=seed,reverse=reverse,version=version,**row))
                            pairs.append((a,b))
                    else:
                        reverse=bool(seed%2)
                        results={}
                        order=[('original',original),('modified',AstDestroyer)]
                        if reverse: order.reverse()
                        for version,cls in order:
                            row=run([cls,OPPONENTS[opp]],case,seed,reverse)[0]
                            results[version]=row
                            save(dict(case=case,opponent=opp,seed=seed,reverse=reverse,version=version,**row))
                        pairs.append((results['original'],results['modified']))
                    print(f'{case}/{opp} seed {seed} complete',flush=True)
                print(f'\n--- {case}/{opp} ---')
                if args.head_to_head:
                    print('Head-to-head: both starting sides tested; bootstrap omitted because games share seeds.')
                    print('Original wins:',sum(a['win'] for a,b in pairs),'Modified wins:',sum(b['win'] for a,b in pairs),'Ties:',sum(a['tie'] for a,b in pairs))
                else: summarize(pairs)
    print('Saved',args.output)

if __name__=='__main__':
    main()
