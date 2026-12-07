"""Final V4-C head-to-head and action latency tests. Run from repository root."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
import argparse
import csv
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from benchmark_robustness import run, original_class, CASES, OPPONENTS
from ast_destroyer import AstDestroyer

original = None
PARAMS = {'V1': {}, 'V3': {'esc_temp': .3, 'w_threat': .1},
          'V4-C': {'margin': 1., 'esc_temp': .3, 'w_threat': .1}}

def init(ref):
    global original
    original = original_class(ref)

def factory(version, timings=None):
    base = original if version == 'V0' else AstDestroyer
    class Controller(base):
        def __init__(self):
            super().__init__()
            if version != 'V0':
                self.p.update(PARAMS[version])
        def actions(self, *args, **kwargs):
            if timings is None:
                return super().actions(*args, **kwargs)
            start = time.perf_counter_ns()
            result = super().actions(*args, **kwargs)
            timings.append((time.perf_counter_ns()-start)/1e6)
            return result
    return Controller

def duel(task):
    opponent, case, seed, reverse = task
    rows = run([factory('V4-C'), factory(opponent)], case, seed, reverse)
    return [dict(opponent=opponent, case=case, seed=seed, reverse=reverse,
                 version=version, **row) for version,row in zip(('V4-C',opponent),rows)]

def profile(case, seed, version):
    times = []
    row = run([factory(version,times), OPPONENTS['test']],case,seed,bool(seed%2))[0]
    if not times:
        raise RuntimeError('No action calls recorded')
    ordered = sorted(times)
    def percentile(p):
        return ordered[min(len(ordered)-1, int(p*(len(ordered)-1)))]
    return dict(case=case, seed=seed, version=version, calls=len(times),
                total_ms=sum(times), mean_ms=statistics.mean(times),
                median_ms=statistics.median(times), p95_ms=percentile(.95),
                p99_ms=percentile(.99), max_ms=max(times), **row)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['duel','timing'],required=True)
    p.add_argument('--games',type=int,default=50,help='Seeds per case; duels play both sides')
    p.add_argument('--start',type=int,default=14001)
    p.add_argument('--cases',nargs='+',choices=CASES,default=['standard','small','dense'])
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--ref',default='9adb557')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if min(a.games,a.workers)<1: p.error('Positive games and workers required')
    if a.mode=='timing' and a.workers!=1: p.error('Timing requires --workers 1')
    results=[]
    with open(a.output,'x',newline='',encoding='utf-8') as f:
        writer=None
        def save(rows):
            nonlocal writer
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader()
            writer.writerows(rows); f.flush(); results.extend(rows)
        if a.mode=='duel':
            tasks=[(opp,case,seed,rev) for opp in ('V0','V3') for case in a.cases
                   for seed in range(a.start,a.start+a.games) for rev in (False,True)]
            random.Random(42).shuffle(tasks)
            with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.ref,)) as pool:
                from concurrent.futures import as_completed
                futures=[pool.submit(duel,t) for t in tasks]
                for i,future in enumerate(as_completed(futures),1):
                    save(future.result())
                    if i%10==0 or i==len(tasks): print(f'{i}/{len(tasks)} games',flush=True)
        else:
            init(a.ref)
            for case in a.cases:
                for seed in range(a.start,a.start+a.games):
                    versions=['V0','V1','V3','V4-C']
                    random.Random(seed).shuffle(versions)
                    for version in versions:
                        save([profile(case,seed,version)])
                    print(f'{case} seed {seed} complete',flush=True)
    for case in a.cases:
        if a.mode=='duel':
            for opp in ('V0','V3'):
                print(f'\n{case} vs {opp}')
                for version in ('V4-C',opp):
                    r=[x for x in results if x['case']==case and x['opponent']==opp and x['version']==version]
                    print(version, 'wins',sum(x['win'] for x in r),'ties',sum(x['tie'] for x in r),
                          'hits',sum(x['hits'] for x in r),'deaths',sum(x['deaths'] for x in r),
                          'eliminations',sum(x['eliminated'] for x in r))
        else:
            print(f'\n{case} action latency (ms)')
            for version in ('V0','V1','V3','V4-C'):
                r=[x for x in results if x['case']==case and x['version']==version]
                print(version, 'weighted mean',round(sum(x['total_ms'] for x in r)/sum(x['calls'] for x in r),4),
                      'median game p95',round(statistics.median(x['p95_ms'] for x in r),4),
                      'max',round(max(x['max_ms'] for x in r),4))
    print('Saved',a.output)

if __name__=='__main__':
    main()
