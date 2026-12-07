"""Compare installed V4-C with the benchmarked V1 + overrides."""
import sys
from pathlib import Path
import importlib.util
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
sys.path.append(str(root / 'benchmarks' / 'scripts'))
from ast_destroyer import AstDestroyer
from benchmark_robustness import run, OPPONENTS
spec = importlib.util.spec_from_file_location('frozen_v1', root / 'benchmarks/scripts/ast_destroyer.py')
v1 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = v1
spec.loader.exec_module(v1)
def candidate():
    c = v1.AstDestroyer()
    c.p.update({'margin': 1., 'esc_temp': .3, 'w_threat': .1})
    return c
if __name__ == '__main__':
    assert AstDestroyer().p == candidate().p, 'Parameter mismatch'
    for case in ('standard', 'small', 'dense'):
        for seed in (16001, 16002):
            a = run([AstDestroyer, OPPONENTS['test']], case, seed, bool(seed % 2))[0]
            b = run([candidate, OPPONENTS['test']], case, seed, bool(seed % 2))[0]
            a.pop('wall_seconds'); b.pop('wall_seconds')
            assert a == b, (case, seed, a, b)
            print('PASS', case, seed)
