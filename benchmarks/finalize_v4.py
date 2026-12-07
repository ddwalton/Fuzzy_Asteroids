"""Organize the performance branch and install V4-C. Dry run by default."""
import argparse
import ast
import hashlib
from pathlib import Path
import subprocess
import sys

EXPECTED = '9de117001c3ee76732e188b14abe020a8a9095fbba53fca89e72f40b6e567ae3'
SCRIPTS = '''ast_destroyer_v2.py benchmark_robustness.py benchmark_v2.py benchmark_v3.py benchmark_v4_final.py run_extended.py test_periodic_geometry.py tune_v3.py tune_v3_combinations.py tune_v4.py tune_v4_combinations.py tune_v4_parallel.py v3_candidate.json'''.split()
RESULTS = '''head_to_head.csv opponent_results.csv smoke_test.csv standard_results.csv stress_results.csv v2_smoke.csv v2_stress_results.csv v3_combinations.csv v3_head_to_head.csv v3_head_to_head_dense.csv v3_screen.csv v3_smoke.csv v3_validation_opponents.csv v3_validation_standard.csv v3_validation_stress.csv v4_combinations.csv v4_final_head_to_head.csv v4_final_smoke.csv v4_final_timing.csv v4_screen.csv v4_screen_backup.csv v4_smoke.csv v4_validation_opponents.csv v4_validation_robustness.csv v4_validation_standard.csv'''.split()
README = '''# Performance benchmarks\n\nThe scripts directory contains a frozen V1 `ast_destroyer.py` (commit 14d6ee7), so historical parameter overrides retain their original meaning. V2 is experimental, not the production controller. Raw CSVs are in results.\n\nRun from the repository root in the activated virtual environment, for example in PowerShell:\n\n```powershell\n$env:PYTHONPATH = (Get-Location).Path\npython benchmarks/scripts/benchmark_v4_final.py --mode duel --games 1 --cases standard --workers 6 --output benchmarks/results/recheck.csv\npython benchmarks/scripts/test_periodic_geometry.py\n```\n\nUse a new output filename. Git history must contain 9adb557. The scripts intentionally import the frozen V1 from their own directory; the root controller is V4-C. The geometry test covers experimental V2, not the production planner.\n'''
VERIFY = '''"""Compare installed V4-C with the benchmarked V1 + overrides."""\nimport sys\nfrom pathlib import Path\nimport importlib.util\nroot = Path(__file__).resolve().parents[1]\nsys.path.insert(0, str(root))\nsys.path.append(str(root / 'benchmarks' / 'scripts'))\nfrom ast_destroyer import AstDestroyer\nfrom benchmark_robustness import run, OPPONENTS\nspec = importlib.util.spec_from_file_location('frozen_v1', root / 'benchmarks/scripts/ast_destroyer.py')\nv1 = importlib.util.module_from_spec(spec)\nsys.modules[spec.name] = v1\nspec.loader.exec_module(v1)\ndef candidate():\n    c = v1.AstDestroyer()\n    c.p.update({'margin': 1., 'esc_temp': .3, 'w_threat': .1})\n    return c\nif __name__ == '__main__':\n    assert AstDestroyer().p == candidate().p, 'Parameter mismatch'\n    for case in ('standard', 'small', 'dense'):\n        for seed in (16001, 16002):\n            a = run([AstDestroyer, OPPONENTS['test']], case, seed, bool(seed % 2))[0]\n            b = run([candidate, OPPONENTS['test']], case, seed, bool(seed % 2))[0]\n            a.pop('wall_seconds'); b.pop('wall_seconds')\n            assert a == b, (case, seed, a, b)\n            print('PASS', case, seed)\n'''
def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path.cwd()
    if Path(git('rev-parse','--show-toplevel')).resolve() != root.resolve():
        raise SystemExit('Run from repository root.')
    if git('branch','--show-current') != 'sean-performance-testing' or not git('rev-parse','HEAD').startswith('14d6ee7'):
        raise SystemExit('Unexpected branch or commit; stopping.')
    if git('status','--porcelain','--untracked-files=no'):
        raise SystemExit('Tracked changes present; stopping.')
    source = root / 'ast_destroyer.py'
    raw = source.read_bytes()
    s = raw.decode('utf-8')
    if hashlib.sha256(s.replace('\r\n','\n').encode()).hexdigest() != EXPECTED:
        raise SystemExit('Controller differs from uploaded V1; stopping.')
    old = '0.3128, 0.1379, 0.0, 0.0748, 0.4232, 0.6891'
    new = '0.3128, 0.06666666666666667, 0.0, 0.025, 0.4232, 0.4545454545454546'
    assert s.count(old) == 1
    updated = s.replace(old,new).replace('BEST_GENES = [','# Final V4-C: three perception genes refined by benchmark screening.\nBEST_GENES = [',1)
    if '\r\n' in s: updated = updated.replace('\r\n','\n').replace('\n','\r\n')
    compile(updated, str(source), 'exec')
    moves = [(root/n, root/'benchmarks/scripts'/n) for n in SCRIPTS] + [(root/n, root/'benchmarks/results'/n) for n in RESULTS]
    writes = {root/'benchmarks/scripts/ast_destroyer.py':raw, root/'benchmarks/README.md':README.encode(), root/'benchmarks/verify_final.py':VERIFY.encode()}
    if (root/'benchmarks').exists(): raise SystemExit('benchmarks already exists; stopping to avoid overwrites.')
    tracked = set(git('ls-files').splitlines())
    if any(a.name in tracked for a,b in moves): raise SystemExit('Unexpected tracked benchmark file; stopping.')
    missing = [a.name for a,b in moves if not a.is_file()]
    if missing: raise SystemExit('Missing expected files: '+', '.join(missing))
    print(f'Plan: move {len(moves)} files, preserve frozen V1, install V4-C, create README and equivalence test.')
    if not args.apply:
        print('Dry run only. Repeat with --apply to proceed.'); return
    for d in (root/'benchmarks/scripts',root/'benchmarks/results'): d.mkdir(parents=True)
    for path,data in writes.items():
        with path.open('xb') as f: f.write(data)
    for a,b in moves: a.rename(b)
    source.write_bytes(updated.encode('utf-8'))
    print('Complete. No files deleted or staged. Run the regression and equivalence tests next.')
if __name__ == '__main__':
    main()
