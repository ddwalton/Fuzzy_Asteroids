# Performance benchmarks

See the [performance report](../PERFORMANCE_REPORT.md) for methods, results and limitations. The root `ast_destroyer.py` is the production V4-C controller; `scripts/ast_destroyer.py` is frozen V1 (14d6ee7), intentionally used by historical benchmark scripts. Do not replace the frozen copy with the production controller. V0 is loaded from Git revision 9adb557. V2 is experimental.

## Setup (PowerShell)

Run from the repository root with the existing virtual environment activated. Install `requirements.txt` if setting up a fresh environment. Keep Git history (a shallow checkout may lack the original revision).

```powershell
$env:PYTHONPATH = (Get-Location).Path
git show 9adb557:ast_destroyer.py | Out-Null
python -m unittest test_robustness -v
python benchmarks/verify_final.py
python benchmarks/scripts/test_periodic_geometry.py
```

The production regression and equivalence checks are separate from experimental V2 geometry tests. Use new CSV filenames so raw results remain unchanged.

## Reproduce final experiments

```powershell
python benchmarks/scripts/benchmark_v4_final.py --mode duel --games 1 --cases standard --workers 6 --output benchmarks/results/recheck_smoke.csv
python benchmarks/scripts/tune_v4_combinations.py --games 20 --cases small intermediate small_moderate dense stress --start 10001 --workers 6 --output benchmarks/results/recheck_combinations.csv
python benchmarks/scripts/tune_v4_combinations.py --games 50 --cases standard --start 11001 --workers 6 --output benchmarks/results/recheck_standard.csv
python benchmarks/scripts/tune_v4_combinations.py --games 30 --cases small intermediate small_moderate dense stress large sparse --start 12001 --workers 6 --output benchmarks/results/recheck_robustness.csv
python benchmarks/scripts/tune_v4_combinations.py --games 20 --cases standard --opponents scott dion --start 13001 --workers 6 --output benchmarks/results/recheck_opponents.csv
python benchmarks/scripts/benchmark_v4_final.py --mode duel --games 50 --cases standard small dense --start 14001 --workers 6 --output benchmarks/results/recheck_duels.csv
python benchmarks/scripts/benchmark_v4_final.py --mode timing --games 10 --cases standard small dense stress --start 15001 --workers 1 --output benchmarks/results/recheck_timing.csv
```

Run timing separately without parallel benchmarks. Worker count can be reduced for smaller machines. Full reproduction is optional for review; the original results are already saved. The final duel/timing script requires new output files and does not resume. The parallel tuning scripts support `--resume` with matching arguments and source versions.

- [Script inventory](scripts/README.md)
- [Results inventory](results/README.md)
