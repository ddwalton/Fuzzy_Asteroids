# Benchmark scripts and experimental controllers

Run from the repository root with `PYTHONPATH` set as in [benchmark instructions](../README.md). Use file paths rather than importing these scripts as packages, so their local frozen V1 module is selected first.

| File | Purpose |
|---|---|
| ast_destroyer.py | Frozen V1 controller (not production) |
| ast_destroyer_v2.py | Experimental periodic segment geometry |
| test_periodic_geometry.py | V2-only explicit and randomized geometry tests |
| benchmark_robustness.py | Paired V0/V1 benchmarking; common scenario and scoring functions |
| benchmark_v2.py | Experimental V2 benchmark |
| benchmark_v3.py | V3 benchmark |
| run_extended.py | Historical extended baseline experiment |
| tune_v3.py | Single-parameter screening |
| tune_v3_combinations.py | V3 combination screening and validation |
| v3_candidate.json | Selected V3 parameter overrides |
| tune_v4.py | Sequential V4 screening |
| tune_v4_parallel.py | Parallel V4 screening with resume |
| tune_v4_combinations.py | Fixed nine-configuration screening and validation |
| benchmark_v4_final.py | Final direct competition and action timing |

Historical scripts are retained for reproducibility, not as additional production controllers. `verify_final.py` in the parent directory compares the root production controller to frozen V1 plus V4-C overrides. The V2 implementation is not used in the final candidate. Relocated historical scripts other than the already-run equivalence test have not all been re-executed after organization.
