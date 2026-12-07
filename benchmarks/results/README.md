# Raw benchmark results

CSV files are preserved from the original experiments. Do not edit them to change conclusions. The [performance report](../../PERFORMANCE_REPORT.md) summarizes the final comparisons.

| File or group | Contents |
|---|---|
| smoke_test.csv, standard_results.csv, stress_results.csv, opponent_results.csv, head_to_head.csv | Early V0/V1 benchmarks |
| v2_smoke.csv, v2_stress_results.csv | Experimental V2 tests |
| v3_screen.csv, v3_combinations.csv, v3_smoke.csv | V3 screening and smoke tests |
| v3_validation_*.csv | V3 independent validation |
| v3_head_to_head*.csv | V3 direct competition |
| v4_screen.csv, v4_smoke.csv | V4 screening and smoke tests |
| v4_screen_backup.csv | Partial backup of screening; do not count as new games |
| v4_combinations.csv | 900 combination-screening games |
| v4_validation_standard.csv | 450 standard validation games |
| v4_validation_robustness.csv | 1,890 robustness validation games |
| v4_validation_opponents.csv | 360 alternative-opponent validation games |
| v4_final_smoke.csv | Final duel smoke test |
| v4_final_head_to_head.csv | 600 games, 1,200 controller rows |
| v4_final_timing.csv | 160 profiling games, one profiled controller row per game |

## Column conventions

`config` or `version` identifies the controller; `case`, `opponent`, `seed` and `reverse` identify the scenario and orientation where applicable. `hits` means asteroid hits, `shots` means shots fired, `bullets_hit` means successful bullet hits. `win` and `tie` are hit-based indicators. `eliminated` indicates at least three deaths. `sim_time` and `wall_seconds` are seconds; timing columns ending in `_ms` are milliseconds. `calls` is the number of measured action calls. The weighted mean latency is `sum(total_ms) / sum(calls)`. The per-game p95 values cannot reconstruct a pooled action p95.

When aggregating direct competition, select one controller row per game or group by version. Do not count both sides as two games, and exclude backups and smoke tests from the main experiment inventory.
