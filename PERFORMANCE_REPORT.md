# AstDestroyer performance report

ECE 449 — Fall 2026 | Group 14 | Performance testing contribution: Sean William Janzen

## Summary

V4-C retains the original five-system Mamdani fuzzy tree and GA training interface. It adds a targeted periodic collision prediction correction and refines three perception parameters through benchmark screening. Compared with the original controller, independent validation produced 9.70% more asteroid hits, 13.60% fewer deaths and 31.25% fewer eliminations. Direct competition favored V4-C overall, particularly on dense maps, but not on the standard map. These findings support V4-C as a general-purpose candidate, not a guarantee of superior assignment scores. The team should decide whether to replace its submitted version.

## Development and methodology

- **V0:** original Git revision `9adb557`.
- **V1:** periodic collision prediction fix and regression tests, revision `14d6ee7`. The planner selects the nearest periodic image at each predicted segment start while preserving continuous relative displacement. A synthetic approaching wrapped asteroid previously returned no collision; the regression now passes. This is a targeted correction, not a proof of exact geometry for arbitrary velocities.
- **V2:** experimental more complete periodic segment distance calculation. Its six explicit cases and 6,000 randomized geometry cases passed; it was not selected because it added computation without improving the observed stress-test gameplay over V1. Those geometry tests apply to V2 only.
- **V3:** V1 with `esc_temp=0.3`, `w_threat=0.1`, selected through parameter screening.
- **V4-C:** V3 with `margin=1.0`. Selected using the V4 combination screening before independent validation; no further tuning on the validation sets.

The original GA-derived vector remains the basis of the final controller. Three entries were refined by empirical screening, not a new GA run. All other genes and fuzzy rules were retained.

| Parameter | V1 | V4-C | Final normalized gene |
|---|---:|---:|---:|
| w_threat | 0.20685 | 0.1 | 0.06666666666666667 |
| margin | 2.992 | 1.0 | 0.025 |
| esc_temp | 0.429005 | 0.3 | 0.4545454545454546 |

Headless KesslerGame 2.4.0 simulations use a 60-second limit, 30 updates/s, unlimited ammunition, three lives and three mines per ship. Comparisons use matching seeds; starting positions alternate by seed in validation and are swapped for each duel. Parallel runs used six workers; latency profiling used one. Wins mean strictly more asteroid hits; accuracy is reported separately and not used to break ties. Eliminations mean three or more deaths. Aggregate accuracy is total bullet hits divided by total shots, not asteroid hits divided by shots.

| Scenario | Map | Initial asteroids |
|---|---|---:|
| standard | 1000 x 800 | 10 |
| small | 800 x 600 | 10 |
| intermediate | 900 x 700 | 10 |
| small_moderate | 800 x 600 | 15 |
| dense | 1000 x 800 | 20 |
| stress | 800 x 600 | 20 |
| large | 1600 x 1200 | 10 |
| sparse | 1000 x 800 | 5 |

## V4 experiment inventory

| Stage | Games | Seeds (start) |
|---|---:|---:|
| Initial screening | 285 | 9001 |
| Combination screening | 900 | 10001 |
| Standard validation | 450 | 11001 |
| Robustness validation | 1,890 | 12001 |
| Alternative opponents | 360 | 13001 |
| Direct head-to-head | 600 | 14001 |
| Action latency | 160 | 15001 |
| Total | 4,645 | |

Counts exclude earlier V1–V3 tests, smoke tests, duplicate backup CSVs and final equivalence checks. Each head-to-head game has two controller rows in its CSV.

## Independent validation

300 matched conditions per configuration (2,700 games across nine configurations). Standard and robustness tests use TestController; alternative opponents are ScottDickController and DionController. All configurations won 300/300 by hits.

| Configuration | Hits | Deaths | Eliminations | Accuracy |
|---|---:|---:|---:|---:|
| V1 | 95,364 | 348 | 73 | 90.82% |
| V0 | 93,768 | 353 | 80 | 90.87% |
| V4-B | 100,115 | 299 | 64 | 90.99% |
| V4-C | 102,861 | 305 | 55 | 90.92% |
| V3 | 96,698 | 324 | 68 | 90.70% |
| V4-D | 101,694 | 294 | 55 | 90.93% |
| V4-A | 97,332 | 341 | 71 | 90.75% |
| V4-E | 102,461 | 296 | 59 | 90.90% |
| V4-F | 101,033 | 301 | 61 | 90.98% |

### Hits by scenario and opponent

| Scenario / opponent | V0 | V3 | V4-C | Change vs V0 |
|---|---:|---:|---:|---:|
| dense / test | 11,186 | 13,273 | 14,799 | +32.30% |
| intermediate / test | 10,925 | 11,121 | 11,162 | +2.17% |
| large / test | 10,339 | 10,373 | 10,377 | +0.37% |
| small / test | 11,235 | 10,615 | 11,262 | +0.24% |
| small_moderate / test | 8,270 | 9,327 | 12,001 | +45.11% |
| sparse / test | 5,198 | 5,211 | 5,195 | -0.06% |
| standard / dion | 6,337 | 6,176 | 6,285 | -0.82% |
| standard / scott | 6,621 | 6,590 | 6,725 | +1.57% |
| standard / test | 17,921 | 18,221 | 18,360 | +2.45% |
| stress / test | 5,736 | 5,791 | 6,695 | +16.72% |

V4-C has the highest aggregate hit count, though some other candidates have fewer deaths. Small-map hits recovered relative to V3, but small-map deaths rose from 27 (V0) to 31 (V4-C) and eliminations from one to two. Extreme stress remains difficult (29/30 V4-C games ended with the controller eliminated). This is not universal superiority.

## Direct head-to-head

50 fresh seeds per map and opponent, each played twice with swapped starting positions.

| Opponent | Map | V4-C wins | Losses | Ties |
|---|---|---:|---:|---:|
| V0 | dense | 56 | 41 | 3 |
| V0 | small | 59 | 40 | 1 |
| V0 | standard | 44 | 54 | 2 |
| V3 | dense | 59 | 38 | 3 |
| V3 | small | 49 | 48 | 3 |
| V3 | standard | 44 | 51 | 5 |
| Total | All | 311 | 272 | 17 |

V4-C won 53.34% of decisive games, with a combined 45.60% standard, 55.10% small and 59.28% dense decisive win rate. The standard-map regression matters for the course evaluation. The margin of overall victory is modest; swapped sides and shared seeds are correlated, so these counts should not be interpreted as independent statistical trials.

## Computational performance

Desktop: Ryzen 5 9600X, 32 GB DDR5. Timed individual `actions()` calls with `perf_counter_ns`, excluding controller construction. Four maps x ten seeds x four versions = 160 games. No GPU acceleration was required. Weighted mean is total recorded milliseconds / total action calls; game percentiles are not pooled action percentiles.

| Version | Calls | Weighted mean (ms) | Maximum (ms) |
|---|---:|---:|---:|
| V0 | 42,886 | 0.873 | 11.408 |
| V1 | 42,978 | 1.135 | 40.725 |
| V3 | 50,478 | 1.139 | 19.392 |
| V4-C | 47,747 | 1.132 | 22.777 |

V4-C's pooled mean is about 30% above V0. In stress tests its mean was 1.873 ms and maximum 22.777 ms, below the nominal 33.333 ms frame budget for a single controller call. This does not establish a whole-engine real-time guarantee. Gameplay trajectories, instrumentation, cache state and machine load influence the timings.

## Final integration and verification

The production controller encodes the three final values in `BEST_GENES` rather than overriding decoded parameters at runtime. The frozen V1 source is retained under `benchmarks/scripts/` for historical experiments. On the Windows desktop, all five production regression tests passed, and all six paired equivalence checks (12 games; seeds 16001–16002 on standard, small and dense maps) matched recorded gameplay metrics excluding wall time. This is tested equivalence, not proof of equivalence for all states. A scikit-fuzzy deprecation warning was observed but did not prevent tests passing.

## Reproduction and limitations

See [benchmark instructions](benchmarks/README.md), [script inventory](benchmarks/scripts/README.md) and [data inventory](benchmarks/results/README.md). Raw results are retained for audit. The benchmark uses hit-based wins, not the full course tie-breaking procedure. Results depend on the tested maps, seeds, opponents and dependency versions. The final production geometry is V1, not the experimental V2 algorithm. Review and merge are team decisions; this report does not claim that a resubmission has occurred.
