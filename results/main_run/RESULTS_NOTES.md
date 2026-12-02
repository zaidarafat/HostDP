# Final Kaggle run (Version 4, 2026-12-01/02, GPU T4 x2, stopped at 11h15m)

Coverage: hybrid_tree all 5 seeds x 5 eps; hybrid_public seeds 0-4 (eps 4: 4 seeds, eps 8: 3 seeds);
dpctgan_record, hybrid (CTGAN benign), ctgan: seeds 0, 2, 4 only (process A ran out of time on seeds 1 and 3).
All synthetic outputs repaired (validity 1.0; raw validity 0.30-0.60). Full table: stats.txt and summary_final.txt.

## Main numbers (mean ± sd over seeds)
| Method | eps | Macro-F1 RF | Minority recall | Benign recall | Benign W1 vs 2018 test | Benign corr diff |
|---|---|---|---|---|---|---|
| Real data | - | 0.949 | 0.854 | 0.999 | 0.035 (real members) | 0.011 |
| SMOTE (non-private) | - | 0.939 | 0.931 | 0.997 | - | - |
| CTGAN (non-private) | inf | 0.810 | 0.761 | 0.992 | 0.080 | 0.043 |
| DP-CTGAN record | 1 | 0.580 | 0.332 | 0.988 | 0.087 | 0.055 |
| DP-CTGAN record | 4 | 0.667 | 0.389 | 0.993 | 0.103 | 0.059 |
| Hybrid-Tree (host DP benign) | 1 | 0.591 | 0.336 | 0.984 | 0.280 | 0.329 |
| Hybrid-Tree | 4 | 0.673 | 0.348 | 0.955 | 0.241 | 0.256 |
| Hybrid-Public (no private benign) | 1 | 0.474 | 0.151 | 0.979 | 0.305 | 0.122 |
| Hybrid-Public | 4 | 0.679 | 0.319 | 0.973 | 0.305 | 0.122 |
| Hybrid (old, HostDP-CTGAN benign) | 1 | 0.552 | 0.483 | 0.586 | 0.455 | 0.389 |

## Paired Wilcoxon tests
- Hybrid-Tree vs record-level DP-CTGAN (n=15): macro-F1 +0.001 (p=0.64), minority -0.02 (p=0.72),
  benign recall -0.020 (p=2e-4), benign W1 +0.164 (p=6e-5), benign corr +0.237 (p=6e-5).
  => Host-level protection of benign traffic costs nothing in downstream macro-F1, but benign fidelity is much lower.
- Hybrid-Tree vs Hybrid-Public (same attack model, n=22): macro-F1 +0.039 (p=0.03), minority +0.081 (p=6e-4),
  benign W1 -0.041 (p=2e-6), protocol TVD -0.052 (p=0.007), but corr +0.179 and port TVD +0.069 (worse).
- Old Hybrid (CTGAN benign) vs Hybrid-Tree at eps 1,4 (n=6): macro-F1 -0.072, benign recall -0.347, minority +0.115 (all p=0.031).
- The earlier "+0.19 minority recall for hybrid vs record" does NOT replicate with a good benign generator:
  it came from the weak benign model (classifier calls fewer flows benign, so attack recall rises).

## Canary audit: INVALID as designed (found 2026-12-02)
Canary AUCs: CTGAN 0.564, record 0.55-0.56, Hybrid-Tree 0.52-0.54, Hybrid-Public (null) 0.46-0.47.
Control test (CPU, 3 seeds): HostDP-Tree trained WITHOUT inserting any canary already gives AUC 0.47-0.60,
and the same per-seed value at eps = 0.05 and eps = inf. Cause: each canary copies a random flow of a
MEMBER host (make_canaries template = members), so a generator that fits member data scores some canaries
higher by chance, independent of insertion. The AUC measures fidelity to members, not leakage of the canary.
This also undermines the earlier (kaggle_full) claim that record-level DP leaks canaries.
Fix: build canaries from public (or non-member) flows, and compare against a no-insertion control of the same generator.
