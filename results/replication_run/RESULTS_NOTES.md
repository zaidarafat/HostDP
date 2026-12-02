# Privacy-audit run (Kaggle Version 5, 2026-12-02; all 5 seeds complete)
Canaries now built from PUBLIC (CIC-IDS2017) benign flows: 200 inserted vs 200 held-out per seed, 100 flows each.
CPU control (HostDP-Tree, 5 seeds): no-insertion AUC 0.47-0.54, i.e. the audit is now unbiased (chance = 0.5, sd ~0.03).

## Canary AUC (mean ± sd over 5 seeds; TPR at 1% FPR)
| Method | eps | AUC | per seed (0..4) | TPR@1%FPR |
|---|---|---|---|---|
| Real data (members incl. canaries) | - | 0.986 | - | 0.67 |
| CTGAN (non-private) | inf | 0.537 ± 0.033 | .549 .547 .580 .500 .507 | 0.015 |
| DP-CTGAN record-level | 1 | 0.513 ± 0.034 | .527 .541 .544 .474 .479 | 0.012 |
| DP-CTGAN record-level | 8 | 0.525 ± 0.031 | .540 .546 .555 .485 .499 | 0.020 |
| Hybrid-Tree (host-level benign) | 1 | 0.511 ± 0.032 | .532 .523 .545 .478 .474 | 0.010 |
| Hybrid-Tree | 8 | 0.507 ± 0.039 | .524 .525 .554 .472 .461 | 0.023 |

Strong shared per-seed effect (all methods ~0.53-0.55 on seeds 0-2, ~0.48 on seeds 3-4: same canary draw per seed),
so methods must be compared paired by seed:
- CTGAN minus Hybrid-Tree: +0.026 (eps 1), +0.029 (eps 8); positive on 5/5 seeds (Wilcoxon p=0.062, the minimum for n=5).
- CTGAN minus record-level DP: +0.024 (eps 1), +0.012 (eps 8); 5/5 seeds.
- Hybrid-Tree minus record-level DP: -0.010 (n=10, p=0.084).
- Host-level MIA and record-level MIA ~0.50 for every synthetic method.

Reading: no generator memorises canaries strongly (even non-private CTGAN only 0.537, TPR@1%FPR at chance).
The black-box audit cannot separate host-level from record-level DP. The earlier claim that record-level DP
"leaks canaries" (kaggle_full) is withdrawn: it came from the biased canary construction.
The difference between the two mechanisms is the formal guarantee: record-level eps bounds a host that sends n flows
only by group privacy (roughly n*eps), meaningless for hosts with hundreds of flows; host-level DP bounds the host directly.

## Utility (this run, eps 1 and 8, 5 seeds) — Hybrid-Tree minus record-level DP-CTGAN, paired (n=10)
macro-F1 RF +0.008 (p=1.0), XGB +0.001 (p=0.85), minority recall +0.110 (p=0.064), benign recall -0.016 (p=0.002),
benign W1 +0.164 (p=0.002), benign corr diff +0.223 (p=0.002). Consistent with kaggle_final.
