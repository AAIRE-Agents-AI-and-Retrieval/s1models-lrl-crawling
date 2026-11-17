# Harvest statistics of the main runs

Inputs: main_runs.json, jev_extra_languages.json. Jobs expected 210, done 210, missing 0.

## Method (design 9)
- V = V_final = V_X,L(B_L) per arm and label after the post-filters (budget = 10 % of N_L). Ratio = V_X / V_Y per label.
- Paired Wilcoxon signed-rank test on V_X - V_Y over the labels both arms have; zero differences are dropped. p values: own numpy implementation, Monte Carlo and exact sign-flip (exact for up to 20 non-zero differences, else Monte Carlo).
- Holm-Bonferroni over the 9 planned comparisons of one label set (the Holm family): ZS/B, ZSL/B, JEV/B, PL/B, ZSL/ZS, ZS/JEV, ZSL/JEV, ZS/PL, ZSL/PL. label oracle / B is descriptive only (the label oracle is a greedy reference, not an upper bound): no Holm p; its raw p is shown for information.
- Secondary: for comparisons with B, the same Wilcoxon test on log(V_X/V_B) (labels with V_X, V_B > 0). It is not in the Holm family.
- Group reports (design 9.3): every set is repeated for the test labels with / without training data (`data_group`) and for the seed-site groups `lt10` / `ge10` (`site_group`). Groups come from `config/panel60.tsv`. Holm is applied inside each group table. Small groups give weak tests.
- Median ratio over labels with a 95 % percentile bootstrap CI (10000 resamples, seed 0). A label with V_Y = 0 has no ratio and is left out of the ratio only.
- Effect size: matched-pairs rank-biserial r = (W+ - W-)/(W+ + W-); also wins / ties / losses.
- JEV is compared on its 20 labels, PL on its 10 labels with data. Every comparison uses the shared labels only; "n" is the number of shared labels in the set.
- Label sets: D24 drops labels with N_L < 1,000 (design 9.2). D26 variants add (D26 B decided: main set) a limit on the pages in L in the store: A < 100, B < 300, C none. N_L and pages in L come from the test bed files. A D26 variant is not a decision.
- Run noise: two FIFO runs differ by a factor <= 1.44 in 90 % of pairs. Do not report single-label wins.

## Set all40: all 40 test labels (40 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 40 | 565 | 1.000 | 0.511 |
| label oracle | 40 | 1416 | 1.965 | 1.000 |
| ZS | 40 | 770 | 1.271 | 0.673 |
| ZSL | 40 | 856 | 1.332 | 0.749 |
| JEV | 40 | 1268 | 1.381 | 0.858 |
| PL | 10 | 1769 | 1.105 | 0.784 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 40 | 1.271 [1.080, 1.378] | 683.5 / 96.5 | 29/1/10 | 0.75 | 0.0000 | 0.0002 | 0.0016 |
| ZSL / B | 40 | 1.332 [1.176, 1.539] | 732.0 / 48.0 | 32/1/7 | 0.88 | 0.0000 | 0.0000 | 0.0000 |
| JEV / B | 40 | 1.381 [1.212, 1.996] | 642.0 / 24.0 | 33/4/3 | 0.93 | 0.0000 | 0.0000 | 0.0000 |
| PL / B | 10 | 1.105 [0.887, 1.760] | 41.0 / 14.0 | 8/0/2 | 0.49 | 0.1934 | 0.5801 | 0.2754 |
| label oracle / B (descriptive) | 40 | 1.965 [1.597, 2.489] | 595.0 / 0.0 | 34/6/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 40 | 1.039 [1.009, 1.073] | 513.5 / 116.5 | 27/5/8 | 0.63 | 0.0008 | 0.0040 | - |
| ZS / JEV | 40 | 0.909 [0.800, 0.962] | 125.5 / 694.5 | 7/0/33 | -0.69 | 0.0001 | 0.0004 | - |
| ZSL / JEV | 40 | 0.918 [0.832, 0.960] | 237.0 / 583.0 | 10/0/30 | -0.42 | 0.0187 | 0.0749 | - |
| ZS / PL | 10 | 1.019 [0.838, 1.646] | 33.0 / 22.0 | 5/0/5 | 0.20 | 0.6250 | 0.6250 | - |
| ZSL / PL | 10 | 1.095 [0.935, 1.722] | 40.0 / 15.0 | 6/0/4 | 0.45 | 0.2324 | 0.5801 | - |

Ceiling C = min(B_L, pages in L in the store); gap closed = (V - V_B) / (C - V_B). Median over the labels of the set that have the arm (a label with C <= V_B has no gap share). The label oracle is a greedy reference, not a bound; C ignores reachability.

| Arm | n gap | median gap closed | n V/C | median V/C |
|---|---|---|---|---|
| B | 0 | - | 40 | 0.397 |
| label oracle | 39 | 0.770 | 40 | 0.908 |
| ZS | 39 | 0.187 | 40 | 0.554 |
| ZSL | 39 | 0.240 | 40 | 0.569 |
| JEV | 39 | 0.342 | 40 | 0.689 |
| PL | 10 | 0.095 | 10 | 0.479 |

Arm-label cases with V above the label oracle: ZS 2 of 40 (bew_Latn, lld_Latn); ZSL 1 of 40 (lld_Latn); JEV 5 of 40 (ady_Cyrl, bew_Latn, lld_Latn, rmn_Latn, yua_Latn); PL 2 of 10 (lld_Latn, rmn_Latn). Total 10 of 130.

Median removed-link share of the closed graph (arm B, labels of the set): 0.191.

### all40, data_group=with (10 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 10 | 1574 | 1.000 | 0.531 |
| label oracle | 10 | 4737 | 1.900 | 1.000 |
| ZS | 10 | 2996 | 1.419 | 0.759 |
| ZSL | 10 | 3274 | 1.495 | 0.895 |
| JEV | 10 | 3376 | 1.898 | 0.973 |
| PL | 10 | 1769 | 1.105 | 0.784 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 10 | 1.419 [1.115, 1.853] | 45.0 / 0.0 | 9/1/0 | 1.00 | 0.0039 | 0.0312 | 0.0039 |
| ZSL / B | 10 | 1.495 [1.249, 1.873] | 45.0 / 0.0 | 9/1/0 | 1.00 | 0.0039 | 0.0312 | 0.0039 |
| JEV / B | 10 | 1.898 [1.335, 2.133] | 55.0 / 0.0 | 10/0/0 | 1.00 | 0.0020 | 0.0176 | 0.0020 |
| PL / B | 10 | 1.105 [0.887, 1.760] | 41.0 / 14.0 | 8/0/2 | 0.49 | 0.1934 | 0.7734 | 0.2754 |
| label oracle / B (descriptive) | 10 | 1.900 [1.230, 2.592] | 45.0 / 0.0 | 9/1/0 | 1.00 | 0.0039 | - | 0.0039 |
| ZSL / ZS | 10 | 1.063 [0.997, 1.141] | 42.0 / 3.0 | 7/1/2 | 0.87 | 0.0195 | 0.0977 | - |
| ZS / JEV | 10 | 0.871 [0.703, 0.971] | 3.0 / 52.0 | 1/0/9 | -0.89 | 0.0098 | 0.0586 | - |
| ZSL / JEV | 10 | 0.917 [0.750, 1.027] | 16.0 / 39.0 | 3/0/7 | -0.42 | 0.2754 | 0.7734 | - |
| ZS / PL | 10 | 1.019 [0.838, 1.646] | 33.0 / 22.0 | 5/0/5 | 0.20 | 0.6250 | 0.7734 | - |
| ZSL / PL | 10 | 1.095 [0.935, 1.722] | 40.0 / 15.0 | 6/0/4 | 0.45 | 0.2324 | 0.7734 | - |

### all40, data_group=without (30 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 30 | 332 | 1.000 | 0.506 |
| label oracle | 30 | 1292 | 1.987 | 1.000 |
| ZS | 30 | 560 | 1.200 | 0.665 |
| ZSL | 30 | 629 | 1.257 | 0.717 |
| JEV | 30 | 641 | 1.318 | 0.825 |
| PL | 0 | - | - | - |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 30 | 1.200 [1.021, 1.367] | 373.5 / 91.5 | 20/0/10 | 0.61 | 0.0028 | 0.0194 | 0.0467 |
| ZSL / B | 30 | 1.257 [1.089, 1.526] | 417.0 / 48.0 | 23/0/7 | 0.79 | 0.0001 | 0.0004 | 0.0021 |
| JEV / B | 30 | 1.318 [1.102, 1.813] | 330.0 / 21.0 | 23/4/3 | 0.88 | 0.0000 | 0.0000 | 0.0000 |
| PL / B | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| label oracle / B (descriptive) | 30 | 1.987 [1.597, 2.858] | 325.0 / 0.0 | 25/5/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 30 | 1.030 [1.002, 1.066] | 272.5 / 78.5 | 20/4/6 | 0.55 | 0.0122 | 0.0609 | - |
| ZS / JEV | 30 | 0.919 [0.800, 0.967] | 92.0 / 373.0 | 6/0/24 | -0.60 | 0.0030 | 0.0194 | - |
| ZSL / JEV | 30 | 0.918 [0.825, 0.950] | 132.0 / 333.0 | 7/0/23 | -0.43 | 0.0379 | 0.1518 | - |
| ZS / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| ZSL / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |

### all40, site_group=lt10 (22 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 22 | 264 | 1.000 | 0.469 |
| label oracle | 22 | 810 | 2.135 | 1.000 |
| ZS | 22 | 287 | 1.200 | 0.656 |
| ZSL | 22 | 287 | 1.199 | 0.697 |
| JEV | 22 | 328 | 1.212 | 0.828 |
| PL | 0 | - | - | - |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 22 | 1.200 [0.941, 1.374] | 201.5 / 51.5 | 14/0/8 | 0.59 | 0.0127 | 0.0889 | 0.0977 |
| ZSL / B | 22 | 1.199 [0.978, 1.458] | 205.0 / 48.0 | 15/0/7 | 0.62 | 0.0088 | 0.0700 | 0.0634 |
| JEV / B | 22 | 1.212 [1.003, 1.399] | 152.0 / 19.0 | 15/4/3 | 0.78 | 0.0023 | 0.0210 | 0.0034 |
| PL / B | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| label oracle / B (descriptive) | 22 | 2.135 [1.187, 3.258] | 153.0 / 0.0 | 17/5/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 22 | 1.020 [1.000, 1.048] | 128.5 / 42.5 | 14/4/4 | 0.50 | 0.0613 | 0.3678 | - |
| ZS / JEV | 22 | 0.931 [0.805, 0.976] | 69.0 / 184.0 | 5/0/17 | -0.45 | 0.0631 | 0.3678 | - |
| ZSL / JEV | 22 | 0.918 [0.803, 0.978] | 93.0 / 160.0 | 6/0/16 | -0.26 | 0.2858 | 1.0000 | - |
| ZS / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| ZSL / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |

### all40, site_group=ge10 (18 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 18 | 1574 | 1.000 | 0.568 |
| label oracle | 18 | 4536 | 1.761 | 1.000 |
| ZS | 18 | 2804 | 1.362 | 0.721 |
| ZSL | 18 | 3092 | 1.492 | 0.792 |
| JEV | 18 | 3398 | 1.898 | 0.858 |
| PL | 10 | 1769 | 1.105 | 0.784 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 18 | 1.362 [1.080, 1.459] | 142.0 / 11.0 | 15/1/2 | 0.86 | 0.0008 | 0.0050 | 0.0067 |
| ZSL / B | 18 | 1.492 [1.278, 1.788] | 153.0 / 0.0 | 17/1/0 | 1.00 | 0.0000 | 0.0001 | 0.0000 |
| JEV / B | 18 | 1.898 [1.332, 2.243] | 171.0 / 0.0 | 18/0/0 | 1.00 | 0.0000 | 0.0001 | 0.0000 |
| PL / B | 10 | 1.105 [0.887, 1.760] | 41.0 / 14.0 | 8/0/2 | 0.49 | 0.1934 | 0.5801 | 0.2754 |
| label oracle / B (descriptive) | 18 | 1.761 [1.520, 2.489] | 153.0 / 0.0 | 17/1/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 18 | 1.073 [1.020, 1.152] | 140.0 / 13.0 | 13/1/4 | 0.83 | 0.0013 | 0.0067 | - |
| ZS / JEV | 18 | 0.871 [0.691, 0.970] | 8.0 / 163.0 | 2/0/16 | -0.91 | 0.0002 | 0.0013 | - |
| ZSL / JEV | 18 | 0.902 [0.798, 0.994] | 33.0 / 138.0 | 4/0/14 | -0.61 | 0.0208 | 0.0833 | - |
| ZS / PL | 10 | 1.019 [0.838, 1.646] | 33.0 / 22.0 | 5/0/5 | 0.20 | 0.6250 | 0.6250 | - |
| ZSL / PL | 10 | 1.095 [0.935, 1.722] | 40.0 / 15.0 | 6/0/4 | 0.45 | 0.2324 | 0.5801 | - |

## Set D24: drop N_L < 1,000 (39 labels)

Dropped relative to all40: maz_Latn.

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 39 | 609 | 1.000 | 0.480 |
| label oracle | 39 | 1493 | 2.081 | 1.000 |
| ZS | 39 | 782 | 1.276 | 0.667 |
| ZSL | 39 | 881 | 1.340 | 0.741 |
| JEV | 39 | 1457 | 1.392 | 0.847 |
| PL | 10 | 1769 | 1.105 | 0.784 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 39 | 1.276 [1.093, 1.383] | 654.5 / 86.5 | 29/1/9 | 0.77 | 0.0000 | 0.0002 | 0.0014 |
| ZSL / B | 39 | 1.340 [1.185, 1.543] | 700.0 / 41.0 | 32/1/6 | 0.89 | 0.0000 | 0.0000 | 0.0000 |
| JEV / B | 39 | 1.392 [1.252, 2.008] | 642.0 / 24.0 | 33/3/3 | 0.93 | 0.0000 | 0.0000 | 0.0000 |
| PL / B | 10 | 1.105 [0.887, 1.760] | 41.0 / 14.0 | 8/0/2 | 0.49 | 0.1934 | 0.5801 | 0.2754 |
| label oracle / B (descriptive) | 39 | 2.081 [1.602, 2.562] | 595.0 / 0.0 | 34/5/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 39 | 1.040 [1.014, 1.078] | 513.5 / 116.5 | 27/4/8 | 0.63 | 0.0008 | 0.0040 | - |
| ZS / JEV | 39 | 0.907 [0.800, 0.965] | 118.5 / 661.5 | 7/0/32 | -0.70 | 0.0001 | 0.0004 | - |
| ZSL / JEV | 39 | 0.917 [0.828, 0.971] | 227.0 / 553.0 | 10/0/29 | -0.42 | 0.0217 | 0.0869 | - |
| ZS / PL | 10 | 1.019 [0.838, 1.646] | 33.0 / 22.0 | 5/0/5 | 0.20 | 0.6250 | 0.6250 | - |
| ZSL / PL | 10 | 1.095 [0.935, 1.722] | 40.0 / 15.0 | 6/0/4 | 0.45 | 0.2324 | 0.5801 | - |

Ceiling C = min(B_L, pages in L in the store); gap closed = (V - V_B) / (C - V_B). Median over the labels of the set that have the arm (a label with C <= V_B has no gap share). The label oracle is a greedy reference, not a bound; C ignores reachability.

| Arm | n gap | median gap closed | n V/C | median V/C |
|---|---|---|---|---|
| B | 0 | - | 39 | 0.368 |
| label oracle | 38 | 0.788 | 39 | 0.916 |
| ZS | 38 | 0.199 | 39 | 0.561 |
| ZSL | 38 | 0.247 | 39 | 0.582 |
| JEV | 38 | 0.350 | 39 | 0.700 |
| PL | 10 | 0.095 | 10 | 0.479 |

Arm-label cases with V above the label oracle: ZS 2 of 39 (bew_Latn, lld_Latn); ZSL 1 of 39 (lld_Latn); JEV 5 of 39 (ady_Cyrl, bew_Latn, lld_Latn, rmn_Latn, yua_Latn); PL 2 of 10 (lld_Latn, rmn_Latn). Total 10 of 127.

Median removed-link share of the closed graph (arm B, labels of the set): 0.193.

### D24, data_group=with (10 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 10 | 1574 | 1.000 | 0.531 |
| label oracle | 10 | 4737 | 1.900 | 1.000 |
| ZS | 10 | 2996 | 1.419 | 0.759 |
| ZSL | 10 | 3274 | 1.495 | 0.895 |
| JEV | 10 | 3376 | 1.898 | 0.973 |
| PL | 10 | 1769 | 1.105 | 0.784 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 10 | 1.419 [1.115, 1.853] | 45.0 / 0.0 | 9/1/0 | 1.00 | 0.0039 | 0.0312 | 0.0039 |
| ZSL / B | 10 | 1.495 [1.249, 1.873] | 45.0 / 0.0 | 9/1/0 | 1.00 | 0.0039 | 0.0312 | 0.0039 |
| JEV / B | 10 | 1.898 [1.335, 2.133] | 55.0 / 0.0 | 10/0/0 | 1.00 | 0.0020 | 0.0176 | 0.0020 |
| PL / B | 10 | 1.105 [0.887, 1.760] | 41.0 / 14.0 | 8/0/2 | 0.49 | 0.1934 | 0.7734 | 0.2754 |
| label oracle / B (descriptive) | 10 | 1.900 [1.230, 2.592] | 45.0 / 0.0 | 9/1/0 | 1.00 | 0.0039 | - | 0.0039 |
| ZSL / ZS | 10 | 1.063 [0.997, 1.141] | 42.0 / 3.0 | 7/1/2 | 0.87 | 0.0195 | 0.0977 | - |
| ZS / JEV | 10 | 0.871 [0.703, 0.971] | 3.0 / 52.0 | 1/0/9 | -0.89 | 0.0098 | 0.0586 | - |
| ZSL / JEV | 10 | 0.917 [0.750, 1.027] | 16.0 / 39.0 | 3/0/7 | -0.42 | 0.2754 | 0.7734 | - |
| ZS / PL | 10 | 1.019 [0.838, 1.646] | 33.0 / 22.0 | 5/0/5 | 0.20 | 0.6250 | 0.7734 | - |
| ZSL / PL | 10 | 1.095 [0.935, 1.722] | 40.0 / 15.0 | 6/0/4 | 0.45 | 0.2324 | 0.7734 | - |

### D24, data_group=without (29 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 29 | 335 | 1.000 | 0.471 |
| label oracle | 29 | 1336 | 2.125 | 1.000 |
| ZS | 29 | 617 | 1.232 | 0.664 |
| ZSL | 29 | 631 | 1.273 | 0.707 |
| JEV | 29 | 663 | 1.329 | 0.821 |
| PL | 0 | - | - | - |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 29 | 1.232 [1.058, 1.371] | 353.5 / 81.5 | 20/0/9 | 0.63 | 0.0023 | 0.0161 | 0.0426 |
| ZSL / B | 29 | 1.273 [1.119, 1.536] | 394.0 / 41.0 | 23/0/6 | 0.81 | 0.0000 | 0.0004 | 0.0016 |
| JEV / B | 29 | 1.329 [1.115, 2.227] | 330.0 / 21.0 | 23/3/3 | 0.88 | 0.0000 | 0.0000 | 0.0000 |
| PL / B | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| label oracle / B (descriptive) | 29 | 2.125 [1.602, 2.938] | 325.0 / 0.0 | 25/4/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 29 | 1.033 [1.005, 1.068] | 272.5 / 78.5 | 20/3/6 | 0.55 | 0.0122 | 0.0609 | - |
| ZS / JEV | 29 | 0.910 [0.800, 0.969] | 86.0 / 349.0 | 6/0/23 | -0.60 | 0.0035 | 0.0211 | - |
| ZSL / JEV | 29 | 0.917 [0.814, 0.950] | 125.0 / 310.0 | 7/0/22 | -0.43 | 0.0444 | 0.1777 | - |
| ZS / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| ZSL / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |

### D24, site_group=lt10 (21 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 21 | 283 | 1.000 | 0.466 |
| label oracle | 21 | 921 | 2.144 | 1.000 |
| ZS | 21 | 315 | 1.232 | 0.645 |
| ZSL | 21 | 291 | 1.213 | 0.689 |
| JEV | 21 | 330 | 1.252 | 0.778 |
| PL | 0 | - | - | - |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 21 | 1.232 [0.984, 1.374] | 187.5 / 43.5 | 14/0/7 | 0.62 | 0.0105 | 0.0733 | 0.0886 |
| ZSL / B | 21 | 1.213 [1.028, 1.515] | 190.0 / 41.0 | 15/0/6 | 0.65 | 0.0079 | 0.0628 | 0.0496 |
| JEV / B | 21 | 1.252 [1.007, 1.399] | 152.0 / 19.0 | 15/3/3 | 0.78 | 0.0023 | 0.0210 | 0.0034 |
| PL / B | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| label oracle / B (descriptive) | 21 | 2.144 [1.366, 3.278] | 153.0 / 0.0 | 17/4/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 21 | 1.025 [1.000, 1.048] | 128.5 / 42.5 | 14/3/4 | 0.50 | 0.0613 | 0.3678 | - |
| ZS / JEV | 21 | 0.934 [0.800, 0.985] | 64.0 / 167.0 | 5/0/16 | -0.45 | 0.0742 | 0.3708 | - |
| ZSL / JEV | 21 | 0.917 [0.800, 0.978] | 87.0 / 144.0 | 6/0/15 | -0.25 | 0.3369 | 1.0000 | - |
| ZS / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| ZSL / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |

### D24, site_group=ge10 (18 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 18 | 1574 | 1.000 | 0.568 |
| label oracle | 18 | 4536 | 1.761 | 1.000 |
| ZS | 18 | 2804 | 1.362 | 0.721 |
| ZSL | 18 | 3092 | 1.492 | 0.792 |
| JEV | 18 | 3398 | 1.898 | 0.858 |
| PL | 10 | 1769 | 1.105 | 0.784 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 18 | 1.362 [1.080, 1.459] | 142.0 / 11.0 | 15/1/2 | 0.86 | 0.0008 | 0.0050 | 0.0067 |
| ZSL / B | 18 | 1.492 [1.278, 1.788] | 153.0 / 0.0 | 17/1/0 | 1.00 | 0.0000 | 0.0001 | 0.0000 |
| JEV / B | 18 | 1.898 [1.332, 2.243] | 171.0 / 0.0 | 18/0/0 | 1.00 | 0.0000 | 0.0001 | 0.0000 |
| PL / B | 10 | 1.105 [0.887, 1.760] | 41.0 / 14.0 | 8/0/2 | 0.49 | 0.1934 | 0.5801 | 0.2754 |
| label oracle / B (descriptive) | 18 | 1.761 [1.520, 2.489] | 153.0 / 0.0 | 17/1/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 18 | 1.073 [1.020, 1.152] | 140.0 / 13.0 | 13/1/4 | 0.83 | 0.0013 | 0.0067 | - |
| ZS / JEV | 18 | 0.871 [0.691, 0.970] | 8.0 / 163.0 | 2/0/16 | -0.91 | 0.0002 | 0.0013 | - |
| ZSL / JEV | 18 | 0.902 [0.798, 0.994] | 33.0 / 138.0 | 4/0/14 | -0.61 | 0.0208 | 0.0833 | - |
| ZS / PL | 10 | 1.019 [0.838, 1.646] | 33.0 / 22.0 | 5/0/5 | 0.20 | 0.6250 | 0.6250 | - |
| ZSL / PL | 10 | 1.095 [0.935, 1.722] | 40.0 / 15.0 | 6/0/4 | 0.45 | 0.2324 | 0.5801 | - |

## Set D26-A: D24 and drop pages in L < 100 (33 labels)

Dropped relative to D24: crk_Latn, doi_Deva, ikt_Latn, moh_Latn, otw_Latn, rmn_Latn.

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 33 | 960 | 1.000 | 0.470 |
| label oracle | 33 | 2320 | 2.130 | 1.000 |
| ZS | 33 | 1046 | 1.361 | 0.654 |
| ZSL | 33 | 1742 | 1.388 | 0.707 |
| JEV | 33 | 1985 | 1.400 | 0.805 |
| PL | 9 | 2621 | 1.168 | 0.680 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 33 | 1.361 [1.168, 1.455] | 512.0 / 49.0 | 27/0/6 | 0.83 | 0.0000 | 0.0001 | 0.0004 |
| ZSL / B | 33 | 1.388 [1.273, 1.549] | 546.0 / 15.0 | 30/0/3 | 0.95 | 0.0000 | 0.0000 | 0.0000 |
| JEV / B | 33 | 1.400 [1.329, 2.227] | 516.0 / 12.0 | 30/1/2 | 0.95 | 0.0000 | 0.0000 | 0.0000 |
| PL / B | 9 | 1.168 [0.732, 1.847] | 33.0 / 12.0 | 7/0/2 | 0.47 | 0.2500 | 0.6094 | 0.3594 |
| label oracle / B (descriptive) | 33 | 2.130 [1.759, 2.938] | 528.0 / 0.0 | 32/1/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 33 | 1.048 [1.027, 1.093] | 459.5 / 101.5 | 26/0/7 | 0.64 | 0.0009 | 0.0043 | - |
| ZS / JEV | 33 | 0.897 [0.795, 0.969] | 77.5 / 483.5 | 7/0/26 | -0.72 | 0.0001 | 0.0007 | - |
| ZSL / JEV | 33 | 0.880 [0.828, 0.978] | 168.0 / 393.0 | 9/0/24 | -0.40 | 0.0435 | 0.1741 | - |
| ZS / PL | 9 | 1.042 [0.827, 1.889] | 28.0 / 17.0 | 5/0/4 | 0.24 | 0.5703 | 0.6094 | - |
| ZSL / PL | 9 | 1.107 [0.835, 1.977] | 34.0 / 11.0 | 6/0/3 | 0.51 | 0.2031 | 0.6094 | - |

Ceiling C = min(B_L, pages in L in the store); gap closed = (V - V_B) / (C - V_B). Median over the labels of the set that have the arm (a label with C <= V_B has no gap share). The label oracle is a greedy reference, not a bound; C ignores reachability.

| Arm | n gap | median gap closed | n V/C | median V/C |
|---|---|---|---|---|
| B | 0 | - | 33 | 0.286 |
| label oracle | 33 | 0.874 | 33 | 0.929 |
| ZS | 33 | 0.216 | 33 | 0.515 |
| ZSL | 33 | 0.272 | 33 | 0.557 |
| JEV | 33 | 0.426 | 33 | 0.678 |
| PL | 9 | 0.075 | 9 | 0.455 |

Arm-label cases with V above the label oracle: ZS 2 of 33 (bew_Latn, lld_Latn); ZSL 1 of 33 (lld_Latn); JEV 4 of 33 (ady_Cyrl, bew_Latn, lld_Latn, yua_Latn); PL 1 of 9 (lld_Latn). Total 8 of 108.

Median removed-link share of the closed graph (arm B, labels of the set): 0.237.

### D26-A, data_group=with (9 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 9 | 1790 | 1.000 | 0.480 |
| label oracle | 9 | 4781 | 2.081 | 1.000 |
| ZS | 9 | 3377 | 1.455 | 0.687 |
| ZSL | 9 | 3642 | 1.543 | 0.804 |
| JEV | 9 | 3507 | 1.983 | 0.965 |
| PL | 9 | 2621 | 1.168 | 0.680 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 9 | 1.455 [1.115, 1.887] | 45.0 / 0.0 | 9/0/0 | 1.00 | 0.0039 | 0.0352 | 0.0039 |
| ZSL / B | 9 | 1.543 [1.324, 2.035] | 45.0 / 0.0 | 9/0/0 | 1.00 | 0.0039 | 0.0352 | 0.0039 |
| JEV / B | 9 | 1.983 [1.335, 2.258] | 45.0 / 0.0 | 9/0/0 | 1.00 | 0.0039 | 0.0352 | 0.0039 |
| PL / B | 9 | 1.168 [0.732, 1.847] | 33.0 / 12.0 | 7/0/2 | 0.47 | 0.2500 | 0.8125 | 0.3594 |
| label oracle / B (descriptive) | 9 | 2.081 [1.282, 3.054] | 45.0 / 0.0 | 9/0/0 | 1.00 | 0.0039 | - | 0.0039 |
| ZSL / ZS | 9 | 1.078 [0.954, 1.170] | 42.0 / 3.0 | 7/0/2 | 0.87 | 0.0195 | 0.0977 | - |
| ZS / JEV | 9 | 0.836 [0.678, 0.972] | 2.0 / 43.0 | 1/0/8 | -0.91 | 0.0117 | 0.0703 | - |
| ZSL / JEV | 9 | 0.864 [0.671, 1.062] | 13.0 / 32.0 | 3/0/6 | -0.42 | 0.3008 | 0.8125 | - |
| ZS / PL | 9 | 1.042 [0.827, 1.889] | 28.0 / 17.0 | 5/0/4 | 0.24 | 0.5703 | 0.8125 | - |
| ZSL / PL | 9 | 1.107 [0.835, 1.977] | 34.0 / 11.0 | 6/0/3 | 0.51 | 0.2031 | 0.8125 | - |

### D26-A, data_group=without (24 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 24 | 610 | 1.000 | 0.461 |
| label oracle | 24 | 1668 | 2.169 | 1.000 |
| ZS | 24 | 816 | 1.271 | 0.620 |
| ZSL | 24 | 1110 | 1.327 | 0.702 |
| JEV | 24 | 1529 | 1.381 | 0.778 |
| PL | 0 | - | - | - |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 24 | 1.271 [1.093, 1.374] | 256.0 / 44.0 | 18/0/6 | 0.71 | 0.0014 | 0.0101 | 0.0192 |
| ZSL / B | 24 | 1.327 [1.185, 1.549] | 285.0 / 15.0 | 21/0/3 | 0.90 | 0.0000 | 0.0001 | 0.0003 |
| JEV / B | 24 | 1.381 [1.252, 2.461] | 264.0 / 12.0 | 21/1/2 | 0.91 | 0.0000 | 0.0001 | 0.0000 |
| PL / B | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| label oracle / B (descriptive) | 24 | 2.169 [1.759, 3.649] | 276.0 / 0.0 | 23/1/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 24 | 1.043 [1.016, 1.093] | 232.5 / 67.5 | 19/0/5 | 0.55 | 0.0166 | 0.0832 | - |
| ZS / JEV | 24 | 0.903 [0.795, 0.985] | 57.0 / 243.0 | 6/0/18 | -0.62 | 0.0062 | 0.0374 | - |
| ZSL / JEV | 24 | 0.900 [0.801, 0.978] | 91.0 / 209.0 | 6/0/18 | -0.39 | 0.0934 | 0.3738 | - |
| ZS / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| ZSL / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |

### D26-A, site_group=lt10 (16 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 16 | 320 | 1.000 | 0.398 |
| label oracle | 16 | 1240 | 2.566 | 1.000 |
| ZS | 16 | 534 | 1.280 | 0.590 |
| ZSL | 16 | 513 | 1.306 | 0.600 |
| JEV | 16 | 538 | 1.331 | 0.690 |
| PL | 0 | - | - | - |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 16 | 1.280 [1.108, 1.674] | 120.0 / 16.0 | 12/0/4 | 0.76 | 0.0052 | 0.0361 | 0.0386 |
| ZSL / B | 16 | 1.306 [1.031, 1.688] | 121.0 / 15.0 | 13/0/3 | 0.78 | 0.0042 | 0.0334 | 0.0182 |
| JEV / B | 16 | 1.331 [1.089, 2.537] | 110.0 / 10.0 | 13/1/2 | 0.83 | 0.0026 | 0.0236 | 0.0054 |
| PL / B | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| label oracle / B (descriptive) | 16 | 2.566 [1.848, 3.737] | 120.0 / 0.0 | 15/1/0 | 1.00 | 0.0001 | - | 0.0001 |
| ZSL / ZS | 16 | 1.030 [1.014, 1.064] | 100.5 / 35.5 | 13/0/3 | 0.48 | 0.0958 | 0.5746 | - |
| ZS / JEV | 16 | 0.915 [0.702, 1.003] | 40.0 / 96.0 | 5/0/11 | -0.41 | 0.1591 | 0.7953 | - |
| ZSL / JEV | 16 | 0.900 [0.712, 1.172] | 58.0 / 78.0 | 5/0/11 | -0.15 | 0.6322 | 1.0000 | - |
| ZS / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| ZSL / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |

### D26-A, site_group=ge10 (17 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 17 | 1790 | 1.000 | 0.561 |
| label oracle | 17 | 4693 | 1.783 | 1.000 |
| ZS | 17 | 2993 | 1.362 | 0.687 |
| ZSL | 17 | 3279 | 1.536 | 0.780 |
| JEV | 17 | 3507 | 1.983 | 0.847 |
| PL | 9 | 2621 | 1.168 | 0.680 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 17 | 1.362 [1.093, 1.463] | 142.0 / 11.0 | 15/0/2 | 0.86 | 0.0008 | 0.0050 | 0.0067 |
| ZSL / B | 17 | 1.536 [1.315, 1.862] | 153.0 / 0.0 | 17/0/0 | 1.00 | 0.0000 | 0.0001 | 0.0000 |
| JEV / B | 17 | 1.983 [1.335, 2.258] | 153.0 / 0.0 | 17/0/0 | 1.00 | 0.0000 | 0.0001 | 0.0000 |
| PL / B | 9 | 1.168 [0.732, 1.847] | 33.0 / 12.0 | 7/0/2 | 0.47 | 0.2500 | 0.6094 | 0.3594 |
| label oracle / B (descriptive) | 17 | 1.783 [1.591, 2.562] | 153.0 / 0.0 | 17/0/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 17 | 1.078 [1.040, 1.170] | 140.0 / 13.0 | 13/0/4 | 0.83 | 0.0013 | 0.0067 | - |
| ZS / JEV | 17 | 0.836 [0.678, 0.969] | 6.0 / 147.0 | 2/0/15 | -0.92 | 0.0002 | 0.0015 | - |
| ZSL / JEV | 17 | 0.864 [0.768, 0.997] | 29.0 / 124.0 | 4/0/13 | -0.62 | 0.0232 | 0.0929 | - |
| ZS / PL | 9 | 1.042 [0.827, 1.889] | 28.0 / 17.0 | 5/0/4 | 0.24 | 0.5703 | 0.6094 | - |
| ZSL / PL | 9 | 1.107 [0.835, 1.977] | 34.0 / 11.0 | 6/0/3 | 0.51 | 0.2031 | 0.6094 | - |

## Set D26-B: D24 and drop pages in L < 300 (30 labels)

Dropped relative to D24: aii_Syrc, cak_Latn, crk_Latn, doi_Deva, efi_Latn, ikt_Latn, moh_Latn, otw_Latn, rmn_Latn.

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 30 | 1076 | 1.000 | 0.468 |
| label oracle | 30 | 3020 | 2.137 | 1.000 |
| ZS | 30 | 1618 | 1.367 | 0.659 |
| ZSL | 30 | 2254 | 1.482 | 0.717 |
| JEV | 30 | 2560 | 1.713 | 0.792 |
| PL | 9 | 2621 | 1.168 | 0.680 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 30 | 1.367 [1.249, 1.459] | 435.0 / 30.0 | 27/0/3 | 0.87 | 0.0000 | 0.0001 | 0.0000 |
| ZSL / B | 30 | 1.482 [1.315, 1.713] | 462.0 / 3.0 | 29/0/1 | 0.99 | 0.0000 | 0.0000 | 0.0000 |
| JEV / B | 30 | 1.713 [1.352, 2.243] | 457.0 / 8.0 | 28/0/2 | 0.97 | 0.0000 | 0.0000 | 0.0000 |
| PL / B | 9 | 1.168 [0.732, 1.847] | 33.0 / 12.0 | 7/0/2 | 0.47 | 0.2500 | 0.6094 | 0.3594 |
| label oracle / B (descriptive) | 30 | 2.137 [1.771, 3.166] | 465.0 / 0.0 | 30/0/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 30 | 1.049 [1.022, 1.094] | 384.5 / 80.5 | 23/0/7 | 0.65 | 0.0010 | 0.0051 | - |
| ZS / JEV | 30 | 0.909 [0.771, 0.973] | 63.0 / 402.0 | 7/0/23 | -0.73 | 0.0002 | 0.0013 | - |
| ZSL / JEV | 30 | 0.905 [0.821, 0.994] | 143.0 / 322.0 | 9/0/21 | -0.38 | 0.0658 | 0.2633 | - |
| ZS / PL | 9 | 1.042 [0.827, 1.889] | 28.0 / 17.0 | 5/0/4 | 0.24 | 0.5703 | 0.6094 | - |
| ZSL / PL | 9 | 1.107 [0.835, 1.977] | 34.0 / 11.0 | 6/0/3 | 0.51 | 0.2031 | 0.6094 | - |

Ceiling C = min(B_L, pages in L in the store); gap closed = (V - V_B) / (C - V_B). Median over the labels of the set that have the arm (a label with C <= V_B has no gap share). The label oracle is a greedy reference, not a bound; C ignores reachability.

| Arm | n gap | median gap closed | n V/C | median V/C |
|---|---|---|---|---|
| B | 0 | - | 30 | 0.279 |
| label oracle | 30 | 0.881 | 30 | 0.927 |
| ZS | 30 | 0.221 | 30 | 0.531 |
| ZSL | 30 | 0.331 | 30 | 0.569 |
| JEV | 30 | 0.469 | 30 | 0.675 |
| PL | 9 | 0.075 | 9 | 0.455 |

Arm-label cases with V above the label oracle: ZS 2 of 30 (bew_Latn, lld_Latn); ZSL 1 of 30 (lld_Latn); JEV 4 of 30 (ady_Cyrl, bew_Latn, lld_Latn, yua_Latn); PL 1 of 9 (lld_Latn). Total 8 of 99.

Median removed-link share of the closed graph (arm B, labels of the set): 0.252.

### D26-B, data_group=with (9 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 9 | 1790 | 1.000 | 0.480 |
| label oracle | 9 | 4781 | 2.081 | 1.000 |
| ZS | 9 | 3377 | 1.455 | 0.687 |
| ZSL | 9 | 3642 | 1.543 | 0.804 |
| JEV | 9 | 3507 | 1.983 | 0.965 |
| PL | 9 | 2621 | 1.168 | 0.680 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 9 | 1.455 [1.115, 1.887] | 45.0 / 0.0 | 9/0/0 | 1.00 | 0.0039 | 0.0352 | 0.0039 |
| ZSL / B | 9 | 1.543 [1.324, 2.035] | 45.0 / 0.0 | 9/0/0 | 1.00 | 0.0039 | 0.0352 | 0.0039 |
| JEV / B | 9 | 1.983 [1.335, 2.258] | 45.0 / 0.0 | 9/0/0 | 1.00 | 0.0039 | 0.0352 | 0.0039 |
| PL / B | 9 | 1.168 [0.732, 1.847] | 33.0 / 12.0 | 7/0/2 | 0.47 | 0.2500 | 0.8125 | 0.3594 |
| label oracle / B (descriptive) | 9 | 2.081 [1.282, 3.054] | 45.0 / 0.0 | 9/0/0 | 1.00 | 0.0039 | - | 0.0039 |
| ZSL / ZS | 9 | 1.078 [0.954, 1.170] | 42.0 / 3.0 | 7/0/2 | 0.87 | 0.0195 | 0.0977 | - |
| ZS / JEV | 9 | 0.836 [0.678, 0.972] | 2.0 / 43.0 | 1/0/8 | -0.91 | 0.0117 | 0.0703 | - |
| ZSL / JEV | 9 | 0.864 [0.671, 1.062] | 13.0 / 32.0 | 3/0/6 | -0.42 | 0.3008 | 0.8125 | - |
| ZS / PL | 9 | 1.042 [0.827, 1.889] | 28.0 / 17.0 | 5/0/4 | 0.24 | 0.5703 | 0.8125 | - |
| ZSL / PL | 9 | 1.107 [0.835, 1.977] | 34.0 / 11.0 | 6/0/3 | 0.51 | 0.2031 | 0.8125 | - |

### D26-B, data_group=without (21 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 21 | 719 | 1.000 | 0.456 |
| label oracle | 21 | 2022 | 2.194 | 1.000 |
| ZS | 21 | 1008 | 1.284 | 0.645 |
| ZSL | 21 | 1742 | 1.366 | 0.705 |
| JEV | 21 | 1935 | 1.399 | 0.778 |
| PL | 0 | - | - | - |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 21 | 1.284 [1.168, 1.455] | 206.0 / 25.0 | 18/0/3 | 0.78 | 0.0009 | 0.0066 | 0.0028 |
| ZSL / B | 21 | 1.366 [1.241, 1.862] | 228.0 / 3.0 | 20/0/1 | 0.97 | 0.0000 | 0.0001 | 0.0000 |
| JEV / B | 21 | 1.399 [1.306, 2.537] | 223.0 / 8.0 | 19/0/2 | 0.93 | 0.0000 | 0.0002 | 0.0001 |
| PL / B | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| label oracle / B (descriptive) | 21 | 2.194 [1.783, 3.672] | 231.0 / 0.0 | 21/0/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 21 | 1.038 [1.014, 1.093] | 178.5 / 52.5 | 16/0/5 | 0.55 | 0.0268 | 0.1340 | - |
| ZS / JEV | 21 | 0.934 [0.795, 0.987] | 45.0 / 186.0 | 6/0/15 | -0.61 | 0.0127 | 0.0762 | - |
| ZSL / JEV | 21 | 0.940 [0.814, 0.997] | 74.0 / 157.0 | 6/0/15 | -0.36 | 0.1581 | 0.6323 | - |
| ZS / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| ZSL / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |

### D26-B, site_group=lt10 (13 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 13 | 335 | 1.000 | 0.305 |
| label oracle | 13 | 1336 | 3.278 | 1.000 |
| ZS | 13 | 628 | 1.371 | 0.595 |
| ZSL | 13 | 631 | 1.366 | 0.623 |
| JEV | 13 | 663 | 1.392 | 0.672 |
| PL | 0 | - | - | - |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 13 | 1.371 [1.232, 1.978] | 88.0 / 3.0 | 12/0/1 | 0.93 | 0.0012 | 0.0110 | 0.0034 |
| ZSL / B | 13 | 1.366 [1.213, 2.010] | 88.0 / 3.0 | 12/0/1 | 0.93 | 0.0012 | 0.0110 | 0.0007 |
| JEV / B | 13 | 1.392 [1.252, 2.645] | 85.0 / 6.0 | 11/0/2 | 0.87 | 0.0034 | 0.0239 | 0.0105 |
| PL / B | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| label oracle / B (descriptive) | 13 | 3.278 [2.125, 3.775] | 91.0 / 0.0 | 13/0/0 | 1.00 | 0.0002 | - | 0.0002 |
| ZSL / ZS | 13 | 1.027 [1.005, 1.064] | 64.5 / 26.5 | 10/0/3 | 0.42 | 0.1973 | 1.0000 | - |
| ZS / JEV | 13 | 0.985 [0.795, 1.008] | 31.0 / 60.0 | 5/0/8 | -0.32 | 0.3396 | 1.0000 | - |
| ZSL / JEV | 13 | 0.947 [0.735, 1.220] | 44.0 / 47.0 | 5/0/8 | -0.03 | 0.9460 | 1.0000 | - |
| ZS / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| ZSL / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |

### D26-B, site_group=ge10 (17 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 17 | 1790 | 1.000 | 0.561 |
| label oracle | 17 | 4693 | 1.783 | 1.000 |
| ZS | 17 | 2993 | 1.362 | 0.687 |
| ZSL | 17 | 3279 | 1.536 | 0.780 |
| JEV | 17 | 3507 | 1.983 | 0.847 |
| PL | 9 | 2621 | 1.168 | 0.680 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 17 | 1.362 [1.093, 1.463] | 142.0 / 11.0 | 15/0/2 | 0.86 | 0.0008 | 0.0050 | 0.0067 |
| ZSL / B | 17 | 1.536 [1.315, 1.862] | 153.0 / 0.0 | 17/0/0 | 1.00 | 0.0000 | 0.0001 | 0.0000 |
| JEV / B | 17 | 1.983 [1.335, 2.258] | 153.0 / 0.0 | 17/0/0 | 1.00 | 0.0000 | 0.0001 | 0.0000 |
| PL / B | 9 | 1.168 [0.732, 1.847] | 33.0 / 12.0 | 7/0/2 | 0.47 | 0.2500 | 0.6094 | 0.3594 |
| label oracle / B (descriptive) | 17 | 1.783 [1.591, 2.562] | 153.0 / 0.0 | 17/0/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 17 | 1.078 [1.040, 1.170] | 140.0 / 13.0 | 13/0/4 | 0.83 | 0.0013 | 0.0067 | - |
| ZS / JEV | 17 | 0.836 [0.678, 0.969] | 6.0 / 147.0 | 2/0/15 | -0.92 | 0.0002 | 0.0015 | - |
| ZSL / JEV | 17 | 0.864 [0.768, 0.997] | 29.0 / 124.0 | 4/0/13 | -0.62 | 0.0232 | 0.0929 | - |
| ZS / PL | 9 | 1.042 [0.827, 1.889] | 28.0 / 17.0 | 5/0/4 | 0.24 | 0.5703 | 0.6094 | - |
| ZSL / PL | 9 | 1.107 [0.835, 1.977] | 34.0 / 11.0 | 6/0/3 | 0.51 | 0.2031 | 0.6094 | - |

## Set D26-C: D24 only (no second limit) (39 labels)

Dropped relative to D24: none.

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 39 | 609 | 1.000 | 0.480 |
| label oracle | 39 | 1493 | 2.081 | 1.000 |
| ZS | 39 | 782 | 1.276 | 0.667 |
| ZSL | 39 | 881 | 1.340 | 0.741 |
| JEV | 39 | 1457 | 1.392 | 0.847 |
| PL | 10 | 1769 | 1.105 | 0.784 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 39 | 1.276 [1.093, 1.383] | 654.5 / 86.5 | 29/1/9 | 0.77 | 0.0000 | 0.0002 | 0.0014 |
| ZSL / B | 39 | 1.340 [1.185, 1.543] | 700.0 / 41.0 | 32/1/6 | 0.89 | 0.0000 | 0.0000 | 0.0000 |
| JEV / B | 39 | 1.392 [1.252, 2.008] | 642.0 / 24.0 | 33/3/3 | 0.93 | 0.0000 | 0.0000 | 0.0000 |
| PL / B | 10 | 1.105 [0.887, 1.760] | 41.0 / 14.0 | 8/0/2 | 0.49 | 0.1934 | 0.5801 | 0.2754 |
| label oracle / B (descriptive) | 39 | 2.081 [1.602, 2.562] | 595.0 / 0.0 | 34/5/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 39 | 1.040 [1.014, 1.078] | 513.5 / 116.5 | 27/4/8 | 0.63 | 0.0008 | 0.0040 | - |
| ZS / JEV | 39 | 0.907 [0.800, 0.965] | 118.5 / 661.5 | 7/0/32 | -0.70 | 0.0001 | 0.0004 | - |
| ZSL / JEV | 39 | 0.917 [0.828, 0.971] | 227.0 / 553.0 | 10/0/29 | -0.42 | 0.0217 | 0.0869 | - |
| ZS / PL | 10 | 1.019 [0.838, 1.646] | 33.0 / 22.0 | 5/0/5 | 0.20 | 0.6250 | 0.6250 | - |
| ZSL / PL | 10 | 1.095 [0.935, 1.722] | 40.0 / 15.0 | 6/0/4 | 0.45 | 0.2324 | 0.5801 | - |

Ceiling C = min(B_L, pages in L in the store); gap closed = (V - V_B) / (C - V_B). Median over the labels of the set that have the arm (a label with C <= V_B has no gap share). The label oracle is a greedy reference, not a bound; C ignores reachability.

| Arm | n gap | median gap closed | n V/C | median V/C |
|---|---|---|---|---|
| B | 0 | - | 39 | 0.368 |
| label oracle | 38 | 0.788 | 39 | 0.916 |
| ZS | 38 | 0.199 | 39 | 0.561 |
| ZSL | 38 | 0.247 | 39 | 0.582 |
| JEV | 38 | 0.350 | 39 | 0.700 |
| PL | 10 | 0.095 | 10 | 0.479 |

Arm-label cases with V above the label oracle: ZS 2 of 39 (bew_Latn, lld_Latn); ZSL 1 of 39 (lld_Latn); JEV 5 of 39 (ady_Cyrl, bew_Latn, lld_Latn, rmn_Latn, yua_Latn); PL 2 of 10 (lld_Latn, rmn_Latn). Total 10 of 127.

Median removed-link share of the closed graph (arm B, labels of the set): 0.193.

### D26-C, data_group=with (10 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 10 | 1574 | 1.000 | 0.531 |
| label oracle | 10 | 4737 | 1.900 | 1.000 |
| ZS | 10 | 2996 | 1.419 | 0.759 |
| ZSL | 10 | 3274 | 1.495 | 0.895 |
| JEV | 10 | 3376 | 1.898 | 0.973 |
| PL | 10 | 1769 | 1.105 | 0.784 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 10 | 1.419 [1.115, 1.853] | 45.0 / 0.0 | 9/1/0 | 1.00 | 0.0039 | 0.0312 | 0.0039 |
| ZSL / B | 10 | 1.495 [1.249, 1.873] | 45.0 / 0.0 | 9/1/0 | 1.00 | 0.0039 | 0.0312 | 0.0039 |
| JEV / B | 10 | 1.898 [1.335, 2.133] | 55.0 / 0.0 | 10/0/0 | 1.00 | 0.0020 | 0.0176 | 0.0020 |
| PL / B | 10 | 1.105 [0.887, 1.760] | 41.0 / 14.0 | 8/0/2 | 0.49 | 0.1934 | 0.7734 | 0.2754 |
| label oracle / B (descriptive) | 10 | 1.900 [1.230, 2.592] | 45.0 / 0.0 | 9/1/0 | 1.00 | 0.0039 | - | 0.0039 |
| ZSL / ZS | 10 | 1.063 [0.997, 1.141] | 42.0 / 3.0 | 7/1/2 | 0.87 | 0.0195 | 0.0977 | - |
| ZS / JEV | 10 | 0.871 [0.703, 0.971] | 3.0 / 52.0 | 1/0/9 | -0.89 | 0.0098 | 0.0586 | - |
| ZSL / JEV | 10 | 0.917 [0.750, 1.027] | 16.0 / 39.0 | 3/0/7 | -0.42 | 0.2754 | 0.7734 | - |
| ZS / PL | 10 | 1.019 [0.838, 1.646] | 33.0 / 22.0 | 5/0/5 | 0.20 | 0.6250 | 0.7734 | - |
| ZSL / PL | 10 | 1.095 [0.935, 1.722] | 40.0 / 15.0 | 6/0/4 | 0.45 | 0.2324 | 0.7734 | - |

### D26-C, data_group=without (29 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 29 | 335 | 1.000 | 0.471 |
| label oracle | 29 | 1336 | 2.125 | 1.000 |
| ZS | 29 | 617 | 1.232 | 0.664 |
| ZSL | 29 | 631 | 1.273 | 0.707 |
| JEV | 29 | 663 | 1.329 | 0.821 |
| PL | 0 | - | - | - |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 29 | 1.232 [1.058, 1.371] | 353.5 / 81.5 | 20/0/9 | 0.63 | 0.0023 | 0.0161 | 0.0426 |
| ZSL / B | 29 | 1.273 [1.119, 1.536] | 394.0 / 41.0 | 23/0/6 | 0.81 | 0.0000 | 0.0004 | 0.0016 |
| JEV / B | 29 | 1.329 [1.115, 2.227] | 330.0 / 21.0 | 23/3/3 | 0.88 | 0.0000 | 0.0000 | 0.0000 |
| PL / B | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| label oracle / B (descriptive) | 29 | 2.125 [1.602, 2.938] | 325.0 / 0.0 | 25/4/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 29 | 1.033 [1.005, 1.068] | 272.5 / 78.5 | 20/3/6 | 0.55 | 0.0122 | 0.0609 | - |
| ZS / JEV | 29 | 0.910 [0.800, 0.969] | 86.0 / 349.0 | 6/0/23 | -0.60 | 0.0035 | 0.0211 | - |
| ZSL / JEV | 29 | 0.917 [0.814, 0.950] | 125.0 / 310.0 | 7/0/22 | -0.43 | 0.0444 | 0.1777 | - |
| ZS / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| ZSL / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |

### D26-C, site_group=lt10 (21 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 21 | 283 | 1.000 | 0.466 |
| label oracle | 21 | 921 | 2.144 | 1.000 |
| ZS | 21 | 315 | 1.232 | 0.645 |
| ZSL | 21 | 291 | 1.213 | 0.689 |
| JEV | 21 | 330 | 1.252 | 0.778 |
| PL | 0 | - | - | - |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 21 | 1.232 [0.984, 1.374] | 187.5 / 43.5 | 14/0/7 | 0.62 | 0.0105 | 0.0733 | 0.0886 |
| ZSL / B | 21 | 1.213 [1.028, 1.515] | 190.0 / 41.0 | 15/0/6 | 0.65 | 0.0079 | 0.0628 | 0.0496 |
| JEV / B | 21 | 1.252 [1.007, 1.399] | 152.0 / 19.0 | 15/3/3 | 0.78 | 0.0023 | 0.0210 | 0.0034 |
| PL / B | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| label oracle / B (descriptive) | 21 | 2.144 [1.366, 3.278] | 153.0 / 0.0 | 17/4/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 21 | 1.025 [1.000, 1.048] | 128.5 / 42.5 | 14/3/4 | 0.50 | 0.0613 | 0.3678 | - |
| ZS / JEV | 21 | 0.934 [0.800, 0.985] | 64.0 / 167.0 | 5/0/16 | -0.45 | 0.0742 | 0.3708 | - |
| ZSL / JEV | 21 | 0.917 [0.800, 0.978] | 87.0 / 144.0 | 6/0/15 | -0.25 | 0.3369 | 1.0000 | - |
| ZS / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |
| ZSL / PL | 0 | - | 0.0 / 0.0 | 0/0/0 | - | - | - | - |

### D26-C, site_group=ge10 (18 labels)

| Arm | n labels | median V | median V/B | median V/label oracle |
|---|---|---|---|---|
| B | 18 | 1574 | 1.000 | 0.568 |
| label oracle | 18 | 4536 | 1.761 | 1.000 |
| ZS | 18 | 2804 | 1.362 | 0.721 |
| ZSL | 18 | 3092 | 1.492 | 0.792 |
| JEV | 18 | 3398 | 1.898 | 0.858 |
| PL | 10 | 1769 | 1.105 | 0.784 |

Median V/B and V/label oracle: each arm on its own labels of the set.

| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |
|---|---|---|---|---|---|---|---|---|
| ZS / B | 18 | 1.362 [1.080, 1.459] | 142.0 / 11.0 | 15/1/2 | 0.86 | 0.0008 | 0.0050 | 0.0067 |
| ZSL / B | 18 | 1.492 [1.278, 1.788] | 153.0 / 0.0 | 17/1/0 | 1.00 | 0.0000 | 0.0001 | 0.0000 |
| JEV / B | 18 | 1.898 [1.332, 2.243] | 171.0 / 0.0 | 18/0/0 | 1.00 | 0.0000 | 0.0001 | 0.0000 |
| PL / B | 10 | 1.105 [0.887, 1.760] | 41.0 / 14.0 | 8/0/2 | 0.49 | 0.1934 | 0.5801 | 0.2754 |
| label oracle / B (descriptive) | 18 | 1.761 [1.520, 2.489] | 153.0 / 0.0 | 17/1/0 | 1.00 | 0.0000 | - | 0.0000 |
| ZSL / ZS | 18 | 1.073 [1.020, 1.152] | 140.0 / 13.0 | 13/1/4 | 0.83 | 0.0013 | 0.0067 | - |
| ZS / JEV | 18 | 0.871 [0.691, 0.970] | 8.0 / 163.0 | 2/0/16 | -0.91 | 0.0002 | 0.0013 | - |
| ZSL / JEV | 18 | 0.902 [0.798, 0.994] | 33.0 / 138.0 | 4/0/14 | -0.61 | 0.0208 | 0.0833 | - |
| ZS / PL | 10 | 1.019 [0.838, 1.646] | 33.0 / 22.0 | 5/0/5 | 0.20 | 0.6250 | 0.6250 | - |
| ZSL / PL | 10 | 1.095 [0.935, 1.722] | 40.0 / 15.0 | 6/0/4 | 0.45 | 0.2324 | 0.5801 | - |

## GlotLID risk, descriptive (set D26-B)

Risk flag: `data/glotlid_confusion.tsv` (design 9.3, D3 A): high = tier P or tier M, else low. GlotLID errors are the same for all arms, so this is a caveat, not a test. Median of V_X/V_B over the labels of D26-B with V_B > 0. No test. The Holm family is unchanged.

- low risk (30 labels): median ZS/B 1.367 (n 30), median ZSL/B 1.482 (n 30).
- high risk (0 labels): no median. No panel label passes tier P or tier M (the D3 A panel rule excluded them).
- with tier-J note (10 labels): median ZS/B 1.419 (n 10), median ZSL/B 1.482 (n 10).
- without tier-J note (20 labels): median ZS/B 1.323 (n 20), median ZSL/B 1.451 (n 20).

## V per label

N_L and pages in L: the test bed files. Flags: D24 = in the D24 set; A, B = in D26 variant A, B. Groups: data_group / site_group of `config/panel60.tsv`. Removed share = removed-link share of the closed graph (design 5.6), arm B run. GlotLID risk: high / low from `data/glotlid_confusion.tsv`, with the tier-J note in brackets if any.

| Label | N_L | pages in L | data | site | removed share | D24 | A | B | B | label oracle | ZS | ZSL | JEV | PL | GlotLID risk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| abk_Cyrl | 41765 | 16136 | without | ge10 | 0.480 | y | y | y | 1018 | 3885 | 2993 | 3279 | 3290 | - | low |
| ady_Cyrl | 15959 | 381 | without | lt10 | 0.000 | y | y | y | 99 | 183 | 122 | 126 | 326 | - | low (kbd) |
| aii_Syrc | 17099 | 241 | without | lt10 | 0.000 | y | y | n | 64 | 188 | 63 | 66 | 75 | - | low |
| ast_Latn | 76762 | 44160 | with | ge10 | 0.486 | y | y | y | 6345 | 7100 | 6768 | 7040 | 6964 | 6498 | low (spa/cat) |
| bew_Latn | 25846 | 4180 | with | ge10 | 0.193 | y | y | y | 238 | 409 | 441 | 408 | 472 | 278 | low (ind/zsm) |
| bxr_Cyrl | 87723 | 27815 | without | ge10 | 0.237 | y | y | y | 5376 | 8614 | 5719 | 6018 | 7144 | - | low |
| cak_Latn | 9998 | 137 | without | lt10 | 0.184 | y | y | n | 136 | 136 | 122 | 125 | 136 | - | low ((Mayan cluster)) |
| ceb_Latn | 47185 | 12646 | with | ge10 | 0.291 | y | y | y | 3499 | 4693 | 3903 | 4633 | 4671 | 4660 | low |
| cos_Latn | 52200 | 10651 | with | ge10 | 0.284 | y | y | y | 1357 | 4781 | 2615 | 2905 | 3507 | 2625 | low (ita) |
| crk_Latn | 15622 | 41 | without | lt10 | 0.001 | y | n | n | 9 | 25 | 23 | 22 | 24 | - | low ((Cree cluster)) |
| doi_Deva | 1313 | 71 | without | lt10 | 0.118 | y | n | n | 52 | 58 | 55 | 55 | 58 | - | low (hin) |
| dsb_Latn | 57644 | 17949 | with | ge10 | 0.334 | y | y | y | 2515 | 5356 | 3679 | 4305 | 4055 | 2621 | low (hsb/pol) |
| efi_Latn | 9997 | 146 | without | lt10 | 0.189 | y | y | n | 143 | 144 | 13 | 15 | 144 | - | low |
| ewe_Latn | 30953 | 2639 | without | lt10 | 0.108 | y | y | y | 312 | 1493 | 617 | 627 | 1457 | - | low |
| fon_Latn | 13320 | 5836 | without | lt10 | 0.349 | y | y | y | 381 | 1249 | 849 | 881 | 330 | - | low |
| gor_Latn | 28072 | 1433 | without | lt10 | 0.387 | y | y | y | 335 | 1230 | 259 | 283 | 177 | - | low |
| hnj_Latn | 8932 | 1303 | without | lt10 | 0.242 | y | y | y | 329 | 699 | 451 | 399 | 458 | - | low |
| hsb_Latn | 56619 | 26420 | with | ge10 | 0.034 | y | y | y | 2653 | 5522 | 3612 | 4093 | 5328 | 4900 | low |
| ikt_Latn | 23220 | 79 | without | lt10 | 0.001 | y | n | n | 65 | 65 | 55 | 62 | 57 | - | low (ike) |
| lez_Cyrl | 54351 | 7347 | without | ge10 | 0.305 | y | y | y | 719 | 1842 | 1046 | 1339 | 1601 | - | low |
| lld_Latn | 57786 | 6379 | with | ge10 | 0.000 | y | y | y | 521 | 668 | 758 | 723 | 1078 | 917 | low (ita/fur) |
| ltg_Latn | 26463 | 2826 | with | ge10 | 0.011 | y | y | y | 960 | 2320 | 1328 | 1390 | 2168 | 703 | low (lav) |
| maz_Latn | 620 | 31 | without | lt10 | 0.000 | n | n | n | 14 | 14 | 13 | 13 | 14 | - | low |
| mni_Mtei | 33487 | 12685 | without | lt10 | 0.430 | y | y | y | 1496 | 3208 | 1909 | 2267 | 1935 | - | low (mni_Beng) |
| mns_Cyrl | 19933 | 1365 | without | lt10 | 0.011 | y | y | y | 283 | 1338 | 315 | 291 | 396 | - | low |
| mnw_Mymr | 14284 | 5549 | without | lt10 | 0.413 | y | y | y | 609 | 1336 | 782 | 832 | 663 | - | low |
| moh_Latn | 2390 | 11 | without | lt10 | 0.000 | y | n | n | 5 | 5 | 4 | 4 | 5 | - | low |
| new_Deva | 44063 | 19315 | without | ge10 | 0.093 | y | y | y | 1200 | 4379 | 503 | 2241 | 2953 | - | low |
| oss_Cyrl | 34457 | 14798 | without | lt10 | 0.000 | y | y | y | 2469 | 3373 | 2885 | 2925 | 3090 | - | low |
| otw_Latn | 10027 | 74 | without | lt10 | 0.181 | y | n | n | 74 | 74 | 47 | 47 | 74 | - | low ((Ojibwe cluster)) |
| pfl_Latn | 65613 | 11683 | with | ge10 | 0.263 | y | y | y | 1790 | 5466 | 3377 | 3642 | 3246 | 30 | low (deu) |
| rmn_Latn | 22012 | 80 | with | ge10 | 0.000 | y | n | n | 66 | 66 | 66 | 66 | 68 | 68 | low (Romani cluster) |
| shn_Mymr | 29252 | 23606 | without | ge10 | 0.282 | y | y | y | 1953 | 2831 | 2135 | 2281 | 1985 | - | low |
| tcy_Knda | 53969 | 17129 | without | ge10 | 0.345 | y | y | y | 3293 | 5240 | 4168 | 4085 | 4302 | - | low |
| udm_Cyrl | 46594 | 14536 | without | lt10 | 0.440 | y | y | y | 2497 | 4392 | 3430 | 3345 | 3419 | - | low |
| uzs_Arab | 48764 | 4880 | without | lt10 | 0.000 | y | y | y | 611 | 4387 | 3440 | 4161 | 3412 | - | low |
| war_Latn | 74619 | 14449 | without | ge10 | 0.216 | y | y | y | 4177 | 7266 | 5691 | 5494 | 5847 | - | low (ceb/hil) |
| xal_Cyrl | 17009 | 3637 | without | lt10 | 0.233 | y | y | y | 293 | 1095 | 628 | 631 | 775 | - | low |
| yua_Latn | 55808 | 6639 | without | ge10 | 0.113 | y | y | y | 1134 | 2022 | 1008 | 1742 | 4087 | - | low |
| zyb_Latn | 12920 | 1664 | without | lt10 | 0.366 | y | y | y | 244 | 921 | 368 | 378 | 619 | - | low |
