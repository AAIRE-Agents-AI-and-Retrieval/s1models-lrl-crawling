# Zero-shot-model

Final zero-shot GBM for the test labels (design 7.1, 8.1). Script: `the zero-shot training script (not shipped)` (`check1`, `train`).

Model: `the final zero-shot model (zs_final.pkl)` (same format as `the leave-one-language-out models`). Metadata: `results/zero_shot_model.json`.
SHA-256 (retrain 2026-11-05, current): `022941d11ce6e17aac4c5043b90f4395ace431c68247264670821d7fb79215ff`. First model (2026-11-03): `b4bba442…`.

Training: all 16 dev labels (incl. mak_Latn, positives only), 25 features (v2), HGB (200 iter, depth 4, lr 0.1, seed 0), <= 8,000 rows per label (default_rng(0)/the dev-set rerun rows).
Host rule (D14): drop a row if its source or target host is a seed host of a test label.
Retrain 2026-11-05: seeds from `data/test_split/seeds/` (the test bed test-bed seeds, 40 of 40 labels, 423 hosts). 18,826 rows dropped, 94,498 rows remain, 51.1 % positive.
First model: seeds from `data/seeds/` (8 labels without a file, 304 hosts), 23,610 rows dropped, 89,714 rows. Checks 1 and 2 below are for the first model; check 1 uses no host rule, so its value does not change.

Check 1: leave-one-label-out macro AP (15 labels with two classes) = 0.7769994. The dev-set rerun `macro_new.ap_gbm_v2` = 0.7769994. Difference 0.0 (all 15 per-label values are equal). File: `results/zero_shot_check1.json`.

Check 2: ZS-CN replay of ike_Cans (dev batch 1 store, closed graph, share 0.1) with `zs_final`: V = 363. The zero-shot crawl arms with the leave-one-label-out model: 360. ike is in the training set, so this is not a test number. The result file is not shipped.
Replay option: `scripts/replay.py --zs-model-dir <dir> --zs-model-name zs_final`.
