# Dev-snapshots: test-bed stores of the 20 dev labels (GlotCrawl-60 dev split)

Card D35 A. The 14 new stores use the test bed build code and settings: sample seed 34, up to 8 hosts per bin, 3 seeds per host; site cap 2,000, raise 10,000; one-hop 25 per netloc; one GlotLID label pass; chmod a-w; arm B replay (share 0.1, closed graph, tag r1). Six stores exist from dev batch 1 (bre, ike, chv) and dev batch 2 (mak, wsg, xmf). They have the same settings and stay unchanged (lead decision 3a).

N_L = site pages with status 2xx. B_L = ceil(0.1 N_L). V = V of plain (arm B) at share 0.1.

| Label | Source | Sampled hosts | Site pages | One-hop pages | N_L | B_L | V plain | Store GB | Site h | Wall h |
|---|---|---|---|---|---|---|---|---|---|---|
| atj_Latn | batch3 | 11 | 31881 | 27971 | 22106 | 2211 | 1105 | 0.52 | 4.33 | 8.78 |
| ava_Cyrl | batch3 | 11 | 90104 | 52473 | 48828 | 4883 | 526 | 1.61 | 3.45 | 10.59 |
| bre_Latn | batch1 | 24 | 156296 | 36790 | 102056 | 10206 | 6337 | 1.90 | 5.55 | n/a |
| chv_Cyrl | batch1 | 22 | 175676 | 47113 | 133792 | 13380 | 10002 | 2.80 | 5.57 | n/a |
| fij_Latn | batch3 | 11 | 14850 | 12919 | 5513 | 552 | 333 | 0.22 | 1.74 | 7.42 |
| ike_Cans | batch1 | 16 | 27214 | 7306 | 26413 | 2642 | 379 | 0.35 | 2.79 | n/a |
| ium_Latn | batch3 | 3 | 10191 | 0 | 6676 | 668 | 529 | 0.08 | 2.83 | 2.96 |
| kaa_Cyrl | batch3 | 13 | 15667 | 133 | 3869 | 387 | 113 | 0.03 | 4.14 | 5.67 |
| kbd_Cyrl | batch3 | 15 | 53897 | 19525 | 38459 | 3846 | 540 | 0.83 | 2.83 | 12.72 |
| ksw_Mymr | batch3 | 8 | 15113 | 262 | 9503 | 951 | 530 | 0.24 | 8.68 | 8.79 |
| lug_Latn | batch3 | 19 | 12831 | 373 | 4195 | 420 | 19 | 0.25 | 5.21 | 5.3 |
| mak_Latn | batch2 | 5 | 165 | 77 | 144 | 15 | 9 | 0.00 | 0.03 | n/a |
| mni_Beng | batch3 | 15 | 18482 | 924 | 17638 | 1764 | 315 | 0.32 | 2.91 | 3.09 |
| nah_Latn | batch3 | 10 | 62195 | 33689 | 36139 | 3614 | 360 | 0.85 | 5.54 | 8.76 |
| qxl_Latn | batch3 | 2 | 152 | 37 | 146 | 15 | 1 | 0.00 | 0.04 | 0.14 |
| rmc_Latn | batch3 | 9 | 16277 | 2849 | 10650 | 1065 | 40 | 0.14 | 2.78 | 2.98 |
| sma_Latn | batch3 | 13 | 45977 | 9730 | 36682 | 3669 | 299 | 2.06 | 3.17 | 3.58 |
| smn_Latn | batch3 | 17 | 63765 | 41091 | 42377 | 4238 | 2950 | 1.61 | 6.87 | 13.34 |
| wsg_Telu | batch2 | 2 | 589 | 33 | 360 | 36 | 29 | 0.00 | 0.13 | n/a |
| xmf_Geor | batch2 | 3 | 48956 | 48850 | 27514 | 2752 | 2183 | 0.94 | 5.32 | n/a |

Totals (20 labels): N_L 573060, stored pages 1202423, store size 14.8 GB. New (14 labels): 8.8 GB, wall time of the build 13.99 h.

## One-hop losses of the old stores

dev batch 1 and dev batch 2 ran before the fd fix (4a27a11) and had no repair pass. Some selected one-hop URLs are not in the store. N_L does not change (it counts site rows only). The stores stay as they are.

Lost = selected one-hop URLs without a row on a netloc with an "onehop error" log line. Without a row (all) also counts URLs that robots.txt blocks (no row by design).

| Label | Source | One-hop pages | URLs selected | Without a row (all) | Lost | Lost netlocs | Error log lines |
|---|---|---|---|---|---|---|---|
| bre_Latn | batch1 | 36790 | 33969 | 2022 | 79 | 49 | 103 |
| chv_Cyrl | batch1 | 47113 | 42589 | 4804 | 87 | 46 | 75 |
| ike_Cans | batch1 | 7306 | 5995 | 555 | 17 | 14 | 22 |
| mak_Latn | batch2 | 77 | 153 | 101 | 0 | 0 | 0 |
| wsg_Telu | batch2 | 33 | 108 | 75 | 0 | 0 | 0 |
| xmf_Geor | batch2 | 48850 | 45484 | 6370 | 43 | 24 | 54 |

dev batch 1 one-hop log: 155 error lines in total (one line per netloc that failed).

dev batch 2 one-hop log: 54 error lines in total (one line per netloc that failed).

New stores: no lost one-hop URLs.

New stores with no one-hop candidates (no link from a site page to a host outside the sample): ium_Latn.

## Shared hosts between dev and test (lead decision 2A)

The dev sample uses the test bed rule without change. So some sampled dev hosts are also sampled hosts of test stores. Full list: `results/dev_split_shared_hosts.tsv` (17 rows: exact 17).

| Dev label | Shared hosts (kind: test labels) |
|---|---|
| fij_Latn | dominicweb.eu (exact: ewe_Latn); recipeselected.com (exact: yua_Latn) |
| ike_Cans | www.nwb-oen.ca (exact: ikt_Latn) |
| ium_Latn | kinhthanh.cdnvn.com (exact: hnj_Latn); kinhthanh.httlvn.org (exact: hnj_Latn) |
| kaa_Cyrl | corpora.tika.apache.org (exact: abk_Cyrl) |
| kbd_Cyrl | dovlet.info (exact: ady_Cyrl); incubator.m.wikimedia.org (exact: cak_Latn, efi_Latn, mni_Mtei, otw_Latn, pfl_Latn, shn_Mymr, yua_Latn); www.adyglife.com (exact: ady_Cyrl); www.circassianpress.com (exact: ady_Cyrl) |
| ksw_Mymr | principles-of-humanity.org (exact: shn_Mymr) |
| lug_Latn | aivideo-app.com (exact: doi_Deva, mni_Mtei); help.grindr.com (exact: doi_Deva); www.divmagic.com (exact: ewe_Latn) |
| nah_Latn | incubator.m.wikimedia.org (exact: cak_Latn, efi_Latn, mni_Mtei, otw_Latn, pfl_Latn, shn_Mymr, yua_Latn) |
| sma_Latn | www.socialstyrelsen.se (exact: rmn_Latn) |
| xmf_Geor | incubator.m.wikimedia.org (exact: cak_Latn, efi_Latn, mni_Mtei, otw_Latn, pfl_Latn, shn_Mymr, yua_Latn) |

One-hop netlocs: 54181 distinct netlocs in the 20 dev stores; 18432 (34.0%) are also one-hop netlocs of a test store.

| Dev label | One-hop netlocs | Also in a test store | Share | Test labels |
|---|---|---|---|---|
| atj_Latn | 3438 | 1631 | 0.474 | 40 |
| ava_Cyrl | 13614 | 6237 | 0.458 | 40 |
| bre_Latn | 9880 | 5394 | 0.546 | 40 |
| chv_Cyrl | 11780 | 3753 | 0.319 | 40 |
| fij_Latn | 1430 | 1257 | 0.879 | 39 |
| ike_Cans | 1744 | 677 | 0.388 | 40 |
| ium_Latn | 0 | 0 | 0.000 | 0 |
| kaa_Cyrl | 28 | 12 | 0.429 | 38 |
| kbd_Cyrl | 3580 | 2315 | 0.647 | 40 |
| ksw_Mymr | 75 | 16 | 0.213 | 39 |
| lug_Latn | 181 | 85 | 0.470 | 40 |
| mak_Latn | 4 | 4 | 1.000 | 22 |
| mni_Beng | 296 | 57 | 0.193 | 40 |
| nah_Latn | 6908 | 6282 | 0.909 | 40 |
| qxl_Latn | 9 | 3 | 0.333 | 6 |
| rmc_Latn | 739 | 127 | 0.172 | 40 |
| sma_Latn | 2982 | 1480 | 0.496 | 40 |
| smn_Latn | 8631 | 4676 | 0.542 | 40 |
| wsg_Telu | 5 | 4 | 0.800 | 36 |
| xmf_Geor | 14153 | 8578 | 0.606 | 40 |

The dev stores are not training data of the released model. Training used the first crawler runs live links with the final zero-shot model host rule (rows with a test seed host are dropped). The dev stores are for tuning and checks only.

Sources: `results/dev_split_runs/` (host files of `the store summary script (not shipped) host` and `scripts/dev_split_scan.py`).
