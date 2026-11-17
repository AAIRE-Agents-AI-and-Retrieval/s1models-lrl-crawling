# Test-bed-test-labels: test-bed stores of the 40 test labels

Test-bed stores of the test labels (design 5, dev batch 1 settings: cap 2000, cap-raise 10000, one-hop 25 per host, one label pass). Arm B replay: share 0.1, closed graph, tag r1. N_L = site pages with status 2xx. B_L = ceil(0.1 N_L). V = V of plain (arm B) at share 0.1. Small: N_L < 1,000 (D24 B).

| Label | Sampled sites | N_L | B_L | V plain | Stored pages | Store size (MB) | Small |
|---|---|---|---|---|---|---|---|
| abk_Cyrl | 17 | 41765 | 4177 | 1018.0000 | 73307 | 806.1 | no |
| ady_Cyrl | 9 | 15959 | 1596 | 99.0000 | 30107 | 1037.3 | no |
| aii_Syrc | 8 | 17099 | 1710 | 64.0000 | 39665 | 252.0 | no |
| ast_Latn | 24 | 76762 | 7677 | 6345.0000 | 215879 | 3009.8 | no |
| bew_Latn | 21 | 25846 | 2585 | 238.0000 | 31554 | 1564.7 | no |
| bxr_Cyrl | 18 | 87723 | 8773 | 5376.0000 | 158126 | 1299.7 | no |
| cak_Latn | 4 | 9998 | 1000 | 136.0000 | 32217 | 260.3 | no |
| ceb_Latn | 20 | 47185 | 4719 | 3499.0000 | 58486 | 1726.3 | no |
| cos_Latn | 22 | 52200 | 5220 | 1357.0000 | 106322 | 1816.6 | no |
| crk_Latn | 8 | 15622 | 1563 | 9.0000 | 36088 | 496.5 | no |
| doi_Deva | 10 | 1313 | 132 | 52.0000 | 8106 | 65.2 | no |
| dsb_Latn | 16 | 57644 | 5765 | 2515.0000 | 116436 | 1241.5 | no |
| efi_Latn | 2 | 9997 | 1000 | 143.0000 | 36791 | 352.7 | no |
| ewe_Latn | 12 | 30953 | 3096 | 312.0000 | 62044 | 782.3 | no |
| fon_Latn | 4 | 13320 | 1332 | 381.0000 | 49743 | 368.1 | no |
| gor_Latn | 3 | 28072 | 2808 | 335.0000 | 58843 | 568.7 | no |
| hnj_Latn | 9 | 8932 | 894 | 329.0000 | 13914 | 160.9 | no |
| hsb_Latn | 18 | 56619 | 5662 | 2653.0000 | 64815 | 866.3 | no |
| ikt_Latn | 9 | 23220 | 2322 | 65.0000 | 23672 | 89.5 | no |
| lez_Cyrl | 11 | 54351 | 5436 | 719.0000 | 112848 | 1089.9 | no |
| lld_Latn | 11 | 57786 | 5779 | 521.0000 | 60365 | 765.2 | no |
| ltg_Latn | 15 | 26463 | 2647 | 960.0000 | 28979 | 392.6 | no |
| maz_Latn | 3 | 620 | 62 | 14.0000 | 1166 | 12.7 | yes |
| mni_Mtei | 6 | 33487 | 3349 | 1496.0000 | 92784 | 806.1 | no |
| mns_Cyrl | 3 | 19933 | 1994 | 283.0000 | 31159 | 317.2 | no |
| mnw_Mymr | 4 | 14284 | 1429 | 609.0000 | 52156 | 551.1 | no |
| moh_Latn | 6 | 2390 | 239 | 5.0000 | 5443 | 87.4 | no |
| new_Deva | 13 | 44063 | 4407 | 1200.0000 | 85206 | 915.2 | no |
| oss_Cyrl | 12 | 34457 | 3446 | 2469.0000 | 36296 | 540.9 | no |
| otw_Latn | 8 | 10027 | 1003 | 74.0000 | 36155 | 335.3 | no |
| pfl_Latn | 15 | 65613 | 6562 | 1790.0000 | 146453 | 1393.8 | no |
| rmn_Latn | 9 | 22012 | 2202 | 66.0000 | 30184 | 1250.3 | no |
| shn_Mymr | 15 | 29252 | 2926 | 1953.0000 | 89503 | 863.0 | no |
| tcy_Knda | 15 | 53969 | 5397 | 3293.0000 | 117512 | 1583.1 | no |
| udm_Cyrl | 17 | 46594 | 4660 | 2497.0000 | 91349 | 1014.3 | no |
| uzs_Arab | 14 | 48764 | 4877 | 611.0000 | 59482 | 545.8 | no |
| war_Latn | 16 | 74619 | 7462 | 4177.0000 | 159480 | 1625.0 | no |
| xal_Cyrl | 4 | 17009 | 1701 | 293.0000 | 33815 | 415.7 | no |
| yua_Latn | 13 | 55808 | 5581 | 1134.0000 | 100653 | 1617.9 | no |
| zyb_Latn | 5 | 12920 | 1292 | 244.0000 | 53378 | 338.1 | no |

Totals: 40 labels, 1 small, N_L sum 1344650, stored pages 2640481, store size 33.2 GB.

Small labels: maz_Latn.

Sources: per-host files made by `the store summary script (not shipped) host` (copies in `the run folders (not shipped)`).
