# Pages in L per test-bed store (check of low V)

Date: 2026-11-05. Source: read-only queries on the test bed stores on the two run hosts (labeled stores only; ast_Latn was not labeled yet).
`N_L` = site pages with status 2xx. `L in store` = pages of any kind with GlotLID label L and confidence >= 0.7 (the verify rule of the crawler). This count is the upper limit of V for every arm. `V plain` = V_final of the arm B replay (share 0.1); `None` = replay not done.

| Label | N_L | L in store | V plain |
|---|---|---|---|
| moh_Latn | 2390 | 11 | 5 |
| maz_Latn | 620 | 31 | 14 |
| crk_Latn | 15622 | 41 | 9 |
| doi_Deva | 1313 | 71 | 52 |
| otw_Latn | 10027 | 74 | 74 |
| ikt_Latn | 23220 | 79 | 65 |
| rmn_Latn | 22012 | 80 | 66 |
| cak_Latn | 9998 | 137 | 136 |
| efi_Latn | 9997 | 146 | 143 |
| aii_Syrc | 17099 | 241 | 64 |
| ady_Cyrl | 15959 | 381 | 99 |
| hnj_Latn | 8932 | 1303 | 329 |
| mns_Cyrl | 19933 | 1365 | 283 |
| gor_Latn | 28072 | 1433 | 335 |
| zyb_Latn | 12920 | 1664 | 244 |
| ewe_Latn | 30953 | 2639 | 312 |
| ltg_Latn | 26463 | 2826 | 960 |
| xal_Cyrl | 17009 | 3637 | 293 |
| bew_Latn | 25846 | 4180 | 238 |
| uzs_Arab | 48764 | 4880 | 611 |
| mnw_Mymr | 14284 | 5549 | 609 |
| fon_Latn | 13320 | 5836 | 381 |
| lld_Latn | 57786 | 6379 | 521 |
| yua_Latn | 55808 | 6639 | 1134 |
| lez_Cyrl | 54351 | 7347 | 719 |
| cos_Latn | 52200 | 10651 | None |
| pfl_Latn | 65613 | 11683 | 1790 |
| ceb_Latn | 47185 | 12646 | 3499 |
| mni_Mtei | 33487 | 12685 | 1496 |
| war_Latn | 74619 | 14449 | None |
| udm_Cyrl | 46594 | 14536 | 2497 |
| oss_Cyrl | 34457 | 14798 | 2469 |
| abk_Cyrl | 41765 | 16136 | 1018 |
| tcy_Knda | 53969 | 17129 | 3293 |
| dsb_Latn | 57644 | 17949 | 2515 |
| new_Deva | 44063 | 19315 | 1200 |
| shn_Mymr | 29252 | 23606 | 1953 |
| hsb_Latn | 56619 | 26420 | 2653 |
| bxr_Cyrl | 87723 | 27815 | 5376 |

Labels: 39. L in store < 100: 7. L in store < 300: 10.

## crk_Latn and moh_Latn

- crk_Latn: 15,622 site pages, but only 41 pages in L (39 site, 2 one-hop). The sampled sites are mostly English or French: creeliteracy.org 27 of 5,688 site pages in L, www.canada.ca 2 of 9,275. creeliteracy.org also has 214 pages that GlotLID labels csw_Latn (Swampy Cree, a near dialect). thisisourshot.ca (3 seeds) answered 503 to robots.txt and to all page requests, so it has 0 pages.
- moh_Latn: 2,390 site pages, but only 11 pages in L (6 site, 5 one-hop). mbq-tmt.org has 2,233 pages, of which 1 is in L; its robots.txt blocks CCBot, so the post-filter removes it. fnti.net (4 seeds) gave only 301 and 404.
- Cause: the sampled sites hold very few pages in L. The crawl did not miss them: arm B found 9 of 41 (crk) and 5 of 11 (moh).
- Consequence: V of every arm on these labels is at most 41 and 11. A difference of a few pages decides the arm order there. N_L does not show this, because N_L counts pages in all languages.
