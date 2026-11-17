# Reproduce the results

This file has one section per experiment. The names are the names of `python reproduce.py --list`.
Paths are relative to the repository root. Run the commands with the Python of your venv (`README.md`).

There are three levels:
1. Statistics, tables and figures from the shipped run summaries: `python reproduce.py all` (no download, about 2 minutes).
2. Replay of the crawls from the data set GlotCrawl-60: `python reproduce.py replay` (download of one or more languages, `DATA.md`).
3. A new test bed from the live web: `python reproduce.py build-test-bed` prints the steps (days; the web changes, so the test bed is different).

Each experiment writes to `reproduced/`. It compares each file with the shipped file in `results/` and prints `same as` or `DIFFERS from`.

## Set-up
- Python 3.10. `pip install -r requirements.txt`. Figures: also `requirements-figures.txt`.
- Data root (models, stores, runs): env `LRL_DATA`, default `~/lrl-crawl-data`.
- GlotLID v3 (`model_v3.bin`): env `LRL_GLOTLID_MODEL`. Level 3, `scripts/export_text_free.py export` and the trained per-language scorer need it. Levels 1 and 2 do not need it.
- ISO 639-3 codes: `/usr/share/iso-codes/json/iso_639-3.json` (package `iso-codes`). The address-code rule and the zero-shot scorers need it.
- Paid Jev runs only: env `TYPESAFE_AI_API_KEY`, or env `LRL_ENV_FILE` = a file with that key. The cost guard (`src/costguard.py`) writes `docs/costs.csv` (empty in this repository). The ledger of the study is `results/costs_ledger.csv`.

## Inputs of level 1
- `results/runs/main_runs.json`: BFS, oracle, zero-shot fixed and learning on 40 languages, Jev on 20 languages, trained per-language scorer on 10 languages (190 runs).
- `results/runs/jev_extra_languages.json`: Jev on the other 20 test languages (20 runs). `results/runs/jev_languages.tsv` lists the 40 Jev languages.
- `results/runs/rules.json`: page-language rule and address-code rule on 40 languages (80 runs).
- `results/runs/zero_shot_learning_seed1.json`, `..._seed2.json`: the learning scorer with the seeds 1 and 2 (80 runs).
- `results/decider_harvest.tsv`: harvest and GPU time of Perplexity Decider on the 40 test languages.
- Each `.json` file has a `.tsv` copy with one row per run (harvest `V_final`, `digest` of the fetch sequence).

## main-table
Gives: Table 1 (median harvest / BFS, 95 % CI, number of languages where the crawler is better than BFS, cost).

```
python reproduce.py main-table
```

Steps:
1. `scripts/harvest_statistics.py` reads the main runs and writes `reproduced/harvest_statistics.{md,json}` (same as `results/harvest_statistics.*`).
2. The `significance-tests` experiment (see below).
3. `scripts/paper_figures.py` computes the medians and CIs (10,000 bootstrap resamples, seed 0). It checks them against `results/significance_tests.json`.
4. It writes `reproduced/table1.md` and, with matplotlib, the plots of the last column (`reproduced/figures/table_main/`).

Output: `reproduced/table1.md`.

## significance-tests
Gives: the p values of Section 5. Paired Wilcoxon signed-rank tests, Holm correction over 14 tests (with Perplexity Decider).

```
python reproduce.py significance-tests
```

Output: `reproduced/significance_tests.{md,json}`. They must be the same as `results/significance_tests.*` (byte for byte).
The file also has the seed spread of the learning scorer over three seeds.

## harvest-curves
Gives: Figure 2 (median harvest over the used request budget, 40 test languages).

```
python reproduce.py harvest-curves
```

Needs `requirements-figures.txt`. Input: `results/harvest_curves.tsv` (harvest at each budget share, per language and crawler).
`scripts/collect_curves.py` makes this table again from run directories. Output: `reproduced/figures/harvest_over_budget.{pdf,png}`.

## costs
Gives: the Cost column of Table 1 and the cost numbers of Section 5.

```
python reproduce.py costs
```

- Jev: the sum of `usd` of the rows of `results/costs_ledger.csv` with the experiment `main-runs` or `jev-extra-languages` and `usd` > 0 (40 rows).
- Perplexity Decider: the sum of `api_seconds` in `results/decider_harvest.tsv`.
- Zero-shot scorers: the sum of the replay `seconds` of the crawler minus the sum of BFS, over the test languages (`results/runs/main_runs.tsv`).

Output: `reproduced/costs.md`.

## dev-split-check
Gives: the development split numbers of Section 4 (sites, seed URLs, stored pages) and the list of hosts that the development and the test split share.

```
python reproduce.py dev-split-check
```

Output: `reproduced/dev_split_shared_hosts.tsv` (same as `results/dev_split_shared_hosts.tsv`).
The full report of the 20 development stores is `results/dev_split.md`. `scripts/dev_split_report.py report` makes it from host scan files that are not shipped.
The development split was built in three batches with the same code and settings (`data/dev_split/batch1`, `batch2`, `batch3`).

## trained-scorer-weakness
Gives: why the trained per-language scorer is not better than BFS (Section 5, reference crawlers): few effective training sites (table T3) and fetches in a neighbouring language (table T4).

```
python reproduce.py trained-scorer-weakness
```

It prints the tables of the shipped result `results/trained_scorer_weakness.json` (also `results/trained_scorer_weakness.md`).
The full analysis (`scripts/trained_scorer_weakness.py analyze`) also reads Common Crawl link files of the 10 languages and an own-data curve file. They are not shipped.

## replay
Gives: the runs behind Table 1, for one language, from the data set. It checks each run against the shipped result row.

1. Get access to GlotCrawl-60 and download one language (`DATA.md`). Example: the folder `hf/`.
2. Run:
   ```
   python reproduce.py replay --lang maz_Latn --hf-root hf
   python reproduce.py replay --lang maz_Latn --hf-root hf --crawler bfs --crawler address-code-rule
   ```

The command:
1. checks the SHA-256 of the downloaded files (`checksums/<split>/<language>.sha256`);
2. converts the download to `data/release/<language>/` (`scripts/convert_hf_download.py`);
3. replays each crawler with the study settings: scope seed, budget 10 % of the fetchable pages, 1 worker, closed graph (`scripts/replay.py`);
4. compares harvest and `digest` with the row in `results/runs/`. Equal digests mean the same crawl, page for page.

Crawlers: `bfs`, `oracle`, `page-language-rule`, `address-code-rule`, `zero-shot-fixed`, `zero-shot-learning`.
The zero-shot scorers need `models/zs_final.pkl` of the data set. Without `--crawler`, the command replays all of them.
We checked all six on `maz_Latn`.

Many languages: `scripts/run_many.py` runs the jobs in parallel under `scripts/watchdog.py` (memory and disk limits). `scripts/host_runner.sh` is the host wrapper of the study. Set `LRL_HOST_DATA`, `LRL_PY` and `LRL_ZS_MODEL_DIR` first.

`jev`, `decider` and `trained-per-language` do not replay from the data set directly. `scripts/replay.py --score-table <tsv>` replays a crawler from a table of per-link scores (columns `norm`, `score`, optional `src_norm`, `label`; `ScoreTableScorer` in `src/release_replay.py`). `DATA.md` tells how to make the table for the trained per-language scorer, and what a Jev replay needs. We did not check these replays against the study digests.

## build-test-bed
Gives: a new test bed from the live web (Section 4). It takes days and gives a different test bed, because the web changes.

```
python reproduce.py build-test-bed    # prints the steps
```

Scripts: `scripts/build_needs_live_web/` (README there). Order of the study:
1. Sample the sites and the seeds: `sample_sites.py --per-bin 8 --host-split data/host_split --out <D>/test_split --lang <L> ...` (seed 34). Output `<D>/test_split/sample.json`, `<D>/test_split/seeds/<L>.txt`.
2. Build each language, under `scripts/watchdog.py`:
   1. `build_store.py site --lang L --seeds <D>/test_split/seeds/L.txt --store-dir <D>/store --cap 2000 --cap-raise 10000`
   2. `build_store.py onehop L --store-dir <D>/store --per-host 25`
   3. `label_pages.py --lang L --store-dir <D>/store`, then make `<D>/store/L.sqlite` read-only
3. Replay from the stores: `scripts/replay.py ... --store-dir <D>/store` (the settings of the replay section, without `--release-dir`). Many jobs: `scripts/run_many.py run --store-dir <D>/store ...` (`--dry` lists the jobs).
4. Text-free export of your stores: `scripts/export_text_free.py export --lang L --store-dir <D>/store --seeds-dir <D>/test_split/seeds --out <D>/release [--runs-dir <runs>]`, then `scripts/export_text_free.py check --root <D>/release`.

Study facts: 40 stores, 2,640,481 pages, 33.2 GB, built 2026-11-03 to 2026-11-05 (`results/test_bed.md`). Main runs: 190 jobs, 0 failed. Jev on all 40 test languages: 40 runs, $14.56 in total (`results/costs_ledger.csv`).
