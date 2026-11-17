# Decision Models in Web Crawling: A Case Study on Low-Resource Languages

Code, configuration, seeds and results of the paper "Decision Models in Web Crawling: A Case Study on Low-Resource Languages" (Michael Dinzinger, University of Passau; under review). The data set of the paper is [GlotCrawl-60](https://huggingface.co/datasets/anonymousaccount/GlotCrawl-60) on Hugging Face (gated, research-only licence).

**Question.** A crawler starts from a few seed URLs of sites in a low-resource language and has a fixed request budget.
Do decision models (Jev, Perplexity Decider) choose the next link better than cheap scorers and rules?

**Main result (Table 1).** Harvest = number of unique pages in the target language that a crawler fetches within its budget.
The table gives the harvest relative to a breadth-first (BFS) crawler: the median over the test languages and its 95 % bootstrap CI.

| Crawler | Languages | Harvest / BFS | 95 % CI | Better than BFS | Cost for 40 languages |
|---|---:|---:|---|---:|---|
| Page-language rule | 40 | 1.00 | 0.99-1.17 | 19 | - |
| Address-code rule | 40 | 1.17 | 1.00-1.34 | 24 | - |
| Zero-shot scorer, fixed | 40 | 1.27 | 1.08-1.38 | 29 | 0.4 CPU h |
| Zero-shot scorer, learning | 40 | 1.33 | 1.18-1.54 | 32 | 0.9 CPU h |
| Jev (decision model, TypeSafe API) | 40 | 1.38 | 1.21-2.00 | 33 | $14.56 |
| Perplexity Decider (open weights) | 40 | 1.34 | 1.26-1.73 | 34 | 43 H200 GPU h |
| Trained per-language scorer | 10 | 1.11 | 0.89-1.76 | 8 | - |
| Label oracle | 40 | 1.97 | 1.60-2.49 | 34 | - |

## Experiments

One command gives each paper item. `python reproduce.py --list` shows the list. `python reproduce.py all` runs all experiments that need no download (about 2 minutes).
Each experiment writes to `reproduced/` and compares its files with the shipped files in `results/`.

| Paper item | Command | Output file | Needs | Time |
|---|---|---|---|---|
| Table 1 | `python reproduce.py main-table` | `reproduced/table1.md`, `reproduced/figures/table_main/` | nothing | 1 min |
| Section 5, p values (Holm over 14 tests) | `python reproduce.py significance-tests` | `reproduced/significance_tests.md` | nothing | 1 min |
| Figure 2 (harvest over the budget) | `python reproduce.py harvest-curves` | `reproduced/figures/harvest_over_budget.pdf` | `requirements-figures.txt` | 10 s |
| Table 1 (Cost), Section 5 | `python reproduce.py costs` | `reproduced/costs.md` | nothing | 1 s |
| Section 4 (development split) | `python reproduce.py dev-split-check` | `reproduced/dev_split_shared_hosts.tsv` | nothing | 5 s |
| Section 5 (trained per-language scorer) | `python reproduce.py trained-scorer-weakness` | printed tables (`results/trained_scorer_weakness.md`) | nothing | 1 s |
| Table 1 runs of one language | `python reproduce.py replay --lang maz_Latn --hf-root hf` | `reproduced/runs/` | download of GlotCrawl-60 (`DATA.md`) | 1-30 min per language |
| Section 4 (web snapshots) | `python reproduce.py build-test-bed` | printed steps | live web, GlotLID | days |

`docs/reproduce.md` has one section per experiment.

### Crawler names

Use the plain name on the command line. The result files and the data set use the code.

| Crawler | Command-line name | Code in the result files |
|---|---|---|
| BFS crawler (first in, first out) | `bfs` | `B` |
| Page-language rule | `page-language-rule` | `R1` |
| Address-code rule | `address-code-rule` | `R2` |
| Zero-shot scorer, fixed | `zero-shot-fixed` | `ZS` |
| Zero-shot scorer, learning | `zero-shot-learning` | `ZSL` |
| Jev | `jev` | `JEV` |
| Perplexity Decider | `decider` | `OPENDM` |
| Trained per-language scorer | `trained-per-language` | `PL` |
| Label oracle | `oracle` | `ORACLE` |

In the result files, `V` (or `V_final`) is the harvest.

## Install

Python 3.10.

```
python3 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/python -m pytest -q
venv/bin/python reproduce.py all
```

- Figures: also install `requirements-figures.txt`. A new test bed from the live web: also install `requirements-build.txt`.
- Some steps need the GlotLID v3 model (`model_v3.bin`, about 1.7 GB). We do not ship it. Get it from https://huggingface.co/cis-lmu/glotlid and set `LRL_GLOTLID_MODEL` to the file. The replay of the data set does not need it.
- ISO 639-3 codes come from `/usr/share/iso-codes/json/iso_639-3.json` (Debian/Ubuntu package `iso-codes`). The address-code rule and the zero-shot scorers need this file. Without it, they see fewer language codes, and the results are different.

## Folders

| Folder | Content |
|---|---|
| `reproduce.py` | one command per experiment (see above) |
| `src/` | crawler loop, replay, scorers (zero-shot, rules, Jev client, Perplexity Decider client and server, per-language fastText), reader of the converted data set |
| `scripts/` | the tools behind `reproduce.py`: `replay.py` (one replay), `run_many.py` (many replays in parallel), `harvest_statistics.py`, `significance_tests.py`, `paper_figures.py`, `convert_hf_download.py`, `dev_split_report.py`, `trained_scorer_weakness.py`, and helpers |
| `scripts/build_needs_live_web/` | scripts that built the test bed from the live web (not necessary for a replay) |
| `config/` | crawler settings, panel of 60 languages, blocklist, ISO 639 codes, Jev language lists |
| `data/` | sites and seeds of the test split (`data/test_split`, 40 languages) and of the development split (`data/dev_split`, 20 languages, built in three batches), host split, GlotLID confusion table |
| `results/` | run summaries of all crawlers (`results/runs/`: harvest and digest per run), statistics, curves, cost ledger of the paid runs (`costs_ledger.csv`) |
| `figures/` | paper figures (`harvest_over_budget`, `table_main/`) |
| `tests/` | unit and equality tests (`pytest -q`) |

The page table, link graph, page texts, link texts, robots.txt files, run outputs and model files are large.
They are in the gated Hugging Face data set [GlotCrawl-60](https://huggingface.co/datasets/anonymousaccount/GlotCrawl-60), not in this repository (`DATA.md`).
This repository has no page texts, no link texts, no raw HTML and no WARC files.

## Your own scorer

- A scorer that needs only URLs, page labels and the per-link numbers runs on the converted data set as is (`src/release_replay.py`).
- A scorer with fixed per-link scores can use `scripts/replay.py --score-table` (TSV: `norm`, `score`, optional `src_norm`).
- A scorer that reads anchor or page text can use the configs `link_texts` and `page_texts` of the data set. The replay code of this repository does not read them yet.

## Settings you must change

- `config/crawl.yaml`, `user_agent`: it holds the placeholder `contact: <your e-mail>` (also `UA` in `src/cc_pairs.py`). Put your own contact there before you fetch pages from the live web.
- Data root: `~/lrl-crawl-data` by default. Set `LRL_DATA` to change it.
- Paid Jev runs read the API key from the env var `TYPESAFE_AI_API_KEY` or from the file named in `LRL_ENV_FILE`.
- The usage notes of `scripts/collect_decider_harvest.py` and `scripts/collect_curves.py` name the cluster folder `/shared/<user>/` and a cluster login script that is not shipped. Use your own folder and login.

## Licence and citation

- Code and the files in this repository: MIT (`LICENSE`).
- The data set [GlotCrawl-60](https://huggingface.co/datasets/anonymousaccount/GlotCrawl-60) on Hugging Face: research-only data licence `LICENSE-data` v1.0 (on the data set page). You get access through the form on that page.
- Third-party parts: `NOTICE`. How to cite: `CITATION.cff`. Data sheet: `DATASHEET.md`.

Takedown: if a URL or a page in the data concerns you, write to Michael Dinzinger (michael.dinzinger@uni-passau.de) or open a discussion in the Community tab of the data set. We remove the data.
