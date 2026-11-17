# Data: GlotCrawl-60 on Hugging Face

The data of the study is the Hugging Face data set GlotCrawl-60:
https://huggingface.co/datasets/anonymousaccount/GlotCrawl-60

This repository does not hold the data set. It holds only seeds, site samples and run summaries (`README.md`).

## Access

- The whole data set is behind a gate.
- To get access, log in to Hugging Face, fill in the form on the data set page and accept the licence `LICENSE-data` v1.0.
- The licence is for non-commercial research only. Do not redistribute the page texts or the link texts.
- Access is granted when you submit the form.
- To download, use a Hugging Face token of the account that has access (log in with `hf auth login`).

## Layout

The data set has 60 languages in two splits:

- `dev`: 20 languages. Use them to develop and tune a crawler.
- `test`: 40 languages. Use them only for the final evaluation. The paper reports results on these.

Each Parquet file holds one config of one language: `<config>/<split>/<label>.parquet`, for example `pages/test/maz_Latn.parquet`.
Each file has the column `label`.

| Config | One row per | Content |
|---|---|---|
| `pages` | stored URL | row id `rid`, URL, normalized URL, status, redirect target, content type, sizes, GlotLID label and confidence of the page text, text SHA-1, filter flags (`pf_blocklist`, `pf_ccbot`), number of links |
| `links` | `<a href>` of an analyzed page | `rid` of the source page, position `pos` in document order, raw `href`, GlotLID numbers of the anchor and context text (`a_*`, `c_*`, `anchor_chars`, `anchor_words`, `hl_is_L`) |
| `link_texts` | row of `links` | anchor text, 100 characters of text left and right of the link, link attributes (join on `label`, `rid`, `pos`) |
| `page_texts` | stored page with status < 400 | main text (`trafilatura.extract`), text SHA-1, `sha1_match` |
| `robots` | site | the robots.txt file as the crawl stored it |
| `onehop` | URL | URLs one link away from the seed sites |
| `seeds` | seed URL | seed URLs in file order (`pos`) |
| `label_info` | language | site information, export and build information (JSON) |
| `run_summaries` | study run (arm, language) | budget, fetches, harvest (`V_final`), curve, `digest` of the fetch sequence, full summary (JSON) |
| `fetches` | fetch of a study run | URL, status, GlotLID label, `verified`, the score that ordered the frontier |
| `scores_jev` | Jev cache entry | cache key of `src/jev_scorer.py` (`key`), probability `p`, model |
| `scores_pl` | link (`rid`, `pos`) | score of the per-language fastText scorer (10 test languages) |

Other folders:

- `models/`: `zs_final.pkl` (zero-shot scorer of the arms ZS and ZSL), `zs_final_train.npz` (its training matrix, numbers only), `pl/pl_<label>_F2.bin` (per-language fastText scorers of the arm PL, 10 test languages), `manifest.json` (size and SHA-256 of each model file).
  `zs_final.pkl` is a Python pickle. Load it only if you trust the source.
- `runs/<split>/<label>/<run>/replay_requests.jsonl.gz`: the request log of each study run.
- `checksums/`: SHA-256 of every file (`common.sha256`, and one file per split and language).
- `code/`: the converter `convert_hf_download.py`. It is the same file as `scripts/convert_hf_download.py` of this repository.
- `LICENSE-data`: the data licence.

The data set has no raw HTML and no WARC files.

## Download one language

Download only the files of one language. Example for `maz_Latn` of the test split (Python, package `huggingface_hub`):

```python
from huggingface_hub import snapshot_download
snapshot_download("anonymousaccount/GlotCrawl-60", repo_type="dataset", local_dir="hf",
                  allow_patterns=["*/test/maz_Latn.parquet", "models/*", "checksums/test/maz_Latn.sha256"])
```

You can also load one config with the `datasets` package:

```python
from datasets import load_dataset
pages = load_dataset("anonymousaccount/GlotCrawl-60", "pages", data_files="pages/test/maz_Latn.parquet")
```

## Check the download

Compare the SHA-256 of each file with `checksums/<split>/<label>.sha256`.
The paths in this file are relative to the root of the data set. Run in the download folder:
`sha256sum --ignore-missing -c checksums/test/maz_Latn.sha256`.

## Convert and replay

One command checks, converts and replays one language: `python reproduce.py replay --lang maz_Latn --hf-root hf` (`docs/reproduce.md`, section replay).
The steps below do the same by hand. `scripts/replay.py` takes the crawler codes of the table in `README.md` (`--arm B` = bfs).

The replay code reads one folder per language. `meta.json` gives the layout version (an older internal name).
`scripts/convert_hf_download.py` writes this folder from the configs `pages`, `links`, `robots`, `onehop`, `seeds` and `label_info`.
It needs only `pyarrow`.

```
python scripts/convert_hf_download.py --hf-root hf --split test --lang maz_Latn --out data/release
python scripts/replay.py --lang maz_Latn --arm B --arm ORACLE --arm R1 --arm R2 \
    --release-dir data/release --runs-dir runs \
    --share 0.1 --workers 1 --tag r1 --closed-graph --scope seed --mode CN
```

The folder `data/release/` is ignored by git.
The converter writes `data/release/<label>/` with `pages.parquet`, `links.parquet`, `robots.parquet`, `onehop.parquet`, `seeds.txt`, `site_info.json` and `meta.json`.
Each run writes `runs/<arm dir>/<label>/summary.json`.
Its `digest` must equal the `digest` of the same arm and language in `run_summaries` and in `results/runs/main_runs.tsv` or `results/runs/rules.tsv`.

## Which crawlers replay from the data set

| Crawler (code) | Replays | Needs | Digest check |
|---|---|---|---|
| bfs (`B`) | yes | - | equal (checked on maz_Latn) |
| oracle (`ORACLE`) | yes | - | equal (checked on maz_Latn) |
| page-language-rule, address-code-rule (`R1`, `R2`) | yes | the ISO 639-3 code file (`README.md`) | equal (checked on maz_Latn) |
| zero-shot-fixed, zero-shot-learning (`ZS`, `ZSL`) | yes | `models/zs_final.pkl`: `--arm ZS --arm ZSL --zs-model-dir hf/models --zs-model-name zs_final` | equal (checked on maz_Latn) |
| trained-per-language (`PL`) | only with a score table | a TSV for `--score-table` that you make from `scores_pl`, `links` and `pages` (see below) | not checked |
| jev (`JEV`) | not directly | see below | not checked |
| decider (`OPENDM`) | no | a GPU, the model weights and `src/decider_server.py`; the Decider cache is not in the data set | - |

Trained per-language scorer. `scores_pl` gives the score of each link (`rid`, `pos`) for its 10 languages.
`--score-table` reads a TSV with the columns `norm` (normalized target URL), `score`, and the optional columns `src_norm` (normalized source URL) and `label` (see `ScoreTableScorer` in `src/release_replay.py`).
To make it, join `scores_pl` with `links` on (`rid`, `pos`) and with `pages` on `rid`.
Resolve `href` against the page URL and normalize it with `normalize_url` of `src/urlnorm.py` (`norm`). Use `pages.norm` as `src_norm`.
If one source page has two or more links to the same target, put the maximum score in the table (the frontier keeps the maximum, `Frontier.add`).
The data set does not ship this table, and we did not check that this replay gives the study digest.
The models `models/pl/pl_<label>_F2.bin` and the config `link_texts` let you score the links again.

Jev. `scores_jev` holds the probabilities of the study runs, keyed by the cache key of `src/jev_scorer.py`.
The key is a hash of the question state, and the state includes the anchor text and the context text of the link.
The text-free replay does not build this state. It does not read `link_texts`.
Thus a Jev replay needs new code that builds the state from `link_texts` and `page_texts`, or a score table as for PL.
A new Jev run with the API is a paid run.
The per-fetch scores of the study runs are in `fetches.score`.

## Check of a converted folder

`python scripts/export_text_free.py check --root data/release` scans the converted folders: no forbidden column, no long free-text string, no HTML tag.
