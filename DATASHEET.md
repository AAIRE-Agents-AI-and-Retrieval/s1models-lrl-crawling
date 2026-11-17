# Data sheet: GlotCrawl-60

Format after Gebru et al., "Datasheets for Datasets".
Data set: https://huggingface.co/datasets/anonymousaccount/GlotCrawl-60 (gated). Layout and use: `DATA.md`.

## Motivation
- Purpose: a fixed, repeatable test bed to compare link scorers of focused crawlers for low-resource languages. All crawlers replay on the same stored copy, with the same seeds, scope and budget.
- Paper: "Decision Models in Web Crawling: A Case Study on Low-Resource Languages" (under review).
- Creators: Michael Dinzinger (University of Passau). Contact: michael.dinzinger@uni-passau.de.

## Composition
- 60 languages (labels `<iso639-3>_<script>`, `config/panel60.tsv`) in two splits:
  - `test`: 40 languages, 449 sampled sites, 1,020 seed URLs, 2,640,481 stored pages (`results/test_bed.md`).
  - `dev`: 20 languages, 229 sampled sites, 538 seed URLs, 1,202,423 stored pages (`results/dev_split.md`).
- Per language:
  - a page table: URL, normalized URL, status, redirect target, content type, GlotLID label and confidence, text length, SHA-1 of the extracted text, filter flags;
  - the main text of each page with status < 400 (`page_texts`);
  - a link table: source page, raw `href`, document order, numbers per link;
  - the link texts: anchor text, 100 characters of context left and right, link attributes (`link_texts`);
  - the robots.txt files of the sites, one-hop candidate URLs, the seeds;
  - the outputs of the study runs (run summaries, fetches, request logs) and the cached scores of the Jev scorer and of the per-language scorer.
- The numbers per link are GlotLID scores of the anchor and of the context, relative to the language L (`a_*`, `c_*`), the anchor length in characters and words, and a hreflang flag.
- Models: the zero-shot scorer (`zs_final.pkl`) with its training matrix (numbers only), and 10 per-language fastText scorers. A fastText model holds words and character n-grams of link texts.
- Not included: raw HTML, HTTP headers, WARC files, the GlotLID model, GlotCC text, the cache of the Perplexity Decider.
- Personal data: page texts, link texts and URLs can contain names, e-mail addresses or other personal data of the public web pages. We did not remove them. The licence forbids the identification of persons. Takedown: see below.

## Collection
- Sites: a seeded sample (seed 34) of the hosts of GlotCC (derived from Common Crawl) per language, with a fixed host split (`data/host_split/`, `data/test_split/sample.json`; dev: `data/dev_split/batch1`, `data/dev_split/batch2`, `data/dev_split/batch3`). No search engine and no GlotWeb index were used.
- Crawl: live crawl. The test split was fetched from 2026-11-03 to 2026-11-05 (UTC). The dev split was fetched in 2026 with the same code and settings (`results/dev_split.md`).
- User agent `LRLCrawlResearch/0.1` with a contact address. The crawler obeyed robots.txt for this agent (cache 24 hours), waited at least 1 s between two requests to one host, and skipped the domains of the GlotWeb blocklist.
- Per site: up to 2,000 pages (raised to 10,000 for sites with pages left, `data/test_split/plan.tsv`), plus one hop to other hosts (25 pages per host).
- Labels: GlotLID v3 on the text that trafilatura extracts. A page is "verified in L" if the label is L and the confidence is at or above the threshold in `config/crawl.yaml`.

## Preprocessing
- The export reads the stores read-only and writes one Parquet file per config and language. It removes the raw body and the headers. It keeps the extracted main text and the link texts in separate configs (`page_texts`, `link_texts`).
- `page_texts.sha1_match` tells if the text SHA-1 equals `pages.text_sha1`.
- `checksums/` gives the SHA-256 of every file.

## Uses
- Intended: non-commercial research on focused crawling and on language identification of web pages; replay of link scorers; comparison with the study runs by digest and harvest.
- The text-free replay code of this repository uses only URLs, page labels and the numbers per link. Scorers that read anchor or page text can use `link_texts` and `page_texts`.
- Not intended: commercial use, identification of persons, redistribution of the page texts or link texts (licence `LICENSE-data` v1.0).
- The web changes. A new fetch gives other pages.

## Limits and bias
- Language labels come from one model (GlotLID). Its errors are in the labels (`data/glotlid_confusion.tsv`).
- All languages with training data for the per-language scorer are in Latin script.
- The data set is a snapshot of 2026. It is a closed copy: links out of the stored pages are dropped in the replay.
- Pages of sites that block CCBot in robots.txt are flagged (`pf_ccbot`), not removed. Count: 81,072 of 2,640,481 test pages (all 40 test languages have some), and 12,496 of 1,202,423 dev pages (15 of the 20 dev languages).

## Distribution and maintenance
- Host: Hugging Face, https://huggingface.co/datasets/anonymousaccount/GlotCrawl-60. Access: a form and the research-only licence `LICENSE-data` v1.0.
- The code and the files of this repository are under MIT (`LICENSE`). The MIT licence does not cover the data set.
- Takedown: write to michael.dinzinger@uni-passau.de or open a discussion in the Community tab of the data set. We remove the rows of the named URLs in the next version.
