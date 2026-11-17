# Scripts that need the live web

These scripts built the test bed in 2026-11 (`docs/reproduce.md`, section build-test-bed; `python reproduce.py build-test-bed`). You do not need them to replay.

- `sample_sites.py`: sample sites and seeds per language from the GlotCC hosts. It needs a local copy of GlotCC.
- `build_store.py`: crawl the sampled sites into a store (`site`) and fetch one hop to other hosts (`onehop`).
- `label_pages.py`: run trafilatura and GlotLID on the stored pages.
- `build_controller.py`: start the jobs on the hosts of the study. It is specific to our machines (host names, paths); adapt it.

Requirements: `requirements.txt` and `requirements-build.txt`, the GlotLID model (`LRL_GLOTLID_MODEL`), and internet access.

Before a live crawl: put your own contact in `user_agent` of `config/crawl.yaml`. Obey robots.txt and wait at least 1 s between two requests to one host. A new crawl gives a different test bed: the web changes.

Run them from the repository root, for example `python scripts/build_needs_live_web/build_store.py site --lang L ...`.
