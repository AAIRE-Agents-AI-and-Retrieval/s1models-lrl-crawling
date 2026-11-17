# GlotLID confusion-risk column for the panel60 labels

Design 9.3 asks for a GlotLID confusion-risk caveat column. This note records the rule, the sources and the result.

## Rule (D3 A)
- Tier P: a paper, the README or `languages-v3.md` names a conflated pair for the label.
- Tier M: GlotLID v3 table has no entry, or F1 < 0.97, or precision < 0.95, or recall < 0.95.
- Risk flag: "high" if tier P or tier M. Else "low".
- Tier J (agent judgement) is a note only. It does not change the flag.

## Sources
- GlotLID v3 per-label table: `https://raw.githubusercontent.com/cisnlp/GlotLID/main/languages-v3.md`. Downloaded 2026-11-06. sha256 `25d579570712a73c7176a02dc8651ddcf8b8aa09ae76306b6738ea50acd2dad8`. Size 280,479 bytes. The repo license is Apache 2.0. The file is committed as `languages-v3.md (study repository, not shipped)`.
- Tier P and tier J flags: `docs/panel_all_labels.tsv` (panel build). It has no tier-P flag for a panel60 label.
- Panel labels and roles: `config/panel60.tsv`.
- The file F1, precision and recall values equal the values in `docs/panel_all_labels.tsv` for all 60 labels (checked, 0 differences).
- The v3 table has no confusion matrix. The column `most_confused` is therefore empty. The tier-J note names a pair only as an unchecked guess.

## Build
    python scripts/glotlid_confusion.py     # writes data/glotlid_confusion.tsv (60 rows)

## Result
- Test labels (40): 0 high-risk, 40 low-risk. Dev labels (20): 0 high-risk, 20 low-risk.
- Set D26-B (30 labels): 0 high-risk.
- List of high-risk labels: none. The D3 A panel rule removed every tier-P and tier-M label before the panel was drawn. Panel swaps (a panel swap) used the same pool, so no later label is flagged. The lowest values in the panel are pfl_Latn F1 0.9747, new_Deva recall 0.9590 and ast_Latn precision 0.9586. All are above the limits.
- Tier-J notes (not part of the flag): 16 of 40 test labels, 5 of 20 dev labels. The set D26-B has 10 labels with a note: ady_Cyrl, ast_Latn, bew_Latn, cos_Latn, dsb_Latn, lld_Latn, ltg_Latn, mni_Mtei, pfl_Latn, war_Latn.
- The descriptive split high vs low risk has no high group. The analysis therefore also shows the split by tier-J note (descriptive only). In set D26-B: median ZS/B 1.419 and ZSL/B 1.482 for 10 labels with a note. Median ZS/B 1.323 and ZSL/B 1.451 for 20 labels without a note. No test. The Holm family is unchanged.

## Use in the main runs output
`python scripts/harvest_statistics.py <summaries> --confusion data/glotlid_confusion.tsv --out results/harvest_statistics` adds the column "GlotLID risk" to the per-label V table and one descriptive section. Without `--confusion`, the output is byte-identical to the earlier file. All existing numbers in `results/harvest_statistics.{md,json}` are unchanged.
