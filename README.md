# Psychology Knowledge Distillation

Private research repository for comparing direct supervised fine-tuning (M2) and offline top-k soft-target knowledge distillation (M3) for psychology-domain and social-cognitive reasoning.

**Status:** active research / pre-submission. Do not describe this repository or manuscript as submission-ready until the author confirmations in `docs/author_confirmations.md` are resolved.

## Models

| ID | Description |
|---|---|
| M0 | Base Qwen3-1.7B |
| M1 | Qwen3-8B psychology-domain teacher, QLoRA SFT |
| M2 | Qwen3-1.7B direct SFT student |
| M3 | Qwen3-1.7B offline top-64 token-level soft-target KD student |

## Verified research notes

- Initial corpus: 4,174 chunks; retained corpus: 4,170.
- Frozen split: 3,076 train, 585 validation, 509 test.
- Splitting is source-book-level.
- M3 uses teacher-selected top-64 vocabulary tokens at each prediction position, temperature 2.0, restricted-support KL, and equal CE/KD weighting.
- Teacher and student distributions are renormalized over the same selected support; mass outside top-64 is excluded from the KD term.
- Benchmark: 700 items across seven dimensions. Structural audit flagged repeated questions/scenarios and similar pairs.

See `docs/limitations.md` and `docs/author_confirmations.md`.

## Repository layout

`configs/` configurations · `src/` code · `data/` approved data assets/manifests · `artifacts/` reproducibility metadata · `experiments/` run records · `results/` curated outputs · `reports/` analysis · `paper/` manuscript · `docs/` decisions and limitations.

## Data policy

Do not commit source PDFs, model weights, adapters, secrets, large target arrays, or data without redistribution rights. Use manifests and checksums for externally stored artifacts. Review benchmark licensing before publishing it, even in a private repository.

See `docs/github_setup.md` for setup and push commands.
