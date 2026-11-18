# Current limitations and audit notes

1. Structural benchmark audit flagged 63 exact duplicate-question groups, 50 exact duplicate-scenario groups, and 1,918 similar pairs at threshold 0.82. Categories may overlap.
2. Structural validity does not establish content validity or expert review.
3. The 600-item filtered rescoring is a sensitivity analysis on existing predictions, not a fresh inference run.
4. M1's near-ceiling score warrants overlap and difficulty review; it is not proof of contamination.
5. M3 is top-k-restricted KL, not full-vocabulary KL. Probability mass outside top-64 is excluded from the KD term.
6. M3 target-generation runtime is unavailable, so end-to-end computational cost is unknown.
7. M2 and M3 training-loss magnitudes are not directly comparable because their objectives differ.
8. Missing run metadata must be marked unavailable, not guessed.
