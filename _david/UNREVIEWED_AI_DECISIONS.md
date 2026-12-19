# UNREVIEWED AI HYPOTHESES ONLY — DO NOT TREAT AS SETTLED TRUTH

> [!CAUTION]
> **EPISTEMIC BOUNDARY:** Every entry below is an **unreviewed AI-drafted hypothesis** that **David has NOT manually read and signed off yet**.
> - **NEVER** cite entries below as settled facts, supervisor-approved decisions, or ground truth.
> - Always verify numbers directly against live code (`_david/code/`), raw run outputs (`_david/output/`), or primary papers (`bakalarska_prace/papers/full_text_md/`).
> - Confirmed project ground facts live in [`BASE_FACTS.md`](BASE_FACTS.md); retired methods and archived notes live in [`archive/HISTORICAL_NOTES.md`](archive/HISTORICAL_NOTES.md).

> [!IMPORTANT]
> **WEEKLY REVIEW REMINDER FOR FUTURE AGENTS**
> - `last_human_review`: `2026-12-18`
> - `review_cadence_days`: `7`
> - **Rule:** At the start of any session where today's date is **7 or more days past `last_human_review`** and unreviewed items remain below, **briefly remind David once** to review `_david/UNREVIEWED_AI_DECISIONS.md` (promote verified items to `_david/BASE_FACTS.md`, move retired ones to `_david/archive/HISTORICAL_NOTES.md`, and update `last_human_review`).

---

## Pending Unreviewed AI Notes (Awaiting David's Manual Review)

### [UNREVIEWED — 2026-12-05] Single-Query EGCG ROCS Boundary on `Cuřínová 2026` Analogs
- **AI summary (verify against raw TSVs before citing):** Against the 4-conformer EGCG `fdef` ROCS scorer, compact nanomolar `Cuřínová 2026` THQX leads (`MW 246–270`) scored `TanimotoCombo = 0.757–0.786` (`ColorT` diluted by EGCG's `8` phenolic `-OH`s), whereas bulkier `7c` (`MW 404`) scored `0.919`. Hypothesis to review: single-reference EGCG ROCS targets a full-envelope 3-ring scaffold-hopping regime rather than local truncated-core SAR cliffs.

### [REMINDER — 2026-12-19] Deferred Wave-2 Study: `TverskyCombo` + `2D Dissimilarity`
- **Action after Wave-1 pure-`ETKDGv3` runs complete:** Remind David to review Wave-1 reward/diversity outcomes (`C:S = 1.2:0.8 / 1.4:0.6` and decoupled Fit-Color `C(0.3, 0.7) / C(0.2, 0.8)`) and launch Wave 2 combining `C:S × Fit-Color`, mild Shape+Color Fit, and `murcko_ecfp4` 2D dissimilarity (`dissim_fp=murcko_ecfp4`) with the winning `TverskyCombo` weights.
