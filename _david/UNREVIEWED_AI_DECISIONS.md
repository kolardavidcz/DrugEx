> [!CAUTION] AI-UNREVIEWED NOTES — NOT YET VERIFIED BY HUMAN.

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

### [REMINDER — 2026-12-19] Deferred Study: `TverskyCombo` + `2D Dissimilarity`
- **Action after Training Budget (`n_samples`) & Conformer (`K`, `C`) studies complete:** Remind David to evaluate `2D Dissimilarity` (`dissim_fp=murcko_ecfp4`) and ROCS `C:S` / decoupled Fit-Color `TverskyCombo` variants (`C:S = 1.2:0.8 / 1.4:0.6`, `C(0.3, 0.7) / C(0.2, 0.8)`), then combine the winning settings.
