# Future Health Trajectory — One-pager

**Tagline:** Show yourself in 5 years — if nothing changes, or if you act now.

## Problem

Chronic disease (obesity, diabetes, heart disease) is predictable but feels abstract. People underinvest in prevention because the consequences feel far away. We have more data than ever (EHR, wearables, photos) but rarely use it to make the future *visible*.

## Solution

A **multimodal AI** that turns passive health data into personalized **future-self images**:

- **Path A:** You in 5 years if you continue your current trajectory.
- **Path B:** You in 5 years if you make specific, evidence-based lifestyle interventions.

Inputs: one photo, basic health metrics (age, BMI, sex, ethnicity, condition focus), and optional wearables. Outputs: two side-by-side images plus a short, science-backed prognosis summary.

## Why it wins (multimodal + impact)

- **Multimodal in, multimodal out:** Vision (photo) + tabular (EHR-style) + optional time series (wearables) → generative images. Clear end-to-end story for judges.
- **Science-backed:** Prognosis layer cites Framingham, Look AHEAD, and ethnicity-adjusted cohorts (e.g. MASALA). Not a black box.
- **Dual trajectory:** We show both “no change” and “with intervention” so the product is constructive, not fear-only.
- **Chronic-condition focus:** Obesity, diabetes, heart disease — huge burden and clear criteria for “visual delta.”
- **Emotional pull:** “Your face in 5 years” is memorable and shareable.

## Team (4)

ML/Multimodal | Data/Science | Full-stack/Demo | Pitch/Narrative

## Tech (MVP)

- **Backend:** FastAPI; prognosis module (rule-based, citable); image pipeline (mock/placeholder; optional Replicate SDXL + InstantID).
- **Frontend:** Streamlit — upload photo + form, side-by-side Path A/B, prognosis card.
- **Data:** Synthetic/mock health fields; optional CSV for wearables later.

## Next steps

- Video (3–5 s future-self morph).
- More conditions and EHR integration (HL7/FHIR).
- Clinician-in-the-loop and ethics review.

---

*This is a motivational visualization. Not a diagnostic tool. Discuss with your doctor.*
