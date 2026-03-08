# Future Health Trajectory

**Show yourself in 5 years — if nothing changes, or if you act now.**

Multimodal AI demo: photo + health metrics (EHR-style) → future-self images on two paths (Path A: no change; Path B: with interventions). Science-backed prognosis for chronic conditions (obesity/metabolic, diabetes, heart disease). For hackathon demo only; not a diagnostic tool.

## Quick start (1-day hackathon)

### 1. Backend (FastAPI)

```bash
cd /Users/nihaarshah/claudecowork
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

API: http://127.0.0.1:8000  
Docs: http://127.0.0.1:8000/docs

### 2. Frontend (Streamlit)

In another terminal (same venv):

```bash
streamlit run frontend/app.py
```

Open http://localhost:8501 — fill the form, upload a photo, then click **Generate trajectories**. For **AI-generated** future self images, set **`GEMINI_API_KEY`** (Google AI Studio / Nano Banana) or **`REPLICATE_API_TOKEN`**, upload a photo, and leave **"Use placeholder images only"** unchecked (generation takes ~30s–2 min).

**Trajectory explorer (RL demo):** In the app sidebar, select **View → Trajectory explorer**. Enter BMI, resting HR, HRV, age, sex, ethnicity (or paste WHOOP JSON under **Load from WHOOP**), then click **Optimize trajectory**. No photo or image API keys needed.

### 3. Optional: pre-generate placeholder images

```bash
python scripts/generate_placeholders.py
```

## Main features

### 1. Future self (Path A / Path B)

- **Input:** Photo + health form (age, sex, BMI, ethnicity, condition, years ahead).
- **Output:** Side-by-side images of “you in X years” on two paths, plus risk and short summaries.
  - **Path A** — No change: if you keep current habits.
  - **Path B** — With intervention: sustained lifestyle changes (e.g. weight, activity).
- **Under the hood:** Rule-based prognosis (Framingham-style risk, Look AHEAD/DPP-style trajectories). Optional AI image generation (Gemini or Replicate) for future-self visuals.

### 2. Trajectory explorer (RL optimization)

- **Input:** Current health state: BMI, resting HR, HRV (e.g. from WHOOP), age, sex, ethnicity. Optional: paste WHOOP recovery JSON to auto-fill HR and HRV.
- **Output:**
  - **Three scenarios** over 1 year (52 weeks):
    - **Status Quo** — Same habits (mid carbs, mid steps) → projected risk and metrics.
    - **Recommended path** — Optimized weekly plan (diet + steps) to lower 1-year heart-disease risk.
    - **Aggressive** — Max intervention every week (low carb + high steps).
  - **Risk reduction** — % drop in risk vs status quo for recommended and aggressive paths.
  - **Charts** — Risk, BMI, resting HR, HRV over 52 weeks for each scenario.
  - **Personalized plan** — Top interventions from the recommended path with frequency, %, and short descriptions.
  - **Next 1–2 weeks** — Concrete actions (carbs %, steps level) to start with.
- **Under the hood:** Small RL-style env: state (BMI, HR, HRV, demographics), actions (carb bucket × steps bucket), rule-based weekly transitions, reward = negative risk. Optimization by random shooting over action sequences; optional discount γ and per-step reward. Optional Gymnasium wrapper for PPO-ready use.

### 3. WHOOP integration

- **Parse WHOOP recovery JSON** — In Trajectory explorer, paste a single Recovery object or array; app extracts `resting_heart_rate` and `hrv_rmssd_milli` and fills Resting HR and HRV. Use **Load from WHOOP** → paste JSON → **Parse and apply**.

---

## Project layout

- `backend/` — FastAPI app, prognosis, image pipeline, **env** (RL state/action/transition), **gym_env** (Gymnasium wrapper), **whoop** (WHOOP adapter)
- `frontend/` — Streamlit UI
- `docs/` — Prognosis card, one-pager, FAQ for pitch
- `sample_assets/` — Placeholder Path A/B images for backup demo

## Environment

- `BACKEND_URL` — Frontend talks to this (default http://127.0.0.1:8000)
- `GEMINI_API_KEY` or `GOOGLE_API_KEY` — **Preferred.** Google Gemini 2.5 Flash Image (Nano Banana) for AI image generation. Get a key at [Google AI Studio](https://aistudio.google.com/).
- `REPLICATE_API_TOKEN` (or `REPLICATE_API_KEY`) — Fallback: Replicate InstantID. Get one at replicate.com.
- `GEMINI_IMAGE_MODEL` — Optional; defaults to `gemini-2.5-flash-image`.
- `USE_MOCK_IMAGES` — Set to `1` or `true` to always use placeholders.

## Pitch

See `docs/one_pager.md` and `docs/faq.md`. Demo flow: hook → problem → solution → live side-by-side Path A/B → impact.
