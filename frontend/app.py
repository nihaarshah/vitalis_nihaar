"""
Future Health Trajectory — Streamlit frontend.
Upload photo + health form → side-by-side Path A / Path B images + prognosis.
Trajectory explorer: current vs alternative 1-year trajectory (RL env).
"""
import base64
import io
import json
import os
import requests
import streamlit as st
import pandas as pd

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")


def render_trajectory_explorer():
    st.title("Trajectory explorer")
    st.caption(
        "See your projected path if you keep current habits vs an optimized plan. "
        "Uses BMI, resting HR, and HRV (e.g. from WHOOP). One step = one week; horizon = 1 year."
    )
    with st.expander("How this works", expanded=False):
        st.markdown("""
        We simulate **three paths** over 1 year (52 weeks), one step per week:

        - **Status Quo** — If you keep doing what you do now (mid carbs, mid steps), this is where your heart-disease risk and metrics are headed.
        - **Recommended path** — An optimizer searches thousands of possible weekly plans (diet + steps) and picks the sequence that **lowers your 1-year risk** the most. This is your personalized plan.
        - **Aggressive** — A fixed “max effort” plan (low carb + high steps every week) to show the best possible outcome if you stick to it.

        The system uses a simple **rule-based model** of how diet and activity affect BMI, resting HR, and HRV week by week (inspired by studies like Look AHEAD and DPP). No AI training required—easy to explain and audit.
        """)
    with st.sidebar:
        st.header("Current state (WHOOP / manual)")
        with st.expander("Load from WHOOP (CSV or JSON)"):
            whoop_csv = st.file_uploader(
                "Upload physiological_cycles.csv",
                type=["csv"],
                key="whoop_csv",
                help="WHOOP export. Resting HR and HRV are averaged over last 7 rows.",
            )
            if st.button("Parse CSV and apply", key="whoop_parse_csv"):
                if whoop_csv is not None:
                    try:
                        r = requests.post(
                            f"{BACKEND_URL}/whoop/parse-csv",
                            files={"file": (whoop_csv.name, whoop_csv.getvalue(), "text/csv")},
                            timeout=10,
                        )
                        r.raise_for_status()
                        out = r.json()
                        if "resting_hr" in out:
                            st.session_state["te_hr"] = out["resting_hr"]
                        if "hrv_ms" in out:
                            st.session_state["te_hrv"] = out["hrv_ms"]
                        st.success("Resting HR and HRV updated from WHOOP CSV.")
                    except requests.exceptions.RequestException as e:
                        st.error(f"Backend error: {e}")
                else:
                    st.warning("Upload a CSV file first.")
            st.caption("— or paste Recovery JSON below —")
            whoop_help = "Paste a single Recovery object or an array of Recovery objects from WHOOP API. Uses score.resting_heart_rate and score.hrv_rmssd_milli."
            whoop_json = st.text_area("WHOOP Recovery JSON", height=120, help=whoop_help, key="whoop_json")
            if st.button("Parse JSON and apply", key="whoop_parse"):
                if whoop_json.strip():
                    try:
                        data = json.loads(whoop_json)
                        r = requests.post(f"{BACKEND_URL}/whoop/parse", json=data, timeout=10)
                        r.raise_for_status()
                        out = r.json()
                        if "resting_hr" in out:
                            st.session_state["te_hr"] = out["resting_hr"]
                        if "hrv_ms" in out:
                            st.session_state["te_hrv"] = out["hrv_ms"]
                        st.success("Resting HR and HRV updated from WHOOP.")
                    except json.JSONDecodeError as e:
                        st.error(f"Invalid JSON: {e}")
                    except requests.exceptions.RequestException as e:
                        st.error(f"Backend error: {e}")
                else:
                    st.warning("Paste JSON first.")
        bmi = st.number_input("BMI", min_value=14.0, max_value=60.0, value=26.0, step=0.5, key="te_bmi")
        resting_hr = st.number_input("Resting HR (bpm)", min_value=40.0, max_value=120.0, value=float(st.session_state.get("te_hr", 65)), key="te_hr")
        hrv_ms = st.number_input("HRV (ms)", min_value=10.0, max_value=200.0, value=float(st.session_state.get("te_hrv", 45.0)), step=1.0, key="te_hrv")
        age = st.number_input("Age", min_value=18, max_value=100, value=40, key="te_age")
        sex = st.selectbox("Sex", options=["male", "female", "other"], key="te_sex")
        ethnicity = st.selectbox(
            "Ethnicity",
            options=["white", "black", "south_asian", "east_asian", "hispanic_latino", "other"],
            key="te_ethnicity",
        )
        horizon_weeks = st.slider("Horizon (weeks)", min_value=4, max_value=52, value=52, key="te_horizon")
        n_samples = st.number_input("Optimization samples", min_value=100, max_value=3000, value=1000, step=100, key="te_n")
        optimize_btn = st.button("Optimize trajectory", key="te_optimize")

    if not optimize_btn:
        st.info("Set your current state in the sidebar and click **Optimize trajectory**.")
        return

    payload = {
        "bmi": bmi,
        "resting_hr": float(resting_hr),
        "hrv_ms": hrv_ms,
        "age": age,
        "sex": sex,
        "ethnicity": ethnicity,
        "horizon_weeks": horizon_weeks,
        "n_samples": n_samples,
    }
    try:
        with st.spinner("Running trajectory optimization (random shooting)..."):
            r = requests.post(
                f"{BACKEND_URL}/trajectory/optimize",
                json=payload,
                timeout=120,
            )
            r.raise_for_status()
            out = r.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Backend error: {e}. Is the API running at {BACKEND_URL}?")
        return

    cur = out["current_trajectory"]
    alt = out["alternative_trajectory"]
    rec = out["recommended_actions"]
    risk_cur = out["risk_at_end_current"]
    risk_alt = out["risk_at_end_alternative"]
    agg = out.get("aggressive_trajectory") or []
    risk_agg = out.get("risk_at_end_aggressive")
    recommendations = out.get("recommendations") or []
    risk_reduction_moderate = out.get("risk_reduction_moderate_pct")
    risk_reduction_aggressive = out.get("risk_reduction_aggressive_pct")

    # Scenario labels (integration guide: Status Quo / Moderate / Aggressive)
    st.subheader("Three scenarios")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Status Quo", "No change", f"Risk at 1 year: {risk_cur:.1%}")
    with col2:
        label = "Recommended path"
        if risk_reduction_moderate is not None:
            st.metric(label, f"Risk ↓ {risk_reduction_moderate:.1f}%", f"Risk at 1 year: {risk_alt:.1%}")
        else:
            st.metric(label, "Optimized", f"Risk at 1 year: {risk_alt:.1%}")
    with col3:
        if risk_agg is not None:
            if risk_reduction_aggressive is not None:
                st.metric("Aggressive", f"Risk ↓ {risk_reduction_aggressive:.1f}%", f"Risk at 1 year: {risk_agg:.1%}")
            else:
                st.metric("Aggressive", "Max intervention", f"Risk at 1 year: {risk_agg:.1%}")

    if risk_reduction_moderate is not None and risk_reduction_moderate > 0:
        st.success(f"**Disease risk reduction (recommended path):** {risk_reduction_moderate:.1f}% lower than status quo by end of year.")

    st.caption("Recommended actions for next 1–2 weeks:")
    carb_labels = ["Low (<30%)", "Mid (30–50%)", "High (>50%)"]
    steps_labels = ["Low (<5k)", "Mid (5–10k)", "High (10k+)"]
    for i, a in enumerate(rec):
        st.write(f"**Week {i + 1}:** Carbs {carb_labels[a['carb']]}, Steps {steps_labels[a['steps']]}")

    if recommendations:
        st.subheader("Personalized intervention plan (from recommended path)")
        for rec_item in recommendations:
            desc = rec_item.get("description", "")
            pct = rec_item.get("percentage")
            freq = rec_item.get("frequency", 0)
            priority = rec_item.get("priority", "")
            key = rec_item.get("intervention", "")
            pct_str = f" — {pct:.1f}% of weeks" if pct is not None else f" — {freq} weeks"
            st.markdown(f"**{key.replace('_', ' ').replace('+', ' + ')}** {pct_str} ({priority} priority)")
            if desc:
                st.caption(desc)

    weeks = [p["week"] for p in cur]
    df = pd.DataFrame({
        "week": weeks,
        "current_risk": [p["risk"] for p in cur],
        "alternative_risk": [p["risk"] for p in alt],
        "current_bmi": [p["bmi"] for p in cur],
        "alternative_bmi": [p["bmi"] for p in alt],
        "current_hr": [p["resting_hr"] for p in cur],
        "alternative_hr": [p["resting_hr"] for p in alt],
        "current_hrv": [p["hrv_ms"] for p in cur],
        "alternative_hrv": [p["hrv_ms"] for p in alt],
    })
    if agg:
        df["aggressive_risk"] = [p["risk"] for p in agg]
        df["aggressive_bmi"] = [p["bmi"] for p in agg]

    st.write("**Trajectories over time**")
    risk_cols = ["current_risk", "alternative_risk"]
    bmi_cols = ["current_bmi", "alternative_bmi"]
    if agg:
        risk_cols.append("aggressive_risk")
        bmi_cols.append("aggressive_bmi")
    df_risk = df[["week"] + risk_cols].set_index("week").rename(columns={
        "current_risk": "Status Quo", "alternative_risk": "Recommended path", "aggressive_risk": "Aggressive"
    })
    df_bmi = df[["week"] + bmi_cols].set_index("week").rename(columns={
        "current_bmi": "Status Quo", "alternative_bmi": "Recommended path", "aggressive_bmi": "Aggressive"
    })
    c1, c2 = st.columns(2)
    with c1:
        st.line_chart(df_risk)
        st.caption("Heart disease risk")
    with c2:
        st.line_chart(df_bmi)
        st.caption("BMI")
    c3, c4 = st.columns(2)
    with c3:
        st.line_chart(df[["week", "current_hr", "alternative_hr"]].set_index("week").rename(
            columns={"current_hr": "Status Quo", "alternative_hr": "Recommended path"}
        ))
        st.caption("Resting HR (bpm)")
    with c4:
        st.line_chart(df[["week", "current_hrv", "alternative_hrv"]].set_index("week").rename(
            columns={"current_hrv": "Status Quo", "alternative_hrv": "Recommended path"}
        ))
        st.caption("HRV (ms)")


def main():
    st.set_page_config(page_title="Future Health Trajectory", layout="wide")
    mode = st.sidebar.radio("View", ["Future self", "Trajectory explorer"])
    if mode == "Trajectory explorer":
        render_trajectory_explorer()
        return

    st.title("Show yourself in 5 years — if nothing changes, or if you act now.")
    st.caption(
        "Multimodal demo: your photo + health metrics → your future appearance on two paths. "
        "For motivation only — discuss with your doctor."
    )

    with st.sidebar:
        st.header("Health inputs")
        age = st.number_input("Age", min_value=18, max_value=100, value=40)
        sex = st.selectbox("Sex", options=["male", "female", "other"])
        bmi = st.number_input("BMI", min_value=14.0, max_value=60.0, value=28.0, step=0.5)
        ethnicity = st.selectbox(
            "Ethnicity (for risk personalization)",
            options=["white", "black", "south_asian", "east_asian", "hispanic_latino", "other"],
        )
        condition = st.selectbox(
            "Condition focus",
            options=["obesity_metabolic", "diabetes", "heart_disease", "none"],
        )
        years_ahead = st.number_input("Years ahead", min_value=1, max_value=20, value=5)
        photo = st.file_uploader(
            "Upload a photo (required for AI-generated future self)",
            type=["png", "jpg", "jpeg"],
            help="Required for AI image generation. Leave unchecked below to use placeholders only.",
        )
        use_mock = st.checkbox(
            "Use placeholder images only (no AI generation)",
            value=not bool(
                os.getenv("GEMINI_API_KEY")
                or os.getenv("GOOGLE_API_KEY")
                or os.getenv("REPLICATE_API_TOKEN")
                or os.getenv("REPLICATE_API_KEY")
            ),
            help="Uncheck to use Google Gemini (Nano Banana) or Replicate. Requires an API key and a photo. Takes ~30s–2 min.",
        )
        submit = st.button("Generate trajectories")

    if submit:
        try:
            with st.spinner("Computing prognosis and generating future images (AI may take 1–2 min)..."):
                files = {}
                if photo is not None:
                    files["photo"] = (photo.name, photo.getvalue(), photo.type or "image/jpeg")
                data = {
                    "age": age,
                    "sex": sex,
                    "bmi": bmi,
                    "ethnicity": ethnicity,
                    "condition": condition,
                    "years_ahead": years_ahead,
                    "use_mock": "true" if use_mock else "false",
                }
                r = requests.post(
                    f"{BACKEND_URL}/trajectory",
                    data=data,
                    files=files or None,
                    timeout=180,
                )
                r.raise_for_status()
                out = r.json()
        except requests.exceptions.RequestException as e:
            st.error(f"Backend error: {e}. Is the API running at {BACKEND_URL}?")
            return

        prognosis = out["prognosis"]
        img_a_b64 = out.get("image_path_a_base64", "")
        img_b_b64 = out.get("image_path_b_base64", "")
        source_a = out.get("image_source_a", "placeholder")
        source_b = out.get("image_source_b", "placeholder")

        if not img_a_b64 or not img_b_b64:
            st.error("No images returned from the server. Check that the backend is running and try again.")
            return

        try:
            img_a_bytes = base64.b64decode(img_a_b64)
            img_b_bytes = base64.b64decode(img_b_b64)
        except Exception as e:
            st.error(f"Could not decode images: {e}")
            return

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Path A — No change")
            st.caption("If you continue your current trajectory.")
            st.image(img_a_bytes, use_container_width=True)
            if source_a == "placeholder":
                st.warning("Placeholder (no API key set or AI unavailable). Set GEMINI_API_KEY and upload a photo.")
            st.info(prognosis["summary_path_a"])
            st.metric("Projected risk (Path A)", f"{prognosis['risk_score_path_a']:.0%}")

        with col_b:
            st.subheader("Path B — With intervention")
            st.caption("If you make sustained lifestyle changes.")
            st.image(img_b_bytes, use_container_width=True)
            if source_b == "placeholder":
                st.warning("Placeholder (no API key set or AI unavailable). Set GEMINI_API_KEY and upload a photo.")
            st.success(prognosis["summary_path_b"])
            st.metric("Projected risk (Path B)", f"{prognosis['risk_score_path_b']:.0%}")

        with st.expander("Science & references"):
            st.write(prognosis["intervention_description"])
            for ref in prognosis["citations"]:
                st.write(f"• {ref}")

    else:
        st.info("Fill the form in the sidebar and click **Generate trajectories** to see Path A vs Path B.")


if __name__ == "__main__":
    main()
