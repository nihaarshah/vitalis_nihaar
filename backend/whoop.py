"""
WHOOP API adapter: map WHOOP responses to HealthState fields.
Use with Trajectory explorer: fetch recovery (and optionally cycle) data from WHOOP,
then call whoop_recovery_to_state_fields() or whoop_parse_csv() for the env state.
BMI, age, sex, ethnicity still come from user profile or manual input.
"""
import csv
import io
from typing import Any


# CSV column names from WHOOP physiological_cycles export
CSV_RESTING_HR = "Resting heart rate (bpm)"
CSV_HRV_MS = "Heart rate variability (ms)"


def whoop_parse_csv(csv_content: str | bytes, max_rows: int = 7) -> dict[str, float]:
    """
    Parse WHOOP physiological_cycles.csv (header row with comma-separated columns).
    Extracts Resting heart rate (bpm) and Heart rate variability (ms), returns
    average over the last max_rows rows (default 7). Returns dict with resting_hr, hrv_ms.
    """
    if isinstance(csv_content, bytes):
        csv_content = csv_content.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(csv_content))
    rows = list(reader)
    if not rows:
        return {}
    samples = rows[-max_rows:]
    resting_hrs: list[float] = []
    hrv_ms_list: list[float] = []
    for row in samples:
        rh = row.get(CSV_RESTING_HR, "").strip()
        if rh and rh.replace(".", "").replace("-", "").isdigit():
            resting_hrs.append(float(rh))
        hrv = row.get(CSV_HRV_MS, "").strip()
        if hrv and hrv.replace(".", "").replace("-", "").isdigit():
            hrv_ms_list.append(float(hrv))
    out: dict[str, float] = {}
    if resting_hrs:
        out["resting_hr"] = sum(resting_hrs) / len(resting_hrs)
    if hrv_ms_list:
        out["hrv_ms"] = sum(hrv_ms_list) / len(hrv_ms_list)
    return out


def whoop_recovery_to_state_fields(recovery: dict[str, Any]) -> dict[str, float]:
    """
    Map a single WHOOP Recovery response to resting_hr and hrv_ms.
    WHOOP Recovery JSON: score.resting_heart_rate (bpm), score.hrv_rmssd_milli (ms).
    Returns dict with keys: resting_hr, hrv_ms.
    """
    score = recovery.get("score") or {}
    resting_hr = score.get("resting_heart_rate")
    hrv_milli = score.get("hrv_rmssd_milli")
    out: dict[str, float] = {}
    if resting_hr is not None:
        out["resting_hr"] = float(resting_hr)
    if hrv_milli is not None:
        out["hrv_ms"] = float(hrv_milli)
    return out


def whoop_recoveries_to_rolling_avg(
    recoveries: list[dict[str, Any]], max_days: int = 7
) -> dict[str, float]:
    """
    Aggregate multiple WHOOP Recovery records (e.g. last 7 days) into
    7-day rolling averages for resting_hr and hrv_ms.
    Use this to build the current state for trajectory optimization.
    """
    if not recoveries:
        return {}
    samples = recoveries[:max_days]
    resting_hrs: list[float] = []
    hrv_ms_list: list[float] = []
    for r in samples:
        fields = whoop_recovery_to_state_fields(r)
        if "resting_hr" in fields:
            resting_hrs.append(fields["resting_hr"])
        if "hrv_ms" in fields:
            hrv_ms_list.append(fields["hrv_ms"])
    out: dict[str, float] = {}
    if resting_hrs:
        out["resting_hr"] = sum(resting_hrs) / len(resting_hrs)
    if hrv_ms_list:
        out["hrv_ms"] = sum(hrv_ms_list) / len(hrv_ms_list)
    return out
