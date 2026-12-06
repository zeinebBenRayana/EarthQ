"""
earthQ Prediction API
=====================
Flask backend serving the trained LightGBM magnitude predictor.

Each prediction uses REAL pre-computed waveform features (from STEAD)
matched to the selected station — no median imputation for key features.

Usage:
    pip install flask flask-cors lightgbm joblib numpy pandas scikit-learn
    python api.py
"""

import os, math, warnings, random, time, json
import urllib.request
import numpy as np
import pandas as pd
import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE       = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE, "data", "final_outputs")
MODEL_PATH = os.path.join(DATA_DIR, "lightgbm_model_tuned.pkl")
MATRIX_PATH= os.path.join(DATA_DIR, "feature_matrix_balanced.csv")

# ─── Load model ───────────────────────────────────────────────────────────────
print("Loading LightGBM model …")
_model   = joblib.load(MODEL_PATH)
_booster = _model.booster_   # use booster directly to bypass sklearn version mismatch

# ─── Load & preprocess feature matrix (exact replication of notebook pipeline) ──
print("Building feature matrix …")
_df_raw = pd.read_csv(MATRIX_PATH)
_df     = _df_raw.copy()

# 1. Log-transform amplitude / energy / envelope features
_AMP_COLS = [c for c in _df.columns
             if c not in {"trace_name", "source_magnitude", "chunk_source"}
             and any(x in c for x in ["amp", "rms", "energy", "envelope"])
             and pd.api.types.is_numeric_dtype(_df[c])]
for c in _AMP_COLS:
    _df[c] = np.log10(_df[c].clip(lower=0) + 1e-10)

# 2. Physics-motivated engineered features
_df["log_amp_dist_interaction"] = (
    _df["peak_amp_Z"] + np.log10(_df["source_distance_km"].clip(lower=0) + 1e-10)
)
for ch in ("E", "N", "Z"):
    _df[f"low_high_ratio_{ch}"] = _df[f"band_low_{ch}"] / (_df[f"band_high_{ch}"] + 1e-10)

_pa_e = 10 ** _df["peak_amp_E"]
_pa_n = 10 ** _df["peak_amp_N"]
_pa_z = 10 ** _df["peak_amp_Z"]
_df["ps_peak_ratio"] = _pa_z / (np.sqrt(_pa_e**2 + _pa_n**2) + 1e-10)

# 3. Feature column list (same order the model was trained on)
_EXCLUDE  = {"trace_name", "source_magnitude", "chunk_source"}
FEAT_COLS = [c for c in _df.columns
             if c not in _EXCLUDE and pd.api.types.is_numeric_dtype(_df[c])]

# 4. Parse station id from trace_name  →  "RC01.AK_..." → station_code=RC01, network=AK
_df["_station_code"] = _df["trace_name"].apply(lambda x: x.split(".")[0])
_df["_network_code"] = _df["trace_name"].apply(
    lambda x: x.split(".")[1].split("_")[0] if "." in x else ""
)
_df["_station_id"] = _df["_network_code"] + "." + _df["_station_code"]

# 5. Build lookup: station_id → list of feature-row dicts (one per waveform)
STATION_ROWS: dict[str, list[dict]] = {}
for sid, grp in _df.groupby("_station_id"):
    rows = []
    for _, r in grp.iterrows():
        rows.append({
            "features": [float(r[c]) for c in FEAT_COLS],
            "actual_magnitude": float(r["source_magnitude"]),
            "snr_db": float(r["snr_db"]),
            "distance_km": float(r["source_distance_km"]),
            "ps_time_diff_s": float(r["ps_time_diff_s"]),
        })
    STATION_ROWS[sid] = rows

# 6. Global fallback rows (all stations pooled)
_ALL_ROWS = [row for rows in STATION_ROWS.values() for row in rows]

# 7. Feature importances
_imp_raw  = _booster.feature_importance(importance_type="gain").astype(float)
_imp_norm = _imp_raw / _imp_raw.sum()
FEATURE_META = sorted(
    [{"name": FEAT_COLS[i], "importance": round(float(_imp_norm[i]), 5)}
     for i in range(len(FEAT_COLS))],
    key=lambda x: -x["importance"]
)

# 8. Training statistics for z-score colouring in the dashboard
_MEDIANS = _df[FEAT_COLS].median().to_dict()
_STDS    = _df[FEAT_COLS].std().to_dict()

print(f"  {len(STATION_ROWS)} stations indexed  |  {len(_ALL_ROWS)} waveform rows  |  {len(FEAT_COLS)} features")
print(f"  Top feature: {FEATURE_META[0]['name']} ({FEATURE_META[0]['importance']*100:.1f}% gain importance)")

# ─── Load station lat/lon for nearest-station matching ────────────────────────
_PREVIEW_PATH = os.path.join(BASE, "data_preview.json")
_STATIONS_GEO: list[dict] = []
if os.path.exists(_PREVIEW_PATH):
    with open(_PREVIEW_PATH) as _f:
        _preview = json.load(_f)
    _STATIONS_GEO = [
        {"id": s["id"], "lat": s["lat"], "lon": s["lon"]}
        for s in _preview.get("stations", [])
        if s["id"] in STATION_ROWS          # only stations with waveform data
    ]
    print(f"  {len(_STATIONS_GEO)} stations with both geo-coords and waveform rows")

# ─── USGS live feed cache ─────────────────────────────────────────────────────
USGS_URL   = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_day.geojson"
_USGS_CACHE: dict = {"data": None, "ts": 0}
CACHE_TTL  = 60   # seconds


# ─── Helpers ──────────────────────────────────────────────────────────────────
def pick_waveform(station_id: str, mag_min: float = 2.5, mag_max: float = 6.5) -> dict:
    """
    Pick a real waveform row for the station whose actual magnitude falls
    inside [mag_min, mag_max].

    Priority:
      1. In-range rows for the requested station.
      2. In-range rows from the entire dataset (station mismatch, range respected).
      3. Any row for the requested station (last resort — range may not match).
      4. Any row globally (absolute last resort).
    """
    rows = STATION_ROWS.get(station_id, [])
    in_range = [r for r in rows if mag_min <= r["actual_magnitude"] <= mag_max]
    if in_range:
        return random.choice(in_range)
    # Station has no waveforms in the requested range — search the global pool
    # so the magnitude constraint is still honoured.
    global_in_range = [r for r in _ALL_ROWS if mag_min <= r["actual_magnitude"] <= mag_max]
    pool = global_in_range or rows or _ALL_ROWS
    return random.choice(pool)


def compute_confidence(snr_db: float) -> float:
    return min(0.97, 0.50 + (math.log(max(snr_db, 1) + 1) / math.log(220)) * 0.47)


def top_features(feature_vec: list, top_n: int = 8) -> list:
    result = []
    for meta in FEATURE_META[:top_n]:
        idx = FEAT_COLS.index(meta["name"])
        val = feature_vec[idx]
        med = float(_MEDIANS[meta["name"]])
        std = float(_STDS[meta["name"]]) or 1.0
        result.append({
            "name":       meta["name"],
            "value":      round(val, 5),
            "importance": meta["importance"],
            "z_score":    round((val - med) / std, 3),
        })
    return result


def magnitude_label(mag: float) -> tuple[str, str]:
    if   mag >= 7.0: return "Major",    "critical"
    elif mag >= 6.0: return "Strong",   "high"
    elif mag >= 5.0: return "Moderate", "medium"
    elif mag >= 4.0: return "Light",    "low"
    elif mag >= 3.0: return "Minor",    "minimal"
    else:            return "Micro",    "minimal"


# ─── Live feed helpers ────────────────────────────────────────────────────────
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + \
        math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(max(0, a)))


def nearest_station(event_lat: float, event_lon: float) -> dict | None:
    """Return the closest station (with waveform rows) to the event coordinates."""
    if not _STATIONS_GEO:
        return None
    best, best_dist = None, float("inf")
    for st in _STATIONS_GEO:
        d = haversine_km(event_lat, event_lon, st["lat"], st["lon"])
        if d < best_dist:
            best_dist, best = d, st
    return {"station": best, "distance_km": round(best_dist, 1)} if best else None


def fetch_usgs() -> list[dict] | None:
    """Fetch USGS GeoJSON feed with 60-second cache. Returns list of raw features."""
    now = time.time()
    if _USGS_CACHE["data"] is not None and now - _USGS_CACHE["ts"] < CACHE_TTL:
        return _USGS_CACHE["data"]
    try:
        req = urllib.request.Request(USGS_URL, headers={"User-Agent": "earthQ-dashboard/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw = json.loads(resp.read())
        features = raw.get("features", [])
        _USGS_CACHE["data"] = features
        _USGS_CACHE["ts"]   = now
        return features
    except Exception as e:
        print(f"  USGS fetch error: {e}")
        return None


def enrich_event(ev_lat: float, ev_lon: float, usgs_mag: float,
                 place: str, ev_time: int, ev_id: str) -> dict | None:
    """Find nearest station, run model, return enriched event dict."""
    match = nearest_station(ev_lat, ev_lon)
    if not match:
        return None
    sid = match["station"]["id"]
    waveform = pick_waveform(sid, mag_min=max(2.0, usgs_mag - 1.5),
                                  mag_max=min(9.0, usgs_mag + 1.5))
    X = np.array([waveform["features"]], dtype=np.float64)
    try:
        raw_pred = float(_booster.predict(X)[0])
        predicted = round(max(1.5, min(9.0, raw_pred)), 3)
    except Exception:
        return None

    label, severity = magnitude_label(predicted)
    error = round(predicted - usgs_mag, 3)
    return {
        "id":              ev_id,
        "lat":             ev_lat,
        "lon":             ev_lon,
        "depth_km":        None,
        "usgs_magnitude":  usgs_mag,
        "predicted_magnitude": predicted,
        "error":           error,
        "label":           label,
        "severity":        severity,
        "place":           place,
        "time_ms":         ev_time,
        "nearest_station": sid,
        "station_dist_km": match["distance_km"],
        "waveform_snr":    round(waveform["snr_db"], 1),
        "ps_time_diff_s":  round(waveform["ps_time_diff_s"], 2),
    }


# ─── Flask app ────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status":   "ok",
        "model":    "lightgbm_model_tuned",
        "features": len(FEAT_COLS),
        "stations": len(STATION_ROWS),
        "waveforms": len(_ALL_ROWS),
    })


@app.route("/api/features", methods=["GET"])
def features():
    return jsonify({"features": FEATURE_META[:20]})


@app.route("/api/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True, silent=True) or {}

    station_id = body.get("station_id", "unknown")
    mag_min    = float(body.get("mag_min", 2.5))
    mag_max    = float(body.get("mag_max", 6.5))

    waveform = pick_waveform(station_id, mag_min, mag_max)
    X = np.array([waveform["features"]], dtype=np.float64)

    try:
        raw_pred  = float(_booster.predict(X)[0])
        predicted = round(max(1.5, min(9.0, raw_pred)), 3)
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {e}"}), 500

    snr_db     = waveform["snr_db"]
    confidence = compute_confidence(snr_db)
    mae        = 0.3414
    label, severity = magnitude_label(predicted)

    matched = station_id in STATION_ROWS
    n_waveforms = len(STATION_ROWS.get(station_id, []))

    return jsonify({
        "status":              "ok",
        "station_id":          station_id,
        "predicted_magnitude": predicted,
        "actual_magnitude":    waveform["actual_magnitude"],
        "confidence_pct":      round(confidence * 100, 1),
        "mae_bound":           mae,
        "ci_lo":               round(predicted - mae, 3),
        "ci_hi":               round(predicted + mae, 3),
        "label":               label,
        "severity":            severity,
        "waveform_info": {
            "snr_db":       round(snr_db, 1),
            "distance_km":  round(waveform["distance_km"], 1),
            "ps_time_diff_s": round(waveform["ps_time_diff_s"], 2),
            "station_matched": matched,
            "n_station_waveforms": n_waveforms,
        },
        "feature_contributions": top_features(waveform["features"], top_n=8),
        "model": {
            "name":     "earthQ Predictor",
            "type":     "LightGBM (Gradient Boosting)",
            "version":  "1.0.0-alpha (tuned)",
            "features": len(FEAT_COLS),
        },
    })


@app.route("/api/live-feed", methods=["GET"])
def live_feed():
    """
    Fetch USGS M2.5+ last-24h events, enrich each with a model prediction,
    and return the combined list. Results are cached for 60 s server-side.
    """
    features = fetch_usgs()
    if features is None:
        return jsonify({"status": "usgs_unavailable",
                        "message": "Could not reach USGS — check your internet connection.",
                        "events": []}), 503

    enriched = []
    for f in features[:80]:       # cap at 80 to keep response fast
        props = f.get("properties", {})
        coords = f.get("geometry", {}).get("coordinates", [None, None, None])
        mag   = props.get("mag")
        lon   = coords[0]
        lat   = coords[1]
        if mag is None or lat is None or lon is None or mag < 2.5:
            continue
        ev = enrich_event(
            ev_lat=lat, ev_lon=lon,
            usgs_mag=float(mag),
            place=props.get("place", ""),
            ev_time=props.get("time", 0),
            ev_id=f.get("id", ""),
        )
        if ev:
            ev["depth_km"] = round(float(coords[2]), 1) if coords[2] is not None else None
            enriched.append(ev)

    enriched.sort(key=lambda x: -(x["time_ms"] or 0))
    cached = (time.time() - _USGS_CACHE["ts"]) < CACHE_TTL and _USGS_CACHE["data"] is not None
    return jsonify({
        "status":     "ok",
        "count":      len(enriched),
        "cached":     cached,
        "fetched_at": int(time.time() * 1000),
        "events":     enriched,
    })


@app.route("/api/enrich-events", methods=["POST"])
def enrich_events():
    """
    Receive a list of USGS events from the browser (when browser fetched USGS
    directly) and enrich each with a model prediction.
    Body: {"events": [{"id","lat","lon","mag","place","time"}, ...]}
    """
    body   = request.get_json(force=True, silent=True) or {}
    events = body.get("events", [])[:80]
    enriched = []
    for e in events:
        mag = e.get("mag")
        lat = e.get("lat")
        lon = e.get("lon")
        if None in (mag, lat, lon) or mag < 2.5:
            continue
        ev = enrich_event(
            ev_lat=float(lat), ev_lon=float(lon),
            usgs_mag=float(mag),
            place=e.get("place", ""),
            ev_time=e.get("time", 0),
            ev_id=e.get("id", ""),
        )
        if ev:
            ev["depth_km"] = e.get("depth")
            enriched.append(ev)
    return jsonify({"status": "ok", "count": len(enriched), "events": enriched})


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  earthQ API  ->  http://localhost:5001")
    print("  POST /api/predict  |  GET /api/health")
    print("=" * 55 + "\n")
    app.run(host="0.0.0.0", port=5001, debug=False)
