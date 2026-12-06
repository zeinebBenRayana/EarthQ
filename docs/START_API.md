# How to run the earthQ backend

## 1 · Install dependencies (once)

Open a terminal in this folder and run:

```bash
pip install flask flask-cors lightgbm joblib numpy pandas scikit-learn
```

## 2 · Start the API server

```bash
python api.py
```

You should see:
```
=======================================================
  earthQ API  →  http://localhost:5001
  POST /api/predict  |  GET /api/health
=======================================================
```

## 3 · Open the dashboard

Open `dashboard.html` in your browser (double-click it, or use a local server).

The header will change from **"Backend: checking…"** → **"Backend: Live"** once the API is detected.

---

## What the API does

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | GET | Returns `{"status": "ok"}` — used by the dashboard to detect the server |
| `/api/predict` | POST | Runs the real LightGBM model and returns a magnitude prediction |
| `/api/features` | GET | Returns the top 20 features by gain importance |

### Example request

```bash
curl -X POST http://localhost:5001/api/predict \
  -H "Content-Type: application/json" \
  -d '{"station_id":"AK.RC01","snr_db":47.8,"source_distance_km":117,"ps_time_diff_s":13.8}'
```

### Example response

```json
{
  "status": "ok",
  "station_id": "AK.RC01",
  "predicted_magnitude": 3.871,
  "confidence_pct": 83.9,
  "mae_bound": 0.3414,
  "ci_lo": 3.529,
  "ci_hi": 4.212,
  "label": "Minor",
  "severity": "minimal",
  "feature_contributions": [
    {"name": "p50_Z",  "value": ..., "importance": 0.3816, "z_score": 0.12},
    {"name": "snr_db", "value": 47.8, "importance": 0.0343, "z_score": 1.04},
    ...
  ],
  "model": {
    "name": "earthQ Predictor",
    "type": "LightGBM (Gradient Boosting)",
    "version": "1.0.0-alpha (tuned)",
    "features": 77
  }
}
```

---

## If the API is offline

The dashboard falls back to a client-side estimation using the 40 embedded test-set predictions. The feature panel will say **"· estimated"** instead of **"· model"**.

---

## Model details

- **Algorithm:** LightGBM (hyperparameter-tuned with RandomizedSearchCV)
- **Training data:** STEAD chunks 2 + 3, class-balanced (152 samples/bin)
- **Features:** 77 total — 69 waveform features (time-domain, frequency-domain) + 3 metadata (SNR, distance, P-S gap) + 5 physics-derived (log_amp_dist_interaction, low_high_ratio_E/N/Z, ps_peak_ratio)
- **Test MAE:** 0.34 magnitude units
- **Test R²:** 0.88
