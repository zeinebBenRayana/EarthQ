# EarthQ — AI-Powered Earthquake Magnitude Estimation

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-FF6F00)
![LightGBM](https://img.shields.io/badge/LightGBM-228B22)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask)
![Three.js](https://img.shields.io/badge/Three.js-000000?logo=three.js)
![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-blue)

EarthQ is an interactive machine learning platform for earthquake magnitude estimation and seismic data exploration using the [Stanford Earthquake Dataset (STEAD)](https://github.com/smousavi05/STEAD).

The project combines seismic waveform feature engineering, gradient-boosted regression models, explainable AI, a Flask REST API and an interactive 3D visualization dashboard.

## Key Features

- Seismic waveform analysis and feature engineering.
- 77 features extracted from seismic data.
- Comparative evaluation of LightGBM, CatBoost and XGBoost.
- Hyperparameter optimization using RandomizedSearchCV.
- Model explainability using SHAP.
- Interactive 3D globe with seismic station visualization.
- Real-time earthquake event monitoring through USGS.
- Station-based magnitude estimation through a Flask REST API.
- Interactive discovery mode for exploring seismology concepts.

## Application Preview

### Interactive Dashboard

![EarthQ Dashboard](docs/screenshots/dashboard.png)

### Magnitude Estimation

![EarthQ Prediction](docs/screenshots/prediction.png)

### Discovery Mode

![EarthQ Discovery](docs/screenshots/discovery.png)

## System Architecture

```mermaid
flowchart TD
    A[STEAD Seismic Dataset] --> B[Data Preprocessing]
    B --> C[Waveform Feature Extraction]
    C --> D[Dataset Balancing]
    D --> E[Model Training]
    E --> F[XGBoost]
    E --> G[CatBoost]
    E --> H[LightGBM]
    F --> I[Model Evaluation]
    G --> I
    H --> I
    I --> J[LightGBM Optimization]
    J --> K[Trained Model]
    K --> L[Flask REST API]
    L --> M[Interactive 3D Dashboard]
    N[USGS Earthquake Feed] --> M
    J --> O[SHAP Explainability]
```

## Project Scope

EarthQ is an academic machine learning project designed to estimate earthquake magnitude from previously extracted seismic waveform features. It is not a system for forecasting future earthquakes or providing emergency alerts.

## What is in this folder

```
earthQ/
├── README.md                  ← you are here
├── requirements.txt           ← packages for the API + dashboard
├── requirements-notebook.txt  ← extra packages to re-run the notebook
├── api.py                     ← Flask backend (loads the model, serves predictions)
├── dashboard.html             ← frontend – open it in a browser
├── data_preview.json          ← station list/metadata used by the API and embedded in the dashboard
├── notebooks/
│   └── STEAD_Magnitude_Prediction_Final.ipynb   ← full pipeline: EDA → features → models → SHAP → tuning
├── scripts/
│   └── inject_json.py         ← re-embeds data_preview.json into dashboard.html (run from this folder: python scripts/inject_json.py)
├── docs/
│   ├── project_documentation.md   ← write-up of the method and results
│   └── START_API.md               ← earlier API notes
└── data/
    ├── README.md              ← how to get the raw STEAD files (not included)
    └── final_outputs/         ← trained models, balanced feature matrix, metrics, 24 figures
```

## Quick start: run the API and dashboard

You need Python 3.10 or newer. Run these commands from this folder (the one that contains `api.py`).

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python api.py
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 api.py
```

When the server is ready it prints `earthQ API -> http://localhost:5001`.
Leave that terminal open, then double-click `dashboard.html` to open it in your browser.
The header should change from "Backend: checking…" to "Backend: Live".

Quick check that the API is up:
```bash
curl http://localhost:5001/api/health
```

### API endpoints

| Endpoint | Method | What it does |
|---|---|---|
| `/api/health` | GET | Server status, number of features / stations / stored waveforms |
| `/api/features` | GET | Top 20 features by gain importance |
| `/api/predict` | POST | Predicts a magnitude for a station. JSON body: `station_id` (e.g. `"AK.RC01"`), optional `mag_min`, `mag_max` |
| `/api/live-feed` | GET | Pulls the last 24 h of M2.5+ events from USGS and adds a model prediction to each (**needs internet**) |
| `/api/enrich-events` | POST | Same enrichment for a list of events you send |

`/api/predict` does not run the model on raw waveforms. It picks a stored row of features that were
extracted offline from real STEAD waveforms for that station, then runs the model on that row.

## Re-running the notebook

1. `pip install -r requirements-notebook.txt`
2. Download the raw STEAD files and put them in `data/` (see `data/README.md`). Without them you can
   still read the notebook and its saved outputs, but you cannot run it from the top.
3. Start Jupyter from this folder or from `notebooks/` and open
   `notebooks/STEAD_Magnitude_Prediction_Final.ipynb`. The notebook finds `data/` by itself.

Everything the notebook produces is written to `data/final_outputs/`. The feature extraction step is slow,
so the notebook reuses `feature_matrix_balanced.csv` when it already exists.

## Data and results in short

- 70,556 earthquakes after filtering to magnitude 2.5–6.5; balanced down to **456 samples (152 per class: Small / Medium / Large)** because only 152 Large events exist across the two chunks.
- Stratified 70 / 15 / 15 split (319 training samples), 77 model features (waveform statistics, band energies, SNR, distance, P–S time gap and a few physics-motivated combinations).
- Test-set comparison (`data/final_outputs/model_comparison.csv`):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **LightGBM** | **0.328** | 0.435 | 0.877 |
| CatBoost | 0.338 | 0.428 | 0.881 |
| XGBoost | 0.341 | 0.437 | 0.875 |

LightGBM had the lowest MAE, so it was tuned with `RandomizedSearchCV` and saved as
`data/final_outputs/lightgbm_model_tuned.pkl`, which is the model `api.py` loads.

The dataset is small, so treat these numbers as a class project result, not a production benchmark.

## Troubleshooting

- **`FileNotFoundError` for a `.pkl` or `.csv` when starting `api.py`**: run it from inside this folder and make sure `data/final_outputs/` was unzipped completely.
- **Dashboard stays on "Backend: checking…"**: the API is not running or port 5001 is busy. Start `python api.py` and reload the page.
- **LightGBM / scikit-learn compatibility warnings**: check the installed dependency versions if model loading fails. The backend has been successfully launched locally using Python 3.13.7.