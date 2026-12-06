# EarthQ — AI-Powered Earthquake Magnitude Estimation

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-FF6F00)
![LightGBM](https://img.shields.io/badge/LightGBM-228B22)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask)
![Three.js](https://img.shields.io/badge/Three.js-000000?logo=three.js)
![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-blue)

## Project Overview

EarthQ is a machine learning platform designed for earthquake magnitude estimation and interactive seismic data exploration.

The platform combines seismic waveform analysis, advanced feature engineering, gradient-boosted regression models, explainable AI and an interactive 3D visualization dashboard.

Built using the Stanford Earthquake Dataset (STEAD), EarthQ integrates a trained LightGBM regression model with a Flask REST API and real-time seismic event monitoring through the United States Geological Survey (USGS).

## Key Features

- Seismic waveform preprocessing and feature extraction.
- 77 model features derived from seismic signal characteristics.
- Comparative evaluation of LightGBM, CatBoost and XGBoost.
- Hyperparameter optimization using RandomizedSearchCV.
- Model interpretability through SHAP analysis.
- Interactive 3D globe and seismic station visualization.
- Real-time earthquake event monitoring through USGS.
- Station-based earthquake magnitude estimation.
- Interactive discovery mode for seismic and geological exploration.
- REST API integration for model inference.

## Application Preview

### Interactive Seismic Dashboard

![EarthQ Dashboard](docs/screenshots/dashboard.png)

### Earthquake Magnitude Estimation

![EarthQ Prediction](docs/screenshots/prediction.png)

### Discovery Mode

![EarthQ Discovery](docs/screenshots/discovery.png)

## System Architecture

```mermaid
flowchart TD
    A[STEAD Seismic Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Dataset Balancing]
    D --> E[Model Training]
    E --> F[XGBoost]
    E --> G[CatBoost]
    E --> H[LightGBM]
    F --> I[Model Evaluation]
    G --> I
    H --> I
    I --> J[Hyperparameter Optimization]
    J --> K[Optimized LightGBM Model]
    K --> L[Flask REST API]
    L --> M[Interactive 3D Dashboard]
    N[USGS Earthquake Feed] --> L
    K --> O[SHAP Explainability]
```

## Dataset and Feature Engineering

EarthQ uses the [Stanford Earthquake Dataset (STEAD)](https://github.com/smousavi05/STEAD), a seismic dataset containing earthquake waveform recordings and associated metadata.

### Data Preparation

- 70,556 earthquake records after magnitude filtering.
- Magnitude range: 2.5–6.5.
- Balanced dataset of 456 samples across three magnitude categories.
- 152 samples per magnitude category.
- Stratified training, validation and testing split of 70%, 15% and 15%.

### Feature Engineering

The feature engineering pipeline generates 77 model features representing different characteristics of seismic waveforms:

- Statistical waveform properties.
- Frequency-band energy measurements.
- Signal-to-noise ratio (SNR).
- Seismic distance measurements.
- P-wave and S-wave arrival time differences.
- Physics-informed feature combinations.

## Machine Learning Methodology

The magnitude estimation task is formulated as a supervised regression problem.

Three gradient-boosting algorithms were evaluated:

- LightGBM
- CatBoost
- XGBoost

Model selection was based on Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) and the coefficient of determination (R²).

LightGBM was selected based on its lowest MAE and subsequently optimized using RandomizedSearchCV.

The trained model is integrated into the Flask backend for inference using pre-extracted seismic waveform features.

## Model Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| **LightGBM** | **0.328** | 0.435 | 0.877 |
| CatBoost | 0.338 | **0.428** | **0.881** |
| XGBoost | 0.341 | 0.437 | 0.875 |

LightGBM achieved the lowest mean absolute error of 0.328 magnitude units during comparative model evaluation.

These results were obtained using the balanced STEAD subset. Evaluation across larger and more diverse seismic datasets represents an opportunity for further validation and improved generalization.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to analyze feature contributions and improve the interpretability of model predictions.

The explainability component provides insights into the relationship between seismic waveform characteristics and estimated earthquake magnitudes.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Machine Learning | LightGBM, XGBoost, CatBoost, Scikit-learn |
| Data Processing | NumPy, Pandas |
| Explainable AI | SHAP |
| Backend | Flask, Flask-CORS |
| Frontend | HTML, CSS, JavaScript, Three.js |
| Model Serialization | Joblib |
| Experimentation | Jupyter Notebook |
| External Data | STEAD, USGS |

## Repository Structure

```text
EarthQ/
├── api.py
├── dashboard.html
├── data_preview.json
├── requirements.txt
├── requirements-notebook.txt
├── README.md
├── data/
│   ├── README.md
│   └── final_outputs/
├── notebooks/
│   └── STEAD_Magnitude_Prediction_Final.ipynb
├── scripts/
│   └── inject_json.py
└── docs/
    ├── project_documentation.md
    ├── START_API.md
    └── screenshots/
        ├── dashboard.png
        ├── prediction.png
        └── discovery.png
```

## Installation and Usage

### Clone the Repository

```bash
git clone https://github.com/zeinebBenRayana/EarthQ.git
cd EarthQ
```

### Create a Virtual Environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Launch the Backend

```bash
python api.py
```

The Flask API is available at:

http://localhost:5001

### Launch the Dashboard

Open `dashboard.html` in a web browser while the Flask API is running.

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | GET | API status and model information |
| `/api/features` | GET | Feature importance analysis |
| `/api/predict` | POST | Station-based magnitude estimation |
| `/api/live-feed` | GET | Recent USGS earthquake events with model enrichment |
| `/api/enrich-events` | POST | Model enrichment of submitted seismic events |

The prediction endpoint performs inference using stored features extracted from STEAD seismic waveforms.

## Reproducing the Machine Learning Pipeline

The complete machine learning workflow is available in:

`notebooks/STEAD_Magnitude_Prediction_Final.ipynb`

The notebook includes exploratory data analysis, preprocessing, feature engineering, dataset balancing, model training, comparative evaluation, hyperparameter optimization and SHAP analysis.

Notebook dependencies:

```bash
pip install -r requirements-notebook.txt
```

Raw STEAD waveform files are available separately through the original dataset repository. Dataset preparation details are provided in `data/README.md`.

## Project Scope

EarthQ focuses on earthquake magnitude estimation from previously extracted seismic waveform features and interactive seismic event exploration.

The platform does not forecast future earthquakes or operate as an earthquake early-warning system.

## Future Improvements

- Expansion of the training dataset.
- Direct seismic waveform processing and inference.
- Enhanced prediction uncertainty estimation.
- Evaluation across additional seismic regions.
- Containerized deployment using Docker.
- Cloud-based application deployment.

## Author

**Zeineb Ben Rayana**

Software Engineering Student — MedTech, South Mediterranean University

[LinkedIn](https://www.linkedin.com/in/zeineb-ben-rayana-5b6780390/) | [GitHub](https://github.com/zeinebBenRayana)
