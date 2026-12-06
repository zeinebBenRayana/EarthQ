# EarthQ — Earthquake Magnitude Prediction: Project Documentation

**Goal:** Predict earthquake magnitude from seismic waveform data using the STEAD dataset and classical ML.

---

## 1. Dataset

- **Source:** STEAD (STanford EArthquake Dataset) — chunks 2 & 3 (HDF5 + CSV metadata)
- **Filter:** Magnitude range 2.5–6.5, ~18,254 samples
- **Class distribution (heavily skewed):**
  - Small (2.5–4.0): ~87%
  - Medium (4.0–5.5): ~12%
  - Large (5.5–6.5): ~1%

---

## 2. Exploratory Data Analysis (EDA)

Key analyses performed:

- Magnitude distribution histogram and bin counts
- Magnitude vs. source distance scatter plot
- Metadata correlation matrix (SNR, distance, P–S time difference vs. magnitude)
- Magnitude by distance quartile (box plots)
- Sample waveform visualization across E/N/Z channels
- Power Spectral Density (PSD) comparison across magnitude bins

**Key findings:**

- **SNR is the strongest metadata predictor of magnitude** — larger earthquakes produce significantly higher signal-to-noise ratios, making `snr_db` the most informative single feature.
- **Source distance is inversely related to recorded amplitude** but correlates with magnitude through the interaction term `log_amp_dist_interaction`, which partially corrects for geometric spreading.
- **P–S wave arrival time gap (`ps_time_diff_s`)** grows with distance and encodes indirect magnitude information, since larger events tend to be detected from farther stations.
- **Waveforms show clear amplitude and duration differences across bins** — large earthquakes (5.5–6.5) exhibit longer coda, higher peak amplitudes, and richer low-frequency content visible in PSD plots.
- **PSD analysis** revealed that larger events concentrate more energy in the 1–5 Hz band, while smaller events spread energy more flatly, motivating the band energy features (low/mid/high).
- **Severe class imbalance** (~87% small events) risks biasing models toward the dominant class; addressed through stratified splitting rather than resampling.

---

## 3. Feature Extraction

Raw waveforms are 3-component time series (East, North, Vertical) sampled at 100 Hz. Rather than feeding raw waveforms into a model, domain-informed features were engineered to summarize the seismic signal's amplitude, energy, shape, and spectral content. This approach is both computationally efficient (CPU-only constraint) and interpretable.

**~23 features per channel (E, N, Z) → ~79 total features** including metadata.

| Category | Features | Seismic Rationale |
|---|---|---|
| **Amplitude & Energy** | RMS, variance, std, peak amplitude, max envelope, percentiles (p25/p50/p75/p90) | Larger earthquakes release more energy; amplitude statistics directly encode ground motion strength |
| **Waveform Shape** | Skewness, kurtosis, zero-crossing rate (ZCR), duration | Kurtosis captures impulsive onsets; ZCR distinguishes oscillatory signals; duration grows with earthquake size and distance |
| **Spectral Content** | Dominant frequency, frequency centroid, spectral bandwidth, spectral flatness, spectral entropy | Larger events shift energy toward lower frequencies; flatness and entropy measure how spread or tonal the spectrum is |
| **Band Energy** | Energy in low (0–2 Hz), mid (2–8 Hz), high (8–20 Hz) bands; low-high ratio | PSD analysis showed magnitude-dependent energy distribution across frequency bands |
| **Metadata** | `source_distance_km`, `snr_db`, `ps_time_diff_s` | Direct physical correlates: distance affects amplitude, SNR reflects event strength, P–S gap encodes distance |
| **Interaction** | `log_amp_dist_interaction` | Combines peak amplitude and distance to partially correct for geometric attenuation — a physics-motivated engineered feature |

**Feature naming convention:** all waveform features are suffixed with the channel (`_E`, `_N`, `_Z`). The vertical (Z) channel consistently dominates importance rankings because it captures P-wave energy most directly.

**Extraction process:** for each earthquake record, the 3-component waveform array is loaded from HDF5, then each channel is processed independently through a feature function that computes all 23 statistics. The FFT is computed once per channel and reused for all frequency-domain features to avoid redundant computation. Final features are assembled into a flat row and appended to the feature matrix.

---

## 4. Data Splitting

Stratified split (by magnitude bin) to preserve class ratios:

| Split | Ratio |
|---|---|
| Train | 70% |
| Validation | 15% |
| Test | 15% |

Bin edges used: `[2.499, 4.0, 5.5, 6.501]` (safe edges to avoid NaN boundary issues).

---

## 5. Model Training & Comparison

Three gradient boosting models were trained and compared under the same feature set:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **LightGBM** | **0.328** | 0.435 | 0.877 |
| CatBoost | 0.338 | 0.428 | 0.881 |
| XGBoost | 0.341 | 0.437 | 0.875 |

All models included early stopping on a held-out validation set. XGBoost was the initial baseline; LightGBM and CatBoost were added for comparison.

**Why gradient boosting?**
Gradient boosting decision trees (GBDT) are the natural fit here for several reasons. The feature matrix is tabular (~79 hand-crafted features), which is exactly where GBDTs consistently outperform neural networks. They handle mixed-scale and correlated features gracefully without normalization, require no GPU, train fast on a few thousand samples, and produce built-in feature importance scores that align well with SHAP values. Pretrained time series models (e.g., WaveNet, Chronos, transformers) were briefly considered but ruled out — they require raw waveform inputs, are heavy to fine-tune on CPU, and would have offered no interpretability advantage.

**Why these three models specifically?**

- **XGBoost** — the de facto standard GBDT baseline. Level-wise tree growth, strong regularization controls (`reg_alpha`, `reg_lambda`, `max_depth`), well-tested on regression tasks. Used first to establish a performance floor and diagnose overfitting.
- **LightGBM** — leaf-wise tree growth makes it faster and often more accurate on skewed data. Its histogram-based algorithm handles the dominant small-earthquake class efficiently, and it's less prone to overfitting with the right `num_leaves` / `min_child_samples` settings.
- **CatBoost** — symmetric trees and ordered boosting give it strong out-of-the-box performance with less hyperparameter tuning. It also handles feature interactions implicitly, which matters for correlated spectral features across E/N/Z channels.

All three operate on the same feature set and use identical train/val/test splits, ensuring a fair comparison.

---

## 6. Model Selection

**LightGBM** was selected as the final model based on lowest test MAE (0.328). It was subsequently tuned with `RandomizedSearchCV` and saved as `lightgbm_model_tuned.pkl`.

**Overfitting observation (initial XGBoost):**

| Split | MAE | R² |
|---|---|---|
| Train | 0.133 | 0.978 |
| Val | 0.376 | 0.811 |
| Test | 0.341 | 0.875 |

Addressed through stronger regularization (`max_depth=4`, `min_child_weight=10`, `reg_alpha=0.5`, `reg_lambda=2.0`).

---

## 7. Explainability & Error Analysis

- **SHAP beeswarm & bar plots** — global feature importance ranking
- **Per-bin MAE comparison** — error broken down by Small / Medium / Large
- **Best vs. worst predictions** — identified failure patterns

**Top features by importance:**

1. `snr_db` (signal-to-noise ratio) — most predictive
2. `dominant_freq_Z` — Z-channel dominant frequency
3. `source_distance_km`
4. `p50_Z` — median amplitude on Z
5. `ps_time_diff_s` — P–S wave arrival time gap

---

## 8. Outputs

| File | Description |
|---|---|
| `lightgbm_model_tuned.pkl` | Final tuned model |
| `feature_matrix_balanced.csv` | Full feature matrix |
| `test_predictions.csv` | Predictions on test set |
| `feature_importances_best_model.csv` | Per-feature importance scores |
| `model_comparison.csv` | MAE/RMSE/R² across all 3 models |
| `metrics_summary.csv` | Train/Val/Test metrics |
| `*.png` (01–17) | All EDA, training, and SHAP visualizations |
| `api.py` + `dashboard.html` | Prediction API and interactive dashboard |

---

## 9. Key Challenges & Lessons

- **Class imbalance** toward small earthquakes degrades medium/large prediction accuracy.
- **Bin edge handling:** values exactly on stratification boundaries caused NaN — fixed with `BINS_SAFE = [2.499, 4.0, 5.5, 6.501]`.
- **Silent data loss bug:** a missing assignment (`feat_df =`) caused extracted features to be discarded without error.
- **Data expansion:** chunk3 added; an earlier corrupted zip was encountered during download.

---

*Environment: Jupyter Notebook · Python · XGBoost / LightGBM / CatBoost · SHAP · scikit-learn · Windows / CPU-only*