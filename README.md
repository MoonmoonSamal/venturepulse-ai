# 🚀 VenturePulse AI — India Startup Intelligence

**VenturePulse AI** is an end-to-end Business Analytics, Predictive Machine Learning, and Recommendation System for evaluating Indian startup fundraising asks, market saturation, and investor fit.

## 📊 Data Architecture
- **3 Verified Indian VC Funding Trackers (2015–2026):** Sudalraj (Kaggle / Trak.in), Fliarbi (Hugging Face), and Pratham (GitHub) consolidated into **9,050 deduplicated funded deals** (**4,189** clean disclosed VC equity rounds from `$10K–$100M` across 9 macro industry clusters and 7 city hubs).
- **Government of India DPIIT Registry (Dataful):** **250,034** Startup India records filtered to officially approved registrations as the market denominator to measure true sector-and-city VC density without survivorship bias.

## 🧠 Models & Methodology
- **Market Saturation & Intelligence:** Unique funded startups divided by approved DPIIT registrations per `(City × Industry)` niche, plus total funding raised (`$`).
- **Unsupervised Clustering (`K-Means`, `K = 4`):** Segments **63** `(City × Industry)` niches into *Tier-1 Powerhouse Hubs*, *High-Activity / Competitive*, *Moderate / Steady*, and *Emerging / Untapped* (`Silhouette = 0.331`, `Davies-Bouldin = 0.973`).
- **Quantile Regression (`GradientBoostingRegressor` P10 / P25 / P50 / P75 / P90):** Trained with group-aware `GroupShuffleSplit` on normalized `startup_key`, `GroupKFold` CV (`lr=0.05, max_depth=4, min_samples_leaf=20, n_estimators=180, subsample=0.85`), and exponential recency weighting (`exp(-0.12 × (2026 − year))`). Predicts raise bands, Post-Money Valuation (15–25% dilution), and stage-calibrated **Market Clearance Odds**.
  - *Out-of-Sample Scorecard:* **Log R² = 0.698** vs Linear baseline **0.685**; **Log MAE = 0.728** vs **0.735**; **Train/Test MdAPE = 52.0% / 54.3%** (`+2.3%` gap).
  - *Validation Calibration (P25–P75):* **22.4% / 49.4% / 28.2%** (ideal: 25/50/25).
  - *2024–2026 Temporal Holdout (`n = 1,594`):* **52.5%** Median Error, **49.5%** P25–P75 Interval Coverage.
  - *Statistical Significance:* Kruskal-Wallis Stage Effect (`p < 0.0001`) and Levene's Stage Variance Test (`p = 1.30e-07`).
- **Peer & Investor Recommender (`KNN`):** **77.2%** exact-match coverage (`≥3` same City × Industry × Stage peers, `0.182` median log-ticket distance) with smooth All-India stage fallback and active investor ranking.

## 🛠️ Tech Stack
`Python` • `Streamlit` • `Plotly` • `Scikit-Learn` • `Pandas` • `SciPy`

## 📁 Repository Structure
```text
├── app.py                        # Streamlit entry point
├── dashboard.py                  # 4-tab UI, inference engine & GenAI pitch advisor
├── requirements.txt              # Python dependencies
├── notebooks/
│   └── VenturePulse.ipynb        # End-to-end preprocessing, EDA, modeling & export
└── artifacts/
    ├── df_all.parquet
    ├── sat_niche.parquet
    ├── scorecard.csv
    └── venturepulse_models.joblib
```

## ▶️ Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://venturepulse-ai.streamlit.app/)

**Live Public Dashboard:** [https://venturepulse-ai-intel.streamlit.app/](https://venturepulse-ai-intel.streamlit.app/)
