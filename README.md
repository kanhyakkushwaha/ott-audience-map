# 🎬 OTT Audience Map

> Unsupervised machine learning project that clusters student OTT viewers by platform preference, genre taste, binge frequency, and screen time — built for the **SNU Film Fest ML Mini Project**.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Pipeline](#project-pipeline)
- [Key Results](#key-results)
- [Visualizations](#visualizations)
- [Project Structure](#project-structure)
- [Setup & Usage](#setup--usage)
- [Output Files](#output-files)
- [Tech Stack](#tech-stack)
- [Limitations & Future Work](#limitations--future-work)

---

## Overview

This project collects OTT consumption data from students via a Google Form, preprocesses and encodes it, and applies **KMeans clustering** to discover distinct audience segments. The best number of clusters is selected automatically using the **Silhouette Score**. Final profiles are exported as CSVs and visualized using t-SNE, heatmaps, and distribution plots.

**Research question:** *Can student OTT audiences be meaningfully segmented by their platform, genre, and viewing intensity preferences — and if so, what do those segments look like?*

---

## Dataset

| Property         | Detail                                                        |
|------------------|---------------------------------------------------------------|
| Source           | Google Form survey (SNU students)                            |
| Responses        | **111 students**                                             |
| Raw columns      | 73 (messy form headers)                                      |
| Cleaned features | 6 (after renaming and subsetting)                            |
| Collection file  | `Data Collection for ML mini project (Responses) - Form Responses 1.csv` |

### Features Used for Clustering

| Feature                                      | Type        | Description                              |
|----------------------------------------------|-------------|------------------------------------------|
| `movie_genre_top1`                           | Categorical | Top movie genre preference               |
| `series_genre_top1`                          | Categorical | Top series genre preference              |
| `ott_top1`                                   | Categorical | Primary OTT platform used                |
| `content_lang_top1`                          | Categorical | Preferred content language               |
| `binge_freq_per_week`                        | Numerical   | Binge sessions per week                  |
| `screen_time_movies_series_hours_per_week`   | Numerical   | Weekly screen time in hours (capped: 0–40) |

---

## Project Pipeline

```
Raw Survey CSV (111 rows × 73 cols)
        │
        ▼
 1. Load & Rename Columns
    (73 messy headers → 6 clean features)
        │
        ▼
 2. Robust Numeric Cleaning
    (handles "8-9", "10hrs", "12+", NaNs → median imputation)
        │
        ▼
 3. Exploratory Data Analysis (EDA)
    (OTT popularity, screen time distribution, binge frequency)
        │
        ▼
 4. Preprocessing
    ├── Categorical → One-Hot Encoding  (30 binary features)
    └── Numerical   → StandardScaler
        │
        ▼
 5. KMeans Clustering (k = 2 to 7)
    └── Best k selected by Silhouette Score → k = 2
        │
        ▼
 6. Cluster Profiling
    (mode OTT, genre, avg screen time, avg binge per cluster)
        │
        ▼
 7. Dimensionality Reduction & Visualization
    └── t-SNE (2D scatter of all students, colored by cluster)
        │
        ▼
 Output CSVs + PNGs → ott_project_outputs/
```

---

## Key Results

### Optimal Clustering: k = 2

| k | Silhouette Score ↑ | Davies-Bouldin ↓ |
|---|-------------------|-----------------|
| **2** | **0.193** ✅ | 1.846 |
| 3 | 0.117 | 2.191 |
| 4 | 0.122 | 2.065 |
| 5 | 0.112 | 1.837 |
| 6 | 0.121 | 1.738 |
| 7 | 0.127 | 1.700 |

> **k = 2** produced the highest silhouette score (0.193) and was selected as the final model.

---

### Cluster Profiles

| Cluster | Size | Top OTT | Top Movie Genre | Top Series Genre | Avg Screen Time | Avg Binge/Week |
|---------|------|---------|-----------------|------------------|-----------------|----------------|
| **0** — Casual Viewers | 75 | Netflix | Thriller | Crime | 8.3 hrs | 1.76 |
| **1** — Heavy Bingers | 36 | Netflix | Action | Crime | 30.2 hrs | 4.56 |

**Interpretation:**
- **Cluster 0 — Casual Viewers (68%):** The majority segment. Moderate screen time (~8 hrs/week) and low binge frequency. Prefer Thriller movies and Crime series on Netflix.
- **Cluster 1 — Heavy Bingers (32%):** A highly engaged minority. Nearly 4× the screen time (30+ hrs/week) and near-daily binge sessions. Prefer Action movies and Crime series, predominantly on Netflix.

---

## Visualizations

All plots are saved to `ott_project_outputs/`:

| File | Description |
|------|-------------|
| `ott_platform_popularity.png` | Bar chart of most-used OTT platforms among students |
| `screen_time_dist.png` | KDE + histogram of weekly screen time distribution |
| `binge_freq.png` | Count plot of binge sessions per week |
| `ott_vs_movie_heatmap.png` | Heatmap of OTT platform vs. movie genre preferences |
| `tsne_overall.png` | t-SNE 2D projection of all student feature vectors |
| `tsne_kmeans_clusters.png` | t-SNE scatter colored by KMeans cluster assignment |

---

## Project Structure

```
ott-audience-map-main/
│
├── MachineLearningProject.ipynb           # Main analysis notebook
│
├── Data Collection for ML mini project    # Raw survey responses CSV
│   (Responses) - Form Responses 1.csv
│
├── README.md                              # This file
│
└── ott_project_outputs/                   # All generated outputs
    ├── ott_raw.csv                        # Cleaned raw data (pre-encoding)
    ├── ott_features_processed.csv         # Feature matrix after encoding & scaling
    ├── kmeans_scores.csv                  # Silhouette & DB scores for k = 2–7
    ├── cluster_profiles.csv              # Summary profile per cluster
    ├── ott_with_clusters.csv             # Full dataset with cluster labels
    ├── clustered_students.csv            # Per-student cluster assignment
    ├── ott_vs_movie_genre_crosstab.csv   # OTT × genre crosstab
    ├── ott_platform_popularity.png
    ├── screen_time_dist.png
    ├── binge_freq.png
    ├── ott_vs_movie_heatmap.png
    ├── tsne_overall.png
    └── tsne_kmeans_clusters.png
```

---

## Setup & Usage

### Prerequisites

- Python 3.9+
- Jupyter Notebook or JupyterLab

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/ott-audience-map.git
cd ott-audience-map

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Running the Notebook

1. Open `MachineLearningProject.ipynb` in Jupyter
2. Update the `INPUT_CSV` path in **Cell 2** to point to your local CSV:
   ```python
   INPUT_CSV = "Data Collection for ML mini project (Responses) - Form Responses 1.csv"
   ```
3. Run all cells (`Kernel → Restart & Run All`)
4. All outputs will be saved automatically to `ott_project_outputs/`

---

## Output Files

| File | Shape | Description |
|------|-------|-------------|
| `ott_raw.csv` | 111 × 7 | Cleaned data before encoding |
| `ott_features_processed.csv` | 111 × 30 | Final encoded + scaled feature matrix |
| `kmeans_scores.csv` | 6 × 3 | Silhouette & Davies-Bouldin for k = 2–7 |
| `cluster_profiles.csv` | 2 × 7 | Aggregate profile per cluster |
| `ott_with_clusters.csv` | 111 × 8 | Full student data + cluster label |
| `clustered_students.csv` | 111 × 31 | Encoded feature matrix + cluster label |
| `ott_vs_movie_genre_crosstab.csv` | — | Platform × genre frequency table |

---

## Tech Stack

| Category | Tools / Libraries |
|----------|-------------------|
| Language | Python 3.13 |
| Data manipulation | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| ML / Clustering | `scikit-learn` — KMeans, AgglomerativeClustering, DBSCAN |
| Evaluation metrics | Silhouette Score, Davies-Bouldin Index |
| Dimensionality reduction | PCA, t-SNE |
| Preprocessing | OneHotEncoder, StandardScaler |
| Notebook environment | Jupyter Notebook |

---

## Limitations & Future Work

| Limitation | Potential Improvement |
|---|---|
| Small sample (n = 111) | Collect more responses across departments and years |
| Low silhouette score (0.193) | Soft cluster boundaries; try Gaussian Mixture Models (GMM) |
| Only top-1 preferences captured | Capture ranked top-3 to enrich the feature space |
| Hardcoded local CSV path | Accept a relative path or environment variable |
| Single algorithm evaluated | Benchmark DBSCAN and Agglomerative (already imported) |
| No cross-validation | Stability testing via bootstrapped cluster runs |

---

## Authors

Developed as a **Machine Learning Mini Project** for the **SNU Film Festival**.  
Survey data collected from SNU students via Google Forms.

---

## License

This project is for academic use only. Survey data is anonymized — no personally identifiable information is stored or shared.
