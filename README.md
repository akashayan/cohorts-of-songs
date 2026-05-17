# Creating Cohorts of Songs

A machine learning project that applies unsupervised learning to create cohorts (clusters) of Rolling Stones songs from Spotify, enabling smarter song recommendations based on audio characteristics.

## Problem Statement

Spotify aims to group songs into cohorts based on audio features so that each group contains similar types of songs. This enables personalised recommendations — listeners who enjoy one song in a cohort are likely to enjoy others in the same group.

## Dataset

`problem-statement/rolling_stones_spotify.csv` — 1,610 songs across all Rolling Stones albums available on Spotify.

| Feature | Description |
|---|---|
| `acousticness` | Likelihood of being acoustic (0–1) |
| `danceability` | Suitability for dancing (0–1) |
| `energy` | Intensity and activity (0–1) |
| `instrumentalness` | Absence of vocals (0–1) |
| `liveness` | Presence of live audience (0–1) |
| `loudness` | Overall loudness in dB |
| `speechiness` | Spoken-word presence (0–1) |
| `tempo` | Beats per minute |
| `valence` | Musical positiveness (0–1) |
| `popularity` | Spotify popularity score (0–100) |
| `duration_ms` | Track duration in milliseconds |

## Project Structure

```
creating-cohorts-of-songs/
├── creating_cohorts_of_songs.ipynb   # Main notebook
├── problem-statement/
│   ├── rolling_stones_spotify.csv    # Dataset
│   ├── steps.md                      # Project steps
│   └── Course Reference Materials/   # Course notebooks
├── venv/                             # Python virtual environment
├── .gitignore
└── README.md
```

## Steps Performed (Notebook Sections)

| Step | Notebook Section | Description |
|---|---|---|
| **Step 1** | Initial Data Inspection | Missing values, duplicates, erroneous entries, outlier detection |
| **Step 2** | Data Refinement | Remove short tracks, de-duplicate, cap outliers, scale features |
| **Step 3a** | Album Recommendation | Two best albums by count of popular songs (popularity ≥ 40) |
| **Step 3b** | EDA — Patterns | Feature distributions, correlation heatmap, scatter plots, pairplot |
| **Step 3c** | Popularity vs Factors | Correlation with audio features and how it evolved by decade |
| **Step 3d** | Dimensionality Reduction | PCA scree plot, component loadings, 2D projection |
| **Step 4a** | Optimal Clusters | Elbow method (WCSS) + Silhouette score |
| **Step 4b** | K-Means | Final model, PCA visualisation, silhouette plot |
| **Step 4c** | Hierarchical Clustering | Dendrogram, linkage comparison, Agglomerative clustering |
| **Step 4d** | DBSCAN | Parameter tuning, anomaly/noise song detection |
| **Step 4e** | Cluster Definitions | Radar profiles, box plots, cohort labels, algorithm comparison |

## Prerequisites

- Python 3.8 or higher
- pip

## Setup and Run

### 1. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 2. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy jupyter
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook creating_cohorts_of_songs.ipynb
```

### 4. Run all cells

In Jupyter: **Kernel → Restart & Run All**

The notebook runs top-to-bottom. Each step is clearly labelled with a `STEP X` header.

## Algorithms Used

| Algorithm | Purpose |
|---|---|
| **K-Means** | Primary clustering — partitions songs into k cohorts |
| **Agglomerative (Ward)** | Hierarchical clustering — builds a dendrogram of song relationships |
| **DBSCAN** | Density-based clustering — also flags anomalous/outlier songs |
| **PCA** | Dimensionality reduction — reduces 10 features for visualisation and noise removal |

## Key Outputs

- Top 2 recommended albums by popular song count
- Optimal number of clusters (k) determined by Elbow + Silhouette methods
- Each cluster labelled by audio personality (e.g. *High Energy | Danceable | Upbeat | Studio*)
- Side-by-side comparison of all three clustering algorithms
- Anomalous songs identified by DBSCAN (live intros, experimental tracks)
