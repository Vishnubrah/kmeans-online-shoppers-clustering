# Online Shoppers Behaviour Clustering using K-Means

A machine learning assignment that groups online shopping sessions into clusters using **K-Means clustering** (scikit-learn), then looks at which months fall into which cluster to understand how browsing activity varies through the year.

## Project Overview

1. **Data loading**: reads `online_shoppers_intention.csv` (12,330 sessions, 18 columns, no missing values)
2. **Encoding**: `Weekend`, `Revenue` (True/False → 1/0) and `VisitorType` (Returning → 0, New → 1, Other → 2)
3. **Exploratory data analysis**: histograms with KDE, box plots, and a BounceRates vs ExitRates scatter plot coloured by month
4. **Feature selection**: `Month` is held out and used only to interpret the clusters; the remaining 17 columns are used for clustering
5. **Choosing K**: elbow method (WCSS for K = 1 to 14); K = 5 selected
6. **Clustering**: `KMeans(n_clusters=5)` fitted on the data
7. **Cluster profiling**: mean of every feature per cluster, and the months that fall into each cluster
8. **Prediction**: assigning a new session to a cluster with `model.predict`
9. **Evaluation**: silhouette score

## Dataset

[Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (UCI Machine Learning Repository). Place `online_shoppers_intention.csv` in the `data/` folder.

Key columns: page-visit counts and durations (`Administrative`, `Informational`, `ProductRelated`), `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`, `Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`, `Weekend`, and `Revenue`.

## Results

Cluster sizes with K = 5:

| Cluster | Sessions | Profile |
|---|---|---|
| 2 | 8,752 | Light browsing, low page counts and durations |
| 0 | 2,772 | Moderate browsing and long product-page time |
| 1 | 688 | Mid-level engagement |
| 3 | 116 | Heavy browsing, very long product-related durations |
| 4 | 2 | Extreme outlier sessions |

Most sessions fall into one low-activity cluster, with a small number of very high-engagement sessions in the others.

## Getting Started

### Prerequisites
- Python 3.8+
- Jupyter Notebook / JupyterLab, or Google Colab

### Installation

```bash
git clone https://github.com/Vishnubrah/kmeans-online-shoppers-clustering.git
cd kmeans-online-shoppers-clustering
pip install -r requirements.txt
```

### Run

```bash
jupyter notebook k_means_ass.ipynb
```

> **Note:** The notebook was written in Google Colab and uses Google Drive paths
> (`/content/drive/MyDrive/k-means_ass/...`).
> To run it locally, change the `pd.read_csv(...)` path to `data/online_shoppers_intention.csv`
> and remove the `%cd` line at the top.

## Repository Structure

```
.
├── k_means_ass.ipynb    # Main notebook
├── data/
│   └── online_shoppers_intention.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Possible Improvements

- Scale features with `StandardScaler` before clustering. Without scaling, columns with large values such as `ProductRelated_Duration` dominate the distance calculation, which explains the very small clusters.
- Exclude `Revenue` from the clustering features and use it afterwards to compare cluster purchase rates.
- Compare silhouette scores across several values of K, not only the elbow plot.

## Tech Stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## Author

Vishnu Brahmam Nandyala
