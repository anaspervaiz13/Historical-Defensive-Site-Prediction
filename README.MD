# Historical Defensive Site Prediction (Reproduction & Improvement)

## Project Overview
This repository contains the final project code for the reproduction and improvement of a predictive modeling study on **Historical Objects with Defensive Function (HODFs)** in Slovakia.

The project involves migrating the original methodology from **R** to **Python**, reproducing the baseline results, and introducing a novel **Unsupervised Feature Augmentation** step to improve model accuracy.

## Selected Research Paper
**Title:** Prediction of potential occurrence of historical objects with defensive function in Slovakia using machine learning approach  
**Authors:** Vojteková, J., Janizadeh, S., Vojtek, M., et al.  
**Journal:** Scientific Reports (2024)  
**DOI:** [10.1038/s41598-024-82290-1](https://doi.org/10.1038/s41598-024-82290-1)

---

## Data & Code Sources
**The input data and original source code were obtained directly from the original authors.**
* **Input Data:** The shapefiles and Raster TIFFs (`dem.tif`, etc.) used in this project are the exact files provided by the authors of the selected paper.
* **Original Code:** The reference implementation was provided in **R**. I have used this original codebase as a guide to accurately reproduce the logic and methodology in **Python**.

---

## Methodology & Novelty

### 1. Code Migration (R to Python)
The original study used the **R** programming language (`caret` library). I successfully migrated the entire workflow to **Python** using:
* `Geopandas` & `Rasterio` for spatial data handling.
* `Scikit-Learn` for machine learning models.
* `GridSearchCV` for systematic hyperparameter optimization.

### 2. The Novelty: K-Means Feature Augmentation
The original paper treated environmental features (Elevation, Distance to River, etc.) as independent variables.

**My Improvement:** I introduced **K-Means Clustering (k=5)** to pre-process the terrain data. This assigns a specific "Cluster ID" (e.g., *Mountain Zone* vs. *Valley Zone*) to every location. This ID was added as a **6th contextual feature** to the Random Forest model, allowing it to make smarter decisions based on the environmental zone.

---

## Results Comparison

My improved model achieved a higher AUC-ROC score than both the reproduction baseline and the original reported results.

| Model Version | Description | AUC Score |
| :--- | :--- | :--- |
| **Original Paper** | Reported by Vojteková et al. | 0.7900 |
| **My Reproduction** | Python Baseline (Optimized) | 0.8175 |
| **My Novelty** | **Python + K-Means Augmentation** | **0.8325** |

> **Key Finding:** The inclusion of the K-Means `Cluster_ID` improved the model's predictive power by **+0.015** over the baseline.

---
