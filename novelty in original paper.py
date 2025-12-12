import os
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from rasterio.windows import Window
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.vrt import WarpedVRT
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from statsmodels.stats.outliers_influence import variance_inflation_factor


BASE_DIR = os.getcwd()
INPUT_DIR = os.path.join(BASE_DIR, "input_data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_rf_kmeans")

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

RASTER_FILES = {
    "DEM": "dem.tif",
    "River": "distance_from_river.tif",
    "Settlement": "distance_from_settlment.tif",
    "Lithology": "lithology.tif",
    "Repges": "repges_type.tif"
}

TRAIN_SHP = "training_points.shp"
TEST_SHP = "testing_points.shp"


def extract_raster_values(points_gdf, raster_paths):
    """
    Extracts raster values at point locations.
    """
    extracted_data = pd.DataFrame(index=points_gdf.index)
    
    # Check alignment
    with rasterio.open(list(raster_paths.values())[0]) as src:
        if points_gdf.crs != src.crs:
            print(f"Reprojecting points from {points_gdf.crs} to {src.crs}...")
            points_gdf = points_gdf.to_crs(src.crs)

    for name, path in raster_paths.items():
        print(f"Extracting {name}...")
        with rasterio.open(path) as src:
            nodata_val = src.nodata
            # simple sampling
            coord_list = [(x, y) for x, y in zip(points_gdf.geometry.x, points_gdf.geometry.y)]
            sampled_values = list(src.sample(coord_list))
            
            vals = []
            for x in sampled_values:
                val = x[0]
                # Check for standard NoData values
                if val < -1e30: 
                    vals.append(np.nan)
                elif nodata_val is not None and val == nodata_val:
                    vals.append(np.nan)
                else:
                    vals.append(val)
            
            extracted_data[name] = vals
            
    return extracted_data

def calculate_vif(X, thresh=10):
    """
    Removes variables with VIF > threshold.
    """
    X_copy = X.copy()
    print("\nMulticollinearity Analysis (VIF)")
    
    while True:
        vif_data = pd.DataFrame()
        vif_data["feature"] = X_copy.columns
        vif_data["VIF"] = [variance_inflation_factor(X_copy.values, i) 
                           for i in range(len(X_copy.columns))]
        
        max_vif = vif_data["VIF"].max()
        if max_vif > thresh:
            remove_feature = vif_data.sort_values('VIF', ascending=False).iloc[0]['feature']
            print(f"Removing {remove_feature} with VIF {max_vif:.2f}")
            X_copy = X_copy.drop(remove_feature, axis=1)
        else:
            print("All variables below VIF threshold.")
            break
            
    return X_copy, X_copy.columns

def plot_roc_curve(model, X_test, y_test, model_name):
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC - {model_name}')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(OUTPUT_DIR, f"ROC_{model_name}.png"))
    plt.close()
    print(f"ROC curve saved. AUC: {roc_auc:.4f}")
    return roc_auc

def main():
    # 1. Load Data Paths
    raster_paths = {}
    for name, file in RASTER_FILES.items():
        path = os.path.join(INPUT_DIR, file)
        if os.path.exists(path):
            raster_paths[name] = path
    
    # 2. Extract Data
    print("Loading Points...")
    gdf_train = gpd.read_file(os.path.join(INPUT_DIR, TRAIN_SHP))
    gdf_test = gpd.read_file(os.path.join(INPUT_DIR, TEST_SHP))
    
    target_col = 'Castel' if 'Castel' in gdf_train.columns else gdf_train.columns[-2]
    
    X_train_raw = extract_raster_values(gdf_train, raster_paths)
    X_test_raw = extract_raster_values(gdf_test, raster_paths)
    y_train = gdf_train[target_col]
    y_test = gdf_test[target_col]
    
    # 3. Preprocessing (Drop NaNs -> Scale)
    print("\nPreprocessing")
    
    # Combine X and y temporarily to drop rows together
    train_full = pd.concat([X_train_raw, y_train], axis=1).dropna()
    test_full = pd.concat([X_test_raw, y_test], axis=1).dropna()
    
    X_train_clean = train_full[X_train_raw.columns]
    y_train_clean = train_full[target_col]
    
    X_test_clean = test_full[X_test_raw.columns]
    y_test_clean = test_full[target_col]

    scaler = StandardScaler()
    
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_clean), 
                                  columns=X_train_clean.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test_clean), 
                                 columns=X_test_clean.columns)
    
    # 4. VIF Analysis (on Scaled Data)
    X_train_vif, keep_cols = calculate_vif(X_train_scaled, thresh=10)
    X_test_vif = X_test_scaled[keep_cols]
    
    print(f"Base Features: {list(keep_cols)}")

    print("\nK-Means Feature Augmentation")
    
    # We cluster on the VIF-filtered training data
    n_clusters = 5
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(X_train_vif)
    
    # Predict Cluster ID for Train and Test
    train_clusters = kmeans.predict(X_train_vif)
    test_clusters = kmeans.predict(X_test_vif)
    
    X_train_aug = X_train_vif.copy()
    X_test_aug = X_test_vif.copy()
    
    # Add Cluster ID as a new feature
    X_train_aug['Cluster_ID'] = train_clusters
    X_test_aug['Cluster_ID'] = test_clusters
    
    print(f"Added 'Cluster_ID' feature (0-{n_clusters-1})")

    print("\nTraining Random Forest with Augmented Features")
    
    params = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    
    rf_model = RandomForestClassifier(random_state=42)
    
    grid = GridSearchCV(rf_model, params, scoring='roc_auc', cv=3, n_jobs=-1, verbose=1)
    grid.fit(X_train_aug, y_train_clean)
    
    best_rf = grid.best_estimator_
    print(f"\nBest Random Forest Params: {grid.best_params_}")
    
    # Evaluate
    acc = accuracy_score(y_test_clean, best_rf.predict(X_test_aug))
    print(f"Accuracy: {acc:.4f}")
    
    auc_score = plot_roc_curve(best_rf, X_test_aug, y_test_clean, "RandomForest_Augmented")
    
    # Feature Importance
    print("\nFeature Importance:")
    imps = pd.Series(best_rf.feature_importances_, index=X_train_aug.columns).sort_values(ascending=False)
    print(imps)

    print("\nCluster Interpretability Analysis")
    
    # Inverse transform to get original units
    X_train_original_scale = pd.DataFrame(scaler.inverse_transform(X_train_vif), 
                                          columns=X_train_vif.columns)
    X_train_original_scale['Cluster_ID'] = train_clusters
    
    # Calculate Mean values per Cluster
    cluster_profile = X_train_original_scale.groupby('Cluster_ID').mean()
    print("\nMean Feature Values per Cluster (Original Units):")
    print(cluster_profile)
    
    # Save the profile
    cluster_profile.to_csv(os.path.join(OUTPUT_DIR, "cluster_profiles.csv"))
    
    # Visualization: Boxplots
    features_to_plot = ['DEM', 'River', 'Settlement']
    
    plt.figure(figsize=(15, 5))
    for i, feature in enumerate(features_to_plot):
        if feature in X_train_original_scale.columns:
            plt.subplot(1, 3, i+1)
            data = []
            labels = []
            for c in range(n_clusters):
                subset = X_train_original_scale[X_train_original_scale['Cluster_ID'] == c][feature]
                data.append(subset)
                labels.append(f"C{c}")
                
            plt.boxplot(data, labels=labels)
            plt.title(f"{feature} Distribution by Cluster")
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.xlabel("Cluster ID")
            plt.ylabel(feature)
        
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cluster_interpretation.png"))
    print("\nCluster interpretation plot saved.")

    print("\nProcessing Complete!")

if __name__ == "__main__":
    main()
