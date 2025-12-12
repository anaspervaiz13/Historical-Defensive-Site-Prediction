import os
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_curve, auc, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from statsmodels.stats.outliers_influence import variance_inflation_factor


BASE_DIR = os.getcwd()
INPUT_DIR = os.path.join(BASE_DIR, "input_data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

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
                # Check for standard NoData values (random massive negative floats)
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
    print("\n--- Multicollinearity Analysis (VIF) ---")
    
    while True:
        vif_data = pd.DataFrame()
        vif_data["feature"] = X_copy.columns
        vif_data["VIF"] = [variance_inflation_factor(X_copy.values, i) 
                           for i in range(len(X_copy.columns))]
        
        print("\nCurrent VIF Scores:")
        print(vif_data)
        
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
    try:
        if hasattr(model, "predict_proba"):
            y_pred_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_pred_prob = model.decision_function(X_test)
            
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
    except Exception as e:
        print(f"Could not plot ROC for {model_name}: {e}")

def generate_prediction_map(model, model_name, feature_names, scaler, raster_paths, output_dir, ref_raster="River"):
    """
    Generates a prediction map (GeoTIFF) for the given model.
    Handles raster alignment, scaling, and processing in chunks.
    """
    print(f"\nGenerating Prediction Map for {model_name}...")
    
    # 1. Setup Reference Profile (from the 'River' raster, as per R script logic)
    ref_path = raster_paths[ref_raster]
    
    with rasterio.open(ref_path) as ref_src:
        profile = ref_src.profile.copy()
        profile.update(dtype=rasterio.float32, count=1, compress='lzw', nodata=-9999)
        width = ref_src.width
        height = ref_src.height
        bounds = ref_src.bounds
        crs = ref_src.crs
        
    # 2. Open all feature rasters as WarpedVRTs aligned to reference
    # This aligns DEM/Lithology etc to the exact same grid as River
    vrts = {}
    srcs = {}
    
    try:
        for name, path in raster_paths.items():
            if name not in feature_names:
                continue # Skip unused features
                
            src = rasterio.open(path)
            srcs[name] = src
            
            # Create a VRT that forces this raster to match the reference CR/Transform/Shape
            vrt_options = {
                'resampling': Resampling.bilinear if name == 'DEM' else Resampling.nearest,
                'crs': crs,
                'transform': profile['transform'],
                'height': height,
                'width': width
            }
            
            vrts[name] = WarpedVRT(src, **vrt_options)

        # 3. Process in Windows
        # We need to map the 'feature_names' order to validity
        # feature_names might be ['DEM', 'River', ...] - should match keys in vrts
        
        output_filename = os.path.join(output_dir, f"{model_name}_prediction.tif")
        
        with rasterio.open(output_filename, 'w', **profile) as dst:
            
            # Define block size (e.g., 256x256 or 512x512)
            block_size = 512
            
            # Create windows
            windows = []
            for j in range(0, height, block_size):
                for i in range(0, width, block_size):
                    w = Window(i, j, min(block_size, width - i), min(block_size, height - j))
                    windows.append(w)
            
            print(f"Processing {len(windows)} blocks...")
            
            for win in windows:
                # Read all features for this window
                # X_chunk shape: (n_pixels, n_features)
                
                # Check if window is valid for all
                
                # Stack features
                block_data = []
                mask_accum = None # validity mask
                
                for feat in feature_names:
                    # Read from the aligned VRT
                    arr = vrts[feat].read(1, window=win)
                    
                    # Update mask: valid if not nodata and not infinite
                    # Assuming source nodata is set. If not, we might need manual checks.
                    # Using a generic check for "valid data"
                    
                    # Manual nan check
                    # Also check src.nodata if available
                    data_mask = np.isfinite(arr)
                    if vrts[feat].nodata is not None:
                         data_mask = data_mask & (arr != vrts[feat].nodata)
                    
                    if mask_accum is None:
                        mask_accum = data_mask
                    else:
                        mask_accum = mask_accum & data_mask
                    
                    block_data.append(arr)
                
                # Stack: (n_features, rows, cols)
                stack = np.array(block_data)
                n_feats, win_h, win_w = stack.shape
                
                # Reshape to (n_pixels, n_features)
                # Transpose to (rows, cols, n_features) -> flatten
                X_chunk = stack.transpose(1, 2, 0).reshape(-1, n_feats)
                
                # Flat mask
                flat_mask = mask_accum.reshape(-1)
                
                # Prepare Output Array
                pred_chunk = np.full(flat_mask.shape, -9999, dtype=np.float32)
                
                # Only predict on valid pixels
                if np.any(flat_mask):
                    X_valid = X_chunk[flat_mask]
                    
                    # SCALE
                    if scaler:
                        X_valid = scaler.transform(X_valid)
                    
                    # PREDICT PROBABILITY (Class 1)
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(X_valid)[:, 1]
                    else:
                        probs = model.decision_function(X_valid) # For SVM if prob=False, but we set True
                        
                    pred_chunk[flat_mask] = probs
                
                # Reshape back to window
                pred_img = pred_chunk.reshape(win_h, win_w)
                
                # Write
                dst.write(pred_img, 1, window=win)

    except Exception as e:
        print(f"Error during map generation: {e}")
    finally:
        # Cleanup
        for vrt in vrts.values():
            vrt.close()
        for src in srcs.values():
            src.close()
    
    print(f"Saved: {output_filename}")

def main():

    raster_paths = {}
    for name, file in RASTER_FILES.items():
        path = os.path.join(INPUT_DIR, file)
        if os.path.exists(path):
            raster_paths[name] = path
    
    print("Loading Points...")
    gdf_train = gpd.read_file(os.path.join(INPUT_DIR, TRAIN_SHP))
    gdf_test = gpd.read_file(os.path.join(INPUT_DIR, TEST_SHP))
    
    target_col = 'Castel' if 'Castel' in gdf_train.columns else gdf_train.columns[-2]
    
    X_train_raw = extract_raster_values(gdf_train, raster_paths)
    X_test_raw = extract_raster_values(gdf_test, raster_paths)
    y_train = gdf_train[target_col]
    y_test = gdf_test[target_col]
    
    print("\n--- Data Statistics (Cleaned of NoData) ---")
    print(X_train_raw.describe())
    
    print("\n--- Preprocessing ---")
    
    # Combine X and y temporarily to drop rows together
    train_full = pd.concat([X_train_raw, y_train], axis=1)
    test_full = pd.concat([X_test_raw, y_test], axis=1)
    
    initial_len_train = len(train_full)
    initial_len_test = len(test_full)
    
    train_full = train_full.dropna()
    test_full = test_full.dropna()
    
    print(f"Training Data: Dropped {initial_len_train - len(train_full)} rows containing NaNs.")
    print(f"Testing Data: Dropped {initial_len_test - len(test_full)} rows containing NaNs.")
    
    # Separate back
    X_train_clean = train_full[X_train_raw.columns]
    y_train_clean = train_full[target_col]
    
    X_test_clean = test_full[X_test_raw.columns]
    y_test_clean = test_full[target_col]

    scaler = StandardScaler()
    
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_clean), 
                                  columns=X_train_clean.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test_clean), 
                                 columns=X_test_clean.columns)
    
    # Using cleaned data, VIF shouldn't be infinite anymore
    X_train_vif, keep_cols = calculate_vif(X_train_scaled, thresh=10)
    X_test_vif = X_test_scaled[keep_cols]
    
    print(f"Final Features: {list(keep_cols)}")

    print("\nRandom Forest")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_vif, y_train_clean)
    print(f"Accuracy: {accuracy_score(y_test_clean, rf.predict(X_test_vif)):.4f}")
    plot_roc_curve(rf, X_test_vif, y_test_clean, "RandomForest")
    
    print("\nKNN")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_vif, y_train_clean)
    print(f"Accuracy: {accuracy_score(y_test_clean, knn.predict(X_test_vif)):.4f}")
    plot_roc_curve(knn, X_test_vif, y_test_clean, "KNN")
    
    print("\nSVM")
    svm = SVC(kernel='rbf', probability=True, random_state=42)
    svm.fit(X_train_vif, y_train_clean)
    print(f"Accuracy: {accuracy_score(y_test_clean, svm.predict(X_test_vif)):.4f}")
    plot_roc_curve(svm, X_test_vif, y_test_clean, "SVM")
    
    print("\nFeature Importance (RF):")
    imps = pd.Series(rf.feature_importances_, index=keep_cols).sort_values(ascending=False)
    print(imps)

    # Generate Maps
    # Mapping logical names (DEM, River) to filenames in RASTER_FILES is correct.
    # The feature names in 'keep_cols' match the keys in RASTER_FILES.
    
    print("\nGenerating Maps (This takes time)")
    
    # Random Forest Map
    generate_prediction_map(rf, "RandomForest", keep_cols, scaler, raster_paths, OUTPUT_DIR)
    
    # KNN Map
    generate_prediction_map(knn, "KNN", keep_cols, scaler, raster_paths, OUTPUT_DIR)
    
    # SVM Map
    generate_prediction_map(svm, "SVM", keep_cols, scaler, raster_paths, OUTPUT_DIR)
    
    print("\nProcessing Complete!")

if __name__ == "__main__":
    main()
