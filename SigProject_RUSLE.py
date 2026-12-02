import pathlib
import pickle

import joblib
import numpy as np
import pandas as pd
import rasterio
import rioxarray
import verde as vd
from rasterio.transform import xy
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV

# region config
GIS_RASTER = pathlib.Path(r"C:\Users\freya\Downloads\GIS\tapa\Erosion\tapanuli_tengah_rusle_30m_FINAL.tif")

# Order must match the GEE export (predictors, target, then diagnostics).
BAND_NAMES = ["elevation", "aspect_sin", "aspect_cos", "plan_curvature", "profile_curvature",
              "soil_moisture", "temperature", "et", "soil_loss",
              "diag_slope", "diag_R", "diag_K", "diag_LS", "diag_C"]
TARGET_BAND = "soil_loss"
# Diagnostic bands are in the file only for the leakage test; they must never enter X.
DIAGNOSTIC_BANDS = [b for b in BAND_NAMES if b.startswith("diag_")]
PREDICTOR_BANDS = [b for b in BAND_NAMES if b != TARGET_BAND and b not in DIAGNOSTIC_BANDS]

NODATA = -9999

# Target handling (regression)
TARGET_TRANSFORM = "log1p"      # "log1p" for heavy-tailed soil_loss (t/ha/yr); None for bounded indices
CHECK_DISTRIBUTION = True       # print per-band min/max/skew/unique-count after loading

# Sampling (replaces class balancing, which does not apply to a continuous target)
BALANCE_MODE = "none"           # "none" | "cap" (cap over-represented target bins; see balance_indices)
N_BALANCE_BINS = 10
MAX_TRAIN_PIXELS = 200_000      # random cap on training rows for speed; None = use all

OUTER_SPLITS = 5
INNER_SPLITS = 4
BLOCK_SPACING = 5349      # metres before 10000

BUFFER_RADIUS = 2674# before 2144
RANDOM_STATE = 42

WORKDIR = pathlib.Path("../erosion_run_cache")
WORKDIR.mkdir(exist_ok=True)
MODEL_PATH = WORKDIR / "erosion_rf_model.joblib"
SPLIT_PKL = WORKDIR / "split.pkl"
# endregion


# region target transform helpers
def _apply_target_transform(y):
    if TARGET_TRANSFORM == "log1p":
        return np.log1p(np.clip(y, 0, None))
    return y


def _inverse_target_transform(y):
    if TARGET_TRANSFORM == "log1p":
        return np.expm1(y)
    return y
# endregion


# region data checks
def check_data_distribution(X, y, feature_names):
    """Print per-band ranges and flag problems. Random Forest is invariant to monotonic
    feature scaling, so differing min/max across bands is not itself an error."""
    df = pd.DataFrame(X, columns=feature_names)
    desc = df.describe(percentiles=[0.01, 0.5, 0.99]).T[["min", "1%", "50%", "99%", "max", "mean", "std"]]
    desc["skew"] = df.skew()
    desc["n_unique"] = df.nunique()
    print("\nPredictor summary (raw units):")
    print(desc.round(3).to_string())

    n_sentinel = int((df == NODATA).sum().sum())
    if n_sentinel:
        print(f"WARNING: {n_sentinel} predictor values equal NODATA ({NODATA}) slipped through the mask")
    for col in desc.index[desc["n_unique"] <= 1]:
        print(f"WARNING: '{col}' is constant and carries no information")
    for col in desc.index[(desc["n_unique"] > 1) & (desc["n_unique"] < 50)]:
        print(f"NOTE: '{col}' has only {int(desc.loc[col, 'n_unique'])} unique values "
              f"(coarse source; may act as a location proxy)")

    y_s = pd.Series(y)
    print(f"\nTarget ({TARGET_BAND}, transform={TARGET_TRANSFORM}): "
          f"min={y_s.min():.3f} median={y_s.median():.3f} mean={y_s.mean():.3f} "
          f"max={y_s.max():.3f} skew={y_s.skew():.2f}")
    if TARGET_TRANSFORM is None and abs(y_s.skew()) > 2:
        print("NOTE: target is strongly skewed; consider TARGET_TRANSFORM = 'log1p'")
# endregion


# region load
def load_raster_dataset(raster_path, band_names, target_band, exclude_bands=DIAGNOSTIC_BANDS):
    raster = rioxarray.open_rasterio(raster_path, masked=False)   # (bands, rows, cols)
    n_bands = raster.shape[0]
    if n_bands != len(band_names):
        raise ValueError(f"Raster has {n_bands} bands but BAND_NAMES lists {len(band_names)}")

    transform = raster.rio.transform()
    crs = raster.rio.crs
    if crs is not None and crs.is_geographic:
        print("need a projected CRS")

    array = raster.values
    rows, cols = array.shape[1], array.shape[2]
    flat = array.reshape(n_bands, -1).T
    df = pd.DataFrame(flat, columns=band_names)

    predictor_cols = [b for b in band_names if b != target_band and b not in exclude_bands]
    used_cols = predictor_cols + [target_band]

    valid_mask = (df[used_cols] != NODATA).all(axis=1) & np.isfinite(df[used_cols]).all(axis=1)
    valid_mask = valid_mask.values

    row_idx, col_idx = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    easting, northing = xy(transform, row_idx.flatten(), col_idx.flatten())
    coords_all = np.column_stack([easting, northing])

    X = df.loc[valid_mask, predictor_cols].values
    y_raw = df.loc[valid_mask, target_band].values.astype(float)
    y = _apply_target_transform(y_raw)
    coords = coords_all[valid_mask]

    print(f"{len(y)} valid ROI pixels, {len(predictor_cols)} predictors "
          f"(excluded from X: {[b for b in band_names if b in exclude_bands]})")

    if CHECK_DISTRIBUTION:
        check_data_distribution(X, y, predictor_cols)

    return X, y, coords, predictor_cols, raster, transform, crs, valid_mask
# endregion


# region Sampling + spatial split
def balance_indices(idx, y, rng):
    """Regression version. Class balancing does not apply to a continuous target.
    BALANCE_MODE="none": keep all rows.
    BALANCE_MODE="cap" : split the (transformed) target into N_BALANCE_BINS equal-width bins and
                         cap over-represented bins at the median bin size. This shifts the training
                         distribution toward high values, so predictions on the natural test set can
                         be biased upward; check the bias metric before using it.
    MAX_TRAIN_PIXELS   : optional random cap on rows, for speed."""
    idx = np.asarray(idx)
    if len(idx) == 0:
        raise ValueError("empty index set")

    out = idx
    if BALANCE_MODE == "cap":
        lo, hi = np.percentile(y[idx], [1, 99])
        edges = np.linspace(lo, hi, N_BALANCE_BINS + 1)
        bins = np.clip(np.digitize(y[idx], edges[1:-1]), 0, N_BALANCE_BINS - 1)
        counts = np.bincount(bins, minlength=N_BALANCE_BINS)
        cap = int(np.median(counts[counts > 0]))
        keep = []
        for b in range(N_BALANCE_BINS):
            members = idx[bins == b]
            if len(members) > cap:
                members = rng.choice(members, size=cap, replace=False)
            keep.append(members)
        out = np.concatenate(keep)

    if MAX_TRAIN_PIXELS is not None and len(out) > MAX_TRAIN_PIXELS:
        out = rng.choice(out, size=MAX_TRAIN_PIXELS, replace=False)

    return rng.permutation(out)


def apply_buffer(train_idx, test_idx, coords, buffer_radius):
    if buffer_radius <= 0:
        return train_idx, test_idx

    test_tree = cKDTree(coords[test_idx])
    dist_to_test, _ = test_tree.query(coords[train_idx], k=1)
    return train_idx[dist_to_test >= buffer_radius], test_idx


def nested_spatial_split(X, y, coords, outer_splits, inner_splits, block_spacing,
                         buffer_radius, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)


    outer_cv = vd.BlockKFold(spacing=block_spacing, n_splits=outer_splits,
                             shuffle=True, random_state=random_state)
    trainval_idx, test_idx = next(iter(outer_cv.split(coords)))
    n_before = len(trainval_idx)
    trainval_idx, test_idx = apply_buffer(trainval_idx, test_idx, coords, buffer_radius)
    print(f"Outer buffer: train+val {n_before} -> {len(trainval_idx)} pixels "
          f"({len(test_idx)} test pixels)")
    if len(trainval_idx) < 0.3 * n_before:
        print("WARNING: buffer removed most training data; reduce BUFFER_RADIUS")

    X_test, y_test = X[test_idx], y[test_idx]
    X_trainval, y_trainval = X[trainval_idx], y[trainval_idx]
    coords_trainval = coords[trainval_idx]


    inner_cv = vd.BlockKFold(spacing=block_spacing, n_splits=inner_splits,
                             shuffle=True, random_state=random_state)
    inner_folds = []
    for tr, va in inner_cv.split(coords_trainval):
        tr, va = apply_buffer(tr, va, coords_trainval, buffer_radius)
        if len(va) < 2:
            print("WARNING: an inner validation fold is nearly empty; R2 will be unreliable")
        tr = balance_indices(tr, y_trainval, rng)
        inner_folds.append((tr, va))


    bal_idx = balance_indices(np.arange(len(y_trainval)), y_trainval, rng)

    print(f"Test set (natural distribution): {len(y_test)} pixels, "
          f"target mean={y_test.mean():.3f}, std={y_test.std():.3f}")
    print(f"Final training set (BALANCE_MODE={BALANCE_MODE}): {len(bal_idx)} pixels, "
          f"target mean={y_trainval[bal_idx].mean():.3f}, std={y_trainval[bal_idx].std():.3f}")

    return X_trainval, y_trainval, X_test, y_test, inner_folds, bal_idx
# endregion


# region Tuning & evaluate
def tune_and_evaluate(X_trainval, y_trainval, inner_folds, bal_idx):
    param_grid = {
        "n_estimators": [100, 150, 180],
        "max_depth": [None, 5, 10],
        "min_samples_leaf": [1, 5, 8],
    }

    # refit=False: the default refit would train on the full, unsampled train+val set.
    grid = GridSearchCV(
        estimator=RandomForestRegressor(random_state=RANDOM_STATE),
        param_grid=param_grid,
        cv=inner_folds,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        refit=False,
    )
    grid.fit(X_trainval, y_trainval)

    print("Best params:", grid.best_params_)
    print(f"Best spatial validation RMSE: {-grid.best_score_:.4f} "
          f"(target scale: {TARGET_TRANSFORM or 'raw'})")

    final_model = RandomForestRegressor(
        **grid.best_params_, random_state=RANDOM_STATE, n_jobs=-1
    )
    final_model.fit(X_trainval[bal_idx], y_trainval[bal_idx])
    return final_model, grid.best_params_


def _regression_report(label, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    rho = spearmanr(y_true, y_pred)[0]
    print(f"[{label}]")
    print(f"  R2:                {r2_score(y_true, y_pred):.4f}")
    print(f"  RMSE:              {rmse:.4f}")
    print(f"  MAE:               {mean_absolute_error(y_true, y_pred):.4f}")
    print(f"  Median AE:         {median_absolute_error(y_true, y_pred):.4f}")
    print(f"  Bias (pred-true):  {np.mean(y_pred - y_true):.4f}")
    print(f"  Spearman rho:      {rho:.4f}")


def evaluate_final_model(model, X_test, y_test, feature_names):
    test_pred = model.predict(X_test)

    _regression_report(f"test, target scale ({TARGET_TRANSFORM or 'raw'})", y_test, test_pred)
    if TARGET_TRANSFORM is not None:
        # Back-transformed predictions tend to sit near the conditional median, so they can
        # underestimate the mean on the original scale. Read this block with that in mind.
        _regression_report("test, original scale",
                           _inverse_target_transform(y_test),
                           _inverse_target_transform(test_pred))

    k = max(1, int(0.10 * len(y_test)))
    top_true = np.argsort(y_test)[-k:]
    top_pred = np.argsort(test_pred)[-k:]
    overlap = len(np.intersect1d(top_true, top_pred)) / k
    print(f"\nTop-10% overlap (share of true highest-loss pixels also in predicted top 10%): {overlap:.4f}")

    print("\nFeature importances:")
    for name, imp in sorted(zip(feature_names, model.feature_importances_), key=lambda x: -x[1]):
        print(f"  {name}: {imp:.4f}")
# endregion