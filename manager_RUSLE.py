import json
import pathlib
import pickle
import sqlite3
from typing import TypedDict

import joblib
import numpy as np
import pandas as pd
import rasterio
import rioxarray
import verde as vd
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

from SigProject_RUSLE import (
    BALANCE_MODE,
    BAND_NAMES,
    BLOCK_SPACING,
    BUFFER_RADIUS,
    DIAGNOSTIC_BANDS,
    GIS_RASTER,
    INNER_SPLITS,
    MAX_TRAIN_PIXELS,
    N_BALANCE_BINS,
    NODATA,
    OUTER_SPLITS,
    RANDOM_STATE,
    TARGET_BAND,
    TARGET_TRANSFORM,
    _inverse_target_transform,
    apply_buffer,
    balance_indices,
    evaluate_final_model,
    load_raster_dataset,
    nested_spatial_split,
    tune_and_evaluate,
)

WORKDIR = pathlib.Path("../erosion_run_cache")
WORKDIR.mkdir(exist_ok=True)

DATA_NPZ = WORKDIR / "data.npz"
SPLIT_PKL = WORKDIR / "split.pkl"
MODEL_PATH = WORKDIR / "erosion_rf_model.joblib"
BEST_PARAMS_JSON = WORKDIR / "best_params.json"
METRICS_JSON = WORKDIR / "metrics.json"
PRED_TIF = WORKDIR / "erosion_prediction.tif"
PRED_ORIG_TIF = WORKDIR / "erosion_prediction_original.tif" #t/ha/yr
FINGERPRINT_JSON = WORKDIR / "fingerprint.json"
SENS_FOLDS_CSV = WORKDIR / "buffer_sensitivity_folds.csv"
SENS_CSV = WORKDIR / "buffer_sensitivity.csv"

CACHE_FILES = [DATA_NPZ, SPLIT_PKL, MODEL_PATH, BEST_PARAMS_JSON,
               METRICS_JSON, PRED_TIF, PRED_ORIG_TIF,
               SENS_FOLDS_CSV, SENS_CSV]

LEGACY_FILES = [WORKDIR / "erosion_prediction_class.tif",
                WORKDIR / "erosion_prediction_probability.tif"]

FORCE_RERUN = False

RUN_BUFFER_SENSITIVITY = True
BUFFER_GRID = [0, 500, 1000, 2144, 4000, 6000, 10000]   # metres
SENS_MAX_TRAIN = 200_000


# region cache
def current_fingerprint():
    raster = pathlib.Path(GIS_RASTER)
    stat = raster.stat()
    return {
        "raster": str(raster),
        "raster_size": stat.st_size,
        "raster_mtime": int(stat.st_mtime),
        "band_names": list(BAND_NAMES),
        "target_band": TARGET_BAND,
        "diagnostic_bands": list(DIAGNOSTIC_BANDS),
        "target_transform": TARGET_TRANSFORM,
        "balance_mode": BALANCE_MODE,
        "n_balance_bins": N_BALANCE_BINS,
        "max_train_pixels": MAX_TRAIN_PIXELS,
        "outer_splits": OUTER_SPLITS,
        "inner_splits": INNER_SPLITS,
        "block_spacing": BLOCK_SPACING,
        "buffer_radius": BUFFER_RADIUS,
    }


def invalidate_stale_cache():
    fp = current_fingerprint()
    old = json.loads(FINGERPRINT_JSON.read_text()) if FINGERPRINT_JSON.exists() else None
    if FORCE_RERUN or old != fp:
        print("[cache] clearing cached results")
        for p in CACHE_FILES + LEGACY_FILES:
            p.unlink(missing_ok=True)
        FINGERPRINT_JSON.write_text(json.dumps(fp, indent=2))
# endregion


# region metrics
def _metrics_dict(y_true, y_pred):
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "median_ae": float(median_absolute_error(y_true, y_pred)),
        "bias": float(np.mean(y_pred - y_true)),
        "spearman": float(spearmanr(y_true, y_pred)[0]),
    }
# endregion


class PipelineState(TypedDict, total=False):
    status: str


def node_load_data(state: PipelineState) -> PipelineState:
    if DATA_NPZ.exists():
        print("[load_data] cache hit")
        return {"status": "data_loaded"}

    X, y, coords, predictor_cols, raster, transform, crs, valid_mask = load_raster_dataset(
        GIS_RASTER, BAND_NAMES, TARGET_BAND
    )
    np.savez(
        DATA_NPZ,
        X=X, y=y, coords=coords, valid_mask=valid_mask,
        predictor_cols=np.array(predictor_cols),
    )
    return {"status": "data_loaded"}


def node_spatial_split(state: PipelineState) -> PipelineState:
    if SPLIT_PKL.exists():
        print("[spatial_split] cache hit")
        return {"status": "split_done"}

    print("[spatial_split]")
    d = np.load(DATA_NPZ, allow_pickle=True)
    X, y, coords = d["X"], d["y"], d["coords"]

    X_trainval, y_trainval, X_test, y_test, inner_folds, bal_idx = nested_spatial_split(
        X, y, coords,
        outer_splits=OUTER_SPLITS, inner_splits=INNER_SPLITS,
        block_spacing=BLOCK_SPACING, buffer_radius=BUFFER_RADIUS,
    )
    with open(SPLIT_PKL, "wb") as f:
        pickle.dump(
            dict(X_trainval=X_trainval, y_trainval=y_trainval,
                 X_test=X_test, y_test=y_test,
                 inner_folds=inner_folds, bal_idx=bal_idx,
                 predictor_cols=list(d["predictor_cols"])),
            f,
        )
    print(f"[spatial_split] train+val pixels: {len(y_trainval)}, test pixels: {len(y_test)}")
    return {"status": "split_done"}


def node_tune_model(state: PipelineState) -> PipelineState:
    if MODEL_PATH.exists():
        print("[tune_model] cache hit")
        return {"status": "model_trained"}

    print("[tune_model]")
    with open(SPLIT_PKL, "rb") as f:
        split = pickle.load(f)

    best_model, best_params = tune_and_evaluate(
        split["X_trainval"], split["y_trainval"], split["inner_folds"], split["bal_idx"]
    )
    joblib.dump(best_model, MODEL_PATH)
    BEST_PARAMS_JSON.write_text(json.dumps(best_params, indent=2))
    return {"status": "model_trained"}


def node_buffer_sensitivity(state: PipelineState) -> PipelineState:
    if not RUN_BUFFER_SENSITIVITY:
        print("[buffer_sensitivity] disabled")
        return {"status": "sensitivity_skipped"}
    if SENS_CSV.exists():
        print("[buffer_sensitivity] cache hit")
        return {"status": "sensitivity_done"}

    print("[buffer_sensitivity]")
    d = np.load(DATA_NPZ, allow_pickle=True)
    X, y, coords = d["X"], d["y"], d["coords"]
    params = json.loads(BEST_PARAMS_JSON.read_text())

    outer_cv = vd.BlockKFold(spacing=BLOCK_SPACING, n_splits=OUTER_SPLITS,
                             shuffle=True, random_state=RANDOM_STATE)
    folds = list(outer_cv.split(coords))

    rows = []
    for k, (tv0, te) in enumerate(folds):
        if len(te) < 2 or np.std(y[te]) == 0:
            print(f"  fold {k + 1}: test set too small or constant target")
            continue
        for buf in BUFFER_GRID:
            tv, _ = apply_buffer(tv0, te, coords, buf)
            if len(tv) < 2 or np.std(y[tv]) == 0:
                print(f"  fold {k + 1}, buffer {buf}: training set too small or constant target")
                continue
            rng = np.random.default_rng(RANDOM_STATE + k)
            bal = balance_indices(tv, y, rng)
            if SENS_MAX_TRAIN and len(bal) > SENS_MAX_TRAIN:
                bal = rng.choice(bal, size=SENS_MAX_TRAIN, replace=False)
            model = RandomForestRegressor(**params, random_state=RANDOM_STATE, n_jobs=-1)
            model.fit(X[bal], y[bal])
            pred = model.predict(X[te])
            m = _metrics_dict(y[te], pred)
            rows.append({
                "fold": k + 1,
                "buffer_m": buf,
                "n_train_before_sampling": int(len(tv)),
                "n_train": int(len(bal)),
                "n_test": int(len(te)),
                "r2": m["r2"],
                "rmse": m["rmse"],
                "mae": m["mae"],
                "spearman": m["spearman"],
            })
            print(f"  fold {k + 1}, buffer {buf:>6} m: train {len(tv):>9} | "
                  f"R2 {m['r2']:.3f} | RMSE {m['rmse']:.3f} | rho {m['spearman']:.3f}")

    if not rows:
        raise RuntimeError("Buffer sensitivity produced no results")

    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(SENS_FOLDS_CSV, index=False)
    summary = per_fold.groupby("buffer_m").agg(
        n_folds=("fold", "nunique"),
        mean_train_pixels=("n_train_before_sampling", "mean"),
        r2_mean=("r2", "mean"),
        r2_sd=("r2", lambda s: s.std(ddof=0)),
        rmse_mean=("rmse", "mean"),
        mae_mean=("mae", "mean"),
        spearman_mean=("spearman", "mean"),
    ).reset_index()
    print(summary.round(4).to_string(index=False))
    summary.to_csv(SENS_CSV, index=False)
    return {"status": "sensitivity_done"}


def node_evaluate(state: PipelineState) -> PipelineState:
    if METRICS_JSON.exists():
        print("[evaluate] cache hit")
        return {"status": "evaluated"}

    with open(SPLIT_PKL, "rb") as f:
        split = pickle.load(f)
    d = np.load(DATA_NPZ, allow_pickle=True)
    predictor_cols = list(d["predictor_cols"])
    best_model = joblib.load(MODEL_PATH)

    X_test, y_test = split["X_test"], split["y_test"]
    evaluate_final_model(best_model, X_test, y_test, predictor_cols)

    pred = best_model.predict(X_test)
    k = max(1, int(0.10 * len(y_test)))
    top_overlap = len(np.intersect1d(np.argsort(y_test)[-k:], np.argsort(pred)[-k:])) / k

    metrics = {
        "n_test": int(len(y_test)),
        "target_transform": TARGET_TRANSFORM,
        "test_target_mean": float(np.mean(y_test)),
        "test_target_std": float(np.std(y_test)),
        "target_scale": _metrics_dict(y_test, pred),
        "top10_overlap": float(top_overlap),
    }
    if TARGET_TRANSFORM is not None:
        metrics["original_scale"] = _metrics_dict(
            _inverse_target_transform(y_test), _inverse_target_transform(pred)
        )
    METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    return {"status": "evaluated"}


def node_predict_raster(state: PipelineState) -> PipelineState:
    if PRED_TIF.exists() and PRED_ORIG_TIF.exists():
        print("[predict_raster] cache hit")
        return {"status": "done"}

    d = np.load(DATA_NPZ, allow_pickle=True)
    valid_mask = d["valid_mask"]
    predictor_cols = list(d["predictor_cols"])
    best_model = joblib.load(MODEL_PATH)

    raster = rioxarray.open_rasterio(GIS_RASTER, masked=False)
    n_bands = len(BAND_NAMES)
    X_all = raster.values.reshape(n_bands, -1).T
    df_all = pd.DataFrame(X_all, columns=BAND_NAMES)
    X_all_predictors = df_all[predictor_cols].values

    pred_flat = np.full(X_all.shape[0], NODATA, dtype=np.float32)
    pred_orig_flat = np.full(X_all.shape[0], NODATA, dtype=np.float32)
    pred_t = best_model.predict(X_all_predictors[valid_mask])
    pred_flat[valid_mask] = pred_t.astype(np.float32)

    pred_orig_flat[valid_mask] = _inverse_target_transform(pred_t).astype(np.float32)

    height, width = raster.shape[1], raster.shape[2]
    out_meta = dict(driver="GTiff", height=height, width=width, count=1,
                    crs=raster.rio.crs, transform=raster.rio.transform(), compress="LZW")

    with rasterio.open(PRED_TIF, "w", dtype="float32", nodata=NODATA, **out_meta) as dst:
        dst.write(pred_flat.reshape(height, width), 1)
    with rasterio.open(PRED_ORIG_TIF, "w", dtype="float32", nodata=NODATA, **out_meta) as dst:
        dst.write(pred_orig_flat.reshape(height, width), 1)

    print(f"[predict_raster] saved -> {PRED_TIF}, {PRED_ORIG_TIF}")
    return {"status": "done"}


def build_graph(checkpointer):
    graph = StateGraph(PipelineState)
    graph.add_node("load_data", node_load_data)
    graph.add_node("spatial_split", node_spatial_split)
    graph.add_node("tune_model", node_tune_model)
    graph.add_node("buffer_sensitivity", node_buffer_sensitivity)
    graph.add_node("evaluate", node_evaluate)
    graph.add_node("predict_raster", node_predict_raster)

    graph.add_edge(START, "load_data")
    graph.add_edge("load_data", "spatial_split")
    graph.add_edge("spatial_split", "tune_model")
    graph.add_edge("tune_model", "buffer_sensitivity")
    graph.add_edge("buffer_sensitivity", "evaluate")
    graph.add_edge("evaluate", "predict_raster")
    graph.add_edge("predict_raster", END)

    return graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    invalidate_stale_cache()

    conn = sqlite3.connect(WORKDIR / "checkpoints.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    app = build_graph(checkpointer)

    THREAD_ID = "erosion_rf_regression_run_1"
    config = {"configurable": {"thread_id": THREAD_ID}}

    final_state = app.invoke({"status": "start"}, config=config)
    print("\nPipeline finished:", final_state)