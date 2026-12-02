import ee
import pandas as pd

PROJECT_ID = 'sigarsy'

try:
    ee.Initialize(project=PROJECT_ID)
except Exception:
    ee.Authenticate()
    ee.Initialize(project=PROJECT_ID)

# region config
S2_START = '2023-01-01'
S2_END = '2025-01-01'
THRESHOLDS = [20, 30, 50, 70, 100]
REFERENCE_T = 50
MIN_OBS = 5
DIFF_NDVI = 0.05
STATS_SCALE = 100
MASK_SEA = True
OUT_CSV = 'cloud_threshold_check.csv'
# endregion

gaul = ee.FeatureCollection('FAO/GAUL/2025/level2')
roi = gaul.filter(ee.Filter.And(
    ee.Filter.eq('GAUL1_NAME', 'Sumatera Utara'),
    ee.Filter.eq('GAUL2_NAME', 'Tapanuli Tengah')
)).geometry()

s2_all = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
          .filterBounds(roi)
          .filterDate(S2_START, S2_END))

land = ee.Image('NASA/NASADEM_HGT/001').select('elevation').gt(0) if MASK_SEA else ee.Image(1)


# region helpers
def mask_s2(img):
    scl = img.select('SCL')
    bad = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10)).Or(scl.eq(11))
    return img.updateMask(bad.Not())


def add_ndvi(img):
    return img.normalizedDifference(['B8', 'B4']).rename('NDVI')


def collection_at(t):
    return s2_all.filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', t)).map(mask_s2)


def ndvi_median(t):
    return collection_at(t).map(add_ndvi).median()


ndvi_ref = ndvi_median(REFERENCE_T)
REDUCE_KW = dict(geometry=roi, scale=STATS_SCALE, maxPixels=int(1e9), bestEffort=True)


def run_stats(t):
    count = collection_at(t).select('B4').count().rename('n_clear').updateMask(land)

    pct_mean = ee.Reducer.percentile([5, 25, 50, 75, 95]).combine(ee.Reducer.mean(), sharedInputs=True)
    s_count = count.reduceRegion(reducer=pct_mean, **REDUCE_KW)

    flags = ee.Image.cat([count.lt(MIN_OBS).rename('share_lt_min'),
                          count.eq(0).rename('share_no_obs')])
    s_flags = flags.reduceRegion(reducer=ee.Reducer.mean(), **REDUCE_KW)

    diff = ndvi_median(t).subtract(ndvi_ref).abs().rename('ndvi_absdiff').updateMask(land)
    diff_stack = ee.Image.cat([diff, diff.gt(DIFF_NDVI).rename('share_diff_gt')])
    s_diff = diff_stack.reduceRegion(reducer=ee.Reducer.mean(), **REDUCE_KW)

    return s_count.combine(s_flags).combine(s_diff).getInfo()
# endregion


# region run
rows = []
for t in THRESHOLDS:
    n_scenes = s2_all.filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', t)).size().getInfo()
    if n_scenes == 0:
        print(f'threshold {t}: no scenes, skipped')
        continue
    s = run_stats(t)
    rows.append({
        'threshold': t,
        'n_scenes': n_scenes,
        'obs_p5': s.get('n_clear_p5'),
        'obs_p25': s.get('n_clear_p25'),
        'obs_median': s.get('n_clear_p50'),
        'obs_p75': s.get('n_clear_p75'),
        'obs_p95': s.get('n_clear_p95'),
        'obs_mean': s.get('n_clear_mean'),
        'share_lt_min': s.get('share_lt_min'),
        'share_no_obs': s.get('share_no_obs'),
        'ndvi_absdiff': s.get('ndvi_absdiff'),
        'share_diff_gt': s.get('share_diff_gt'),
    })
    print(f'threshold {t}: {n_scenes} scenes done')

table = pd.DataFrame(rows)
print(f'\nPeriod {S2_START} to {S2_END}, MIN_OBS={MIN_OBS}, reference threshold={REFERENCE_T}, '
      f'NDVI diff cut-off={DIFF_NDVI}')
print(table.round(3).to_string(index=False))
table.to_csv(OUT_CSV, index=False)
print(f'\nSaved {OUT_CSV}')
# endregion