import ee

# region GEE init
PROJECT_ID = 'project id'

try:
    ee.Initialize(project=PROJECT_ID)
except Exception:
    ee.Authenticate()
    ee.Initialize(project=PROJECT_ID)

gaul = ee.FeatureCollection('FAO/GAUL/2025/level2')
roi = gaul.filter(ee.Filter.And(
    ee.Filter.eq('GAUL1_NAME', 'Sumatera Utara'),
    ee.Filter.eq('GAUL2_NAME', 'Tapanuli Tengah')
)).geometry()

roi_buf = roi.buffer(3000)

chirps_daily = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').select('precipitation')
era5 = ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR')
# endregion

# region Config
SCALE = 30
TARGET_CRS = 'EPSG:32647'
EPS = 1e-6
RAINFALL_YEARS = list(range(2019, 2024))     # R and ERA5-Land
ESRI_YEAR = 2023
S2_START = '2023-01-01'
S2_END = '2025-01-01'
CLOUDY_SCENE_MAX = 50
MERIT_CELL_M = 90
ESRI_REMAPPED = True
FLAT_SLOPE_DEG = 1.0
LS_MAX = 50
RAIN_DAY_MM = 1.0
C_ALPHA, C_BETA = 2.0, 1.0                   # NDVI->C (van der Knijff et al. 2000)
P_FACTOR = 1.0                               # no conservation data
NODATA = -9999
RUN_STATS = False
RUN_EXPORT = True

target_proj = ee.Projection(TARGET_CRS).atScale(SCALE)

CHIRPS_PROJ = chirps_daily.first().projection()
ERA5_PROJ = era5.first().projection()
# endregion


# region general func
def to_grid(image, method='bilinear', native=None):
    """Resample to the 30 m target grid.
    Composites made by reducing a collection carry no fixed projection, so for those
    pass `native` to pin the source grid before resampling."""
    if native is not None:
        image = image.setDefaultProjection(native)
    return image.resample(method).reproject(target_proj)
# endregion


# region ESRI class codes
if ESRI_REMAPPED:
    ESRI_CODES = {'water': 1, 'trees': 2, 'flooded_veg': 3, 'crops': 4, 'built': 5,
                  'bare': 6, 'snow': 7, 'clouds': 8, 'rangeland': 9}
else:
    ESRI_CODES = {'water': 1, 'trees': 2, 'flooded_veg': 4, 'crops': 5, 'built': 7,
                  'bare': 8, 'snow': 9, 'clouds': 10, 'rangeland': 11}
# endregion


# region DEM & terrain computed on buffered
dem_raw = ee.Image('NASA/NASADEM_HGT/001').select('elevation').clip(roi_buf)
dem = to_grid(dem_raw, 'bilinear').rename('elevation').toFloat().unmask(0)

slope_deg = ee.Terrain.slope(dem).rename('slope').toFloat()
aspect_deg = ee.Terrain.aspect(dem).toFloat()
slope_rad = slope_deg.multiply(3.14159265359 / 180.0)
sin_slope = slope_rad.sin().max(EPS)
slope_pct = slope_rad.tan().multiply(100.0).rename('slope_pct')

flat = slope_deg.lt(FLAT_SLOPE_DEG)

aspect_rad = aspect_deg.multiply(3.14159265359 / 180.0)
aspect_sin = aspect_rad.sin().where(flat, 0).rename('aspect_sin').toFloat()
aspect_cos = aspect_rad.cos().where(flat, 0).rename('aspect_cos').toFloat()
# endregion


# region DEM curvatures
L_CELL = float(SCALE)

zx_kernel = ee.Kernel.fixed(3, 3, [[0, 0, 0], [-1 / (2 * L_CELL), 0, 1 / (2 * L_CELL)], [0, 0, 0]])
zy_kernel = ee.Kernel.fixed(3, 3, [[0, 1 / (2 * L_CELL), 0], [0, 0, 0], [0, -1 / (2 * L_CELL), 0]])
zxx_kernel = ee.Kernel.fixed(3, 3, [[0, 0, 0], [1 / L_CELL**2, -2 / L_CELL**2, 1 / L_CELL**2], [0, 0, 0]])
zyy_kernel = ee.Kernel.fixed(3, 3, [[0, 1 / L_CELL**2, 0], [0, -2 / L_CELL**2, 0], [0, 1 / L_CELL**2, 0]])
zxy_kernel = ee.Kernel.fixed(3, 3, [[-1 / (4 * L_CELL**2), 0, 1 / (4 * L_CELL**2)],
                                     [0, 0, 0],
                                     [1 / (4 * L_CELL**2), 0, -1 / (4 * L_CELL**2)]])

zx = dem.convolve(zx_kernel).rename('zx')
zy = dem.convolve(zy_kernel).rename('zy')
zxx = dem.convolve(zxx_kernel).rename('zxx')
zyy = dem.convolve(zyy_kernel).rename('zyy')
zxy = dem.convolve(zxy_kernel).rename('zxy')
deriv_stack = ee.Image.cat([zx, zy, zxx, zyy, zxy])

profile_curv = deriv_stack.expression(
    '-(zxx*zx*zx + 2*zxy*zx*zy + zyy*zy*zy) / ((zx*zx + zy*zy + eps) * pow(1 + zx*zx + zy*zy, 1.5))',
    {'zx': zx, 'zy': zy, 'zxx': zxx, 'zyy': zyy, 'zxy': zxy, 'eps': EPS}
).rename('profile_curvature').toFloat()

plan_curv = deriv_stack.expression(
    '-(zxx*zy*zy - 2*zxy*zx*zy + zyy*zx*zx) / pow(zx*zx + zy*zy + eps, 1.5)',
    {'zx': zx, 'zy': zy, 'zxx': zxx, 'zyy': zyy, 'zxy': zxy, 'eps': EPS}
).rename('plan_curvature').toFloat()

profile_curv = profile_curv.where(flat, 0).clamp(-1, 1).rename('profile_curvature')
plan_curv = plan_curv.where(flat, 0).clamp(-1, 1).rename('plan_curvature')
# endregion


# region ESRI land cover
ESRI_ASSET = 'projects/sat-io/open-datasets/landcover/ESRI_Global-LULC_10m_TS'
esri_all = ee.ImageCollection(ESRI_ASSET)

esri_col = esri_all.filterBounds(roi_buf) \
    .filterDate(f'{ESRI_YEAR}-01-01', f'{ESRI_YEAR + 1}-01-01')

lulc10 = esri_col.mosaic().select(0).clip(roi_buf).reproject(crs=TARGET_CRS, scale=10)
lulc_class = lulc10.reduceResolution(reducer=ee.Reducer.mode(), maxPixels=64) \
    .reproject(target_proj).rename('lulc')

# soil loss is not meaningful on built land
land_mask = lulc_class.neq(ESRI_CODES['water']).And(lulc_class.neq(ESRI_CODES['built']))
# endregion


# region RUSLE R
#  P = monthly rainfall (mm), N = rain days, M = max daily rainfall (mm)

def monthly_R(year, month):
    start = ee.Date.fromYMD(year, month, 1)
    d = chirps_daily.filterDate(start, start.advance(1, 'month'))
    P = d.sum().max(EPS)
    N = d.map(lambda i: i.gte(RAIN_DAY_MM)).sum().max(1)
    M = d.max().max(EPS)
    return P.pow(1.21).multiply(N.pow(-0.47)).multiply(M.pow(0.53)).multiply(6.119)

R_annual = ee.ImageCollection(
    [monthly_R(y, m) for y in RAINFALL_YEARS for m in range(1, 13)]
).sum().divide(len(RAINFALL_YEARS)).clip(roi_buf)

R = to_grid(R_annual, 'bilinear', native=CHIRPS_PROJ).rename('R').toFloat()
# endregion


# region RUSLE K factor
# SoilGrids: sand/silt/clay in g/kg, soc in dg/kg

def sg_topsoil(name):
    img = ee.Image(f'projects/soilgrids-isric/{name}_mean')
    b = [f'{name}_0-5cm_mean', f'{name}_5-15cm_mean', f'{name}_15-30cm_mean']
    return (img.select(b[0]).multiply(5)
            .add(img.select(b[1]).multiply(10))
            .add(img.select(b[2]).multiply(15))
            .divide(30))

sand = to_grid(sg_topsoil('sand').clip(roi_buf)).divide(10.0).rename('SAN')
silt = to_grid(sg_topsoil('silt').clip(roi_buf)).divide(10.0).rename('SIL')
clay = to_grid(sg_topsoil('clay').clip(roi_buf)).divide(10.0).rename('CLA')
oc = to_grid(sg_topsoil('soc').clip(roi_buf)).divide(100.0).max(0).rename('C')

k_us = ee.Image.cat([sand, silt, clay, oc]).expression(
    '(0.2 + 0.3*exp(-0.0256*SAN*(1 - SIL/100))) '
    '* pow(SIL/(CLA + SIL + eps), 0.3) '
    '* (1 - 0.25*C/(C + exp(3.72 - 2.95*C))) '
    '* (1 - 0.7*(1 - SAN/100)/((1 - SAN/100) + exp(-5.51 + 22.9*(1 - SAN/100))))',
    {'SAN': sand, 'SIL': silt, 'CLA': clay, 'C': oc, 'eps': EPS}
)
K = k_us.multiply(0.1317).rename('K').toFloat()           # t ha h
# endregion


# region RUSLE LS factor
flow_acc_raw = ee.Image('MERIT/Hydro/v1_0_1').select('upa').clip(roi_buf)   # km^2, outlet cell included
flow_acc = to_grid(flow_acc_raw, 'bilinear')

D = float(MERIT_CELL_M)                                    # flow geometry is at MERIT's 90 m grid
A_in = flow_acc.multiply(1e6).subtract(D ** 2).max(0).toDouble()   # upslope area entering the cell (m^2)

beta = sin_slope.divide(0.0896).divide(sin_slope.pow(0.8).multiply(3.0).add(0.56))
m_exp = beta.divide(beta.add(1.0))
shape_x = aspect_rad.sin().abs().add(aspect_rad.cos().abs())

L_fac = (A_in.add(D ** 2).pow(m_exp.add(1.0)).subtract(A_in.pow(m_exp.add(1.0)))
         .divide(ee.Image.constant(D).pow(m_exp.add(2.0))
                 .multiply(shape_x.pow(m_exp))
                 .multiply(ee.Image.constant(22.13).pow(m_exp))))

S_fac = sin_slope.multiply(10.8).add(0.03).where(
    slope_pct.gte(9.0), sin_slope.multiply(16.8).subtract(0.50))

LS = L_fac.multiply(S_fac).clamp(0, LS_MAX).rename('LS').toFloat()
# endregion


# region RUSLE C
s2_raw = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
          .filterBounds(roi)
          .filterDate(S2_START, S2_END)
          .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', CLOUDY_SCENE_MAX)))

s2_proj = s2_raw.first().select('B4').projection()         # 10 m grid

def mask_s2(img):
    scl = img.select('SCL')
    bad = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10)).Or(scl.eq(11))
    return img.updateMask(bad.Not())

def add_ndvi(img):
    return img.normalizedDifference(['B8', 'B4']).rename('NDVI')

ndvi_med = (s2_raw.map(mask_s2).map(add_ndvi).median()
            .setDefaultProjection(s2_proj))
ndvi30 = ndvi_med.reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(target_proj)

ndvi_c = ndvi30.clamp(0, 0.99)
C = ndvi_c.multiply(-C_ALPHA).divide(ee.Image(C_BETA).subtract(ndvi_c)).exp().rename('C').toFloat()
# endregion


# region RUSLE
soil_loss = (R.multiply(K).multiply(LS).multiply(C).multiply(P_FACTOR)
             .rename('soil_loss').toFloat())               # t/ha/yr
# endregion


# region predictors soil moisture, temperature, ET ~11km
def era5_layer(band, name, scale=1.0, offset=0.0):
    img = era5.filterDate(f'{RAINFALL_YEARS[0]}-01-01', f'{RAINFALL_YEARS[-1] + 1}-01-01') \
        .select(band).mean().multiply(scale).add(offset)
    img = img.setDefaultProjection(ERA5_PROJ).reproject(ERA5_PROJ)

    filled = img.unmask(img.focalMean(2, 'square', 'pixels').reproject(ERA5_PROJ))
    return filled.resample('bilinear').reproject(target_proj).clip(roi_buf).rename(name).toFloat()

soil_moisture = era5_layer('volumetric_soil_water_layer_1', 'soil_moisture')
temperature = era5_layer('temperature_2m', 'temperature', offset=-273.15)
et = era5_layer('total_evaporation_sum', 'et', scale=-12000.0)
# endregion


# region band lists
PREDICTOR_BANDS = ['elevation', 'aspect_sin', 'aspect_cos',
                   'plan_curvature', 'profile_curvature',
                   'soil_moisture', 'temperature', 'et']
TARGET_BAND = 'soil_loss'
DIAGNOSTIC_BANDS = ['diag_slope', 'diag_R', 'diag_K', 'diag_LS', 'diag_C']

diag_stack = ee.Image.cat([
    slope_deg.rename('diag_slope'), R.rename('diag_R'), K.rename('diag_K'),
    LS.rename('diag_LS'), C.rename('diag_C'),
])
# endregion


# region sanity stats
# if RUN_STATS:
#     masked_loss = soil_loss.updateMask(land_mask)
#     pct = masked_loss.reduceRegion(
#         reducer=ee.Reducer.percentile([5, 25, 50, 75, 95, 99]),
#         geometry=roi, scale=250, maxPixels=int(1e9), bestEffort=True).getInfo()
#     print('soil_loss percentiles (t/ha/yr):', pct)
#     med = ee.Image.cat([R, K, LS, C]).updateMask(land_mask).reduceRegion(
#         reducer=ee.Reducer.median(),
#         geometry=roi, scale=250, maxPixels=int(1e9), bestEffort=True).getInfo()
#     print('median R, K, LS, C:', med)
# # endregion


# region extract
raster_stack = ee.Image.cat([
    dem, aspect_sin, aspect_cos, plan_curv, profile_curv,
    soil_moisture, temperature, et,
    soil_loss,
    diag_stack,
]).select(PREDICTOR_BANDS + [TARGET_BAND] + DIAGNOSTIC_BANDS) \
    .toFloat().updateMask(land_mask).clip(roi).unmask(NODATA)

task = ee.batch.Export.image.toDrive(
    image=raster_stack,
    description='Tapanuli_Tengah_RUSLE_30m',
    folder='GEE_Exports',
    fileNamePrefix='tapanuli_tengah_rusle_30m',
    scale=SCALE,
    crs=TARGET_CRS,
    region=roi,
    maxPixels=int(1e9),
    fileFormat='GeoTIFF',
    formatOptions={'noData': NODATA},
)
# endregion


if RUN_EXPORT:
    task.start()
    print('Export started:', task.id)
    print('Predictors :', PREDICTOR_BANDS)
    print('Target     :', TARGET_BAND)
    print('Diagnostics:', DIAGNOSTIC_BANDS)