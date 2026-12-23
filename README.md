<h1 align="center">EROSION SUSCEPTIBILITY MAPPING: A STUDY CASE IN TAPANULI TENGAH</h1>
<div align="center">

</div>

## Project Introduction
Soil erosion and slope failure pose a serious threat in the steep-sloped regions of North Sumatra. In November 2025, extreme rainfall caused by Tropical Cyclone Senyar triggered major flooding and landslides across Sumatra; according to the Indonesian National Board for Disaster Management (BNPB), Central Tapanuli Regency was the area most severely affected. This study maps the rates and hazard levels of soil erosion in Central Tapanuli Regency at a 30-meter resolution, utilizing multi-source data up to 2023.


## Key Features ✨
- 🧠 Support for models
- 📊 Multiple evaluation metrics (F1, EM, etc.)
- 🧱 Modular and extensible design
---

## Directory Structure 📂
```
ComoRAG/
├── CloudTest.py                       # Filter area with less cloudy and NDVI clarity
├── export_RUSLE.py                         # Extract data from multiple source to form a tif
├── manager_RUSLE.py                         # Main program using langgraph as flow control and modularity
├── SigProject_RUSLE.py                         # Model and configuration 
├── variogram.py                         # Detecting spatial autocorrelation with macroregional trend removal
├── SHAP.py                         # Test each variable individually to get a grasp of variable importance
├── requirements.txt                     # Dependencies
└── README.md                            # Project documentation
```

---
## Data Preparation & Format 📄
- 📚 **Region Of Interest tif file**: tif file containing bands, for predictor data `bands1`, `bands2`, `etc`

## Quick Start ⚡

### 1. export_RUSLE.py
8 main bands were exported with bilinear resampling and standarization of spatial resampling into 30m the rest of the bands are used only for diagnostic purposes. 

### 2. CloudTest.py
filtering image with exception of if ROI is sits on equator or the area is Cloudy.

### 3. variogram.py
variogram used to compute each data point on all bands to calculate spatial autocorrelation, if ROI have radical transition from coastal into mountain in short range then using macroregional trend removal is the option. the resulted range are being used as the buffer radius and buffer diameter

### 4. manager_RUSLE.py
running the main script SigProject_RUSLE.py with flow control using langgraph and also checkpoint with caching pickle,json and numpy

## Known Issues & TODO 📝

### 🔧 Current Issues
- [ ] **Partial data leakage**: predictor for erosion mapping are derived from information that RUSLE used

### 🚀 Planned Features
- [ ] Support for other country visibility on website and preview of other country
