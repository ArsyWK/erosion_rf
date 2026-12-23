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

## Installation & Environment 🛠️
1. **Python version**: Python 3.10 or above recommended
```bash
pip install -r requirements.txt
```
---

## Data Preparation & Format 📄
- 📚 **Region Of Interest tif file**: tif file containing bands, for predictor data `bands1`, `bands2`, `etc`

## Quick Start ⚡

### 1. export_RUSLE.py

## Known Issues & TODO 📝

### 🔧 Current Issues
- [ ] **Remote Embedding Model Tokenizer Issue**: When using remote vLLM-deployed embedding models, fails due to missing local model files. Need to support local tokenizer for remote embedding models.

### 🚀 Planned Features
- [ ] Support for more embedding model providers (Azure OpenAI, etc.)
