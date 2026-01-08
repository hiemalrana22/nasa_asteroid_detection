# NASA Asteroid Hazard Prediction

**Author:** Hiemal Rana  
**License:** MIT

This project is part of my data science portfolio demonstrating end-to-end ML pipeline development for safety-critical applications.

## Quick Links
- [Full Documentation](README.md)
- [Kaggle Dataset](https://www.kaggle.com/datasets/sakhawat18/asteroid-dataset)

## Key Features
- 🎯 99.99% ROC-AUC with XGBoost
- 🔬 Physics-inspired feature engineering
- 📊 Comprehensive EDA and visualizations
- 🔍 SHAP-based model explainability
- ⚖️ Advanced class imbalance handling

## Quick Start
```bash
# Clone and setup
git clone <your-repo-url>
cd nasa-asteroid

# Install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download data from Kaggle and place in data/asteroids.csv

# Run pipeline
python3 pipeline.py --data data/asteroids.csv --reports reports
```

## Results
Best model: **XGBoost** with 0.9999 ROC-AUC on 938K+ asteroids.

See [README.md](README.md) for complete documentation.
