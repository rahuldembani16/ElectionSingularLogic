# Election Prediction System

## Overview

Advanced AI/ML-powered election prediction system with two modes:
1. **Real-time Prediction**: Predict final results as votes stream in during election night
2. **Future Election Prediction**: Predict next election based on historical patterns

## Technologies Used

| Component | Technology |
|-----------|------------|
| Deep Learning | PyTorch (Temporal Fusion Transformer, LSTM) |
| Gradient Boosting | XGBoost |
| Data Processing | Pandas, NumPy |
| API | FastAPI |
| Dashboard | Plotly Dash |
| Ensemble | Meta-learner with weighted averaging |

## Quick Start

```bash
# Activate environment
cd /data/rahul/RahulResearchProjects/ElectionSingularLogic
source env/bin/activate

# Install dependencies (if needed)
pip install pandas numpy openpyxl xgboost lightgbm torch fastapi uvicorn dash plotly

# 1. Real-time prediction simulation
python election_predictor/scripts/simulate_realtime.py

# 2. Train future election predictor
python election_predictor/scripts/train_future_predictor.py

# 3. Start dashboard
python election_predictor/dashboard/app.py
```

## Project Structure

```
election_predictor/
├── src/
│   ├── data_loader.py              # Single election loader
│   ├── multi_year_loader.py        # Multi-year temporal loader
│   ├── feature_engineering.py      # Feature creation
│   └── models/
│       ├── baseline.py             # Simple predictors
│       ├── gradient_boosting.py    # XGBoost/LightGBM
│       ├── lstm_predictor.py       # Bidirectional LSTM
│       ├── temporal_fusion_transformer.py  # TFT (state-of-the-art)
│       └── ensemble.py             # Meta-learner ensemble
├── scripts/
│   ├── generate_synthetic_data.py  # Create historical data
│   ├── simulate_realtime.py        # Real-time simulation
│   └── train_future_predictor.py   # Train future predictor
├── api/
│   └── main.py                     # FastAPI endpoints
└── dashboard/
    └── app.py                      # Plotly Dash UI
```

## Model Performance

### Real-time Prediction (2024)
| Time | Reporting % | MAE |
|------|-------------|-----|
| +60m | 15.5% | 0.26% |
| +120m | 54.3% | **0.08%** |

### Future Prediction
| Test Year | MAE (top 8) |
|-----------|-------------|
| 2024 | 2.10% |

### 2025 Prediction
| Rank | Party | Predicted % |
|------|-------|-------------|
| 1 | ΝΕΑ ΔΗΜΟΚΡΑΤΙΑ | 33.64% |
| 2 | ΣΥΡΙΖΑ-ΠΣ | 21.43% |
| 3 | ΠΑΣΟΚ | 10.81% |
| 4 | ΚΚΕ | 8.81% |
| 5 | ΕΛΛΗΝΙΚΗ ΛΥΣΗ | 7.09% |

## Replacing Synthetic Data with Real Data

When you have real historical election data:

1. **Format**: Create Excel files matching current structure:
   - `election_dataset_YYYY.xlsx` with sheets: TM, Group Results, Group Results Details, Group Final Results

2. **Location**: Place in `dataset/historical/` folder

3. **Retrain**:
```bash
python election_predictor/scripts/train_future_predictor.py train
```

4. **Predict**:
```bash
python election_predictor/scripts/train_future_predictor.py predict 2026
```

## License

MIT
