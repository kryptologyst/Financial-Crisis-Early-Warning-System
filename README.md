# Financial Crisis Early Warning System

## DISCLAIMER
**This is a research and educational demonstration only. This system is NOT intended for investment advice or real-world financial decision making. All predictions, backtests, and analyses are hypothetical and may be inaccurate. Past performance does not guarantee future results. Always consult qualified financial professionals before making investment decisions.**

## Overview
A comprehensive early warning system for detecting signs of impending financial crises using advanced machine learning techniques. This system analyzes macroeconomic indicators, market conditions, and systemic risk factors to provide probabilistic assessments of crisis likelihood.

## Features
- **Advanced ML Models**: Logistic Regression, XGBoost, LightGBM, Random Forest, and ensemble methods
- **Comprehensive Indicators**: Interest rates, inflation, unemployment, market volatility, credit spreads, GDP growth, and housing prices
- **Time Series Analysis**: Proper temporal validation with expanding/rolling windows
- **Risk Assessment**: VaR, Expected Shortfall, and stress testing capabilities
- **Explainability**: SHAP values and feature importance analysis
- **Interactive Demo**: Streamlit-based visualization and analysis interface
- **Backtesting**: Comprehensive backtesting framework with realistic transaction costs
- **Governance**: Model registry, audit trails, and compliance framework

## Quick Start

### Installation
```bash
# Clone the repository
git clone https://github.com/kryptologyst/Financial-Crisis-Early-Warning-System.git
cd Financial-Crisis-Early-Warning-System

# Install dependencies
pip install -r requirements.txt
```

### Generate Data and Train Models
```bash
# Generate synthetic data and train models
python scripts/train.py --config configs/default.yaml --generate-data
```

### Run Backtesting
```bash
# Run backtest on trained models
python scripts/backtest.py --config configs/backtest.yaml --model xgboost
```

### Launch Interactive Demo
```bash
# Start Streamlit demo
streamlit run demo/app.py
```

## Project Structure
```
├── src/                    # Source code
│   ├── data/              # Data processing modules
│   │   └── generator.py   # Synthetic data generation
│   ├── features/          # Feature engineering
│   │   └── engineering.py # Feature creation and selection
│   ├── models/            # ML models
│   │   └── classifiers.py # Model implementations
│   ├── evaluation/        # Evaluation metrics
│   │   └── metrics.py    # Comprehensive evaluation
│   ├── backtest/          # Backtesting framework
│   └── utils/             # Utility functions
│       └── risk_governance.py # Risk management and governance
├── configs/               # Configuration files
│   ├── default.yaml       # Default training config
│   └── backtest.yaml      # Backtesting config
├── scripts/               # Training and evaluation scripts
│   ├── train.py           # Model training script
│   └── backtest.py        # Backtesting script
├── demo/                  # Streamlit demo application
│   └── app.py             # Main demo app
├── tests/                 # Unit tests
├── assets/                # Generated plots and results
├── data/                  # Data storage
├── models/                # Trained models
├── results/               # Evaluation results
└── logs/                  # Log files
```

## Data Schema
The system expects the following data structure:
- **macro_indicators.csv**: Economic indicators with datetime index
- **crisis_labels.csv**: Historical crisis periods and severity

### Economic Indicators
- Interest Rate (%)
- Inflation Rate (%)
- Unemployment Rate (%)
- Stock Market Performance (%)
- Credit Spread (%)
- Market Volatility (VIX-like)
- GDP Growth (%)
- Housing Price Index

## Model Architecture

### Feature Engineering
- **Technical Indicators**: Rolling statistics, momentum, rate of change
- **Interaction Features**: Cross-indicator relationships
- **Regime Features**: Volatility and economic stress regimes
- **Lag Features**: Historical values for key indicators

### Models
1. **Logistic Regression**: Baseline linear model
2. **Random Forest**: Ensemble of decision trees
3. **XGBoost**: Gradient boosting with regularization
4. **LightGBM**: Fast gradient boosting
5. **Ensemble**: Voting classifier combining multiple models

### Evaluation Metrics
- **ML Metrics**: Accuracy, Precision, Recall, F1-Score, ROC AUC, PR AUC
- **Financial Metrics**: Hit Rate, Lead Time, False Alarm Rate
- **Risk Metrics**: VaR, Expected Shortfall, Maximum Drawdown, Sharpe Ratio

## Configuration
Models and experiments are configured via YAML files in the `configs/` directory.

### Key Parameters
- Data sources and preprocessing
- Model hyperparameters
- Evaluation windows and metrics
- Risk management settings
- Transaction costs and slippage

## Risk Management
- **Position Sizing**: Configurable position limits
- **Stop Loss**: Automatic stop-loss mechanisms
- **Risk Limits**: VaR and drawdown limits
- **Monitoring**: Real-time risk metric tracking

## Explainability
- **Feature Importance**: Model-specific importance rankings
- **SHAP Values**: Individual prediction explanations
- **Waterfall Plots**: Step-by-step prediction breakdown
- **Summary Plots**: Global feature impact analysis

## Governance Framework
- **Model Registry**: Centralized model tracking
- **Audit Trail**: Complete action logging
- **Validation**: Performance threshold checking
- **Model Cards**: Comprehensive model documentation

## Backtesting Framework
- **Realistic Costs**: Commission, slippage, and borrow costs
- **Risk Management**: Position sizing and stop-loss
- **Performance Metrics**: Comprehensive return analysis
- **Crisis Detection**: Early warning effectiveness

## Interactive Demo Features
- **Data Analysis**: Economic indicator visualization
- **Model Training**: Interactive model comparison
- **Predictions**: Real-time crisis probability assessment
- **Risk Assessment**: Comprehensive risk monitoring dashboard

## Usage Examples

### Training Multiple Models
```python
from src.models.classifiers import ModelFactory, ModelTrainer
from src.data.generator import CrisisDataGenerator, DataConfig

# Generate data
config = DataConfig(n_samples=1000, n_crises=50)
generator = CrisisDataGenerator(config)
features, labels = generator.generate_dataset()

# Train models
trainer = ModelTrainer()
models_to_train = [
    {'type': 'logistic', 'random_state': 42},
    {'type': 'xgboost', 'random_state': 42, 'n_estimators': 100},
    {'type': 'lightgbm', 'random_state': 42, 'n_estimators': 100}
]

trained_models = trainer.train_multiple_models(models_to_train, X_train, y_train)
```

### Risk Assessment
```python
from src.utils.risk_governance import RiskManager

# Initialize risk manager
risk_manager = RiskManager(confidence_levels=[0.95, 0.99])

# Calculate risk metrics
risk_metrics = risk_manager.assess_portfolio_risk(returns)

# Check risk limits
violations = risk_manager.check_risk_limits(risk_metrics)
```

### Model Explanation
```python
from src.utils.risk_governance import ModelExplainer

# Initialize explainer
explainer = ModelExplainer()

# Get feature importance
importance_df = explainer.get_feature_importance(model, feature_names)

# Explain individual prediction
explanation = explainer.explain_prediction(model, X, feature_names, sample_idx=0)
```

## Contributing
This is a research project. Contributions should focus on:
- Improving model accuracy and robustness
- Adding new economic indicators
- Enhancing explainability features
- Expanding backtesting capabilities
- Improving risk management tools

## Development Setup
```bash
# Install development dependencies
pip install -r requirements.txt

# Run tests
pytest tests/

# Format code
black src/ scripts/ demo/
ruff check src/ scripts/ demo/

# Type checking
mypy src/
```

## License
This project is for educational and research purposes only.

## Citation
If you use this system in your research, please cite:
```
Financial Crisis Early Warning System
Educational and Research Demonstration
Not for Investment Advice
```

## Support
For questions or issues:
1. Check the documentation
2. Review the example scripts
3. Examine the demo application
4. Consult the configuration files

## Changelog
- v1.0.0: Initial release with comprehensive ML pipeline
- Added multiple model types and ensemble methods
- Implemented risk management and governance framework
- Created interactive Streamlit demo
- Added backtesting framework with realistic costs
# Financial-Crisis-Early-Warning-System
