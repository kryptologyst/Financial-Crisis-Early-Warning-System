"""Test suite for Financial Crisis Early Warning System."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock
import sys
from pathlib import Path

# Add src to path
sys.path.append('src')

from data.generator import CrisisDataGenerator, DataConfig
from features.engineering import FeatureEngineer
from models.classifiers import ModelFactory, ModelTrainer
from evaluation.metrics import CrisisEvaluator
from utils.risk_governance import RiskManager, ModelExplainer
from utils.helpers import set_random_seeds, calculate_performance_metrics


class TestDataGenerator:
    """Test data generation functionality."""
    
    def test_data_config_initialization(self):
        """Test DataConfig initialization."""
        config = DataConfig(n_samples=100, n_crises=10)
        assert config.n_samples == 100
        assert config.n_crises == 10
        assert config.seed == 42
    
    def test_crisis_data_generator(self):
        """Test CrisisDataGenerator."""
        config = DataConfig(n_samples=50, n_crises=5)
        generator = CrisisDataGenerator(config)
        
        features, labels = generator.generate_dataset()
        
        assert len(features) == 50
        assert len(labels) == 50
        assert isinstance(features, pd.DataFrame)
        assert isinstance(labels, pd.Series)
        assert labels.sum() > 0  # Should have some crisis periods
    
    def test_macro_indicators_generation(self):
        """Test macroeconomic indicators generation."""
        config = DataConfig(n_samples=100)
        generator = CrisisDataGenerator(config)
        
        indicators = generator.generate_macro_indicators()
        
        expected_columns = [
            'interest_rate', 'inflation', 'unemployment', 
            'stock_market_performance', 'credit_spread', 
            'market_volatility', 'gdp_growth', 'housing_price_index'
        ]
        
        for col in expected_columns:
            assert col in indicators.columns
            assert not indicators[col].isnull().all()


class TestFeatureEngineering:
    """Test feature engineering functionality."""
    
    def test_feature_engineer_initialization(self):
        """Test FeatureEngineer initialization."""
        engineer = FeatureEngineer(lookback_windows=[3, 6])
        assert engineer.lookback_windows == [3, 6]
        assert engineer.scaler is not None
    
    def test_technical_indicators_creation(self):
        """Test technical indicators creation."""
        # Create sample data
        np.random.seed(42)
        data = pd.DataFrame({
            'interest_rate': np.random.normal(5, 1, 100),
            'inflation': np.random.normal(2, 0.5, 100),
            'unemployment': np.random.normal(4, 1, 100)
        })
        
        engineer = FeatureEngineer(lookback_windows=[3, 6])
        engineered = engineer.create_technical_indicators(data)
        
        # Should have more columns than original
        assert len(engineered.columns) > len(data.columns)
        
        # Check for rolling statistics
        assert any('_ma_3' in col for col in engineered.columns)
        assert any('_std_6' in col for col in engineered.columns)
    
    def test_interaction_features_creation(self):
        """Test interaction features creation."""
        data = pd.DataFrame({
            'interest_rate': [5, 6, 4, 5.5],
            'inflation': [2, 2.5, 1.8, 2.2],
            'unemployment': [4, 5, 3.5, 4.5]
        })
        
        engineer = FeatureEngineer()
        engineered = engineer.create_interaction_features(data)
        
        # Should have interaction features
        assert 'interest_inflation_spread' in engineered.columns
        assert 'interest_unemployment_ratio' in engineered.columns


class TestModels:
    """Test model functionality."""
    
    def test_model_factory(self):
        """Test ModelFactory."""
        # Test logistic regression creation
        model = ModelFactory.create_model('logistic', random_state=42)
        assert model.name == "LogisticRegression"
        assert model.random_state == 42
        
        # Test XGBoost creation
        model = ModelFactory.create_model('xgboost', random_state=42)
        assert model.name == "XGBoost"
        assert model.random_state == 42
    
    def test_model_training(self):
        """Test model training."""
        # Generate sample data
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        trainer = ModelTrainer(random_state=42)
        model = ModelFactory.create_model('logistic', random_state=42)
        
        trained_model = trainer.train_model(model, X, y)
        
        assert trained_model.is_fitted
        assert trained_model.name in trainer.trained_models
    
    def test_model_prediction(self):
        """Test model prediction."""
        # Generate sample data
        np.random.seed(42)
        X_train = np.random.randn(80, 5)
        y_train = np.random.randint(0, 2, 80)
        X_test = np.random.randn(20, 5)
        
        model = ModelFactory.create_model('logistic', random_state=42)
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        
        assert len(predictions) == 20
        assert probabilities.shape == (20, 2)
        assert np.all(predictions >= 0) and np.all(predictions <= 1)


class TestEvaluation:
    """Test evaluation functionality."""
    
    def test_crisis_evaluator_initialization(self):
        """Test CrisisEvaluator initialization."""
        evaluator = CrisisEvaluator()
        assert evaluator.results == {}
    
    def test_ml_metrics_calculation(self):
        """Test ML metrics calculation."""
        evaluator = CrisisEvaluator()
        
        y_true = np.array([0, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 0, 0, 1])
        y_proba = np.array([0.1, 0.9, 0.2, 0.3, 0.8])
        
        metrics = evaluator.calculate_ml_metrics(y_true, y_pred, y_proba)
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'roc_auc' in metrics
        assert 'pr_auc' in metrics
    
    def test_crisis_metrics_calculation(self):
        """Test crisis-specific metrics calculation."""
        evaluator = CrisisEvaluator()
        
        y_true = np.array([0, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 0, 0, 1])
        
        metrics = evaluator.calculate_crisis_metrics(y_true, y_pred)
        
        assert 'hit_rate' in metrics
        assert 'false_alarm_rate' in metrics
        assert 'crisis_detection_rate' in metrics
        assert 'crisis_precision' in metrics


class TestRiskManagement:
    """Test risk management functionality."""
    
    def test_risk_manager_initialization(self):
        """Test RiskManager initialization."""
        risk_manager = RiskManager(confidence_levels=[0.95, 0.99])
        assert risk_manager.confidence_levels == [0.95, 0.99]
        assert risk_manager.risk_limits == {}
    
    def test_var_calculation(self):
        """Test VaR calculation."""
        risk_manager = RiskManager()
        
        returns = np.random.normal(0, 0.02, 1000)
        var_95 = risk_manager.calculate_var(returns, 0.95)
        
        assert isinstance(var_95, float)
        assert var_95 < 0  # VaR should be negative for losses
    
    def test_expected_shortfall_calculation(self):
        """Test Expected Shortfall calculation."""
        risk_manager = RiskManager()
        
        returns = np.random.normal(0, 0.02, 1000)
        es_95 = risk_manager.calculate_expected_shortfall(returns, 0.95)
        
        assert isinstance(es_95, float)
        assert es_95 < 0  # ES should be negative for losses
    
    def test_portfolio_risk_assessment(self):
        """Test portfolio risk assessment."""
        risk_manager = RiskManager()
        
        returns = np.random.normal(0.001, 0.02, 1000)
        risk_metrics = risk_manager.assess_portfolio_risk(returns)
        
        assert 'volatility' in risk_metrics
        assert 'var_95' in risk_metrics
        assert 'es_95' in risk_metrics
        assert 'max_drawdown' in risk_metrics
        assert 'sharpe_ratio' in risk_metrics


class TestUtilities:
    """Test utility functions."""
    
    def test_random_seeds(self):
        """Test random seed setting."""
        set_random_seeds(123)
        # This is hard to test directly, but we can ensure it doesn't raise errors
        assert True
    
    def test_performance_metrics(self):
        """Test performance metrics calculation."""
        returns = np.random.normal(0.001, 0.02, 252)
        metrics = calculate_performance_metrics(returns)
        
        assert 'total_return' in metrics
        assert 'annualized_return' in metrics
        assert 'volatility' in metrics
        assert 'sharpe_ratio' in metrics
        assert 'max_drawdown' in metrics
        assert 'hit_rate' in metrics


class TestIntegration:
    """Test integration between components."""
    
    def test_end_to_end_pipeline(self):
        """Test complete end-to-end pipeline."""
        # Generate data
        config = DataConfig(n_samples=100, n_crises=10)
        generator = CrisisDataGenerator(config)
        features, labels = generator.generate_dataset()
        
        # Engineer features
        engineer = FeatureEngineer()
        engineered_features = engineer.engineer_features(features)
        
        # Prepare features
        X_train, X_test, y_train, y_test, feature_names = engineer.prepare_features(
            engineered_features, labels, test_size=0.2
        )
        
        # Train model
        trainer = ModelTrainer()
        model = ModelFactory.create_model('logistic', random_state=42)
        trained_model = trainer.train_model(model, X_train, y_train)
        
        # Make predictions
        y_pred = trained_model.predict(X_test)
        y_proba = trained_model.predict_proba(X_test)[:, 1]
        
        # Evaluate model
        evaluator = CrisisEvaluator()
        results = evaluator.evaluate_model(
            "test_model", y_test, y_pred, y_proba
        )
        
        # Check results
        assert 'ml_metrics' in results
        assert 'crisis_metrics' in results
        assert 'risk_metrics' in results
        assert 'early_warning_metrics' in results


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
