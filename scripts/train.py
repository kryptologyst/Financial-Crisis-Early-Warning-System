#!/usr/bin/env python3
"""Training script for Financial Crisis Early Warning System."""

import argparse
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import Dict, Any
import warnings
warnings.filterwarnings('ignore')

# Set up deterministic behavior
np.random.seed(42)

# Import our modules
import sys
sys.path.append('src')

from data.generator import CrisisDataGenerator, DataConfig, save_dataset
from features.engineering import FeatureEngineer
from models.classifiers import ModelFactory, ModelTrainer
from evaluation.metrics import CrisisEvaluator


def setup_logging(config: Dict[str, Any]) -> None:
    """Set up logging configuration."""
    log_config = config.get('logging', {})
    
    logging.basicConfig(
        level=getattr(logging, log_config.get('level', 'INFO')),
        format=log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s'),
        handlers=[
            logging.FileHandler(log_config.get('file', 'logs/crisis_warning.log')),
            logging.StreamHandler()
        ]
    )


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def generate_data(config: Dict[str, Any]) -> tuple:
    """Generate synthetic crisis data."""
    logger = logging.getLogger(__name__)
    logger.info("Generating synthetic financial crisis data...")
    
    data_config = DataConfig(**config['data'])
    generator = CrisisDataGenerator(data_config)
    
    features, labels = generator.generate_dataset()
    
    # Save dataset
    save_dataset(features, labels, "data")
    
    logger.info(f"Generated dataset with {len(features)} samples")
    logger.info(f"Crisis periods: {labels.sum()}")
    logger.info(f"Crisis rate: {labels.mean():.2%}")
    
    return features, labels


def engineer_features(features: pd.DataFrame, config: Dict[str, Any]) -> tuple:
    """Engineer features from raw data."""
    logger = logging.getLogger(__name__)
    logger.info("Engineering features...")
    
    feature_config = config['features']
    engineer = FeatureEngineer(
        lookback_windows=feature_config['lookback_windows']
    )
    
    engineered_features = engineer.engineer_features(features)
    
    # Prepare features for training
    X_train, X_test, y_train, y_test, feature_names = engineer.prepare_features(
        engineered_features, 
        features.index.to_series().map(lambda x: 0),  # Dummy labels for now
        test_size=config['training']['test_size'],
        random_state=config['training']['random_state']
    )
    
    logger.info(f"Created {len(feature_names)} engineered features")
    
    return X_train, X_test, y_train, y_test, feature_names, engineer


def train_models(X_train: np.ndarray, y_train: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
    """Train multiple models."""
    logger = logging.getLogger(__name__)
    logger.info("Training models...")
    
    trainer = ModelTrainer(random_state=config['training']['random_state'])
    
    # Train models
    trained_models = trainer.train_multiple_models(
        config['models'],
        X_train, y_train
    )
    
    logger.info(f"Trained {len(trained_models)} models")
    
    return trained_models


def evaluate_models(
    trained_models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Dict[str, Any]
) -> CrisisEvaluator:
    """Evaluate trained models."""
    logger = logging.getLogger(__name__)
    logger.info("Evaluating models...")
    
    evaluator = CrisisEvaluator()
    
    for model_name, model in trained_models.items():
        logger.info(f"Evaluating {model_name}...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Evaluate model
        results = evaluator.evaluate_model(
            model_name,
            y_test,
            y_pred,
            y_proba,
            threshold=config['evaluation']['threshold']
        )
        
        # Print evaluation report
        report = evaluator.create_evaluation_report(model_name)
        logger.info(f"\n{report}")
        
        # Save plots if configured
        if config['evaluation']['save_plots']:
            plots_dir = Path(config['output']['plots_dir'])
            plots_dir.mkdir(parents=True, exist_ok=True)
            
            evaluator.plot_evaluation_curves(
                y_test, y_proba, model_name,
                save_path=str(plots_dir / f"{model_name}_curves.png")
            )
            
            evaluator.plot_confusion_matrix(
                y_test, y_pred, model_name,
                save_path=str(plots_dir / f"{model_name}_confusion.png")
            )
    
    return evaluator


def save_results(
    trained_models: Dict[str, Any],
    evaluator: CrisisEvaluator,
    config: Dict[str, Any]
) -> None:
    """Save trained models and evaluation results."""
    logger = logging.getLogger(__name__)
    logger.info("Saving results...")
    
    # Create output directories
    models_dir = Path(config['output']['models_dir'])
    results_dir = Path(config['output']['results_dir'])
    reports_dir = Path(config['output']['reports_dir'])
    
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    # Save models
    for model_name, model in trained_models.items():
        model_path = models_dir / f"{model_name}.joblib"
        model.save(str(model_path))
        logger.info(f"Saved model: {model_path}")
    
    # Save evaluation results
    results_df = pd.DataFrame({
        model_name: {
            **results['ml_metrics'],
            **results['crisis_metrics'],
            **results.get('risk_metrics', {}),
            **results['early_warning_metrics']
        }
        for model_name, results in evaluator.results.items()
    }).T
    
    results_path = results_dir / "evaluation_results.csv"
    results_df.to_csv(results_path)
    logger.info(f"Saved evaluation results: {results_path}")
    
    # Save detailed reports
    for model_name in evaluator.results.keys():
        report = evaluator.create_evaluation_report(model_name)
        report_path = reports_dir / f"{model_name}_report.txt"
        
        with open(report_path, 'w') as f:
            f.write(report)
        
        logger.info(f"Saved report: {report_path}")


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train Financial Crisis Early Warning System')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to configuration file')
    parser.add_argument('--generate-data', action='store_true',
                       help='Generate new synthetic data')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set up logging
    setup_logging(config)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting Financial Crisis Early Warning System training...")
    logger.info(f"Using configuration: {args.config}")
    
    try:
        # Generate or load data
        if args.generate_data:
            features, labels = generate_data(config)
        else:
            # Try to load existing data
            try:
                features = pd.read_csv('data/macro_indicators.csv', index_col=0, parse_dates=True)
                labels = pd.read_csv('data/crisis_labels.csv', index_col=0, parse_dates=True).squeeze()
                logger.info("Loaded existing dataset")
            except FileNotFoundError:
                logger.info("No existing data found, generating new dataset...")
                features, labels = generate_data(config)
        
        # Engineer features
        X_train, X_test, y_train, y_test, feature_names, engineer = engineer_features(features, config)
        
        # Use actual labels for training
        y_train = labels.iloc[:len(X_train)].values
        y_test = labels.iloc[len(X_train):len(X_train)+len(X_test)].values
        
        # Train models
        trained_models = train_models(X_train, y_train, config)
        
        # Evaluate models
        evaluator = evaluate_models(trained_models, X_test, y_test, config)
        
        # Save results
        save_results(trained_models, evaluator, config)
        
        logger.info("Training completed successfully!")
        
        # Print summary
        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        print(f"Models trained: {len(trained_models)}")
        print(f"Features created: {len(feature_names)}")
        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        print(f"Crisis rate: {labels.mean():.2%}")
        
        # Print best model
        best_model = max(evaluator.results.keys(), 
                        key=lambda x: evaluator.results[x]['ml_metrics']['roc_auc'])
        best_auc = evaluator.results[best_model]['ml_metrics']['roc_auc']
        print(f"Best model: {best_model} (AUC: {best_auc:.4f})")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
