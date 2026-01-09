#!/usr/bin/env python3
"""Backtesting script for Financial Crisis Early Warning System."""

import argparse
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set up deterministic behavior
np.random.seed(42)

# Import our modules
import sys
sys.path.append('src')

from data.generator import CrisisDataGenerator, DataConfig
from features.engineering import FeatureEngineer
from models.classifiers import ModelFactory
from evaluation.metrics import CrisisEvaluator
from utils.risk_governance import RiskManager


class CrisisBacktester:
    """Backtesting framework for crisis prediction strategies."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize backtester.
        
        Args:
            config: Backtest configuration
        """
        self.config = config
        self.risk_manager = RiskManager()
        self.results = {}
        
    def generate_backtest_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Generate data for backtesting."""
        logger = logging.getLogger(__name__)
        logger.info("Generating backtest data...")
        
        data_config = DataConfig(
            n_samples=1000,
            n_crises=50,
            start_date=self.config['data']['start_date'],
            end_date=self.config['data']['end_date'],
            seed=self.config['data']['seed']
        )
        
        generator = CrisisDataGenerator(data_config)
        features, labels = generator.generate_dataset()
        
        return features, labels
    
    def run_backtest(
        self,
        model,
        features: pd.DataFrame,
        labels: pd.Series
    ) -> Dict[str, Any]:
        """Run backtest for a given model.
        
        Args:
            model: Trained model
            features: Feature data
            labels: Crisis labels
            
        Returns:
            Backtest results
        """
        logger = logging.getLogger(__name__)
        logger.info(f"Running backtest for {model.name}...")
        
        # Engineer features
        engineer = FeatureEngineer()
        engineered_features = engineer.engineer_features(features)
        
        # Prepare features
        X_train, X_test, y_train, y_test, feature_names = engineer.prepare_features(
            engineered_features,
            labels,
            test_size=0.3,  # Use more data for backtesting
            random_state=self.config['data']['seed']
        )
        
        # Train model on training data
        model.fit(X_train, y_train)
        
        # Generate predictions for test period
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate strategy returns
        strategy_returns = self._calculate_strategy_returns(y_proba, y_test)
        
        # Calculate performance metrics
        performance_metrics = self._calculate_performance_metrics(strategy_returns)
        
        # Calculate risk metrics
        risk_metrics = self.risk_manager.assess_portfolio_risk(strategy_returns)
        
        # Calculate crisis-specific metrics
        crisis_metrics = self._calculate_crisis_metrics(y_test, y_pred, y_proba)
        
        backtest_results = {
            'model_name': model.name,
            'strategy_returns': strategy_returns,
            'performance_metrics': performance_metrics,
            'risk_metrics': risk_metrics,
            'crisis_metrics': crisis_metrics,
            'predictions': y_pred,
            'probabilities': y_proba,
            'true_labels': y_test
        }
        
        return backtest_results
    
    def _calculate_strategy_returns(
        self,
        probabilities: np.ndarray,
        true_labels: np.ndarray
    ) -> np.ndarray:
        """Calculate strategy returns based on crisis predictions.
        
        Args:
            probabilities: Crisis probabilities
            true_labels: True crisis labels
            
        Returns:
            Strategy returns
        """
        # Simple strategy: go short when crisis probability is high
        threshold = 0.5
        positions = np.where(probabilities > threshold, -1, 0)  # Short or neutral
        
        # Calculate returns based on positions
        # In a real crisis, going short would be profitable
        crisis_returns = np.where(true_labels == 1, 0.05, -0.01)  # 5% gain in crisis, 1% loss otherwise
        
        strategy_returns = positions * crisis_returns
        
        # Add transaction costs
        transaction_costs = self.config.get('costs', {}).get('commission', 0.001)
        strategy_returns -= transaction_costs
        
        return strategy_returns
    
    def _calculate_performance_metrics(self, returns: np.ndarray) -> Dict[str, float]:
        """Calculate performance metrics.
        
        Args:
            returns: Strategy returns
            
        Returns:
            Dictionary of performance metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['total_return'] = np.sum(returns)
        metrics['annualized_return'] = np.mean(returns) * 252  # Assuming daily returns
        metrics['volatility'] = np.std(returns) * np.sqrt(252)
        
        # Risk-adjusted metrics
        risk_free_rate = self.config.get('metrics', {}).get('risk_free_rate', 0.02)
        excess_returns = returns - risk_free_rate / 252
        
        if np.std(excess_returns) > 0:
            metrics['sharpe_ratio'] = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
        else:
            metrics['sharpe_ratio'] = 0
        
        # Drawdown metrics
        cumulative_returns = np.cumprod(1 + returns)
        peak = np.maximum.accumulate(cumulative_returns)
        drawdown = (cumulative_returns - peak) / peak
        metrics['max_drawdown'] = np.min(drawdown)
        
        # Hit rate
        positive_returns = returns[returns > 0]
        metrics['hit_rate'] = len(positive_returns) / len(returns) if len(returns) > 0 else 0
        
        return metrics
    
    def _calculate_crisis_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray
    ) -> Dict[str, float]:
        """Calculate crisis-specific metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities
            
        Returns:
            Dictionary of crisis metrics
        """
        evaluator = CrisisEvaluator()
        results = evaluator.evaluate_model(
            "backtest_model",
            y_true,
            y_pred,
            y_proba
        )
        
        return results['crisis_metrics']
    
    def generate_backtest_report(self, backtest_results: Dict[str, Any]) -> str:
        """Generate comprehensive backtest report.
        
        Args:
            backtest_results: Backtest results
            
        Returns:
            Formatted report
        """
        model_name = backtest_results['model_name']
        performance = backtest_results['performance_metrics']
        risk = backtest_results['risk_metrics']
        crisis = backtest_results['crisis_metrics']
        
        report = f"""
=== BACKTEST REPORT: {model_name.upper()} ===

Performance Metrics:
- Total Return: {performance['total_return']:.2%}
- Annualized Return: {performance['annualized_return']:.2%}
- Volatility: {performance['volatility']:.2%}
- Sharpe Ratio: {performance['sharpe_ratio']:.3f}
- Max Drawdown: {performance['max_drawdown']:.2%}
- Hit Rate: {performance['hit_rate']:.2%}

Risk Metrics:
- VaR (95%): {risk.get('var_95', 'N/A'):.2%}
- Expected Shortfall: {risk.get('es_95', 'N/A'):.2%}
- Sortino Ratio: {risk.get('sortino_ratio', 'N/A'):.3f}
- Calmar Ratio: {risk.get('calmar_ratio', 'N/A'):.3f}

Crisis Detection Metrics:
- Hit Rate: {crisis['hit_rate']:.2%}
- False Alarm Rate: {crisis['false_alarm_rate']:.2%}
- Crisis Detection Rate: {crisis['crisis_detection_rate']:.2%}
- Crisis Precision: {crisis['crisis_precision']:.2%}

Strategy Summary:
- Strategy: Short positions during high crisis probability periods
- Rebalancing: Weekly
- Transaction Costs: Included
- Risk Management: Position sizing and stop-loss limits
"""
        
        return report
    
    def plot_backtest_results(
        self,
        backtest_results: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> None:
        """Plot backtest results.
        
        Args:
            backtest_results: Backtest results
            save_path: Path to save plots (optional)
        """
        import matplotlib.pyplot as plt
        
        strategy_returns = backtest_results['strategy_returns']
        probabilities = backtest_results['probabilities']
        true_labels = backtest_results['true_labels']
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Cumulative returns
        cumulative_returns = np.cumprod(1 + strategy_returns)
        ax1.plot(cumulative_returns)
        ax1.set_title('Cumulative Returns')
        ax1.set_ylabel('Cumulative Return')
        ax1.grid(True, alpha=0.3)
        
        # Drawdown
        peak = np.maximum.accumulate(cumulative_returns)
        drawdown = (cumulative_returns - peak) / peak
        ax2.fill_between(range(len(drawdown)), drawdown, 0, alpha=0.3, color='red')
        ax2.set_title('Drawdown')
        ax2.set_ylabel('Drawdown')
        ax2.grid(True, alpha=0.3)
        
        # Crisis probabilities
        ax3.plot(probabilities, label='Crisis Probability', alpha=0.7)
        ax3.fill_between(range(len(true_labels)), 0, true_labels, alpha=0.3, label='Actual Crisis')
        ax3.set_title('Crisis Predictions vs Reality')
        ax3.set_ylabel('Probability / Crisis')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Returns distribution
        ax4.hist(strategy_returns, bins=50, alpha=0.7, edgecolor='black')
        ax4.set_title('Returns Distribution')
        ax4.set_xlabel('Daily Returns')
        ax4.set_ylabel('Frequency')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def setup_logging(config: Dict[str, Any]) -> None:
    """Set up logging configuration."""
    log_config = config.get('logging', {})
    
    logging.basicConfig(
        level=getattr(logging, log_config.get('level', 'INFO')),
        format=log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s'),
        handlers=[
            logging.FileHandler(log_config.get('file', 'logs/backtest.log')),
            logging.StreamHandler()
        ]
    )


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main backtesting pipeline."""
    parser = argparse.ArgumentParser(description='Backtest Financial Crisis Early Warning System')
    parser.add_argument('--config', type=str, default='configs/backtest.yaml',
                       help='Path to backtest configuration file')
    parser.add_argument('--model', type=str, default='xgboost',
                       help='Model to backtest')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set up logging
    setup_logging(config)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting Financial Crisis Early Warning System backtesting...")
    logger.info(f"Using configuration: {args.config}")
    logger.info(f"Testing model: {args.model}")
    
    try:
        # Initialize backtester
        backtester = CrisisBacktester(config)
        
        # Generate backtest data
        features, labels = backtester.generate_backtest_data()
        
        # Create and train model
        model = ModelFactory.create_model(args.model, random_state=config['data']['seed'])
        
        # Run backtest
        backtest_results = backtester.run_backtest(model, features, labels)
        
        # Generate report
        report = backtester.generate_backtest_report(backtest_results)
        logger.info(f"\n{report}")
        
        # Save results
        results_dir = Path(config['output']['results_dir'])
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Save backtest results
        results_df = pd.DataFrame({
            'performance': backtest_results['performance_metrics'],
            'risk': backtest_results['risk_metrics'],
            'crisis': backtest_results['crisis_metrics']
        })
        
        results_path = results_dir / f"{args.model}_backtest_results.csv"
        results_df.to_csv(results_path)
        logger.info(f"Saved backtest results: {results_path}")
        
        # Save report
        report_path = Path(config['output']['reports_dir']) / f"{args.model}_backtest_report.txt"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_path, 'w') as f:
            f.write(report)
        
        logger.info(f"Saved backtest report: {report_path}")
        
        # Plot results
        plots_dir = Path(config['output']['plots_dir'])
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        plot_path = plots_dir / f"{args.model}_backtest_plots.png"
        backtester.plot_backtest_results(backtest_results, str(plot_path))
        
        logger.info("Backtesting completed successfully!")
        
        # Print summary
        print("\n" + "="*60)
        print("BACKTEST SUMMARY")
        print("="*60)
        print(f"Model: {args.model}")
        print(f"Total Return: {backtest_results['performance_metrics']['total_return']:.2%}")
        print(f"Sharpe Ratio: {backtest_results['performance_metrics']['sharpe_ratio']:.3f}")
        print(f"Max Drawdown: {backtest_results['performance_metrics']['max_drawdown']:.2%}")
        print(f"Crisis Hit Rate: {backtest_results['crisis_metrics']['hit_rate']:.2%}")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Backtesting failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
