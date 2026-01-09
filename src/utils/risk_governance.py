"""Risk management and explainability module for Financial Crisis Early Warning System."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Optional SHAP for explainability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not available. Explainability features will be limited.")


class RiskManager:
    """Risk management and monitoring for crisis prediction."""
    
    def __init__(self, confidence_levels: List[float] = [0.95, 0.99]):
        """Initialize risk manager.
        
        Args:
            confidence_levels: Confidence levels for risk calculations
        """
        self.confidence_levels = confidence_levels
        self.risk_limits = {}
        self.alert_thresholds = {}
        
    def set_risk_limits(self, limits: Dict[str, float]) -> None:
        """Set risk limits for monitoring.
        
        Args:
            limits: Dictionary of risk limits
        """
        self.risk_limits = limits
        
    def set_alert_thresholds(self, thresholds: Dict[str, float]) -> None:
        """Set alert thresholds for risk monitoring.
        
        Args:
            thresholds: Dictionary of alert thresholds
        """
        self.alert_thresholds = thresholds
    
    def calculate_var(self, returns: np.ndarray, confidence_level: float = 0.95) -> float:
        """Calculate Value at Risk (VaR).
        
        Args:
            returns: Array of returns
            confidence_level: Confidence level for VaR
            
        Returns:
            VaR value
        """
        return np.percentile(returns, (1 - confidence_level) * 100)
    
    def calculate_expected_shortfall(self, returns: np.ndarray, confidence_level: float = 0.95) -> float:
        """Calculate Expected Shortfall (Conditional VaR).
        
        Args:
            returns: Array of returns
            confidence_level: Confidence level for ES
            
        Returns:
            Expected Shortfall value
        """
        var = self.calculate_var(returns, confidence_level)
        tail_returns = returns[returns <= var]
        return np.mean(tail_returns) if len(tail_returns) > 0 else var
    
    def calculate_max_drawdown(self, cumulative_returns: np.ndarray) -> float:
        """Calculate maximum drawdown.
        
        Args:
            cumulative_returns: Array of cumulative returns
            
        Returns:
            Maximum drawdown
        """
        peak = np.maximum.accumulate(cumulative_returns)
        drawdown = (cumulative_returns - peak) / peak
        return np.min(drawdown)
    
    def calculate_sharpe_ratio(self, returns: np.ndarray, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio.
        
        Args:
            returns: Array of returns
            risk_free_rate: Risk-free rate
            
        Returns:
            Sharpe ratio
        """
        excess_returns = returns - risk_free_rate
        return np.mean(excess_returns) / np.std(excess_returns) if np.std(excess_returns) > 0 else 0
    
    def calculate_sortino_ratio(self, returns: np.ndarray, risk_free_rate: float = 0.02) -> float:
        """Calculate Sortino ratio.
        
        Args:
            returns: Array of returns
            risk_free_rate: Risk-free rate
            
        Returns:
            Sortino ratio
        """
        excess_returns = returns - risk_free_rate
        downside_returns = excess_returns[excess_returns < 0]
        downside_deviation = np.std(downside_returns) if len(downside_returns) > 0 else 0
        
        return np.mean(excess_returns) / downside_deviation if downside_deviation > 0 else 0
    
    def calculate_calmar_ratio(self, returns: np.ndarray) -> float:
        """Calculate Calmar ratio.
        
        Args:
            returns: Array of returns
            
        Returns:
            Calmar ratio
        """
        cumulative_returns = np.cumprod(1 + returns)
        max_dd = self.calculate_max_drawdown(cumulative_returns)
        annual_return = np.mean(returns) * 252  # Assuming daily returns
        
        return annual_return / abs(max_dd) if max_dd != 0 else 0
    
    def assess_portfolio_risk(
        self,
        returns: np.ndarray,
        weights: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Comprehensive portfolio risk assessment.
        
        Args:
            returns: Array of returns
            weights: Portfolio weights (optional)
            
        Returns:
            Dictionary of risk metrics
        """
        if weights is not None:
            portfolio_returns = np.dot(returns, weights)
        else:
            portfolio_returns = returns
        
        risk_metrics = {}
        
        # Basic risk metrics
        risk_metrics['volatility'] = np.std(portfolio_returns)
        risk_metrics['skewness'] = stats.skew(portfolio_returns)
        risk_metrics['kurtosis'] = stats.kurtosis(portfolio_returns)
        
        # VaR and ES
        for conf_level in self.confidence_levels:
            risk_metrics[f'var_{int(conf_level*100)}'] = self.calculate_var(portfolio_returns, conf_level)
            risk_metrics[f'es_{int(conf_level*100)}'] = self.calculate_expected_shortfall(portfolio_returns, conf_level)
        
        # Drawdown metrics
        cumulative_returns = np.cumprod(1 + portfolio_returns)
        risk_metrics['max_drawdown'] = self.calculate_max_drawdown(cumulative_returns)
        
        # Risk-adjusted returns
        risk_metrics['sharpe_ratio'] = self.calculate_sharpe_ratio(portfolio_returns)
        risk_metrics['sortino_ratio'] = self.calculate_sortino_ratio(portfolio_returns)
        risk_metrics['calmar_ratio'] = self.calculate_calmar_ratio(portfolio_returns)
        
        return risk_metrics
    
    def check_risk_limits(self, risk_metrics: Dict[str, float]) -> Dict[str, bool]:
        """Check if risk metrics exceed limits.
        
        Args:
            risk_metrics: Dictionary of risk metrics
            
        Returns:
            Dictionary of limit violations
        """
        violations = {}
        
        for metric, limit in self.risk_limits.items():
            if metric in risk_metrics:
                violations[metric] = risk_metrics[metric] > limit
        
        return violations
    
    def generate_risk_alerts(self, risk_metrics: Dict[str, float]) -> List[str]:
        """Generate risk alerts based on thresholds.
        
        Args:
            risk_metrics: Dictionary of risk metrics
            
        Returns:
            List of alert messages
        """
        alerts = []
        
        for metric, threshold in self.alert_thresholds.items():
            if metric in risk_metrics:
                if risk_metrics[metric] > threshold:
                    alerts.append(f"ALERT: {metric} ({risk_metrics[metric]:.3f}) exceeds threshold ({threshold:.3f})")
        
        return alerts


class ModelExplainer:
    """Model explainability and interpretability."""
    
    def __init__(self):
        """Initialize model explainer."""
        self.explainer = None
        self.feature_names = []
        
    def fit_explainer(self, model, X_train: np.ndarray, feature_names: List[str]) -> None:
        """Fit SHAP explainer to model.
        
        Args:
            model: Trained model
            X_train: Training features
            feature_names: List of feature names
        """
        if not SHAP_AVAILABLE:
            print("SHAP not available. Using alternative explainability methods.")
            return
        
        self.feature_names = feature_names
        
        try:
            # Try different SHAP explainers based on model type
            if hasattr(model, 'predict_proba'):
                # For tree-based models
                if hasattr(model, 'feature_importances_'):
                    self.explainer = shap.TreeExplainer(model)
                else:
                    # For other models
                    self.explainer = shap.KernelExplainer(model.predict_proba, X_train[:100])
            else:
                self.explainer = shap.KernelExplainer(model.predict, X_train[:100])
                
        except Exception as e:
            print(f"Error fitting SHAP explainer: {e}")
            self.explainer = None
    
    def get_feature_importance(self, model, feature_names: List[str]) -> pd.DataFrame:
        """Get feature importance from model.
        
        Args:
            model: Trained model
            feature_names: List of feature names
            
        Returns:
            DataFrame with feature importance
        """
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_[0])
        else:
            # Fallback: use permutation importance
            from sklearn.inspection import permutation_importance
            perm_importance = permutation_importance(model, X_test, y_test, random_state=42)
            importance = perm_importance.importances_mean
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def get_shap_values(self, X: np.ndarray, max_samples: int = 100) -> Optional[np.ndarray]:
        """Get SHAP values for predictions.
        
        Args:
            X: Features to explain
            max_samples: Maximum samples to explain
            
        Returns:
            SHAP values array
        """
        if self.explainer is None or not SHAP_AVAILABLE:
            return None
        
        try:
            # Limit samples for performance
            X_sample = X[:max_samples] if len(X) > max_samples else X
            
            if hasattr(self.explainer, 'shap_values'):
                shap_values = self.explainer.shap_values(X_sample)
                # For binary classification, take the positive class
                if isinstance(shap_values, list) and len(shap_values) == 2:
                    shap_values = shap_values[1]
            else:
                shap_values = self.explainer(X_sample).values
            
            return shap_values
            
        except Exception as e:
            print(f"Error calculating SHAP values: {e}")
            return None
    
    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        top_n: int = 20,
        save_path: Optional[str] = None
    ) -> None:
        """Plot feature importance.
        
        Args:
            importance_df: DataFrame with feature importance
            top_n: Number of top features to show
            save_path: Path to save plot (optional)
        """
        top_features = importance_df.head(top_n)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(data=top_features, x='importance', y='feature', palette='viridis')
        plt.title(f'Top {top_n} Feature Importance')
        plt.xlabel('Importance')
        plt.ylabel('Features')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_shap_summary(
        self,
        X: np.ndarray,
        shap_values: np.ndarray,
        feature_names: List[str],
        save_path: Optional[str] = None
    ) -> None:
        """Plot SHAP summary.
        
        Args:
            X: Features
            shap_values: SHAP values
            feature_names: List of feature names
            save_path: Path to save plot (optional)
        """
        if not SHAP_AVAILABLE or shap_values is None:
            print("SHAP not available for summary plot")
            return
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
        plt.title('SHAP Summary Plot')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_shap_waterfall(
        self,
        shap_values: np.ndarray,
        feature_names: List[str],
        sample_idx: int = 0,
        save_path: Optional[str] = None
    ) -> None:
        """Plot SHAP waterfall for individual prediction.
        
        Args:
            shap_values: SHAP values
            feature_names: List of feature names
            sample_idx: Index of sample to explain
            save_path: Path to save plot (optional)
        """
        if not SHAP_AVAILABLE or shap_values is None:
            print("SHAP not available for waterfall plot")
            return
        
        plt.figure(figsize=(10, 6))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[sample_idx],
                feature_names=feature_names
            ),
            show=False
        )
        plt.title(f'SHAP Waterfall Plot - Sample {sample_idx}')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def explain_prediction(
        self,
        model,
        X: np.ndarray,
        feature_names: List[str],
        sample_idx: int = 0
    ) -> Dict[str, Any]:
        """Explain individual prediction.
        
        Args:
            model: Trained model
            X: Features
            feature_names: List of feature names
            sample_idx: Index of sample to explain
            
        Returns:
            Dictionary with explanation details
        """
        explanation = {}
        
        # Get prediction
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X[sample_idx:sample_idx+1])[0]
            explanation['prediction'] = model.predict(X[sample_idx:sample_idx+1])[0]
            explanation['probability'] = proba[1] if len(proba) > 1 else proba[0]
        else:
            explanation['prediction'] = model.predict(X[sample_idx:sample_idx+1])[0]
        
        # Get feature importance
        importance_df = self.get_feature_importance(model, feature_names)
        explanation['feature_importance'] = importance_df.head(10).to_dict('records')
        
        # Get SHAP values if available
        shap_values = self.get_shap_values(X[sample_idx:sample_idx+1])
        if shap_values is not None:
            explanation['shap_values'] = shap_values[0].tolist()
            explanation['shap_features'] = feature_names
        
        return explanation


class GovernanceFramework:
    """Governance and compliance framework."""
    
    def __init__(self):
        """Initialize governance framework."""
        self.model_registry = {}
        self.audit_trail = []
        self.compliance_rules = {}
        
    def register_model(
        self,
        model_name: str,
        model_version: str,
        model_type: str,
        training_data_hash: str,
        performance_metrics: Dict[str, float]
    ) -> None:
        """Register model in governance framework.
        
        Args:
            model_name: Name of the model
            model_version: Version of the model
            model_type: Type of the model
            training_data_hash: Hash of training data
            performance_metrics: Model performance metrics
        """
        model_info = {
            'name': model_name,
            'version': model_version,
            'type': model_type,
            'training_data_hash': training_data_hash,
            'performance_metrics': performance_metrics,
            'registration_date': pd.Timestamp.now(),
            'status': 'active'
        }
        
        self.model_registry[f"{model_name}_{model_version}"] = model_info
        
        # Add to audit trail
        self.audit_trail.append({
            'timestamp': pd.Timestamp.now(),
            'action': 'model_registered',
            'model_name': model_name,
            'model_version': model_version,
            'details': model_info
        })
    
    def validate_model(self, model_name: str, model_version: str) -> Dict[str, Any]:
        """Validate model against governance rules.
        
        Args:
            model_name: Name of the model
            model_version: Version of the model
            
        Returns:
            Validation results
        """
        model_key = f"{model_name}_{model_version}"
        
        if model_key not in self.model_registry:
            return {'valid': False, 'reason': 'Model not found in registry'}
        
        model_info = self.model_registry[model_key]
        validation_results = {'valid': True, 'issues': []}
        
        # Check performance thresholds
        performance = model_info['performance_metrics']
        
        if 'roc_auc' in performance and performance['roc_auc'] < 0.7:
            validation_results['issues'].append('ROC AUC below minimum threshold (0.7)')
        
        if 'precision' in performance and performance['precision'] < 0.6:
            validation_results['issues'].append('Precision below minimum threshold (0.6)')
        
        if 'recall' in performance and performance['recall'] < 0.5:
            validation_results['issues'].append('Recall below minimum threshold (0.5)')
        
        if validation_results['issues']:
            validation_results['valid'] = False
        
        # Add to audit trail
        self.audit_trail.append({
            'timestamp': pd.Timestamp.now(),
            'action': 'model_validated',
            'model_name': model_name,
            'model_version': model_version,
            'validation_results': validation_results
        })
        
        return validation_results
    
    def generate_model_card(self, model_name: str, model_version: str) -> str:
        """Generate model card for documentation.
        
        Args:
            model_name: Name of the model
            model_version: Version of the model
            
        Returns:
            Model card as string
        """
        model_key = f"{model_name}_{model_version}"
        
        if model_key not in self.model_registry:
            return "Model not found in registry"
        
        model_info = self.model_registry[model_key]
        
        model_card = f"""
=== MODEL CARD: {model_name.upper()} ===

Model Information:
- Name: {model_info['name']}
- Version: {model_info['version']}
- Type: {model_info['type']}
- Registration Date: {model_info['registration_date']}
- Status: {model_info['status']}

Performance Metrics:
"""
        
        for metric, value in model_info['performance_metrics'].items():
            model_card += f"- {metric}: {value:.4f}\n"
        
        model_card += f"""
Data Information:
- Training Data Hash: {model_info['training_data_hash']}

Governance:
- Model registered in governance framework
- Performance validation completed
- Audit trail maintained

Usage Guidelines:
- This model is for research and educational purposes only
- Not intended for investment advice or real-world financial decisions
- Regular monitoring and validation required
- Performance may degrade over time
"""
        
        return model_card
    
    def get_audit_trail(self) -> pd.DataFrame:
        """Get audit trail as DataFrame.
        
        Returns:
            DataFrame with audit trail
        """
        return pd.DataFrame(self.audit_trail)


if __name__ == "__main__":
    # Test risk management
    risk_manager = RiskManager()
    
    # Generate sample returns
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.02, 1000)
    
    # Calculate risk metrics
    risk_metrics = risk_manager.assess_portfolio_risk(returns)
    
    print("Risk Metrics:")
    for metric, value in risk_metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Test explainability
    explainer = ModelExplainer()
    
    # Generate sample data
    X = np.random.randn(100, 10)
    feature_names = [f'feature_{i}' for i in range(10)]
    
    # Test feature importance
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    
    X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    
    importance_df = explainer.get_feature_importance(model, feature_names)
    print("\nFeature Importance:")
    print(importance_df.head())
