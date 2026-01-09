"""Comprehensive evaluation metrics for Financial Crisis Early Warning System."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, precision_recall_curve, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class CrisisEvaluator:
    """Comprehensive evaluation for crisis prediction models."""
    
    def __init__(self):
        """Initialize evaluator."""
        self.results: Dict[str, Any] = {}
        
    def calculate_ml_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate standard ML metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            
        Returns:
            Dictionary of ML metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'specificity': self._calculate_specificity(y_true, y_pred),
            'balanced_accuracy': (recall_score(y_true, y_pred, zero_division=0) + 
                                 self._calculate_specificity(y_true, y_pred)) / 2
        }
        
        if y_proba is not None:
            metrics.update({
                'roc_auc': roc_auc_score(y_true, y_proba),
                'pr_auc': average_precision_score(y_true, y_proba),
                'log_loss': self._calculate_log_loss(y_true, y_proba)
            })
        
        return metrics
    
    def calculate_crisis_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """Calculate crisis-specific metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            threshold: Classification threshold
            
        Returns:
            Dictionary of crisis-specific metrics
        """
        # Confusion matrix components
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        metrics = {
            'true_positive_rate': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
            'true_negative_rate': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'false_negative_rate': fn / (fn + tp) if (fn + tp) > 0 else 0,
            'positive_predictive_value': tp / (tp + fp) if (tp + fp) > 0 else 0,
            'negative_predictive_value': tn / (tn + fn) if (tn + fn) > 0 else 0,
            'hit_rate': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'false_alarm_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
            'crisis_detection_rate': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'crisis_precision': tp / (tp + fp) if (tp + fp) > 0 else 0
        }
        
        # Calculate Matthews Correlation Coefficient
        metrics['mcc'] = self._calculate_mcc(tn, fp, fn, tp)
        
        # Calculate Youden's J statistic
        metrics['youden_j'] = metrics['true_positive_rate'] - metrics['false_positive_rate']
        
        # Calculate Fowlkes-Mallows index
        metrics['fowlkes_mallows'] = np.sqrt(
            metrics['positive_predictive_value'] * metrics['true_positive_rate']
        )
        
        return metrics
    
    def calculate_risk_metrics(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        confidence_levels: List[float] = [0.95, 0.99]
    ) -> Dict[str, float]:
        """Calculate risk assessment metrics.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            confidence_levels: Confidence levels for VaR calculations
            
        Returns:
            Dictionary of risk metrics
        """
        metrics = {}
        
        # Value at Risk (VaR) and Expected Shortfall (ES)
        for conf_level in confidence_levels:
            alpha = 1 - conf_level
            
            # VaR: Value at Risk
            var_threshold = np.percentile(y_proba, alpha * 100)
            metrics[f'var_{int(conf_level*100)}'] = var_threshold
            
            # ES: Expected Shortfall (Conditional VaR)
            tail_probs = y_proba[y_proba <= var_threshold]
            if len(tail_probs) > 0:
                es_value = np.mean(tail_probs)
                metrics[f'es_{int(conf_level*100)}'] = es_value
            else:
                metrics[f'es_{int(conf_level*100)}'] = var_threshold
        
        # Maximum drawdown in probabilities
        cumulative_max = np.maximum.accumulate(y_proba)
        drawdown = cumulative_max - y_proba
        metrics['max_drawdown'] = np.max(drawdown)
        
        # Probability distribution statistics
        metrics['prob_mean'] = np.mean(y_proba)
        metrics['prob_std'] = np.std(y_proba)
        metrics['prob_skewness'] = stats.skew(y_proba)
        metrics['prob_kurtosis'] = stats.kurtosis(y_proba)
        
        return metrics
    
    def calculate_early_warning_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        timestamps: Optional[pd.DatetimeIndex] = None,
        lead_time_window: int = 6
    ) -> Dict[str, float]:
        """Calculate early warning system metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            timestamps: Time index (optional)
            lead_time_window: Lead time window in periods
            
        Returns:
            Dictionary of early warning metrics
        """
        metrics = {}
        
        # Find crisis periods
        crisis_periods = self._find_crisis_periods(y_true)
        prediction_periods = self._find_crisis_periods(y_pred)
        
        # Lead time analysis
        if len(crisis_periods) > 0 and len(prediction_periods) > 0:
            lead_times = []
            for crisis_start in crisis_periods:
                # Find predictions before crisis
                pre_crisis_predictions = [
                    pred_start for pred_start in prediction_periods
                    if pred_start < crisis_start and pred_start >= crisis_start - lead_time_window
                ]
                
                if pre_crisis_predictions:
                    # Calculate lead time
                    max_pred_start = max(pre_crisis_predictions)
                    lead_time = crisis_start - max_pred_start
                    lead_times.append(lead_time)
            
            if lead_times:
                metrics['avg_lead_time'] = np.mean(lead_times)
                metrics['min_lead_time'] = np.min(lead_times)
                metrics['max_lead_time'] = np.max(lead_times)
                metrics['lead_time_std'] = np.std(lead_times)
        
        # Early warning effectiveness
        total_crises = len(crisis_periods)
        predicted_crises = len([
            crisis_start for crisis_start in crisis_periods
            if any(pred_start <= crisis_start < pred_start + lead_time_window
                   for pred_start in prediction_periods)
        ])
        
        metrics['early_warning_hit_rate'] = predicted_crises / total_crises if total_crises > 0 else 0
        
        # False alarm analysis
        false_alarms = len([
            pred_start for pred_start in prediction_periods
            if not any(pred_start <= crisis_start < pred_start + lead_time_window
                      for crisis_start in crisis_periods)
        ])
        
        metrics['false_alarm_count'] = false_alarms
        metrics['false_alarm_rate'] = false_alarms / len(prediction_periods) if len(prediction_periods) > 0 else 0
        
        return metrics
    
    def evaluate_model(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        timestamps: Optional[pd.DatetimeIndex] = None,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """Comprehensive model evaluation.
        
        Args:
            model_name: Name of the model
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            timestamps: Time index (optional)
            threshold: Classification threshold
            
        Returns:
            Comprehensive evaluation results
        """
        results = {
            'model_name': model_name,
            'threshold': threshold,
            'n_samples': len(y_true),
            'crisis_rate': np.mean(y_true)
        }
        
        # ML metrics
        results['ml_metrics'] = self.calculate_ml_metrics(y_true, y_pred, y_proba)
        
        # Crisis-specific metrics
        results['crisis_metrics'] = self.calculate_crisis_metrics(y_true, y_pred, y_proba, threshold)
        
        # Risk metrics
        if y_proba is not None:
            results['risk_metrics'] = self.calculate_risk_metrics(y_true, y_proba)
        
        # Early warning metrics
        results['early_warning_metrics'] = self.calculate_early_warning_metrics(
            y_true, y_pred, timestamps
        )
        
        # Store results
        self.results[model_name] = results
        
        return results
    
    def create_evaluation_report(self, model_name: str) -> str:
        """Create a comprehensive evaluation report.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Formatted evaluation report
        """
        if model_name not in self.results:
            raise ValueError(f"No results found for model: {model_name}")
        
        results = self.results[model_name]
        
        report = f"""
=== EVALUATION REPORT: {model_name.upper()} ===

Dataset Information:
- Total samples: {results['n_samples']:,}
- Crisis rate: {results['crisis_rate']:.2%}
- Classification threshold: {results['threshold']:.2f}

Machine Learning Metrics:
- Accuracy: {results['ml_metrics']['accuracy']:.4f}
- Precision: {results['ml_metrics']['precision']:.4f}
- Recall: {results['ml_metrics']['recall']:.4f}
- F1-Score: {results['ml_metrics']['f1_score']:.4f}
- Specificity: {results['ml_metrics']['specificity']:.4f}
- Balanced Accuracy: {results['ml_metrics']['balanced_accuracy']:.4f}
"""
        
        if 'roc_auc' in results['ml_metrics']:
            report += f"- ROC AUC: {results['ml_metrics']['roc_auc']:.4f}\n"
            report += f"- PR AUC: {results['ml_metrics']['pr_auc']:.4f}\n"
            report += f"- Log Loss: {results['ml_metrics']['log_loss']:.4f}\n"
        
        report += f"""
Crisis Detection Metrics:
- Hit Rate: {results['crisis_metrics']['hit_rate']:.4f}
- False Alarm Rate: {results['crisis_metrics']['false_alarm_rate']:.4f}
- Crisis Detection Rate: {results['crisis_metrics']['crisis_detection_rate']:.4f}
- Crisis Precision: {results['crisis_metrics']['crisis_precision']:.4f}
- Matthews Correlation Coefficient: {results['crisis_metrics']['mcc']:.4f}
- Youden's J Statistic: {results['crisis_metrics']['youden_j']:.4f}
"""
        
        if 'risk_metrics' in results:
            report += f"""
Risk Assessment Metrics:
- Max Drawdown: {results['risk_metrics']['max_drawdown']:.4f}
- Probability Mean: {results['risk_metrics']['prob_mean']:.4f}
- Probability Std: {results['risk_metrics']['prob_std']:.4f}
- Probability Skewness: {results['risk_metrics']['prob_skewness']:.4f}
"""
        
        report += f"""
Early Warning Metrics:
- Early Warning Hit Rate: {results['early_warning_metrics']['early_warning_hit_rate']:.4f}
- Average Lead Time: {results['early_warning_metrics'].get('avg_lead_time', 'N/A')}
- False Alarm Count: {results['early_warning_metrics']['false_alarm_count']}
- False Alarm Rate: {results['early_warning_metrics']['false_alarm_rate']:.4f}
"""
        
        return report
    
    def plot_evaluation_curves(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        model_name: str,
        save_path: Optional[str] = None
    ) -> None:
        """Plot ROC and Precision-Recall curves.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            model_name: Model name
            save_path: Path to save plots (optional)
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = roc_auc_score(y_true, y_proba)
        
        ax1.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax1.set_xlim([0.0, 1.0])
        ax1.set_ylim([0.0, 1.05])
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title(f'ROC Curve - {model_name}')
        ax1.legend(loc="lower right")
        ax1.grid(True, alpha=0.3)
        
        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        pr_auc = average_precision_score(y_true, y_proba)
        
        ax2.plot(recall, precision, color='darkorange', lw=2,
                label=f'PR curve (AUC = {pr_auc:.3f})')
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title(f'Precision-Recall Curve - {model_name}')
        ax2.legend(loc="lower left")
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        save_path: Optional[str] = None
    ) -> None:
        """Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Model name
            save_path: Path to save plot (optional)
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['No Crisis', 'Crisis'],
                   yticklabels=['No Crisis', 'Crisis'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def _calculate_specificity(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate specificity (True Negative Rate)."""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0
    
    def _calculate_log_loss(self, y_true: np.ndarray, y_proba: np.ndarray) -> float:
        """Calculate log loss."""
        # Avoid log(0) by clipping probabilities
        y_proba_clipped = np.clip(y_proba, 1e-15, 1 - 1e-15)
        return -np.mean(y_true * np.log(y_proba_clipped) + 
                       (1 - y_true) * np.log(1 - y_proba_clipped))
    
    def _calculate_mcc(self, tn: int, fp: int, fn: int, tp: int) -> float:
        """Calculate Matthews Correlation Coefficient."""
        numerator = (tp * tn) - (fp * fn)
        denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return numerator / denominator if denominator > 0 else 0
    
    def _find_crisis_periods(self, labels: np.ndarray) -> List[int]:
        """Find start indices of crisis periods."""
        crisis_periods = []
        in_crisis = False
        
        for i, label in enumerate(labels):
            if label == 1 and not in_crisis:
                crisis_periods.append(i)
                in_crisis = True
            elif label == 0 and in_crisis:
                in_crisis = False
        
        return crisis_periods


if __name__ == "__main__":
    # Test evaluation
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    
    # Generate sample data
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, 
                              n_redundant=0, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Evaluate
    evaluator = CrisisEvaluator()
    results = evaluator.evaluate_model("LogisticRegression", y_test, y_pred, y_proba)
    
    # Print report
    print(evaluator.create_evaluation_report("LogisticRegression"))
