"""Advanced ML models for Financial Crisis Early Warning System."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from abc import ABC, abstractmethod
import joblib
from pathlib import Path

# Core ML libraries
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.calibration import CalibratedClassifierCV

# Advanced ML libraries
import xgboost as xgb
import lightgbm as lgb

# Optional deep learning
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available. Deep learning models will be skipped.")


class BaseModel(ABC):
    """Abstract base class for all models."""
    
    def __init__(self, name: str, random_state: int = 42):
        """Initialize base model.
        
        Args:
            name: Model name
            random_state: Random seed
        """
        self.name = name
        self.random_state = random_state
        self.model = None
        self.is_fitted = False
        
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> 'BaseModel':
        """Fit the model."""
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        pass
    
    def save(self, path: str) -> None:
        """Save model to file."""
        joblib.dump(self.model, path)
        
    def load(self, path: str) -> None:
        """Load model from file."""
        self.model = joblib.load(path)
        self.is_fitted = True


class LogisticRegressionModel(BaseModel):
    """Logistic Regression with regularization."""
    
    def __init__(self, random_state: int = 42, **kwargs):
        """Initialize Logistic Regression model."""
        super().__init__("LogisticRegression", random_state)
        self.model = LogisticRegression(
            random_state=random_state,
            max_iter=1000,
            **kwargs
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> 'LogisticRegressionModel':
        """Fit Logistic Regression model."""
        self.model.fit(X, y)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        return self.model.predict_proba(X)


class RandomForestModel(BaseModel):
    """Random Forest classifier."""
    
    def __init__(self, random_state: int = 42, **kwargs):
        """Initialize Random Forest model."""
        super().__init__("RandomForest", random_state)
        self.model = RandomForestClassifier(
            random_state=random_state,
            n_jobs=-1,
            **kwargs
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> 'RandomForestModel':
        """Fit Random Forest model."""
        self.model.fit(X, y)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        return self.model.predict_proba(X)


class XGBoostModel(BaseModel):
    """XGBoost classifier."""
    
    def __init__(self, random_state: int = 42, **kwargs):
        """Initialize XGBoost model."""
        super().__init__("XGBoost", random_state)
        self.model = xgb.XGBClassifier(
            random_state=random_state,
            eval_metric='logloss',
            **kwargs
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> 'XGBoostModel':
        """Fit XGBoost model."""
        self.model.fit(X, y)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        return self.model.predict_proba(X)


class LightGBMModel(BaseModel):
    """LightGBM classifier."""
    
    def __init__(self, random_state: int = 42, **kwargs):
        """Initialize LightGBM model."""
        super().__init__("LightGBM", random_state)
        self.model = lgb.LGBMClassifier(
            random_state=random_state,
            verbose=-1,
            **kwargs
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> 'LightGBMModel':
        """Fit LightGBM model."""
        self.model.fit(X, y)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        return self.model.predict_proba(X)


if TORCH_AVAILABLE:
    class NeuralNetworkModel(BaseModel):
        """Neural Network classifier using PyTorch."""
        
        def __init__(self, input_dim: int, hidden_dims: List[int] = [64, 32], 
                     dropout_rate: float = 0.3, random_state: int = 42):
            """Initialize Neural Network model."""
            super().__init__("NeuralNetwork", random_state)
            torch.manual_seed(random_state)
            
            # Build network architecture
            layers = []
            prev_dim = input_dim
            
            for hidden_dim in hidden_dims:
                layers.extend([
                    nn.Linear(prev_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout_rate)
                ])
                prev_dim = hidden_dim
            
            layers.append(nn.Linear(prev_dim, 2))  # Binary classification
            
            self.model = nn.Sequential(*layers)
            self.optimizer = None
            self.criterion = nn.CrossEntropyLoss()
            
        def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 100, 
                batch_size: int = 32, learning_rate: float = 0.001, **kwargs) -> 'NeuralNetworkModel':
            """Fit Neural Network model."""
            # Convert to tensors
            X_tensor = torch.FloatTensor(X)
            y_tensor = torch.LongTensor(y)
            
            # Create data loader
            dataset = TensorDataset(X_tensor, y_tensor)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            
            # Initialize optimizer
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
            
            # Training loop
            self.model.train()
            for epoch in range(epochs):
                total_loss = 0
                for batch_X, batch_y in dataloader:
                    self.optimizer.zero_grad()
                    outputs = self.model(batch_X)
                    loss = self.criterion(outputs, batch_y)
                    loss.backward()
                    self.optimizer.step()
                    total_loss += loss.item()
                
                if epoch % 20 == 0:
                    print(f"Epoch {epoch}, Loss: {total_loss/len(dataloader):.4f}")
            
            self.is_fitted = True
            return self
        
        def predict(self, X: np.ndarray) -> np.ndarray:
            """Make predictions."""
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X)
                outputs = self.model(X_tensor)
                _, predicted = torch.max(outputs, 1)
                return predicted.numpy()
        
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            """Predict probabilities."""
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X)
                outputs = self.model(X_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                return probabilities.numpy()


class EnsembleModel(BaseModel):
    """Ensemble model combining multiple classifiers."""
    
    def __init__(self, models: List[BaseModel], voting: str = 'soft', random_state: int = 42):
        """Initialize Ensemble model.
        
        Args:
            models: List of base models
            voting: Voting strategy ('hard' or 'soft')
            random_state: Random seed
        """
        super().__init__("Ensemble", random_state)
        self.base_models = models
        self.voting = voting
        
        # Create voting classifier
        estimators = [(model.name, model.model) for model in models]
        self.model = VotingClassifier(estimators=estimators, voting=voting)
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> 'EnsembleModel':
        """Fit Ensemble model."""
        self.model.fit(X, y)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities."""
        return self.model.predict_proba(X)


class ModelFactory:
    """Factory for creating model instances."""
    
    @staticmethod
    def create_model(model_type: str, **kwargs) -> BaseModel:
        """Create model instance.
        
        Args:
            model_type: Type of model to create
            **kwargs: Model-specific parameters
            
        Returns:
            Model instance
        """
        models = {
            'logistic': LogisticRegressionModel,
            'random_forest': RandomForestModel,
            'xgboost': XGBoostModel,
            'lightgbm': LightGBMModel,
        }
        
        if TORCH_AVAILABLE:
            models['neural_network'] = NeuralNetworkModel
        
        if model_type not in models:
            raise ValueError(f"Unknown model type: {model_type}")
        
        return models[model_type](**kwargs)
    
    @staticmethod
    def create_ensemble(model_types: List[str], **kwargs) -> EnsembleModel:
        """Create ensemble model.
        
        Args:
            model_types: List of model types to include
            **kwargs: Model-specific parameters
            
        Returns:
            Ensemble model instance
        """
        models = [ModelFactory.create_model(model_type, **kwargs) for model_type in model_types]
        return EnsembleModel(models, **kwargs)


class ModelTrainer:
    """Model training and hyperparameter optimization."""
    
    def __init__(self, random_state: int = 42):
        """Initialize model trainer."""
        self.random_state = random_state
        self.trained_models: Dict[str, BaseModel] = {}
        
    def train_model(
        self,
        model: BaseModel,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> BaseModel:
        """Train a single model.
        
        Args:
            model: Model to train
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            **kwargs: Additional training parameters
            
        Returns:
            Trained model
        """
        print(f"Training {model.name}...")
        
        # Train model
        model.fit(X_train, y_train, **kwargs)
        
        # Store trained model
        self.trained_models[model.name] = model
        
        return model
    
    def train_multiple_models(
        self,
        model_configs: List[Dict[str, Any]],
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict[str, BaseModel]:
        """Train multiple models.
        
        Args:
            model_configs: List of model configurations
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Dictionary of trained models
        """
        for config in model_configs:
            model_type = config.pop('type')
            model = ModelFactory.create_model(model_type, **config)
            self.train_model(model, X_train, y_train, X_val, y_val)
        
        return self.trained_models
    
    def hyperparameter_tuning(
        self,
        model: BaseModel,
        X_train: np.ndarray,
        y_train: np.ndarray,
        param_grid: Dict[str, List],
        cv: int = 5
    ) -> BaseModel:
        """Perform hyperparameter tuning.
        
        Args:
            model: Model to tune
            X_train: Training features
            y_train: Training labels
            param_grid: Parameter grid for tuning
            cv: Number of CV folds
            
        Returns:
            Best model after tuning
        """
        print(f"Tuning hyperparameters for {model.name}...")
        
        # Use TimeSeriesSplit for time series data
        tscv = TimeSeriesSplit(n_splits=cv)
        
        # Grid search
        grid_search = GridSearchCV(
            model.model,
            param_grid,
            cv=tscv,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Update model with best parameters
        model.model = grid_search.best_estimator_
        model.is_fitted = True
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return model


if __name__ == "__main__":
    # Test model creation and training
    from sklearn.datasets import make_classification
    
    # Generate sample data
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)
    
    # Split data
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Train different models
    trainer = ModelTrainer()
    
    models_to_train = [
        {'type': 'logistic', 'random_state': 42},
        {'type': 'random_forest', 'random_state': 42, 'n_estimators': 100},
        {'type': 'xgboost', 'random_state': 42, 'n_estimators': 100},
        {'type': 'lightgbm', 'random_state': 42, 'n_estimators': 100}
    ]
    
    trained_models = trainer.train_multiple_models(models_to_train, X_train, y_train)
    
    # Evaluate models
    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        print(f"\n{name} Results:")
        print(f"Accuracy: {(y_pred == y_test).mean():.4f}")
        print(f"AUC Score: {np.mean(y_proba):.4f}")
