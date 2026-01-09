"""Feature engineering module for Financial Crisis Early Warning System."""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """Feature engineering for financial crisis prediction."""
    
    def __init__(self, lookback_windows: List[int] = [3, 6, 12, 24]):
        """Initialize feature engineer.
        
        Args:
            lookback_windows: List of lookback periods for rolling features
        """
        self.lookback_windows = lookback_windows
        self.scaler = RobustScaler()  # More robust to outliers than StandardScaler
        self.feature_names: List[str] = []
        
    def create_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create technical indicators from raw data.
        
        Args:
            df: DataFrame with raw economic indicators
            
        Returns:
            DataFrame with technical indicators
        """
        features_df = df.copy()
        
        # Rolling statistics for each indicator
        for col in df.columns:
            for window in self.lookback_windows:
                # Rolling mean
                features_df[f'{col}_ma_{window}'] = df[col].rolling(window=window).mean()
                
                # Rolling standard deviation (volatility)
                features_df[f'{col}_std_{window}'] = df[col].rolling(window=window).std()
                
                # Rolling min/max
                features_df[f'{col}_min_{window}'] = df[col].rolling(window=window).min()
                features_df[f'{col}_max_{window}'] = df[col].rolling(window=window).max()
                
                # Z-score (current value vs rolling mean)
                rolling_mean = df[col].rolling(window=window).mean()
                rolling_std = df[col].rolling(window=window).std()
                features_df[f'{col}_zscore_{window}'] = (df[col] - rolling_mean) / rolling_std
                
                # Momentum (current vs n periods ago)
                features_df[f'{col}_momentum_{window}'] = df[col] - df[col].shift(window)
                
                # Rate of change
                features_df[f'{col}_roc_{window}'] = df[col].pct_change(window)
        
        return features_df
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between indicators.
        
        Args:
            df: DataFrame with technical indicators
            
        Returns:
            DataFrame with interaction features
        """
        features_df = df.copy()
        
        # Interest rate interactions
        if 'interest_rate' in df.columns:
            # Interest rate vs inflation spread
            if 'inflation' in df.columns:
                features_df['interest_inflation_spread'] = df['interest_rate'] - df['inflation']
            
            # Interest rate vs unemployment correlation
            if 'unemployment' in df.columns:
                features_df['interest_unemployment_ratio'] = df['interest_rate'] / (df['unemployment'] + 1e-6)
        
        # Market stress indicators
        if 'stock_market_performance' in df.columns and 'market_volatility' in df.columns:
            # Risk-adjusted returns
            features_df['risk_adjusted_returns'] = (
                df['stock_market_performance'] / (df['market_volatility'] + 1e-6)
            )
        
        # Credit market stress
        if 'credit_spread' in df.columns and 'interest_rate' in df.columns:
            # Credit spread relative to risk-free rate
            features_df['credit_spread_ratio'] = df['credit_spread'] / (df['interest_rate'] + 1e-6)
        
        # Economic momentum indicators
        economic_cols = ['gdp_growth', 'unemployment', 'inflation']
        available_economic_cols = [col for col in economic_cols if col in df.columns]
        
        if len(available_economic_cols) >= 2:
            # Economic momentum score (weighted average)
            weights = np.array([1.0, -0.5, -0.3])[:len(available_economic_cols)]
            economic_data = df[available_economic_cols].values
            features_df['economic_momentum'] = np.dot(economic_data, weights)
        
        return features_df
    
    def create_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create regime-based features.
        
        Args:
            df: DataFrame with interaction features
            
        Returns:
            DataFrame with regime features
        """
        features_df = df.copy()
        
        # Volatility regimes
        if 'market_volatility' in df.columns:
            vol_ma_12 = df['market_volatility'].rolling(12).mean()
            vol_std_12 = df['market_volatility'].rolling(12).std()
            
            # High volatility regime
            features_df['high_vol_regime'] = (
                df['market_volatility'] > vol_ma_12 + vol_std_12
            ).astype(int)
            
            # Low volatility regime
            features_df['low_vol_regime'] = (
                df['market_volatility'] < vol_ma_12 - vol_std_12
            ).astype(int)
        
        # Interest rate regimes
        if 'interest_rate' in df.columns:
            rate_ma_24 = df['interest_rate'].rolling(24).mean()
            rate_std_24 = df['interest_rate'].rolling(24).std()
            
            # High interest rate regime
            features_df['high_rate_regime'] = (
                df['interest_rate'] > rate_ma_24 + rate_std_24
            ).astype(int)
            
            # Low interest rate regime
            features_df['low_rate_regime'] = (
                df['interest_rate'] < rate_ma_24 - rate_std_24
            ).astype(int)
        
        # Economic stress regime
        stress_indicators = []
        if 'unemployment' in df.columns:
            unemployment_ma = df['unemployment'].rolling(12).mean()
            unemployment_std = df['unemployment'].rolling(12).std()
            stress_indicators.append(df['unemployment'] > unemployment_ma + unemployment_std)
        
        if 'credit_spread' in df.columns:
            credit_ma = df['credit_spread'].rolling(12).mean()
            credit_std = df['credit_spread'].rolling(12).std()
            stress_indicators.append(df['credit_spread'] > credit_ma + credit_std)
        
        if stress_indicators:
            # Economic stress regime (multiple indicators in stress)
            stress_score = sum(stress_indicators)
            features_df['economic_stress_regime'] = (stress_score >= 2).astype(int)
        
        return features_df
    
    def create_lag_features(self, df: pd.DataFrame, lags: List[int] = [1, 2, 3, 6, 12]) -> pd.DataFrame:
        """Create lagged features.
        
        Args:
            df: DataFrame with regime features
            lags: List of lag periods
            
        Returns:
            DataFrame with lagged features
        """
        features_df = df.copy()
        
        # Create lags for key indicators
        key_indicators = ['interest_rate', 'inflation', 'unemployment', 'stock_market_performance']
        
        for col in key_indicators:
            if col in df.columns:
                for lag in lags:
                    features_df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        return features_df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Complete feature engineering pipeline.
        
        Args:
            df: Raw DataFrame with economic indicators
            
        Returns:
            DataFrame with engineered features
        """
        print("Creating technical indicators...")
        features_df = self.create_technical_indicators(df)
        
        print("Creating interaction features...")
        features_df = self.create_interaction_features(features_df)
        
        print("Creating regime features...")
        features_df = self.create_regime_features(features_df)
        
        print("Creating lag features...")
        features_df = self.create_lag_features(features_df)
        
        # Store feature names
        self.feature_names = [col for col in features_df.columns if col not in df.columns]
        
        return features_df
    
    def prepare_features(
        self,
        features_df: pd.DataFrame,
        labels: pd.Series,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """Prepare features for model training.
        
        Args:
            features_df: DataFrame with engineered features
            labels: Crisis labels
            test_size: Test set size
            random_state: Random seed
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test, feature_names)
        """
        # Remove rows with NaN values (from rolling calculations)
        valid_idx = ~features_df.isnull().any(axis=1)
        features_clean = features_df[valid_idx]
        labels_clean = labels[valid_idx]
        
        # Select only engineered features (exclude original columns)
        feature_cols = [col for col in features_clean.columns 
                       if col not in features_df.columns or col in self.feature_names]
        
        X = features_clean[feature_cols].values
        y = labels_clean.values
        
        # Time-based split (no shuffling for time series)
        split_idx = int(len(X) * (1 - test_size))
        
        X_train = X[:split_idx]
        X_test = X[split_idx:]
        y_train = y[:split_idx]
        y_test = y[split_idx:]
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols
    
    def get_feature_importance(self, model, feature_names: List[str]) -> pd.DataFrame:
        """Get feature importance from trained model.
        
        Args:
            model: Trained model with feature_importances_ attribute
            feature_names: List of feature names
            
        Returns:
            DataFrame with feature importance
        """
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_[0])
        else:
            raise ValueError("Model does not have feature importance attributes")
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return importance_df


if __name__ == "__main__":
    # Test feature engineering
    from generator import CrisisDataGenerator, DataConfig
    
    config = DataConfig(n_samples=500)
    generator = CrisisDataGenerator(config)
    features, labels = generator.generate_dataset()
    
    engineer = FeatureEngineer()
    engineered_features = engineer.engineer_features(features)
    
    print(f"Original features: {len(features.columns)}")
    print(f"Engineered features: {len(engineered_features.columns)}")
    print(f"New features created: {len(engineer.feature_names)}")
