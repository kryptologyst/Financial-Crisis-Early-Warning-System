"""Data generation and processing module for Financial Crisis Early Warning System."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import yaml
from pathlib import Path


@dataclass
class DataConfig:
    """Configuration for data generation and processing."""
    n_samples: int = 1000
    n_crises: int = 50
    crisis_duration_mean: int = 12  # months
    crisis_duration_std: int = 3
    seed: int = 42
    start_date: str = "2000-01-01"
    end_date: str = "2023-12-31"


class CrisisDataGenerator:
    """Generate synthetic financial crisis data with realistic patterns."""
    
    def __init__(self, config: DataConfig):
        """Initialize the data generator.
        
        Args:
            config: Data configuration parameters
        """
        self.config = config
        np.random.seed(config.seed)
        
    def generate_macro_indicators(self) -> pd.DataFrame:
        """Generate synthetic macroeconomic indicators.
        
        Returns:
            DataFrame with macroeconomic indicators
        """
        n_samples = self.config.n_samples
        dates = pd.date_range(
            start=self.config.start_date,
            end=self.config.end_date,
            periods=n_samples
        )
        
        # Generate base economic indicators with realistic correlations
        data = {}
        
        # Interest rates (mean-reverting with trend)
        interest_rate = self._generate_mean_reverting_series(
            initial_value=5.0,
            mean=4.5,
            volatility=1.5,
            n_samples=n_samples
        )
        data['interest_rate'] = interest_rate
        
        # Inflation (correlated with interest rates)
        inflation = self._generate_mean_reverting_series(
            initial_value=2.0,
            mean=2.2,
            volatility=0.8,
            n_samples=n_samples
        )
        # Add correlation with interest rates
        inflation += 0.3 * (interest_rate - np.mean(interest_rate))
        data['inflation'] = inflation
        
        # Unemployment (inversely correlated with economic activity)
        unemployment = self._generate_mean_reverting_series(
            initial_value=4.0,
            mean=5.5,
            volatility=1.2,
            n_samples=n_samples
        )
        # Add inverse correlation with interest rates
        unemployment -= 0.2 * (interest_rate - np.mean(interest_rate))
        data['unemployment'] = unemployment
        
        # Stock market performance (more volatile)
        stock_returns = np.random.normal(0.0008, 0.02, n_samples)  # Daily returns
        # Add some momentum and mean reversion
        for i in range(1, n_samples):
            stock_returns[i] += 0.1 * stock_returns[i-1] - 0.05 * np.sum(stock_returns[max(0, i-20):i])
        data['stock_market_performance'] = stock_returns
        
        # Credit spreads (correlated with crisis periods)
        credit_spreads = self._generate_mean_reverting_series(
            initial_value=1.5,
            mean=2.0,
            volatility=0.5,
            n_samples=n_samples
        )
        data['credit_spread'] = credit_spreads
        
        # Market volatility (VIX-like)
        volatility = np.abs(np.random.normal(15, 5, n_samples))
        data['market_volatility'] = volatility
        
        # GDP growth (quarterly, interpolated)
        gdp_growth = self._generate_mean_reverting_series(
            initial_value=2.5,
            mean=2.0,
            volatility=1.0,
            n_samples=n_samples
        )
        data['gdp_growth'] = gdp_growth
        
        # Housing prices (lagged correlation with interest rates)
        housing_prices = self._generate_mean_reverting_series(
            initial_value=100,
            mean=105,
            volatility=3,
            n_samples=n_samples
        )
        # Add lagged inverse correlation with interest rates
        for i in range(12, n_samples):
            housing_prices[i] -= 0.1 * (interest_rate[i-12] - np.mean(interest_rate))
        data['housing_price_index'] = housing_prices
        
        df = pd.DataFrame(data, index=dates)
        return df
    
    def generate_crisis_labels(self, macro_data: pd.DataFrame) -> pd.Series:
        """Generate crisis labels based on macroeconomic conditions.
        
        Args:
            macro_data: DataFrame with macroeconomic indicators
            
        Returns:
            Series with crisis labels (0: no crisis, 1: crisis)
        """
        n_samples = len(macro_data)
        crisis_labels = np.zeros(n_samples)
        
        # Generate crisis periods based on economic stress
        n_crises = self.config.n_crises
        
        for _ in range(n_crises):
            # Crisis start time (avoiding edges)
            start_idx = np.random.randint(50, n_samples - 50)
            
            # Crisis duration
            duration = max(6, int(np.random.normal(
                self.config.crisis_duration_mean,
                self.config.crisis_duration_std
            )))
            
            # Ensure crisis doesn't extend beyond data
            end_idx = min(start_idx + duration, n_samples - 1)
            
            # Mark crisis period
            crisis_labels[start_idx:end_idx] = 1
            
            # Add some economic stress during crisis periods
            stress_factor = np.random.uniform(1.5, 3.0)
            
            # Increase volatility during crisis
            macro_data.loc[macro_data.index[start_idx:end_idx], 'market_volatility'] *= stress_factor
            
            # Increase credit spreads
            macro_data.loc[macro_data.index[start_idx:end_idx], 'credit_spread'] *= stress_factor
            
            # Decrease stock performance
            macro_data.loc[macro_data.index[start_idx:end_idx], 'stock_market_performance'] *= -0.5
            
            # Increase unemployment
            macro_data.loc[macro_data.index[start_idx:end_idx], 'unemployment'] += np.random.uniform(1, 3)
        
        return pd.Series(crisis_labels, index=macro_data.index, name='crisis_label')
    
    def _generate_mean_reverting_series(
        self,
        initial_value: float,
        mean: float,
        volatility: float,
        n_samples: int,
        reversion_speed: float = 0.1
    ) -> np.ndarray:
        """Generate a mean-reverting time series.
        
        Args:
            initial_value: Starting value
            mean: Long-term mean
            volatility: Volatility parameter
            n_samples: Number of samples
            reversion_speed: Speed of mean reversion
            
        Returns:
            Array of mean-reverting values
        """
        values = np.zeros(n_samples)
        values[0] = initial_value
        
        for i in range(1, n_samples):
            # Mean reversion component
            reversion = reversion_speed * (mean - values[i-1])
            # Random shock
            shock = np.random.normal(0, volatility)
            values[i] = values[i-1] + reversion + shock
            
        return values
    
    def generate_dataset(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Generate complete dataset with features and labels.
        
        Returns:
            Tuple of (features_df, labels_series)
        """
        macro_data = self.generate_macro_indicators()
        crisis_labels = self.generate_crisis_labels(macro_data)
        
        return macro_data, crisis_labels


def load_config(config_path: str) -> DataConfig:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        DataConfig object
    """
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    return DataConfig(**config_dict.get('data', {}))


def save_dataset(
    features_df: pd.DataFrame,
    labels_series: pd.Series,
    data_dir: str = "data"
) -> None:
    """Save generated dataset to files.
    
    Args:
        features_df: Features DataFrame
        labels_series: Labels Series
        data_dir: Directory to save data
    """
    data_path = Path(data_dir)
    data_path.mkdir(exist_ok=True)
    
    features_df.to_csv(data_path / "macro_indicators.csv")
    labels_series.to_csv(data_path / "crisis_labels.csv")
    
    print(f"Dataset saved to {data_path}")


if __name__ == "__main__":
    # Generate and save sample dataset
    config = DataConfig()
    generator = CrisisDataGenerator(config)
    
    features, labels = generator.generate_dataset()
    save_dataset(features, labels)
    
    print(f"Generated dataset with {len(features)} samples")
    print(f"Crisis periods: {labels.sum()}")
    print(f"Crisis rate: {labels.mean():.2%}")
