"""Utility functions for Financial Crisis Early Warning System."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from pathlib import Path
import yaml
import joblib
import warnings
warnings.filterwarnings('ignore')


def set_random_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    
    # Set additional seeds if libraries are available
    try:
        import random
        random.seed(seed)
    except ImportError:
        pass
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
) -> logging.Logger:
    """Set up logging configuration.
    
    Args:
        level: Logging level
        log_file: Path to log file (optional)
        log_format: Log message format
        
    Returns:
        Configured logger
    """
    # Create logs directory if it doesn't exist
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=log_format,
        handlers=handlers
    )
    
    return logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    config_file = Path(config_path)
    config_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def create_directories(directories: List[str]) -> None:
    """Create directories if they don't exist.
    
    Args:
        directories: List of directory paths to create
    """
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def save_model(model: Any, model_path: str) -> None:
    """Save model to file.
    
    Args:
        model: Model object to save
        model_path: Path to save model
    """
    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(model, model_path)


def load_model(model_path: str) -> Any:
    """Load model from file.
    
    Args:
        model_path: Path to model file
        
    Returns:
        Loaded model
    """
    return joblib.load(model_path)


def calculate_correlation_matrix(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate correlation matrix with proper handling of missing values.
    
    Args:
        data: DataFrame with numerical data
        
    Returns:
        Correlation matrix
    """
    return data.corr()


def detect_outliers(data: pd.Series, method: str = "iqr", threshold: float = 1.5) -> pd.Series:
    """Detect outliers in data.
    
    Args:
        data: Data series
        method: Method for outlier detection ('iqr', 'zscore', 'modified_zscore')
        threshold: Threshold for outlier detection
        
    Returns:
        Boolean series indicating outliers
    """
    if method == "iqr":
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        return (data < lower_bound) | (data > upper_bound)
    
    elif method == "zscore":
        z_scores = np.abs((data - data.mean()) / data.std())
        return z_scores > threshold
    
    elif method == "modified_zscore":
        median = data.median()
        mad = np.median(np.abs(data - median))
        modified_z_scores = 0.6745 * (data - median) / mad
        return np.abs(modified_z_scores) > threshold
    
    else:
        raise ValueError(f"Unknown outlier detection method: {method}")


def handle_missing_values(
    data: pd.DataFrame,
    method: str = "forward_fill",
    **kwargs
) -> pd.DataFrame:
    """Handle missing values in DataFrame.
    
    Args:
        data: DataFrame with potential missing values
        method: Method for handling missing values
        **kwargs: Additional parameters for specific methods
        
    Returns:
        DataFrame with missing values handled
    """
    if method == "forward_fill":
        return data.fillna(method='ffill')
    
    elif method == "backward_fill":
        return data.fillna(method='bfill')
    
    elif method == "interpolate":
        return data.interpolate(**kwargs)
    
    elif method == "drop":
        return data.dropna(**kwargs)
    
    elif method == "mean":
        return data.fillna(data.mean())
    
    elif method == "median":
        return data.fillna(data.median())
    
    else:
        raise ValueError(f"Unknown missing value handling method: {method}")


def calculate_rolling_statistics(
    data: pd.Series,
    window: int,
    statistics: List[str] = ["mean", "std", "min", "max"]
) -> pd.DataFrame:
    """Calculate rolling statistics for time series data.
    
    Args:
        data: Time series data
        window: Rolling window size
        statistics: List of statistics to calculate
        
    Returns:
        DataFrame with rolling statistics
    """
    result = pd.DataFrame(index=data.index)
    
    for stat in statistics:
        if stat == "mean":
            result[f"{stat}_{window}"] = data.rolling(window=window).mean()
        elif stat == "std":
            result[f"{stat}_{window}"] = data.rolling(window=window).std()
        elif stat == "min":
            result[f"{stat}_{window}"] = data.rolling(window=window).min()
        elif stat == "max":
            result[f"{stat}_{window}"] = data.rolling(window=window).max()
        elif stat == "median":
            result[f"{stat}_{window}"] = data.rolling(window=window).median()
        elif stat == "sum":
            result[f"{stat}_{window}"] = data.rolling(window=window).sum()
        else:
            raise ValueError(f"Unknown statistic: {stat}")
    
    return result


def calculate_technical_indicators(
    data: pd.DataFrame,
    price_col: str = "close",
    volume_col: Optional[str] = None
) -> pd.DataFrame:
    """Calculate technical indicators for financial data.
    
    Args:
        data: DataFrame with OHLCV data
        price_col: Name of price column
        volume_col: Name of volume column (optional)
        
    Returns:
        DataFrame with technical indicators
    """
    result = data.copy()
    
    # Simple Moving Averages
    for window in [5, 10, 20, 50]:
        result[f"sma_{window}"] = data[price_col].rolling(window=window).mean()
    
    # Exponential Moving Averages
    for span in [5, 10, 20, 50]:
        result[f"ema_{span}"] = data[price_col].ewm(span=span).mean()
    
    # Bollinger Bands
    sma_20 = data[price_col].rolling(window=20).mean()
    std_20 = data[price_col].rolling(window=20).std()
    result["bb_upper"] = sma_20 + (std_20 * 2)
    result["bb_lower"] = sma_20 - (std_20 * 2)
    result["bb_width"] = result["bb_upper"] - result["bb_lower"]
    
    # RSI
    delta = data[price_col].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    result["rsi"] = 100 - (100 / (1 + rs))
    
    # MACD
    ema_12 = data[price_col].ewm(span=12).mean()
    ema_26 = data[price_col].ewm(span=26).mean()
    result["macd"] = ema_12 - ema_26
    result["macd_signal"] = result["macd"].ewm(span=9).mean()
    result["macd_histogram"] = result["macd"] - result["macd_signal"]
    
    # Price-based indicators
    result["price_change"] = data[price_col].pct_change()
    result["price_range"] = (data["high"] - data["low"]) / data[price_col]
    
    if volume_col and volume_col in data.columns:
        # Volume-based indicators
        result["volume_sma"] = data[volume_col].rolling(window=20).mean()
        result["volume_ratio"] = data[volume_col] / result["volume_sma"]
    
    return result


def calculate_performance_metrics(
    returns: np.ndarray,
    benchmark_returns: Optional[np.ndarray] = None,
    risk_free_rate: float = 0.02
) -> Dict[str, float]:
    """Calculate comprehensive performance metrics.
    
    Args:
        returns: Strategy returns
        benchmark_returns: Benchmark returns (optional)
        risk_free_rate: Risk-free rate
        
    Returns:
        Dictionary of performance metrics
    """
    metrics = {}
    
    # Basic metrics
    metrics["total_return"] = np.sum(returns)
    metrics["annualized_return"] = np.mean(returns) * 252
    metrics["volatility"] = np.std(returns) * np.sqrt(252)
    
    # Risk-adjusted metrics
    excess_returns = returns - risk_free_rate / 252
    if np.std(excess_returns) > 0:
        metrics["sharpe_ratio"] = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
    else:
        metrics["sharpe_ratio"] = 0
    
    # Drawdown metrics
    cumulative_returns = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(cumulative_returns)
    drawdown = (cumulative_returns - peak) / peak
    metrics["max_drawdown"] = np.min(drawdown)
    
    # Hit rate
    positive_returns = returns[returns > 0]
    metrics["hit_rate"] = len(positive_returns) / len(returns) if len(returns) > 0 else 0
    
    # Benchmark comparison
    if benchmark_returns is not None:
        excess_returns_vs_benchmark = returns - benchmark_returns
        metrics["alpha"] = np.mean(excess_returns_vs_benchmark) * 252
        metrics["beta"] = np.cov(returns, benchmark_returns)[0, 1] / np.var(benchmark_returns)
        metrics["information_ratio"] = (
            np.mean(excess_returns_vs_benchmark) / np.std(excess_returns_vs_benchmark) * np.sqrt(252)
        )
    
    return metrics


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format value as percentage.
    
    Args:
        value: Value to format
        decimals: Number of decimal places
        
    Returns:
        Formatted percentage string
    """
    return f"{value:.{decimals}%}"


def format_currency(value: float, currency: str = "USD") -> str:
    """Format value as currency.
    
    Args:
        value: Value to format
        currency: Currency symbol
        
    Returns:
        Formatted currency string
    """
    return f"{currency} {value:,.2f}"


def validate_data_quality(data: pd.DataFrame) -> Dict[str, Any]:
    """Validate data quality and return summary.
    
    Args:
        data: DataFrame to validate
        
    Returns:
        Dictionary with data quality metrics
    """
    quality_report = {
        "shape": data.shape,
        "missing_values": data.isnull().sum().to_dict(),
        "missing_percentage": (data.isnull().sum() / len(data) * 100).to_dict(),
        "duplicate_rows": data.duplicated().sum(),
        "data_types": data.dtypes.to_dict(),
        "memory_usage": data.memory_usage(deep=True).sum(),
    }
    
    # Check for infinite values
    infinite_cols = []
    for col in data.select_dtypes(include=[np.number]).columns:
        if np.isinf(data[col]).any():
            infinite_cols.append(col)
    quality_report["infinite_values"] = infinite_cols
    
    return quality_report


def create_summary_statistics(data: pd.DataFrame) -> pd.DataFrame:
    """Create comprehensive summary statistics.
    
    Args:
        data: DataFrame to summarize
        
    Returns:
        DataFrame with summary statistics
    """
    summary = data.describe()
    
    # Add additional statistics
    additional_stats = pd.DataFrame(index=["skewness", "kurtosis", "jarque_bera_pvalue"])
    
    for col in data.select_dtypes(include=[np.number]).columns:
        additional_stats[col] = [
            data[col].skew(),
            data[col].kurtosis(),
            # Jarque-Bera test for normality
            # stats.jarque_bera(data[col].dropna())[1] if len(data[col].dropna()) > 0 else np.nan
        ]
    
    return pd.concat([summary, additional_stats])


def export_results(
    results: Dict[str, Any],
    output_dir: str,
    format: str = "csv"
) -> None:
    """Export results to files.
    
    Args:
        results: Dictionary of results to export
        output_dir: Output directory
        format: Export format ('csv', 'json', 'pickle')
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for name, data in results.items():
        if isinstance(data, pd.DataFrame):
            if format == "csv":
                data.to_csv(output_path / f"{name}.csv")
            elif format == "json":
                data.to_json(output_path / f"{name}.json")
            elif format == "pickle":
                data.to_pickle(output_path / f"{name}.pkl")
        elif isinstance(data, dict):
            if format == "json":
                import json
                with open(output_path / f"{name}.json", 'w') as f:
                    json.dump(data, f, indent=2)
            elif format == "pickle":
                joblib.dump(data, output_path / f"{name}.pkl")


if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Test random seed setting
    set_random_seeds(42)
    print("Random seeds set")
    
    # Test data generation
    np.random.seed(42)
    test_data = pd.DataFrame({
        'price': np.random.randn(100).cumsum() + 100,
        'volume': np.random.randint(1000, 10000, 100)
    })
    
    # Test technical indicators
    test_data['high'] = test_data['price'] * 1.01
    test_data['low'] = test_data['price'] * 0.99
    test_data['close'] = test_data['price']
    
    indicators = calculate_technical_indicators(test_data, price_col='close', volume_col='volume')
    print(f"Generated {len(indicators.columns)} technical indicators")
    
    # Test performance metrics
    returns = np.random.normal(0.001, 0.02, 252)
    metrics = calculate_performance_metrics(returns)
    print(f"Calculated {len(metrics)} performance metrics")
    
    # Test data quality validation
    quality_report = validate_data_quality(test_data)
    print(f"Data quality report generated with {len(quality_report)} metrics")
    
    print("All utility functions tested successfully!")
