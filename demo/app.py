"""Streamlit demo application for Financial Crisis Early Warning System."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yaml
import joblib
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')

from data.generator import CrisisDataGenerator, DataConfig
from features.engineering import FeatureEngineer
from models.classifiers import ModelFactory
from evaluation.metrics import CrisisEvaluator


# Page configuration
st.set_page_config(
    page_title="Financial Crisis Early Warning System",
    page_icon="⚠️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .disclaimer {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #dee2e6;
        margin: 0.5rem 0;
    }
    .crisis-alert {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">Financial Crisis Early Warning System</h1>', unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="disclaimer">
    <h4>⚠️ IMPORTANT DISCLAIMER</h4>
    <p><strong>This is a research and educational demonstration only.</strong></p>
    <p>This system is NOT intended for investment advice or real-world financial decision making. 
    All predictions, backtests, and analyses are hypothetical and may be inaccurate. 
    Past performance does not guarantee future results. Always consult qualified financial 
    professionals before making investment decisions.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_data
def load_config():
    """Load configuration."""
    try:
        with open('configs/default.yaml', 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        return None


@st.cache_data
def generate_sample_data():
    """Generate sample data for demonstration."""
    config = DataConfig(n_samples=500, n_crises=25)
    generator = CrisisDataGenerator(config)
    features, labels = generator.generate_dataset()
    return features, labels


@st.cache_data
def load_trained_models():
    """Load trained models if available."""
    models = {}
    models_dir = Path('models')
    
    if models_dir.exists():
        for model_file in models_dir.glob('*.joblib'):
            try:
                model_name = model_file.stem
                model = joblib.load(model_file)
                models[model_name] = model
            except Exception as e:
                st.error(f"Error loading model {model_file}: {e}")
    
    return models


def create_economic_indicators_plot(features_df):
    """Create economic indicators visualization."""
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=['Interest Rate', 'Inflation', 'Unemployment', 
                       'Stock Market Performance', 'Credit Spread', 'Market Volatility'],
        vertical_spacing=0.1
    )
    
    indicators = [
        ('interest_rate', 1, 1),
        ('inflation', 1, 2),
        ('unemployment', 2, 1),
        ('stock_market_performance', 2, 2),
        ('credit_spread', 3, 1),
        ('market_volatility', 3, 2)
    ]
    
    for indicator, row, col in indicators:
        if indicator in features_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=features_df.index,
                    y=features_df[indicator],
                    mode='lines',
                    name=indicator.replace('_', ' ').title(),
                    line=dict(width=2)
                ),
                row=row, col=col
            )
    
    fig.update_layout(
        height=800,
        title_text="Economic Indicators Over Time",
        showlegend=False
    )
    
    return fig


def create_crisis_timeline_plot(features_df, labels_series):
    """Create crisis timeline visualization."""
    fig = go.Figure()
    
    # Add economic indicators
    fig.add_trace(go.Scatter(
        x=features_df.index,
        y=features_df['interest_rate'],
        mode='lines',
        name='Interest Rate',
        yaxis='y1',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=features_df.index,
        y=features_df['unemployment'],
        mode='lines',
        name='Unemployment',
        yaxis='y2',
        line=dict(color='red', width=2)
    ))
    
    # Add crisis periods
    crisis_periods = labels_series[labels_series == 1]
    if len(crisis_periods) > 0:
        fig.add_trace(go.Scatter(
            x=crisis_periods.index,
            y=[max(features_df['interest_rate'].max(), features_df['unemployment'].max())] * len(crisis_periods),
            mode='markers',
            name='Crisis Periods',
            marker=dict(color='red', size=10, symbol='triangle-up'),
            yaxis='y1'
        ))
    
    fig.update_layout(
        title="Crisis Timeline with Key Indicators",
        xaxis_title="Date",
        yaxis=dict(title="Interest Rate", side="left"),
        yaxis2=dict(title="Unemployment Rate", side="right", overlaying="y"),
        height=500
    )
    
    return fig


def create_model_comparison_chart(evaluation_results):
    """Create model comparison chart."""
    if not evaluation_results:
        return None
    
    models = list(evaluation_results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    
    fig = go.Figure()
    
    for metric in metrics:
        values = [evaluation_results[model]['ml_metrics'].get(metric, 0) for model in models]
        fig.add_trace(go.Bar(
            name=metric.replace('_', ' ').title(),
            x=models,
            y=values,
            text=[f'{v:.3f}' for v in values],
            textposition='auto'
        ))
    
    fig.update_layout(
        title="Model Performance Comparison",
        xaxis_title="Models",
        yaxis_title="Score",
        barmode='group',
        height=500
    )
    
    return fig


def create_feature_importance_plot(feature_importance_df):
    """Create feature importance plot."""
    if feature_importance_df is None or feature_importance_df.empty:
        return None
    
    # Take top 20 features
    top_features = feature_importance_df.head(20)
    
    fig = go.Figure(go.Bar(
        x=top_features['importance'],
        y=top_features['feature'],
        orientation='h',
        text=[f'{x:.3f}' for x in top_features['importance']],
        textposition='auto'
    ))
    
    fig.update_layout(
        title="Top 20 Feature Importance",
        xaxis_title="Importance",
        yaxis_title="Features",
        height=600
    )
    
    return fig


def main():
    """Main Streamlit application."""
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Overview", "Data Analysis", "Model Training", "Predictions", "Risk Assessment"]
    )
    
    # Load configuration
    config = load_config()
    if config is None:
        st.error("Configuration file not found. Please ensure configs/default.yaml exists.")
        return
    
    if page == "Overview":
        st.header("System Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("System Capabilities")
            st.markdown("""
            - **Real-time Monitoring**: Continuous analysis of economic indicators
            - **Early Warning**: Predict crisis periods with lead time
            - **Risk Assessment**: Comprehensive risk metrics and VaR calculations
            - **Multiple Models**: Ensemble of advanced ML algorithms
            - **Explainability**: SHAP values and feature importance analysis
            """)
        
        with col2:
            st.subheader("Key Features")
            st.markdown("""
            - Interest Rate Analysis
            - Inflation Monitoring
            - Unemployment Tracking
            - Market Volatility Assessment
            - Credit Spread Analysis
            - GDP Growth Monitoring
            """)
        
        # Load sample data for overview
        features, labels = generate_sample_data()
        
        st.subheader("Sample Data Overview")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Samples", len(features))
        with col2:
            st.metric("Crisis Periods", int(labels.sum()))
        with col3:
            st.metric("Crisis Rate", f"{labels.mean():.1%}")
    
    elif page == "Data Analysis":
        st.header("Economic Data Analysis")
        
        # Generate sample data
        features, labels = generate_sample_data()
        
        # Economic indicators plot
        st.subheader("Economic Indicators")
        indicators_plot = create_economic_indicators_plot(features)
        st.plotly_chart(indicators_plot, use_container_width=True)
        
        # Crisis timeline
        st.subheader("Crisis Timeline")
        timeline_plot = create_crisis_timeline_plot(features, labels)
        st.plotly_chart(timeline_plot, use_container_width=True)
        
        # Data statistics
        st.subheader("Data Statistics")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Descriptive Statistics**")
            st.dataframe(features.describe())
        
        with col2:
            st.write("**Correlation Matrix**")
            corr_matrix = features.corr()
            fig = px.imshow(corr_matrix, text_auto=True, aspect="auto")
            st.plotly_chart(fig, use_container_width=True)
    
    elif page == "Model Training":
        st.header("Model Training and Evaluation")
        
        # Check if models exist
        trained_models = load_trained_models()
        
        if not trained_models:
            st.warning("No trained models found. Please run the training script first.")
            st.code("python scripts/train.py --config configs/default.yaml")
            return
        
        st.success(f"Found {len(trained_models)} trained models")
        
        # Model comparison
        st.subheader("Model Performance Comparison")
        
        # Load evaluation results if available
        try:
            results_df = pd.read_csv('results/evaluation_results.csv', index_col=0)
            evaluation_results = results_df.to_dict('index')
            
            comparison_chart = create_model_comparison_chart(evaluation_results)
            if comparison_chart:
                st.plotly_chart(comparison_chart, use_container_width=True)
            
            # Display results table
            st.subheader("Detailed Results")
            st.dataframe(results_df)
            
        except FileNotFoundError:
            st.warning("Evaluation results not found. Please run the training script first.")
        
        # Feature importance
        st.subheader("Feature Importance Analysis")
        
        # Generate sample feature importance (in real implementation, this would come from trained models)
        feature_names = [
            'interest_rate_ma_12', 'inflation_std_6', 'unemployment_zscore_24',
            'stock_market_performance_momentum_3', 'credit_spread_ratio',
            'market_volatility_ma_6', 'economic_momentum', 'high_vol_regime'
        ]
        
        importance_values = np.random.exponential(0.1, len(feature_names))
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_values
        }).sort_values('importance', ascending=False)
        
        importance_plot = create_feature_importance_plot(feature_importance_df)
        if importance_plot:
            st.plotly_chart(importance_plot, use_container_width=True)
    
    elif page == "Predictions":
        st.header("Crisis Prediction")
        
        st.subheader("Current Economic Conditions")
        
        # Input sliders for economic indicators
        col1, col2 = st.columns(2)
        
        with col1:
            interest_rate = st.slider("Interest Rate (%)", 0.0, 10.0, 4.5, 0.1)
            inflation = st.slider("Inflation Rate (%)", -2.0, 8.0, 2.2, 0.1)
            unemployment = st.slider("Unemployment Rate (%)", 2.0, 15.0, 5.5, 0.1)
        
        with col2:
            stock_performance = st.slider("Stock Market Performance (%)", -5.0, 5.0, 0.0, 0.1)
            credit_spread = st.slider("Credit Spread (%)", 0.5, 5.0, 2.0, 0.1)
            market_volatility = st.slider("Market Volatility", 5.0, 50.0, 15.0, 1.0)
        
        # Create input data
        input_data = np.array([[
            interest_rate, inflation, unemployment, 
            stock_performance, credit_spread, market_volatility
        ]])
        
        # Load models and make predictions
        trained_models = load_trained_models()
        
        if trained_models:
            st.subheader("Crisis Probability Predictions")
            
            predictions = {}
            for model_name, model in trained_models.items():
                try:
                    proba = model.predict_proba(input_data)[0, 1]
                    predictions[model_name] = proba
                except Exception as e:
                    st.error(f"Error with {model_name}: {e}")
            
            if predictions:
                # Display predictions
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    avg_prob = np.mean(list(predictions.values()))
                    st.metric("Average Probability", f"{avg_prob:.1%}")
                
                with col2:
                    max_prob = max(predictions.values())
                    st.metric("Maximum Probability", f"{max_prob:.1%}")
                
                with col3:
                    min_prob = min(predictions.values())
                    st.metric("Minimum Probability", f"{min_prob:.1%}")
                
                # Individual model predictions
                st.subheader("Individual Model Predictions")
                for model_name, prob in predictions.items():
                    col1, col2 = st.columns([1, 3])
                    with col1:
                        st.write(f"**{model_name}**")
                    with col2:
                        st.progress(prob)
                        st.write(f"{prob:.1%}")
                
                # Crisis alert
                if avg_prob > 0.7:
                    st.markdown("""
                    <div class="crisis-alert">
                        <h4>🚨 HIGH CRISIS RISK DETECTED</h4>
                        <p>The system indicates a high probability of financial crisis based on current economic conditions.</p>
                    </div>
                    """, unsafe_allow_html=True)
                elif avg_prob > 0.4:
                    st.markdown("""
                    <div class="crisis-alert">
                        <h4>⚠️ ELEVATED CRISIS RISK</h4>
                        <p>The system indicates elevated risk of financial crisis. Monitor conditions closely.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.success("✅ Low crisis risk detected")
        
        else:
            st.warning("No trained models available for predictions.")
    
    elif page == "Risk Assessment":
        st.header("Risk Assessment and Management")
        
        st.subheader("Risk Metrics")
        
        # Generate sample risk metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("VaR (95%)", "2.3%")
        with col2:
            st.metric("Expected Shortfall", "3.1%")
        with col3:
            st.metric("Max Drawdown", "8.5%")
        with col4:
            st.metric("Sharpe Ratio", "1.2")
        
        st.subheader("Risk Monitoring Dashboard")
        
        # Generate sample risk data
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        risk_data = pd.DataFrame({
            'date': dates,
            'var_95': np.random.exponential(0.02, 100),
            'expected_shortfall': np.random.exponential(0.03, 100),
            'max_drawdown': np.random.exponential(0.05, 100)
        })
        
        # Risk metrics over time
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=risk_data['date'],
            y=risk_data['var_95'],
            mode='lines',
            name='VaR (95%)',
            line=dict(color='red', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=risk_data['date'],
            y=risk_data['expected_shortfall'],
            mode='lines',
            name='Expected Shortfall',
            line=dict(color='orange', width=2)
        ))
        
        fig.update_layout(
            title="Risk Metrics Over Time",
            xaxis_title="Date",
            yaxis_title="Risk Level",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Risk Management Guidelines")
        st.markdown("""
        - **Position Sizing**: Limit exposure to high-risk assets
        - **Stop Loss**: Implement automatic stop-loss mechanisms
        - **Diversification**: Maintain diversified portfolio
        - **Monitoring**: Continuous monitoring of risk metrics
        - **Stress Testing**: Regular stress testing scenarios
        """)


if __name__ == "__main__":
    main()
