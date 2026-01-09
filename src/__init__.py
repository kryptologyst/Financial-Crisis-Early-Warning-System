"""Financial Crisis Early Warning System - Main Package."""

__version__ = "1.0.0"
__author__ = "Financial Crisis Early Warning System Team"
__description__ = "A comprehensive early warning system for detecting signs of impending financial crises"

# Import main modules
from .data.generator import CrisisDataGenerator, DataConfig
from .features.engineering import FeatureEngineer
from .models.classifiers import ModelFactory, ModelTrainer
from .evaluation.metrics import CrisisEvaluator
from .utils.risk_governance import RiskManager, ModelExplainer, GovernanceFramework
from .utils.helpers import set_random_seeds, setup_logging, load_config

__all__ = [
    "CrisisDataGenerator",
    "DataConfig", 
    "FeatureEngineer",
    "ModelFactory",
    "ModelTrainer",
    "CrisisEvaluator",
    "RiskManager",
    "ModelExplainer", 
    "GovernanceFramework",
    "set_random_seeds",
    "setup_logging",
    "load_config"
]
