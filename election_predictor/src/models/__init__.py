# Election Predictor - Models Module
"""
ML/DL models for election prediction
"""

from .baseline import BaselinePredictor, WeightedAveragePredictor
from .gradient_boosting import GradientBoostingPredictor

# Deep learning models (optional - require PyTorch)
try:
    from .transformer_predictor import TransformerPredictor
    from .temporal_fusion_transformer import TFTPredictor
    from .lstm_predictor import LSTMPredictor
    from .ensemble import FutureElectionPredictor
except ImportError:
    TransformerPredictor = None
    TFTPredictor = None
    LSTMPredictor = None
    FutureElectionPredictor = None

__all__ = [
    'BaselinePredictor',
    'WeightedAveragePredictor', 
    'GradientBoostingPredictor',
    'TransformerPredictor',
    'TFTPredictor',
    'LSTMPredictor',
    'FutureElectionPredictor'
]
