"""
Ensemble Meta-Learner for Future Election Prediction
Combines multiple models for robust predictions
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import logging
from pathlib import Path
import pickle

logger = logging.getLogger(__name__)

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class EnsembleConfig:
    """Configuration for ensemble predictor"""
    use_tft: bool = True           # Use Temporal Fusion Transformer
    use_lstm: bool = True          # Use LSTM
    use_xgboost: bool = True       # Use XGBoost
    
    # Meta-learner config
    meta_learner: str = 'weighted_average'  # 'weighted_average', 'stacking', 'voting'
    
    # Model weights (for weighted average)
    weights: Dict[str, float] = field(default_factory=lambda: {
        'tft': 0.4,
        'lstm': 0.3,
        'xgboost': 0.3
    })


class FutureElectionPredictor:
    """
    Ensemble model for predicting future elections.
    
    Combines:
    - Temporal Fusion Transformer (state-of-the-art deep learning)
    - LSTM (captures temporal patterns)
    - XGBoost (robust gradient boosting)
    
    Uses stacking or weighted averaging for final predictions.
    """
    
    def __init__(
        self,
        party_ids: List[int],
        party_names: Dict[int, str],
        config: Optional[EnsembleConfig] = None
    ):
        """
        Initialize ensemble predictor.
        
        Args:
            party_ids: List of party IDs
            party_names: Party ID to name mapping
            config: Ensemble configuration
        """
        self.party_ids = party_ids
        self.party_names = party_names
        self.config = config or EnsembleConfig()
        
        self._models: Dict[str, Any] = {}
        self._is_fitted = False
        self._feature_cols: List[str] = []
    
    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Train all ensemble models.
        
        Args:
            features: Training features
            targets: Target vote percentages
            verbose: Print progress
            
        Returns:
            Training metrics for each model
        """
        self._feature_cols = [c for c in features.columns if c != 'target_year']
        
        metrics = {}
        
        # Train Temporal Fusion Transformer
        if self.config.use_tft and HAS_TORCH:
            try:
                from .temporal_fusion_transformer import TFTPredictor, TFTConfig
                
                logger.info("\n--- Training Temporal Fusion Transformer ---")
                tft_config = TFTConfig(n_parties=len(self.party_ids))
                tft = TFTPredictor(self.party_ids, self.party_names, tft_config)
                history = tft.fit(features, targets, verbose=verbose)
                self._models['tft'] = tft
                metrics['tft'] = {'final_loss': history['loss'][-1]}
                
            except Exception as e:
                logger.warning(f"TFT training failed: {e}")
        
        # Train LSTM
        if self.config.use_lstm and HAS_TORCH:
            try:
                from .lstm_predictor import LSTMPredictor, LSTMConfig
                
                logger.info("\n--- Training LSTM ---")
                lstm = LSTMPredictor(self.party_ids, self.party_names)
                history = lstm.fit(features, targets, verbose=verbose)
                self._models['lstm'] = lstm
                metrics['lstm'] = {'final_loss': history['loss'][-1]}
                
            except Exception as e:
                logger.warning(f"LSTM training failed: {e}")
        
        # Train XGBoost
        if self.config.use_xgboost and HAS_XGB:
            try:
                from .gradient_boosting import GradientBoostingPredictor
                
                logger.info("\n--- Training XGBoost ---")
                xgb_model = GradientBoostingPredictor(
                    self.party_ids, self.party_names, backend='xgboost'
                )
                xgb_model.fit(features, targets, verbose=verbose)
                self._models['xgboost'] = xgb_model
                metrics['xgboost'] = {'trained': True}
                
            except Exception as e:
                logger.warning(f"XGBoost training failed: {e}")
        
        if len(self._models) == 0:
            raise RuntimeError("No models could be trained")
        
        self._is_fitted = True
        logger.info(f"\n✓ Trained {len(self._models)} models: {list(self._models.keys())}")
        
        return metrics
    
    def predict(
        self,
        features: pd.DataFrame,
        return_individual: bool = False
    ) -> Dict[str, Any]:
        """
        Make ensemble predictions.
        
        Args:
            features: Prediction features
            return_individual: Return individual model predictions
            
        Returns:
            Dict with ensemble predictions and optionally individual predictions
        """
        if not self._is_fitted:
            raise ValueError("Model not fitted")
        
        individual_predictions = {}
        
        # Get predictions from each model
        for name, model in self._models.items():
            try:
                result = model.predict(features)
                
                # Normalize to dict format
                if isinstance(result, dict) and 'predictions' in result:
                    preds = result['predictions']
                elif hasattr(result, 'predicted_percentages'):
                    preds = result.predicted_percentages
                else:
                    preds = result
                
                individual_predictions[name] = preds
                
            except Exception as e:
                logger.warning(f"Prediction failed for {name}: {e}")
        
        # Combine predictions
        ensemble_predictions = self._combine_predictions(individual_predictions)
        
        # Calculate confidence intervals from model disagreement
        confidence = self._calculate_confidence(individual_predictions)
        
        result = {
            'predictions': ensemble_predictions,
            'confidence_intervals': confidence,
            'models_used': list(individual_predictions.keys())
        }
        
        if return_individual:
            result['individual_predictions'] = individual_predictions
        
        return result
    
    def _combine_predictions(
        self,
        predictions: Dict[str, Dict[int, float]]
    ) -> Dict[int, float]:
        """Combine predictions using configured method"""
        
        if self.config.meta_learner == 'weighted_average':
            return self._weighted_average(predictions)
        elif self.config.meta_learner == 'voting':
            return self._voting(predictions)
        else:
            return self._weighted_average(predictions)
    
    def _weighted_average(
        self,
        predictions: Dict[str, Dict[int, float]]
    ) -> Dict[int, float]:
        """Weighted average of predictions"""
        
        combined = {}
        total_weight = 0
        
        for model_name, preds in predictions.items():
            weight = self.config.weights.get(model_name, 1.0)
            total_weight += weight
            
            for party_id, pct in preds.items():
                if party_id not in combined:
                    combined[party_id] = 0
                combined[party_id] += pct * weight
        
        if total_weight > 0:
            combined = {k: v / total_weight for k, v in combined.items()}
        
        # Normalize to sum to ~100%
        total_pct = sum(combined.values())
        if total_pct > 0:
            combined = {k: v / total_pct * 100 for k, v in combined.items()}
        
        return combined
    
    def _voting(
        self,
        predictions: Dict[str, Dict[int, float]]
    ) -> Dict[int, float]:
        """Simple average (equal voting)"""
        
        combined = {}
        
        for preds in predictions.values():
            for party_id, pct in preds.items():
                if party_id not in combined:
                    combined[party_id] = []
                combined[party_id].append(pct)
        
        return {k: np.mean(v) for k, v in combined.items()}
    
    def _calculate_confidence(
        self,
        predictions: Dict[str, Dict[int, float]]
    ) -> Dict[int, Tuple[float, float]]:
        """Calculate confidence intervals from model disagreement"""
        
        confidence = {}
        
        # Collect all predictions per party
        party_preds = {}
        for preds in predictions.values():
            for party_id, pct in preds.items():
                if party_id not in party_preds:
                    party_preds[party_id] = []
                party_preds[party_id].append(pct)
        
        # Calculate intervals
        for party_id, pcts in party_preds.items():
            if len(pcts) > 1:
                mean_pct = np.mean(pcts)
                std_pct = np.std(pcts)
                
                # 95% confidence interval
                margin = 1.96 * std_pct
                confidence[party_id] = (
                    max(0, mean_pct - margin),
                    min(100, mean_pct + margin)
                )
            else:
                # Single model - use ±2% default
                confidence[party_id] = (
                    max(0, pcts[0] - 2),
                    min(100, pcts[0] + 2)
                )
        
        return confidence
    
    def predict_next_election(
        self,
        dataset,  # MultiYearDataset
        target_year: int,
        lookback_years: int = 3
    ) -> Dict[str, Any]:
        """
        Predict the next election from historical data.
        
        Args:
            dataset: MultiYearDataset with historical elections
            target_year: Year to predict
            lookback_years: Years of history to use
            
        Returns:
            Prediction results
        """
        # Import here to avoid circular import
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from multi_year_loader import TemporalFeatureEngineer
        
        engineer = TemporalFeatureEngineer(dataset)
        features = engineer.create_prediction_features(target_year, lookback_years)
        
        return self.predict(features)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get aggregated feature importance"""
        
        importance_dfs = []
        
        # Get importance from XGBoost
        if 'xgboost' in self._models:
            try:
                imp = self._models['xgboost'].get_feature_importance()
                imp['model'] = 'xgboost'
                importance_dfs.append(imp)
            except Exception:
                pass
        
        if importance_dfs:
            combined = pd.concat(importance_dfs, ignore_index=True)
            aggregated = combined.groupby('feature')['importance'].mean().reset_index()
            return aggregated.sort_values('importance', ascending=False)
        
        return pd.DataFrame()
    
    def save(self, path: str):
        """Save ensemble to disk"""
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save each model
        for name, model in self._models.items():
            model_path = save_dir / f'{name}_model'
            if hasattr(model, 'save'):
                model.save(str(model_path))
        
        # Save config and metadata
        with open(save_dir / 'ensemble_config.pkl', 'wb') as f:
            pickle.dump({
                'party_ids': self.party_ids,
                'party_names': self.party_names,
                'config': self.config,
                'feature_cols': self._feature_cols,
                'model_names': list(self._models.keys())
            }, f)
        
        logger.info(f"Ensemble saved to {save_dir}")
    
    @classmethod
    def load(cls, path: str) -> 'FutureElectionPredictor':
        """Load ensemble from disk"""
        save_dir = Path(path)
        
        with open(save_dir / 'ensemble_config.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        predictor = cls(
            party_ids=metadata['party_ids'],
            party_names=metadata['party_names'],
            config=metadata['config']
        )
        predictor._feature_cols = metadata['feature_cols']
        
        # Load models
        for name in metadata['model_names']:
            model_path = save_dir / f'{name}_model'
            if model_path.exists() or (save_dir / f'{name}_model.pt').exists():
                try:
                    if name == 'tft':
                        from .temporal_fusion_transformer import TFTPredictor
                        predictor._models[name] = TFTPredictor.load(str(model_path))
                    elif name == 'lstm':
                        from .lstm_predictor import LSTMPredictor
                        predictor._models[name] = LSTMPredictor.load(str(model_path))
                    elif name == 'xgboost':
                        from .gradient_boosting import GradientBoostingPredictor
                        predictor._models[name] = GradientBoostingPredictor.load(str(model_path))
                except Exception as e:
                    logger.warning(f"Could not load {name}: {e}")
        
        predictor._is_fitted = len(predictor._models) > 0
        return predictor
