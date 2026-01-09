"""
Gradient Boosting Models for Election Prediction
Uses XGBoost/LightGBM for accurate vote share prediction
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import logging
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)

# Try to import gradient boosting libraries
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    logger.warning("XGBoost not installed. Install with: pip install xgboost")

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    logger.warning("LightGBM not installed. Install with: pip install lightgbm")

from .baseline import PredictionResult


@dataclass 
class ModelConfig:
    """Configuration for gradient boosting models"""
    n_estimators: int = 500
    max_depth: int = 6
    learning_rate: float = 0.05
    min_child_weight: int = 5
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 50
    random_state: int = 42


class GradientBoostingPredictor:
    """
    Multi-output gradient boosting predictor for election results.
    
    Trains separate models for each party's vote percentage prediction.
    Supports both XGBoost and LightGBM backends.
    """
    
    def __init__(
        self,
        party_ids: List[int],
        party_names: Dict[int, str],
        config: Optional[ModelConfig] = None,
        backend: str = 'xgboost'
    ):
        """
        Initialize the gradient boosting predictor.
        
        Args:
            party_ids: List of party IDs to predict
            party_names: Mapping of party ID to name
            config: Model configuration
            backend: 'xgboost' or 'lightgbm'
        """
        self.party_ids = party_ids
        self.party_names = party_names
        self.config = config or ModelConfig()
        self.backend = backend
        
        # Model storage
        self._models: Dict[int, Any] = {}
        self._feature_names: List[str] = []
        self._is_fitted = False
        
        # Validate backend
        if backend == 'xgboost' and not HAS_XGBOOST:
            raise ImportError("XGBoost not installed")
        if backend == 'lightgbm' and not HAS_LIGHTGBM:
            raise ImportError("LightGBM not installed")
    
    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of feature columns (exclude target and metadata columns)"""
        exclude_patterns = ['final_pct', 'final_votes', 'metadata', '_target', 'target_year']
        return [
            col for col in df.columns
            if not any(pattern in col for pattern in exclude_patterns)
        ]
    
    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        eval_set: Optional[Tuple[pd.DataFrame, pd.DataFrame]] = None,
        verbose: bool = True
    ):
        """
        Train models for all parties.
        
        Args:
            features: Training features
            targets: Training targets (party percentages)
            eval_set: Optional (X_val, y_val) for early stopping
            verbose: Whether to print training progress
        """
        self._feature_names = self._get_feature_columns(features)
        X = features[self._feature_names].values
        
        logger.info(f"Training {len(self.party_ids)} models on {len(features)} samples")
        logger.info(f"Using {len(self._feature_names)} features")
        
        for party_id in self.party_ids:
            # Try both naming conventions
            target_col = f'party_{party_id}_target'
            if target_col not in targets.columns:
                target_col = f'party_{party_id}_final_pct'
            if target_col not in targets.columns:
                logger.warning(f"Target column for party {party_id} not found, skipping")
                continue
            
            y = targets[target_col].values
            
            if self.backend == 'xgboost':
                model = self._train_xgboost(X, y, eval_set, party_id, verbose)
            else:
                model = self._train_lightgbm(X, y, eval_set, party_id, verbose)
            
            self._models[party_id] = model
            
            if verbose:
                logger.info(f"Trained model for party {party_id}: {self.party_names.get(party_id, 'Unknown')}")
        
        self._is_fitted = True
        logger.info("Training complete")
    
    def _train_xgboost(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[Tuple[pd.DataFrame, pd.DataFrame]],
        party_id: int,
        verbose: bool
    ) -> Any:
        """Train XGBoost model"""
        params = {
            'objective': 'reg:squarederror',
            'n_estimators': self.config.n_estimators,
            'max_depth': self.config.max_depth,
            'learning_rate': self.config.learning_rate,
            'min_child_weight': self.config.min_child_weight,
            'subsample': self.config.subsample,
            'colsample_bytree': self.config.colsample_bytree,
            'reg_alpha': self.config.reg_alpha,
            'reg_lambda': self.config.reg_lambda,
            'random_state': self.config.random_state,
            'n_jobs': -1
        }
        
        model = xgb.XGBRegressor(**params)
        
        if eval_set is not None:
            X_val = eval_set[0][self._feature_names].values
            y_val_col = f'party_{party_id}_target'
            if y_val_col not in eval_set[1].columns:
                y_val_col = f'party_{party_id}_final_pct'
            y_val = eval_set[1][y_val_col].values
            model.fit(
                X, y,
                eval_set=[(X_val, y_val)],
                verbose=verbose
            )
        else:
            model.fit(X, y)
        
        return model
    
    def _train_lightgbm(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[Tuple[pd.DataFrame, pd.DataFrame]],
        party_id: int,
        verbose: bool
    ) -> Any:
        """Train LightGBM model"""
        params = {
            'objective': 'regression',
            'n_estimators': self.config.n_estimators,
            'max_depth': self.config.max_depth,
            'learning_rate': self.config.learning_rate,
            'min_child_samples': self.config.min_child_weight,
            'subsample': self.config.subsample,
            'colsample_bytree': self.config.colsample_bytree,
            'reg_alpha': self.config.reg_alpha,
            'reg_lambda': self.config.reg_lambda,
            'random_state': self.config.random_state,
            'n_jobs': -1,
            'verbosity': 1 if verbose else -1
        }
        
        model = lgb.LGBMRegressor(**params)
        
        if eval_set is not None:
            X_val = eval_set[0][self._feature_names].values
            y_val_col = f'party_{party_id}_target'
            if y_val_col not in eval_set[1].columns:
                y_val_col = f'party_{party_id}_final_pct'
            y_val = eval_set[1][y_val_col].values
            model.fit(
                X, y,
                eval_set=[(X_val, y_val)]
            )
        else:
            model.fit(X, y)
        
        return model
    
    def predict(self, features: pd.DataFrame) -> PredictionResult:
        """
        Predict final election results.
        
        Args:
            features: Current voting features
            
        Returns:
            PredictionResult with predictions for all parties
        """
        if not self._is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Only use feature columns that exist in the input
        available_features = [c for c in self._feature_names if c in features.columns]
        if len(available_features) == 0:
            raise ValueError("No matching feature columns found")
        
        X = features[available_features].values
        
        predicted_pct = {}
        for party_id, model in self._models.items():
            pred = model.predict(X)[0]
            predicted_pct[party_id] = max(0, pred)  # Ensure non-negative
        
        # Normalize to sum to 100%
        total_pct = sum(predicted_pct.values())
        if total_pct > 0:
            predicted_pct = {k: v / total_pct * 100 for k, v in predicted_pct.items()}
        
        # Estimate total votes
        estimated_total_votes = 3_928_752
        predicted_votes = {
            party_id: int(pct / 100 * estimated_total_votes)
            for party_id, pct in predicted_pct.items()
        }
        
        return PredictionResult(
            predicted_percentages=predicted_pct,
            predicted_votes=predicted_votes,
            metadata={
                'model': f'gradient_boosting_{self.backend}',
                'n_features': len(self._feature_names),
                'n_parties': len(self._models)
            }
        )
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance aggregated across all party models.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature names and importance scores
        """
        if not self._is_fitted:
            raise ValueError("Model not fitted")
        
        importance_sum = np.zeros(len(self._feature_names))
        
        for model in self._models.values():
            if hasattr(model, 'feature_importances_'):
                importance_sum += model.feature_importances_
        
        importance_df = pd.DataFrame({
            'feature': self._feature_names,
            'importance': importance_sum / len(self._models)
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def save(self, path: str):
        """Save model to disk"""
        save_dict = {
            'models': self._models,
            'feature_names': self._feature_names,
            'party_ids': self.party_ids,
            'party_names': self.party_names,
            'config': self.config,
            'backend': self.backend
        }
        with open(path, 'wb') as f:
            pickle.dump(save_dict, f)
        logger.info(f"Model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'GradientBoostingPredictor':
        """Load model from disk"""
        with open(path, 'rb') as f:
            save_dict = pickle.load(f)
        
        predictor = cls(
            party_ids=save_dict['party_ids'],
            party_names=save_dict['party_names'],
            config=save_dict['config'],
            backend=save_dict['backend']
        )
        predictor._models = save_dict['models']
        predictor._feature_names = save_dict['feature_names']
        predictor._is_fitted = True
        
        logger.info(f"Model loaded from {path}")
        return predictor


class EnsemblePredictor:
    """
    Ensemble of multiple gradient boosting models.
    
    Combines predictions from multiple models (e.g., XGBoost + LightGBM)
    for more robust predictions.
    """
    
    def __init__(
        self,
        party_ids: List[int],
        party_names: Dict[int, str],
        weights: Optional[Dict[str, float]] = None
    ):
        """
        Initialize ensemble predictor.
        
        Args:
            party_ids: List of party IDs
            party_names: Party ID to name mapping
            weights: Optional weights for each model type
        """
        self.party_ids = party_ids
        self.party_names = party_names
        self.weights = weights or {'xgboost': 0.5, 'lightgbm': 0.5}
        self._predictors: Dict[str, GradientBoostingPredictor] = {}
    
    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        eval_set: Optional[Tuple[pd.DataFrame, pd.DataFrame]] = None
    ):
        """Train all ensemble members"""
        for backend in self.weights.keys():
            try:
                predictor = GradientBoostingPredictor(
                    party_ids=self.party_ids,
                    party_names=self.party_names,
                    backend=backend
                )
                predictor.fit(features, targets, eval_set)
                self._predictors[backend] = predictor
            except ImportError:
                logger.warning(f"Skipping {backend} - not installed")
    
    def predict(self, features: pd.DataFrame) -> PredictionResult:
        """Make ensemble prediction"""
        all_predictions = {}
        total_weight = 0
        
        for backend, predictor in self._predictors.items():
            weight = self.weights.get(backend, 1.0)
            result = predictor.predict(features)
            
            for party_id, pct in result.predicted_percentages.items():
                if party_id not in all_predictions:
                    all_predictions[party_id] = 0
                all_predictions[party_id] += pct * weight
            
            total_weight += weight
        
        # Average by total weight
        predicted_pct = {k: v / total_weight for k, v in all_predictions.items()}
        
        # Estimate votes
        estimated_total_votes = 3_928_752
        predicted_votes = {
            party_id: int(pct / 100 * estimated_total_votes)
            for party_id, pct in predicted_pct.items()
        }
        
        return PredictionResult(
            predicted_percentages=predicted_pct,
            predicted_votes=predicted_votes,
            metadata={
                'model': 'ensemble',
                'members': list(self._predictors.keys()),
                'weights': self.weights
            }
        )
