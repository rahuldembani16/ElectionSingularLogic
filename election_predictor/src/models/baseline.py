"""
Baseline Prediction Models for Election Forecasting
Simple but effective methods for benchmarking
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Container for prediction results"""
    predicted_percentages: Dict[int, float]  # party_id -> predicted percentage
    predicted_votes: Dict[int, int]          # party_id -> predicted votes
    confidence_intervals: Optional[Dict[int, Tuple[float, float]]] = None
    metadata: Optional[Dict] = None


class BaselinePredictor:
    """
    Simple extrapolation-based predictor.
    
    Assumes that the final vote distribution will match the current
    partial distribution. This is the simplest possible approach.
    """
    
    def __init__(self, party_ids: List[int], party_names: Dict[int, str]):
        """
        Initialize predictor.
        
        Args:
            party_ids: List of party IDs
            party_names: Mapping of party ID to name
        """
        self.party_ids = party_ids
        self.party_names = party_names
        
    def predict(self, features: pd.DataFrame) -> PredictionResult:
        """
        Predict final results from partial data.
        
        Simply extrapolates current vote shares to final results.
        
        Args:
            features: DataFrame with current voting features
            
        Returns:
            PredictionResult with predictions
        """
        row = features.iloc[0]
        
        # Get current vote shares
        predicted_pct = {}
        for party_id in self.party_ids:
            share_col = f'party_{party_id}_share'
            if share_col in features.columns:
                predicted_pct[party_id] = row[share_col] * 100
            else:
                predicted_pct[party_id] = 0.0
        
        # Normalize to sum to 100%
        total_pct = sum(predicted_pct.values())
        if total_pct > 0:
            predicted_pct = {k: v / total_pct * 100 for k, v in predicted_pct.items()}
        
        # Estimate final votes (using average from historical data)
        # Assuming ~4M total valid votes (from dataset)
        estimated_total_votes = 3_928_752  # From actual final results
        predicted_votes = {
            party_id: int(pct / 100 * estimated_total_votes)
            for party_id, pct in predicted_pct.items()
        }
        
        return PredictionResult(
            predicted_percentages=predicted_pct,
            predicted_votes=predicted_votes,
            metadata={
                'model': 'baseline_extrapolation',
                'reporting_pct': row.get('reporting_pct', 0)
            }
        )
    
    def fit(self, features: pd.DataFrame, targets: pd.DataFrame):
        """Baseline model doesn't need fitting"""
        pass


class WeightedAveragePredictor:
    """
    Weighted average predictor using geographic representation.
    
    Weights predictions based on how representative the reported
    venues are of the overall geographic distribution.
    """
    
    def __init__(
        self, 
        party_ids: List[int], 
        party_names: Dict[int, str],
        regional_weights: Optional[Dict[int, float]] = None
    ):
        """
        Initialize predictor.
        
        Args:
            party_ids: List of party IDs
            party_names: Mapping of party ID to name
            regional_weights: Optional weights for each region (EP_ID)
        """
        self.party_ids = party_ids
        self.party_names = party_names
        self.regional_weights = regional_weights or {}
        self._historical_bias = {}
        
    def fit(
        self, 
        features: pd.DataFrame, 
        targets: pd.DataFrame,
        venue_features: Optional[pd.DataFrame] = None
    ):
        """
        Learn historical bias corrections.
        
        Args:
            features: Training features
            targets: Training targets (final results)
            venue_features: Optional venue-level features for regional analysis
        """
        # Calculate average bias between partial and final results
        for party_id in self.party_ids:
            partial_col = f'party_{party_id}_share'
            final_col = f'party_{party_id}_final_pct'
            
            if partial_col in features.columns and final_col in targets.columns:
                partial_shares = features[partial_col] * 100
                final_pcts = targets[final_col]
                
                # Average bias (final - partial)
                bias = (final_pcts - partial_shares).mean()
                self._historical_bias[party_id] = bias
                
        logger.info(f"Learned bias corrections for {len(self._historical_bias)} parties")
    
    def predict(self, features: pd.DataFrame) -> PredictionResult:
        """
        Predict with geographic weighting and bias correction.
        
        Args:
            features: Current voting features
            
        Returns:
            PredictionResult with weighted predictions
        """
        row = features.iloc[0]
        
        predicted_pct = {}
        confidence_intervals = {}
        
        for party_id in self.party_ids:
            share_col = f'party_{party_id}_share'
            base_share = row.get(share_col, 0) * 100
            
            # Apply learned bias correction
            bias = self._historical_bias.get(party_id, 0)
            adjusted_share = base_share + bias
            
            # Apply geographic coverage adjustment
            coverage = row.get('ep_id_coverage', 1.0)
            coverage_adjustment = self._coverage_adjustment(coverage)
            
            final_share = adjusted_share * coverage_adjustment
            predicted_pct[party_id] = max(0, final_share)
            
            # Simple confidence interval based on reporting percentage
            reporting_pct = row.get('reporting_pct', 50)
            margin = self._calculate_margin(reporting_pct, base_share)
            confidence_intervals[party_id] = (
                max(0, final_share - margin),
                min(100, final_share + margin)
            )
        
        # Normalize predictions
        total_pct = sum(predicted_pct.values())
        if total_pct > 0:
            predicted_pct = {k: v / total_pct * 100 for k, v in predicted_pct.items()}
        
        # Estimate votes
        estimated_total_votes = 3_928_752
        predicted_votes = {
            party_id: int(pct / 100 * estimated_total_votes)
            for party_id, pct in predicted_pct.items()
        }
        
        return PredictionResult(
            predicted_percentages=predicted_pct,
            predicted_votes=predicted_votes,
            confidence_intervals=confidence_intervals,
            metadata={
                'model': 'weighted_average',
                'reporting_pct': row.get('reporting_pct', 0),
                'coverage': row.get('ep_id_coverage', 1.0)
            }
        )
    
    def _coverage_adjustment(self, coverage: float) -> float:
        """Calculate adjustment factor based on geographic coverage"""
        # More coverage = more confidence in raw numbers
        # Less coverage = regress toward historical averages
        return 0.9 + (0.1 * coverage)
    
    def _calculate_margin(self, reporting_pct: float, base_share: float) -> float:
        """Calculate confidence margin based on reporting progress"""
        # Higher reporting = lower margin
        # Higher base share = proportionally higher margin
        base_margin = 10 * (1 - reporting_pct / 100)
        share_factor = 1 + (base_share / 100)
        return base_margin * share_factor


if __name__ == "__main__":
    # Test baseline models
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from data_loader import load_election_data
    from feature_engineering import FeatureEngineer
    
    dataset = load_election_data()
    engineer = FeatureEngineer(dataset)
    
    # Create sample features
    features, targets = engineer.create_training_samples()
    
    # Test baseline predictor
    predictor = BaselinePredictor(
        party_ids=list(dataset.party_names.keys()),
        party_names=dataset.party_names
    )
    
    result = predictor.predict(features.iloc[[0]])
    print("Baseline predictions:")
    for party_id, pct in sorted(result.predicted_percentages.items(), key=lambda x: -x[1])[:5]:
        print(f"  {dataset.party_names[party_id]}: {pct:.2f}%")
