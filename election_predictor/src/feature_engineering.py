"""
Feature Engineering for Election Prediction
Creates features from raw election data for ML models
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging

try:
    from .data_loader import ElectionDataset, ElectionDataLoader
except ImportError:
    from data_loader import ElectionDataset, ElectionDataLoader

logger = logging.getLogger(__name__)


@dataclass
class PredictionFeatures:
    """Container for engineered features and targets"""
    features: pd.DataFrame
    targets: pd.DataFrame
    party_ids: List[int]
    party_names: Dict[int, str]
    metadata: Dict


class FeatureEngineer:
    """
    Creates ML features from election data.
    
    Features include:
    - Geographic aggregations (by region, district)
    - Temporal features (reporting progress)
    - Voting patterns (turnout, valid/invalid ratios)
    - Party-specific partial results
    """
    
    def __init__(self, dataset: ElectionDataset):
        """
        Initialize feature engineer.
        
        Args:
            dataset: Loaded election dataset
        """
        self.dataset = dataset
        self._party_ids = sorted(dataset.final_results['GroupId'].unique())
        self._party_names = dataset.party_names
        
    def create_realtime_features(
        self, 
        reported_results: pd.DataFrame,
        reported_details: pd.DataFrame,
        reporting_percentage: float
    ) -> PredictionFeatures:
        """
        Create features for real-time prediction from partial results.
        
        Args:
            reported_results: Results that have been reported so far
            reported_details: Party-wise vote details reported so far
            reporting_percentage: Percentage of venues that have reported
            
        Returns:
            PredictionFeatures object with features and targets
        """
        features = {}
        
        # 1. Reporting Progress Features
        features['reporting_pct'] = reporting_percentage
        features['venues_reported'] = len(reported_results)
        features['venues_total'] = len(self.dataset.venues)
        
        # 2. Vote aggregate features
        total_valid = reported_results['Egkyra'].sum()
        total_invalid = reported_results['Akyra'].sum()
        total_blank = reported_results['Leyka'].sum()
        total_votes = reported_results['Synolo'].sum()
        
        features['total_valid_votes'] = total_valid
        features['total_votes_cast'] = total_votes
        features['invalid_ratio'] = total_invalid / max(total_votes, 1)
        features['blank_ratio'] = total_blank / max(total_votes, 1)
        
        # 3. Turnout features
        reported_registered = self._get_registered_voters(reported_results['TM_ID'].tolist())
        features['partial_turnout'] = total_votes / max(reported_registered, 1)
        
        # 4. Party-specific partial vote shares
        party_votes = self._aggregate_party_votes(reported_details)
        for party_id in self._party_ids:
            votes = party_votes.get(party_id, 0)
            features[f'party_{party_id}_votes'] = votes
            features[f'party_{party_id}_share'] = votes / max(total_valid, 1)
        
        # 5. Geographic coverage features
        geo_coverage = self._calculate_geographic_coverage(reported_results)
        features.update(geo_coverage)
        
        # 6. Temporal features
        if 'MinutesSincePollsClosed' in reported_results.columns:
            features['avg_reporting_delay'] = reported_results['MinutesSincePollsClosed'].mean()
            features['max_reporting_delay'] = reported_results['MinutesSincePollsClosed'].max()
        
        # Create target (final results)
        targets = self._create_targets()
        
        return PredictionFeatures(
            features=pd.DataFrame([features]),
            targets=targets,
            party_ids=self._party_ids,
            party_names=self._party_names,
            metadata={
                'reporting_percentage': reporting_percentage,
                'total_valid_votes': total_valid
            }
        )
    
    def create_venue_level_features(
        self,
        reported_results: pd.DataFrame,
        reported_details: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Create venue-level features for detailed predictions.
        
        Args:
            reported_results: Results per venue
            reported_details: Party votes per venue
            
        Returns:
            DataFrame with one row per venue and all features
        """
        # Merge venue info with results
        venue_features = self.dataset.venues.merge(
            reported_results,
            on='TM_ID',
            how='inner'
        )
        
        # Calculate voting statistics
        venue_features['turnout'] = venue_features['Synolo'] / venue_features['CATAL'].clip(lower=1)
        venue_features['valid_ratio'] = venue_features['Egkyra'] / venue_features['Synolo'].clip(lower=1)
        
        # Add geographic encoding
        for geo_level in ['EP_ID', 'SNOM_ID', 'PEN_ID', 'DHM_ID']:
            venue_features[f'{geo_level}_encoded'] = pd.factorize(venue_features[geo_level])[0]
        
        # Pivot party votes for each venue
        party_pivot = reported_details.pivot_table(
            index='TM_ID',
            columns='GroupId',
            values='Votes',
            aggfunc='sum',
            fill_value=0
        )
        party_pivot.columns = [f'party_{c}_votes' for c in party_pivot.columns]
        
        venue_features = venue_features.merge(
            party_pivot,
            on='TM_ID',
            how='left'
        )
        
        return venue_features
    
    def create_training_samples(
        self,
        reporting_percentages: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create training samples by simulating different reporting stages.
        
        This takes the full dataset and creates multiple training examples
        by sampling different subsets of venues to simulate partial reporting.
        
        Args:
            reporting_percentages: List of reporting percentages to simulate
            
        Returns:
            Tuple of (features_df, targets_df) for training
        """
        all_features = []
        all_targets = []
        
        for pct in reporting_percentages:
            # Simulate partial reporting
            n_venues = int(len(self.dataset.results) * pct)
            
            # Sample venues (random order to simulate real-time reporting)
            sampled_results = self.dataset.results.sample(n=n_venues, random_state=42)
            sampled_tm_ids = sampled_results['TM_ID'].tolist()
            sampled_details = self.dataset.vote_details[
                self.dataset.vote_details['TM_ID'].isin(sampled_tm_ids)
            ]
            
            # Create features
            sample_features = self.create_realtime_features(
                sampled_results,
                sampled_details,
                pct * 100
            )
            
            all_features.append(sample_features.features)
            all_targets.append(sample_features.targets)
        
        return pd.concat(all_features, ignore_index=True), pd.concat(all_targets, ignore_index=True)
    
    def _aggregate_party_votes(self, details: pd.DataFrame) -> Dict[int, int]:
        """Aggregate votes by party from detail records"""
        return details.groupby('GroupId')['Votes'].sum().to_dict()
    
    def _get_registered_voters(self, tm_ids: List[int]) -> int:
        """Get total registered voters for given venue IDs"""
        return self.dataset.venues[
            self.dataset.venues['TM_ID'].isin(tm_ids)
        ]['CATAL'].sum()
    
    def _calculate_geographic_coverage(self, results: pd.DataFrame) -> Dict[str, float]:
        """Calculate geographic coverage at different levels"""
        reported_tm_ids = results['TM_ID'].tolist()
        reported_venues = self.dataset.venues[
            self.dataset.venues['TM_ID'].isin(reported_tm_ids)
        ]
        
        coverage = {}
        for level in ['EP_ID', 'SNOM_ID', 'PEN_ID', 'EKD_ID']:
            total_units = self.dataset.venues[level].nunique()
            reported_units = reported_venues[level].nunique()
            coverage[f'{level.lower()}_coverage'] = reported_units / total_units
        
        return coverage
    
    def _create_targets(self) -> pd.DataFrame:
        """Create target variables (final vote percentages)"""
        targets = {}
        for _, row in self.dataset.final_results.iterrows():
            party_id = row['GroupId']
            targets[f'party_{party_id}_final_pct'] = row['VotePercentage']
            targets[f'party_{party_id}_final_votes'] = row['Votes']
        
        return pd.DataFrame([targets])


def create_features_from_snapshot(
    loader: ElectionDataLoader,
    minutes_after_close: int
) -> PredictionFeatures:
    """
    Convenience function to create features from a time snapshot.
    
    Args:
        loader: Initialized data loader
        minutes_after_close: Minutes after polls closed
        
    Returns:
        PredictionFeatures for that time point
    """
    dataset = loader.load()
    snapshots = loader.get_temporal_snapshots([minutes_after_close])
    snapshot = snapshots[minutes_after_close]
    
    engineer = FeatureEngineer(dataset)
    return engineer.create_realtime_features(
        snapshot['results'],
        snapshot['vote_details'],
        snapshot['reporting_percentage']
    )


if __name__ == "__main__":
    from pathlib import Path
    
    # Test feature engineering
    data_path = Path(__file__).parent.parent.parent / 'dataset' / 'election_dataset_2024.xlsx'
    loader = ElectionDataLoader(str(data_path))
    dataset = loader.load()
    
    engineer = FeatureEngineer(dataset)
    
    # Create training samples
    features, targets = engineer.create_training_samples()
    print(f"Training samples: {len(features)}")
    print(f"Features: {features.columns.tolist()[:10]}...")
    print(f"Targets: {targets.columns.tolist()[:5]}...")
