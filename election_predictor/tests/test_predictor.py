"""
Tests for Election Prediction System
"""

import pytest
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


class TestDataLoader:
    """Tests for data loading functionality"""
    
    def test_load_dataset(self):
        """Test that dataset loads correctly"""
        from data_loader import ElectionDataLoader
        
        data_path = Path(__file__).parent.parent / 'dataset' / 'election_dataset_2024.xlsx'
        loader = ElectionDataLoader(str(data_path))
        dataset = loader.load()
        
        assert dataset is not None
        assert dataset.num_venues > 0
        assert dataset.num_parties > 0
        assert dataset.total_registered > 0
    
    def test_dataset_structure(self):
        """Test dataset has expected structure"""
        from data_loader import load_election_data
        
        dataset = load_election_data()
        
        # Check venues sheet
        assert 'TM_ID' in dataset.venues.columns
        assert 'EKD_ID' in dataset.venues.columns
        assert 'CATAL' in dataset.venues.columns
        
        # Check results sheet
        assert 'TM_ID' in dataset.results.columns
        assert 'Egkyra' in dataset.results.columns
        assert 'LastUpdate' in dataset.results.columns
        
        # Check vote details
        assert 'GroupId' in dataset.vote_details.columns
        assert 'Votes' in dataset.vote_details.columns
    
    def test_temporal_snapshots(self):
        """Test temporal snapshot creation"""
        from data_loader import ElectionDataLoader
        
        data_path = Path(__file__).parent.parent / 'dataset' / 'election_dataset_2024.xlsx'
        loader = ElectionDataLoader(str(data_path))
        
        snapshots = loader.get_temporal_snapshots([30, 60, 120])
        
        assert 30 in snapshots
        assert 60 in snapshots
        assert 120 in snapshots
        
        # Later snapshots should have more data
        assert snapshots[60]['venues_reported'] >= snapshots[30]['venues_reported']
        assert snapshots[120]['venues_reported'] >= snapshots[60]['venues_reported']


class TestFeatureEngineering:
    """Tests for feature engineering"""
    
    def test_create_features(self):
        """Test feature creation"""
        from data_loader import ElectionDataLoader
        from feature_engineering import FeatureEngineer
        
        data_path = Path(__file__).parent.parent / 'dataset' / 'election_dataset_2024.xlsx'
        loader = ElectionDataLoader(str(data_path))
        dataset = loader.load()
        
        engineer = FeatureEngineer(dataset)
        
        # Get snapshot
        snapshots = loader.get_temporal_snapshots([60])
        snapshot = snapshots[60]
        
        # Create features
        features = engineer.create_realtime_features(
            snapshot['results'],
            snapshot['vote_details'],
            snapshot['reporting_percentage']
        )
        
        assert features.features is not None
        assert len(features.features) > 0
        assert 'reporting_pct' in features.features.columns
    
    def test_training_samples(self):
        """Test training sample generation"""
        from data_loader import load_election_data
        from feature_engineering import FeatureEngineer
        
        dataset = load_election_data()
        engineer = FeatureEngineer(dataset)
        
        features, targets = engineer.create_training_samples([0.25, 0.5, 0.75])
        
        assert len(features) == 3
        assert len(targets) == 3


class TestBaseline:
    """Tests for baseline models"""
    
    def test_baseline_predictor(self):
        """Test baseline predictor"""
        from data_loader import load_election_data, ElectionDataLoader
        from feature_engineering import FeatureEngineer
        from models.baseline import BaselinePredictor
        
        data_path = Path(__file__).parent.parent / 'dataset' / 'election_dataset_2024.xlsx'
        loader = ElectionDataLoader(str(data_path))
        dataset = loader.load()
        
        engineer = FeatureEngineer(dataset)
        predictor = BaselinePredictor(
            party_ids=list(dataset.party_names.keys()),
            party_names=dataset.party_names
        )
        
        # Get snapshot and predict
        snapshots = loader.get_temporal_snapshots([60])
        snapshot = snapshots[60]
        
        features = engineer.create_realtime_features(
            snapshot['results'],
            snapshot['vote_details'],
            snapshot['reporting_percentage']
        )
        
        result = predictor.predict(features.features)
        
        # Check predictions exist
        assert len(result.predicted_percentages) > 0
        assert len(result.predicted_votes) > 0
        
        # Check predictions sum to 100%
        total_pct = sum(result.predicted_percentages.values())
        assert abs(total_pct - 100) < 0.1
    
    def test_weighted_predictor(self):
        """Test weighted average predictor"""
        from data_loader import load_election_data, ElectionDataLoader
        from feature_engineering import FeatureEngineer
        from models.baseline import WeightedAveragePredictor
        
        data_path = Path(__file__).parent.parent / 'dataset' / 'election_dataset_2024.xlsx'
        loader = ElectionDataLoader(str(data_path))
        dataset = loader.load()
        
        engineer = FeatureEngineer(dataset)
        predictor = WeightedAveragePredictor(
            party_ids=list(dataset.party_names.keys()),
            party_names=dataset.party_names
        )
        
        # Get snapshot and predict
        snapshots = loader.get_temporal_snapshots([120])
        snapshot = snapshots[120]
        
        features = engineer.create_realtime_features(
            snapshot['results'],
            snapshot['vote_details'],
            snapshot['reporting_percentage']
        )
        
        result = predictor.predict(features.features)
        
        # Check confidence intervals exist
        assert result.confidence_intervals is not None
        
        # Check predictions are reasonable (within 0-100%)
        for pct in result.predicted_percentages.values():
            assert 0 <= pct <= 100


class TestPredictionAccuracy:
    """Test prediction accuracy metrics"""
    
    def test_accuracy_improves_with_reporting(self):
        """Test that accuracy improves as more venues report"""
        from data_loader import ElectionDataLoader
        from feature_engineering import FeatureEngineer
        from models.baseline import WeightedAveragePredictor
        
        data_path = Path(__file__).parent.parent / 'dataset' / 'election_dataset_2024.xlsx'
        loader = ElectionDataLoader(str(data_path))
        dataset = loader.load()
        
        engineer = FeatureEngineer(dataset)
        predictor = WeightedAveragePredictor(
            party_ids=list(dataset.party_names.keys()),
            party_names=dataset.party_names
        )
        
        # Get actual final results
        actual_pct = {
            int(row['GroupId']): row['VotePercentage']
            for _, row in dataset.final_results.iterrows()
        }
        
        # Test at different intervals
        errors = {}
        for minutes in [30, 120]:
            snapshots = loader.get_temporal_snapshots([minutes])
            snapshot = snapshots[minutes]
            
            features = engineer.create_realtime_features(
                snapshot['results'],
                snapshot['vote_details'],
                snapshot['reporting_percentage']
            )
            
            result = predictor.predict(features.features)
            
            # Calculate mean error
            mae = np.mean([
                abs(result.predicted_percentages.get(pid, 0) - actual_pct.get(pid, 0))
                for pid in actual_pct.keys()
            ])
            errors[minutes] = mae
        
        # Error at 120 min should be lower than at 30 min
        assert errors[120] < errors[30]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
