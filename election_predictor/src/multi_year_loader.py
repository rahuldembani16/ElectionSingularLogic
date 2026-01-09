"""
Multi-Year Election Data Loader
Loads and processes multiple years of election data for future prediction
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ElectionYear:
    """Data for a single election year"""
    year: int
    venues: pd.DataFrame
    results: pd.DataFrame
    vote_details: pd.DataFrame
    final_results: pd.DataFrame
    
    @property
    def total_votes(self) -> int:
        return self.final_results['Votes'].sum()
    
    @property
    def winner(self) -> str:
        return self.final_results.iloc[0]['GroupName']
    
    @property
    def winner_pct(self) -> float:
        return self.final_results.iloc[0]['Votes'] / self.total_votes * 100
    
    def get_party_pct(self, party_id: int) -> float:
        """Get vote percentage for a party"""
        match = self.final_results[self.final_results['GroupId'] == party_id]
        if len(match) > 0:
            return match.iloc[0]['Votes'] / self.total_votes * 100
        return 0.0


@dataclass
class MultiYearDataset:
    """Container for multiple years of election data"""
    elections: Dict[int, ElectionYear] = field(default_factory=dict)
    
    @property
    def years(self) -> List[int]:
        return sorted(self.elections.keys())
    
    @property
    def all_parties(self) -> Dict[int, str]:
        """Get all unique parties across all years"""
        parties = {}
        for election in self.elections.values():
            for _, row in election.final_results.iterrows():
                parties[row['GroupId']] = row['GroupName']
        return parties
    
    def get_party_trajectory(self, party_id: int) -> pd.DataFrame:
        """Get vote percentage over time for a party"""
        data = []
        for year in self.years:
            pct = self.elections[year].get_party_pct(party_id)
            data.append({'year': year, 'percentage': pct})
        return pd.DataFrame(data)
    
    def get_summary(self) -> pd.DataFrame:
        """Get summary of all elections"""
        data = []
        for year in self.years:
            election = self.elections[year]
            data.append({
                'Year': year,
                'Total Votes': election.total_votes,
                'Winner': election.winner,
                'Winner %': round(election.winner_pct, 2)
            })
        return pd.DataFrame(data)


class MultiYearDataLoader:
    """
    Load multiple years of election data for temporal analysis.
    """
    
    def __init__(self, data_dir: str, years: Optional[List[int]] = None):
        """
        Initialize loader.
        
        Args:
            data_dir: Directory containing election datasets
            years: List of years to load (default: all available)
        """
        self.data_dir = Path(data_dir)
        self.years = years
        self._dataset: Optional[MultiYearDataset] = None
    
    def _find_available_years(self) -> List[int]:
        """Find all available election years in directory"""
        years = []
        
        # Check main directory
        for f in self.data_dir.glob('election_dataset_*.xlsx'):
            try:
                year = int(f.stem.split('_')[-1])
                years.append(year)
            except ValueError:
                continue
        
        # Check historical subdirectory
        historical_dir = self.data_dir / 'historical'
        if historical_dir.exists():
            for f in historical_dir.glob('election_dataset_*.xlsx'):
                try:
                    year = int(f.stem.split('_')[-1])
                    years.append(year)
                except ValueError:
                    continue
        
        return sorted(set(years))
    
    def _get_file_path(self, year: int) -> Optional[Path]:
        """Get file path for a specific year"""
        # Check main directory first
        main_path = self.data_dir / f'election_dataset_{year}.xlsx'
        if main_path.exists():
            return main_path
        
        # Check historical subdirectory
        hist_path = self.data_dir / 'historical' / f'election_dataset_{year}.xlsx'
        if hist_path.exists():
            return hist_path
        
        return None
    
    def load(self) -> MultiYearDataset:
        """Load all election years"""
        if self._dataset is not None:
            return self._dataset
        
        available = self._find_available_years()
        years_to_load = self.years if self.years else available
        
        logger.info(f"Found years: {available}")
        logger.info(f"Loading years: {years_to_load}")
        
        dataset = MultiYearDataset()
        
        for year in years_to_load:
            path = self._get_file_path(year)
            if path is None:
                logger.warning(f"No data found for year {year}")
                continue
            
            logger.info(f"Loading {year} from {path}")
            
            election = ElectionYear(
                year=year,
                venues=pd.read_excel(path, sheet_name='TM'),
                results=pd.read_excel(path, sheet_name='Group Results'),
                vote_details=pd.read_excel(path, sheet_name='Group Results Details'),
                final_results=pd.read_excel(path, sheet_name='Group Final Results')
            )
            
            # Sort final results by votes
            election.final_results = election.final_results.sort_values(
                'Votes', ascending=False
            ).reset_index(drop=True)
            
            dataset.elections[year] = election
        
        self._dataset = dataset
        logger.info(f"Loaded {len(dataset.elections)} election years")
        
        return dataset


class TemporalFeatureEngineer:
    """
    Create temporal features across multiple elections for future prediction.
    """
    
    def __init__(self, dataset: MultiYearDataset):
        """
        Initialize with multi-year dataset.
        
        Args:
            dataset: MultiYearDataset containing historical elections
        """
        self.dataset = dataset
        self.all_parties = dataset.all_parties
    
    def create_training_data(
        self,
        target_year: int,
        lookback_years: int = 3
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Create training features and target for predicting a specific year.
        
        Args:
            target_year: Year to predict
            lookback_years: Number of previous years to use as features
            
        Returns:
            (features_df, target_df) tuple
        """
        years = self.dataset.years
        
        if target_year not in years:
            raise ValueError(f"Target year {target_year} not in dataset")
        
        target_idx = years.index(target_year)
        if target_idx < lookback_years:
            raise ValueError(f"Not enough history for {lookback_years} year lookback")
        
        # Get historical years
        history_years = years[target_idx - lookback_years:target_idx]
        
        features = self._create_temporal_features(history_years, target_year)
        targets = self._create_targets(target_year)
        
        return features, targets
    
    def _create_temporal_features(
        self, 
        history_years: List[int],
        target_year: int
    ) -> pd.DataFrame:
        """Create features from historical years"""
        
        features = {}
        
        # For each party, create temporal features
        for party_id, party_name in self.all_parties.items():
            party_history = []
            
            for year in history_years:
                election = self.dataset.elections.get(year)
                if election:
                    pct = election.get_party_pct(party_id)
                    party_history.append(pct)
                else:
                    party_history.append(0.0)
            
            # Features for this party
            if len(party_history) > 0:
                features[f'party_{party_id}_last_pct'] = party_history[-1]
                features[f'party_{party_id}_avg_pct'] = np.mean(party_history)
                features[f'party_{party_id}_trend'] = (
                    party_history[-1] - party_history[0]
                ) if len(party_history) > 1 else 0
                features[f'party_{party_id}_volatility'] = np.std(party_history)
        
        # Global features
        total_votes_history = [
            self.dataset.elections[y].total_votes 
            for y in history_years 
            if y in self.dataset.elections
        ]
        
        features['avg_total_votes'] = np.mean(total_votes_history)
        features['total_votes_trend'] = (
            total_votes_history[-1] - total_votes_history[0]
        ) if len(total_votes_history) > 1 else 0
        
        # Years since last election
        if history_years:
            features['years_since_last'] = target_year - history_years[-1]
        
        return pd.DataFrame([features])
    
    def _create_targets(self, target_year: int) -> pd.DataFrame:
        """Create target variables (party vote percentages)"""
        election = self.dataset.elections[target_year]
        
        targets = {}
        for party_id in self.all_parties.keys():
            targets[f'party_{party_id}_target'] = election.get_party_pct(party_id)
        
        return pd.DataFrame([targets])
    
    def create_all_training_samples(
        self,
        lookback_years: int = 3
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create training data for all possible target years.
        
        Returns:
            (all_features, all_targets) DataFrames
        """
        years = self.dataset.years
        
        all_features = []
        all_targets = []
        
        for i, target_year in enumerate(years):
            if i < lookback_years:
                continue  # Not enough history
            
            try:
                features, targets = self.create_training_data(
                    target_year, lookback_years
                )
                features['target_year'] = target_year
                all_features.append(features)
                all_targets.append(targets)
            except ValueError:
                continue
        
        return pd.concat(all_features, ignore_index=True), pd.concat(all_targets, ignore_index=True)
    
    def create_prediction_features(
        self,
        future_year: int,
        lookback_years: int = 3
    ) -> pd.DataFrame:
        """
        Create features to predict a future year.
        
        Uses most recent available years as history.
        
        Args:
            future_year: Year to predict
            lookback_years: Number of historical years to use
            
        Returns:
            Features DataFrame
        """
        years = self.dataset.years
        history_years = years[-lookback_years:]
        
        features = self._create_temporal_features(history_years, future_year)
        features['target_year'] = future_year
        
        return features


def load_multi_year_data(data_dir: str = None) -> MultiYearDataset:
    """
    Convenience function to load multi-year data.
    
    Args:
        data_dir: Path to data directory (defaults to dataset folder)
        
    Returns:
        MultiYearDataset object
    """
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent.parent / 'dataset'
    
    loader = MultiYearDataLoader(str(data_dir))
    return loader.load()


if __name__ == "__main__":
    # Test the loader
    dataset = load_multi_year_data()
    
    print("Election Summary:")
    print(dataset.get_summary().to_string(index=False))
    
    print("\nParty trajectories (top 3):")
    parties = list(dataset.all_parties.items())[:3]
    for party_id, name in parties:
        trajectory = dataset.get_party_trajectory(party_id)
        print(f"\n{name}:")
        print(trajectory.to_string(index=False))
    
    # Test feature engineering
    engineer = TemporalFeatureEngineer(dataset)
    features, targets = engineer.create_all_training_samples()
    
    print(f"\nTraining samples: {len(features)}")
    print(f"Features per sample: {len(features.columns)}")
