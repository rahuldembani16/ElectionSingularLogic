"""
Data Loader for Election Dataset
Handles loading, parsing, and preprocessing of Greek European Elections 2024 data
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ElectionDataset:
    """Container for all election data sheets"""
    venues: pd.DataFrame          # TM sheet - voting venues
    results: pd.DataFrame         # Group Results - aggregated results per venue
    vote_details: pd.DataFrame    # Group Results Details - party-wise votes
    final_results: pd.DataFrame   # Group Final Results - national totals
    
    @property
    def num_venues(self) -> int:
        return len(self.venues)
    
    @property
    def num_parties(self) -> int:
        return self.final_results['GroupId'].nunique()
    
    @property
    def total_registered(self) -> int:
        return self.venues['CATAL'].sum()
    
    @property
    def party_names(self) -> Dict[int, str]:
        return dict(zip(self.final_results['GroupId'], self.final_results['GroupName']))


class ElectionDataLoader:
    """
    Loads and preprocesses election data from Excel files.
    
    The dataset contains:
    - TM: Voting venues with geographic hierarchy
    - Group Results: Aggregated voting results per venue
    - Group Results Details: Party-wise vote breakdown
    - Group Final Results: National totals
    """
    
    SHEET_NAMES = {
        'venues': 'TM',
        'results': 'Group Results',
        'vote_details': 'Group Results Details',
        'final_results': 'Group Final Results'
    }
    
    def __init__(self, data_path: str):
        """
        Initialize the data loader.
        
        Args:
            data_path: Path to the election dataset Excel file
        """
        self.data_path = Path(data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Dataset not found: {data_path}")
        
        self._dataset: Optional[ElectionDataset] = None
        
    def load(self, force_reload: bool = False) -> ElectionDataset:
        """
        Load all sheets from the Excel file.
        
        Args:
            force_reload: If True, reload even if already loaded
            
        Returns:
            ElectionDataset containing all data sheets
        """
        if self._dataset is not None and not force_reload:
            return self._dataset
            
        logger.info(f"Loading election data from {self.data_path}")
        
        # Load all sheets
        venues = pd.read_excel(self.data_path, sheet_name=self.SHEET_NAMES['venues'])
        results = pd.read_excel(self.data_path, sheet_name=self.SHEET_NAMES['results'])
        vote_details = pd.read_excel(self.data_path, sheet_name=self.SHEET_NAMES['vote_details'])
        final_results = pd.read_excel(self.data_path, sheet_name=self.SHEET_NAMES['final_results'])
        
        # Preprocess each sheet
        venues = self._preprocess_venues(venues)
        results = self._preprocess_results(results)
        vote_details = self._preprocess_vote_details(vote_details)
        final_results = self._preprocess_final_results(final_results)
        
        self._dataset = ElectionDataset(
            venues=venues,
            results=results,
            vote_details=vote_details,
            final_results=final_results
        )
        
        logger.info(f"Loaded {self._dataset.num_venues} venues, {self._dataset.num_parties} parties")
        return self._dataset
    
    def _preprocess_venues(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess voting venues data"""
        # Ensure column types
        id_columns = ['TM_ID', 'EKD_ID', 'DEN_ID', 'DHM_ID', 'PEN_ID', 'SNOM_ID', 'EP_ID']
        for col in id_columns:
            df[col] = df[col].astype(int)
        df['CATAL'] = df['CATAL'].astype(int)
        return df
    
    def _preprocess_results(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess group results data"""
        # Parse timestamp
        df['LastUpdate'] = pd.to_datetime(df['LastUpdate'])
        
        # Add derived columns
        df['ReportingOrder'] = df['LastUpdate'].rank(method='dense').astype(int)
        
        # Calculate time since polls closed (19:00)
        polls_closed = pd.Timestamp('2024-06-09 19:00:00')
        df['MinutesSincePollsClosed'] = (df['LastUpdate'] - polls_closed).dt.total_seconds() / 60
        
        return df
    
    def _preprocess_vote_details(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess party-wise vote details"""
        df['LastUpdate'] = pd.to_datetime(df['LastUpdate'])
        return df
    
    def _preprocess_final_results(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess final national results"""
        # Calculate vote percentages
        total_votes = df['Votes'].sum()
        df['VotePercentage'] = (df['Votes'] / total_votes * 100).round(4)
        return df
    
    def get_merged_dataset(self) -> pd.DataFrame:
        """
        Create a merged dataset combining venues with their results.
        
        Returns:
            DataFrame with venue info and voting results
        """
        dataset = self.load()
        
        # Merge venues with results
        merged = dataset.venues.merge(
            dataset.results,
            on='TM_ID',
            how='left'
        )
        
        return merged
    
    def get_temporal_snapshots(self, intervals_minutes: list = [30, 60, 90, 120, 180]) -> Dict[int, pd.DataFrame]:
        """
        Create snapshots of results at different time intervals after polls closed.
        
        This simulates real-time prediction scenarios by showing what data
        was available at different points in time.
        
        Args:
            intervals_minutes: List of minutes after polls closed
            
        Returns:
            Dictionary mapping minutes to available data at that time
        """
        dataset = self.load()
        polls_closed = pd.Timestamp('2024-06-09 19:00:00')
        
        snapshots = {}
        for minutes in intervals_minutes:
            cutoff = polls_closed + pd.Timedelta(minutes=minutes)
            
            # Get results reported by cutoff time
            available_results = dataset.results[
                dataset.results['LastUpdate'] <= cutoff
            ].copy()
            
            # Get corresponding vote details
            available_details = dataset.vote_details[
                dataset.vote_details['LastUpdate'] <= cutoff
            ].copy()
            
            # Calculate reporting progress
            reporting_pct = len(available_results) / len(dataset.results) * 100
            
            logger.info(f"At +{minutes}min: {len(available_results)} venues ({reporting_pct:.1f}%)")
            
            snapshots[minutes] = {
                'results': available_results,
                'vote_details': available_details,
                'reporting_percentage': reporting_pct,
                'venues_reported': len(available_results)
            }
        
        return snapshots


def load_election_data(data_path: str = None) -> ElectionDataset:
    """
    Convenience function to load election data.
    
    Args:
        data_path: Path to Excel file (defaults to dataset location)
        
    Returns:
        ElectionDataset object
    """
    if data_path is None:
        # Default path relative to project root
        data_path = Path(__file__).parent.parent.parent / 'dataset' / 'election_dataset_2024.xlsx'
    
    loader = ElectionDataLoader(data_path)
    return loader.load()


if __name__ == "__main__":
    # Test the data loader
    dataset = load_election_data()
    print(f"Loaded {dataset.num_venues} venues")
    print(f"Parties: {dataset.num_parties}")
    print(f"Total registered voters: {dataset.total_registered:,}")
    print("\nTop 5 parties:")
    top_5 = dataset.final_results.nlargest(5, 'Votes')
    print(top_5[['GroupName', 'Votes', 'VotePercentage']].to_string())
