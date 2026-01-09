"""
Synthetic Historical Election Data Generator
Creates realistic election data for 2017-2023 based on 2024 patterns
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Tuple
import sys

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


class SyntheticElectionGenerator:
    """
    Generate synthetic historical election data based on real 2024 data.
    
    Creates realistic vote patterns with:
    - Party popularity trends over time
    - Regional voting stability
    - Realistic vote swings between elections
    - New/merged party handling
    """
    
    # Historical vote shares (approximate) for major Greek parties
    # These create realistic trajectories ending at 2024 actual values
    PARTY_TRAJECTORIES = {
        1: {'name': 'ΝΕΑ ΔΗΜΟΚΡΑΤΙΑ', 2024: 28.32, 2017: 28.1, 'trend': 'stable'},
        2: {'name': 'ΣΥΡΙΖΑ-ΠΣ', 2024: 14.92, 2017: 27.0, 'trend': 'declining'},
        3: {'name': 'ΠΑΣΟΚ - Κίνημα Αλλαγής', 2024: 12.78, 2017: 6.0, 'trend': 'rising'},
        4: {'name': 'ΚΟΜΜΟΥΝΙΣΤΙΚΟ ΚΟΜΜΑ ΕΛΛΑΔΑΣ', 2024: 9.25, 2017: 5.5, 'trend': 'rising'},
        5: {'name': 'ΕΛΛΗΝΙΚΗ ΛΥΣΗ', 2024: 9.29, 2017: 0.0, 'trend': 'new_2019'},
        6: {'name': 'ΝΙΚΗ', 2024: 4.36, 2017: 0.0, 'trend': 'new_2023'},
        7: {'name': 'ΠΛΕΥΣΗ ΕΛΕΥΘΕΡΙΑΣ', 2024: 3.40, 2017: 0.0, 'trend': 'new_2021'},
        8: {'name': 'ΜέΡΑ25', 2024: 2.55, 2017: 0.0, 'trend': 'new_2019'},
    }
    
    # Years to generate
    YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023]
    
    def __init__(self, real_2024_path: str, output_dir: str):
        """
        Initialize generator.
        
        Args:
            real_2024_path: Path to actual 2024 election dataset
            output_dir: Directory to save synthetic datasets
        """
        self.real_2024_path = Path(real_2024_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load 2024 data as template
        self._load_2024_data()
        
    def _load_2024_data(self):
        """Load 2024 data as template"""
        logger.info("Loading 2024 data as template...")
        
        self.venues_2024 = pd.read_excel(self.real_2024_path, sheet_name='TM')
        self.results_2024 = pd.read_excel(self.real_2024_path, sheet_name='Group Results')
        self.details_2024 = pd.read_excel(self.real_2024_path, sheet_name='Group Results Details')
        self.final_2024 = pd.read_excel(self.real_2024_path, sheet_name='Group Final Results')
        
        logger.info(f"Loaded {len(self.venues_2024)} venues, {len(self.final_2024)} parties")
    
    def _calculate_party_trajectory(self, party_id: int, year: int) -> float:
        """
        Calculate party vote share for a given year.
        
        Uses linear interpolation with some noise for realism.
        """
        if party_id not in self.PARTY_TRAJECTORIES:
            # Minor party - stable low support
            base_pct = self.final_2024[
                self.final_2024['GroupId'] == party_id
            ]['Votes'].sum() / self.final_2024['Votes'].sum() * 100
            
            # Add historical variation
            return max(0.1, base_pct * np.random.uniform(0.5, 1.5))
        
        info = self.PARTY_TRAJECTORIES[party_id]
        pct_2024 = info[2024]
        
        # Handle new parties
        if info['trend'] == 'new_2019' and year < 2019:
            return 0.0
        elif info['trend'] == 'new_2021' and year < 2021:
            return 0.0
        elif info['trend'] == 'new_2023' and year < 2023:
            return 0.0
        
        # Calculate trajectory
        pct_2017 = info.get(2017, pct_2024 * 0.5)
        
        # Linear interpolation with noise
        progress = (year - 2017) / (2024 - 2017)
        base_pct = pct_2017 + (pct_2024 - pct_2017) * progress
        
        # Add election-specific noise (±15%)
        noise = np.random.uniform(-0.15, 0.15) * base_pct
        
        return max(0.0, base_pct + noise)
    
    def _generate_venue_results(
        self, 
        year: int, 
        party_shares: Dict[int, float]
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate venue-level results for a year.
        
        Maintains regional voting patterns from 2024 with historical adjustments.
        """
        # Use 2024 structure as template
        results = self.results_2024.copy()
        
        # Adjust total votes (turnout variation by year)
        turnout_factor = {
            2017: 0.92, 2018: 0.88, 2019: 0.95,
            2020: 0.85, 2021: 0.90, 2022: 0.93, 2023: 0.97
        }.get(year, 0.95)
        
        results['Gramenoi'] = (results['Gramenoi'] * np.random.uniform(0.98, 1.02)).astype(int)
        results['Synolo'] = (results['Synolo'] * turnout_factor * np.random.uniform(0.95, 1.05)).astype(int)
        results['Egkyra'] = (results['Synolo'] * np.random.uniform(0.97, 0.99)).astype(int)
        results['Akyra'] = (results['Synolo'] - results['Egkyra']) * np.random.randint(3, 8) // 10
        results['Leyka'] = results['Synolo'] - results['Egkyra'] - results['Akyra']
        
        # Generate election date
        election_date = pd.Timestamp(f'{year}-05-{np.random.randint(20, 30)} 19:00:00')
        
        # Adjust timestamps
        time_deltas = (self.results_2024['LastUpdate'] - self.results_2024['LastUpdate'].min())
        results['LastUpdate'] = election_date + time_deltas
        
        # Generate party-wise details
        details_list = []
        
        for tm_id in results['TM_ID'].unique():
            venue_votes = results[results['TM_ID'] == tm_id]['Egkyra'].values[0]
            venue_time = results[results['TM_ID'] == tm_id]['LastUpdate'].values[0]
            
            # Get regional bias from 2024
            regional_bias = self._get_regional_bias(tm_id)
            
            remaining_votes = venue_votes
            for party_id, base_share in party_shares.items():
                if base_share <= 0:
                    continue
                
                # Apply regional bias
                adjusted_share = base_share * regional_bias.get(party_id, 1.0)
                party_votes = int(venue_votes * adjusted_share / 100)
                party_votes = min(party_votes, remaining_votes)
                remaining_votes -= party_votes
                
                if party_votes > 0:
                    details_list.append({
                        'TM_ID': tm_id,
                        'GroupId': party_id,
                        'GroupName': self._get_party_name(party_id),
                        'Votes': party_votes,
                        'LastUpdate': venue_time
                    })
        
        details = pd.DataFrame(details_list)
        
        return results, details
    
    def _get_regional_bias(self, tm_id: int) -> Dict[int, float]:
        """
        Get regional voting bias based on 2024 patterns.
        
        Some regions consistently vote more for certain parties.
        """
        # Get 2024 venue votes
        venue_details = self.details_2024[self.details_2024['TM_ID'] == tm_id]
        national_avg = self.final_2024.set_index('GroupId')['Votes'] / self.final_2024['Votes'].sum()
        
        bias = {}
        for party_id in self.final_2024['GroupId'].unique():
            party_votes = venue_details[venue_details['GroupId'] == party_id]['Votes'].sum()
            venue_total = venue_details['Votes'].sum()
            
            if venue_total > 0:
                venue_share = party_votes / venue_total
                nat_share = national_avg.get(party_id, 0.01)
                
                if nat_share > 0:
                    # Regional bias factor (how much this region deviates)
                    bias[party_id] = min(2.0, max(0.5, venue_share / nat_share))
                else:
                    bias[party_id] = 1.0
            else:
                bias[party_id] = 1.0
        
        return bias
    
    def _get_party_name(self, party_id: int) -> str:
        """Get party name from ID"""
        match = self.final_2024[self.final_2024['GroupId'] == party_id]
        if len(match) > 0:
            return match.iloc[0]['GroupName']
        return f"Party {party_id}"
    
    def _generate_final_results(
        self, 
        details: pd.DataFrame,
        party_shares: Dict[int, float]
    ) -> pd.DataFrame:
        """Generate national final results from venue details"""
        final = details.groupby(['GroupId', 'GroupName'])['Votes'].sum().reset_index()
        final = final.sort_values('Votes', ascending=False).reset_index(drop=True)
        return final
    
    def generate_year(self, year: int) -> str:
        """
        Generate complete election dataset for a year.
        
        Returns path to saved Excel file.
        """
        logger.info(f"\n{'='*50}")
        logger.info(f"Generating election data for {year}...")
        logger.info(f"{'='*50}")
        
        # Calculate party shares for this year
        party_shares = {}
        for party_id in self.final_2024['GroupId'].unique():
            party_shares[party_id] = self._calculate_party_trajectory(party_id, year)
        
        # Normalize to 100%
        total = sum(party_shares.values())
        party_shares = {k: v / total * 100 for k, v in party_shares.items()}
        
        logger.info(f"Top parties for {year}:")
        sorted_shares = sorted(party_shares.items(), key=lambda x: -x[1])[:5]
        for party_id, share in sorted_shares:
            logger.info(f"  {self._get_party_name(party_id)[:25]}: {share:.2f}%")
        
        # Generate venue-level data
        results, details = self._generate_venue_results(year, party_shares)
        
        # Generate final results
        final = self._generate_final_results(details, party_shares)
        
        # Save to Excel
        output_path = self.output_dir / f'election_dataset_{year}.xlsx'
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            self.venues_2024.to_excel(writer, sheet_name='TM', index=False)
            results.to_excel(writer, sheet_name='Group Results', index=False)
            details.to_excel(writer, sheet_name='Group Results Details', index=False)
            final.to_excel(writer, sheet_name='Group Final Results', index=False)
        
        logger.info(f"Saved to {output_path}")
        return str(output_path)
    
    def generate_all_years(self) -> List[str]:
        """Generate datasets for all historical years"""
        np.random.seed(42)  # For reproducibility
        
        paths = []
        for year in self.YEARS:
            path = self.generate_year(year)
            paths.append(path)
        
        logger.info(f"\n{'='*50}")
        logger.info(f"Generated {len(paths)} synthetic election datasets")
        logger.info(f"{'='*50}")
        
        return paths
    
    def generate_summary(self) -> pd.DataFrame:
        """Generate summary of all elections for quick reference"""
        summary_data = []
        
        for year in self.YEARS + [2024]:
            if year == 2024:
                path = self.real_2024_path
            else:
                path = self.output_dir / f'election_dataset_{year}.xlsx'
            
            if path.exists():
                final = pd.read_excel(path, sheet_name='Group Final Results')
                results = pd.read_excel(path, sheet_name='Group Results')
                
                total_votes = final['Votes'].sum()
                winner = final.iloc[0]
                
                summary_data.append({
                    'Year': year,
                    'Total Votes': total_votes,
                    'Winner': winner['GroupName'],
                    'Winner %': winner['Votes'] / total_votes * 100,
                    'Turnout': results['Synolo'].sum() / results['Gramenoi'].sum() * 100
                })
        
        return pd.DataFrame(summary_data)


def main():
    """Generate all synthetic historical data"""
    
    # Paths
    real_2024 = Path(__file__).resolve().parent.parent.parent / 'dataset' / 'election_dataset_2024.xlsx'
    output_dir = Path(__file__).resolve().parent.parent.parent / 'dataset' / 'historical'
    
    # Generate
    generator = SyntheticElectionGenerator(str(real_2024), str(output_dir))
    paths = generator.generate_all_years()
    
    # Print summary
    summary = generator.generate_summary()
    print("\n" + "="*60)
    print("ELECTION SUMMARY (2017-2024)")
    print("="*60)
    print(summary.to_string(index=False))
    
    return paths


if __name__ == "__main__":
    main()
