"""
Real-Time Election Simulation Script
Replays election data to test prediction accuracy
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import logging
from typing import Dict, List
from tabulate import tabulate

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data_loader import ElectionDataLoader, load_election_data
from feature_engineering import FeatureEngineer
from models.baseline import BaselinePredictor, WeightedAveragePredictor

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def calculate_metrics(
    predicted: Dict[int, float],
    actual: Dict[int, float]
) -> Dict[str, float]:
    """Calculate prediction accuracy metrics"""
    errors = []
    abs_errors = []
    
    for party_id in predicted.keys():
        pred_pct = predicted.get(party_id, 0)
        actual_pct = actual.get(party_id, 0)
        
        error = pred_pct - actual_pct
        errors.append(error)
        abs_errors.append(abs(error))
    
    return {
        'mae': np.mean(abs_errors),
        'max_error': max(abs_errors),
        'rmse': np.sqrt(np.mean([e**2 for e in errors]))
    }


def run_simulation():
    """Run the real-time prediction simulation"""
    
    print("=" * 60)
    print("🗳️  ELECTION PREDICTION SIMULATION")
    print("=" * 60)
    print()
    
    # Load data
    data_path = Path(__file__).resolve().parent.parent.parent / 'dataset' / 'election_dataset_2024.xlsx'
    loader = ElectionDataLoader(str(data_path))
    dataset = loader.load()
    feature_engineer = FeatureEngineer(dataset)
    
    print(f"📊 Dataset: 2024 Greek European Elections")
    print(f"   • {dataset.num_venues:,} voting venues")
    print(f"   • {dataset.num_parties} political parties")
    print(f"   • {dataset.total_registered:,} registered voters")
    print()
    
    # Get actual final results
    actual_pct = {
        int(row['GroupId']): row['VotePercentage']
        for _, row in dataset.final_results.iterrows()
    }
    
    # Initialize predictors
    predictors = {
        'Baseline': BaselinePredictor(
            party_ids=list(dataset.party_names.keys()),
            party_names=dataset.party_names
        ),
        'Weighted': WeightedAveragePredictor(
            party_ids=list(dataset.party_names.keys()),
            party_names=dataset.party_names
        )
    }
    
    # Time intervals to simulate
    intervals = [15, 30, 45, 60, 90, 120, 180, 240, 300]
    
    print("⏱️  Running simulation at different time points...")
    print("-" * 60)
    
    results = []
    
    for minutes in intervals:
        # Get snapshot
        snapshots = loader.get_temporal_snapshots([minutes])
        snapshot = snapshots[minutes]
        
        # Create features
        features = feature_engineer.create_realtime_features(
            snapshot['results'],
            snapshot['vote_details'],
            snapshot['reporting_percentage']
        )
        
        row = {
            'Time': f"+{minutes}m",
            'Reporting %': f"{snapshot['reporting_percentage']:.1f}%",
            'Venues': f"{snapshot['venues_reported']:,}"
        }
        
        # Get predictions from each model
        for name, predictor in predictors.items():
            result = predictor.predict(features.features)
            metrics = calculate_metrics(result.predicted_percentages, actual_pct)
            row[f'{name} MAE'] = f"{metrics['mae']:.2f}%"
        
        results.append(row)
        
        # Print top predictions at key intervals
        if minutes in [30, 60, 120]:
            print(f"\n📍 At +{minutes} minutes ({snapshot['reporting_percentage']:.1f}% reported):")
            
            # Get weighted predictor result
            weighted_result = predictors['Weighted'].predict(features.features)
            
            # Show top 5 predictions vs actual
            top_parties = sorted(
                weighted_result.predicted_percentages.items(),
                key=lambda x: -x[1]
            )[:5]
            
            print("\n   Rank | Party                    | Predicted | Actual  | Error")
            print("   -----|--------------------------|-----------|---------|-------")
            
            for rank, (party_id, pred_pct) in enumerate(top_parties, 1):
                actual = actual_pct.get(party_id, 0)
                error = pred_pct - actual
                party_name = dataset.party_names.get(party_id, "?")[:24]
                print(f"   {rank:4} | {party_name:24} | {pred_pct:8.2f}% | {actual:6.2f}% | {error:+5.2f}%")
    
    # Print summary table
    print("\n" + "=" * 60)
    print("📈 ACCURACY SUMMARY")
    print("=" * 60)
    print()
    print(tabulate(results, headers='keys', tablefmt='simple'))
    
    # Final accuracy assessment
    print("\n" + "-" * 60)
    print("🎯 FINAL ASSESSMENT")
    print("-" * 60)
    
    # Get best prediction (at 120 min)
    snapshots = loader.get_temporal_snapshots([120])
    snapshot = snapshots[120]
    features = feature_engineer.create_realtime_features(
        snapshot['results'],
        snapshot['vote_details'],
        snapshot['reporting_percentage']
    )
    
    final_result = predictors['Weighted'].predict(features.features)
    final_metrics = calculate_metrics(final_result.predicted_percentages, actual_pct)
    
    print(f"\n   At 2 hours (with {snapshot['reporting_percentage']:.1f}% reporting):")
    print(f"   • Mean Absolute Error: {final_metrics['mae']:.3f}%")
    print(f"   • Maximum Error: {final_metrics['max_error']:.3f}%")
    print(f"   • RMSE: {final_metrics['rmse']:.3f}%")
    
    # Assess if major party rankings are correct
    pred_ranking = sorted(
        final_result.predicted_percentages.items(),
        key=lambda x: -x[1]
    )[:5]
    actual_ranking = sorted(actual_pct.items(), key=lambda x: -x[1])[:5]
    
    pred_top5 = [p[0] for p in pred_ranking]
    actual_top5 = [a[0] for a in actual_ranking]
    
    correct_positions = sum(1 for i, pid in enumerate(pred_top5) if i < len(actual_top5) and actual_top5[i] == pid)
    
    print(f"\n   Top 5 Ranking Accuracy: {correct_positions}/5 positions correct")
    print()
    
    return results


if __name__ == "__main__":
    try:
        from tabulate import tabulate
    except ImportError:
        print("Installing tabulate...")
        import subprocess
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'tabulate', '-q'])
        from tabulate import tabulate
    
    run_simulation()
