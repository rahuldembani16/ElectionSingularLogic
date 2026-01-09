"""
Train Future Election Prediction Models
Main training script for the ensemble system
"""

import sys
from pathlib import Path
import logging
import argparse
from datetime import datetime

# Setup path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from multi_year_loader import load_multi_year_data, TemporalFeatureEngineer
from models.ensemble import FutureElectionPredictor, EnsembleConfig

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_future_predictor(
    data_dir: str,
    output_dir: str,
    lookback_years: int = 3,
    use_tft: bool = True,
    use_lstm: bool = True,
    use_xgboost: bool = True,
    verbose: bool = True
):
    """
    Train the future election prediction ensemble.
    
    Args:
        data_dir: Directory containing election datasets
        output_dir: Directory to save trained models
        lookback_years: Number of historical years as features
        use_tft: Include Temporal Fusion Transformer
        use_lstm: Include LSTM
        use_xgboost: Include XGBoost
        verbose: Print training progress
    """
    
    print("="*60)
    print("🗳️  FUTURE ELECTION PREDICTION - MODEL TRAINING")
    print("="*60)
    print()
    
    # Load data
    logger.info("Loading multi-year election data...")
    dataset = load_multi_year_data(data_dir)
    
    print(f"📊 Loaded {len(dataset.elections)} elections")
    print(dataset.get_summary().to_string(index=False))
    print()
    
    # Create training data
    logger.info("Creating temporal features...")
    engineer = TemporalFeatureEngineer(dataset)
    features, targets = engineer.create_all_training_samples(lookback_years)
    
    print(f"📈 Training samples: {len(features)}")
    print(f"   Features per sample: {len(features.columns)}")
    print(f"   Target parties: {len([c for c in targets.columns if c.endswith('_target')])}")
    print()
    
    # Configure ensemble
    config = EnsembleConfig(
        use_tft=use_tft,
        use_lstm=use_lstm,
        use_xgboost=use_xgboost
    )
    
    # Initialize predictor
    predictor = FutureElectionPredictor(
        party_ids=list(dataset.all_parties.keys()),
        party_names=dataset.all_parties,
        config=config
    )
    
    # Train
    print("="*60)
    print("🚀 TRAINING ENSEMBLE MODELS")
    print("="*60)
    
    metrics = predictor.fit(features, targets, verbose=verbose)
    
    print()
    print("="*60)
    print("✅ TRAINING COMPLETE")
    print("="*60)
    
    for model_name, model_metrics in metrics.items():
        print(f"   {model_name}: {model_metrics}")
    
    # Save model
    output_path = Path(output_dir) / 'trained_models'
    predictor.save(str(output_path))
    print(f"\n💾 Model saved to: {output_path}")
    
    # Test prediction on latest year
    latest_year = max(dataset.years)
    test_features, test_targets = engineer.create_training_data(latest_year, lookback_years)
    
    print()
    print("="*60)
    print(f"🔮 TEST PREDICTION: {latest_year}")
    print("="*60)
    
    result = predictor.predict(test_features, return_individual=True)
    
    # Compare to actual
    print("\n   Party                    | Predicted | Actual  | Error")
    print("   -------------------------|-----------|---------|-------")
    
    actual_election = dataset.elections[latest_year]
    
    sorted_predictions = sorted(
        result['predictions'].items(),
        key=lambda x: -x[1]
    )[:8]
    
    total_error = 0
    for party_id, pred_pct in sorted_predictions:
        actual_pct = actual_election.get_party_pct(party_id)
        error = pred_pct - actual_pct
        total_error += abs(error)
        
        party_name = dataset.all_parties.get(party_id, f"Party {party_id}")[:25]
        print(f"   {party_name:25} | {pred_pct:8.2f}% | {actual_pct:6.2f}% | {error:+5.2f}%")
    
    print(f"\n   Mean Absolute Error (top 8): {total_error/8:.2f}%")
    
    return predictor


def predict_future_election(
    model_dir: str,
    data_dir: str,
    target_year: int,
    lookback_years: int = 3
):
    """
    Predict a future election using trained model.
    
    Args:
        model_dir: Directory containing trained models
        data_dir: Directory containing historical data
        target_year: Year to predict
        lookback_years: Years of history to use
    """
    
    print("="*60)
    print(f"🔮 PREDICTING ELECTION: {target_year}")
    print("="*60)
    print()
    
    # Load model
    logger.info("Loading trained model...")
    predictor = FutureElectionPredictor.load(model_dir)
    
    # Load data
    logger.info("Loading historical data...")
    dataset = load_multi_year_data(data_dir)
    
    # Create features
    engineer = TemporalFeatureEngineer(dataset)
    features = engineer.create_prediction_features(target_year, lookback_years)
    
    print(f"📊 Using {lookback_years} years of history: {dataset.years[-lookback_years:]}")
    print()
    
    # Predict
    result = predictor.predict(features, return_individual=True)
    
    print("="*60)
    print(f"📊 PREDICTED RESULTS FOR {target_year}")
    print("="*60)
    
    print("\n   Rank | Party                    | Predicted | Confidence Interval")
    print("   -----|--------------------------|-----------|--------------------")
    
    sorted_predictions = sorted(
        result['predictions'].items(),
        key=lambda x: -x[1]
    )
    
    for rank, (party_id, pred_pct) in enumerate(sorted_predictions[:10], 1):
        party_name = predictor.party_names.get(party_id, f"Party {party_id}")[:24]
        
        ci = result['confidence_intervals'].get(party_id, (0, 0))
        ci_str = f"[{ci[0]:.1f}% - {ci[1]:.1f}%]"
        
        print(f"   {rank:4} | {party_name:24} | {pred_pct:8.2f}% | {ci_str}")
    
    print()
    print(f"   Models used: {', '.join(result['models_used'])}")
    
    # Show individual model predictions
    if 'individual_predictions' in result:
        print()
        print("   Individual Model Predictions (Top Party):")
        top_party_id = sorted_predictions[0][0]
        top_party_name = predictor.party_names.get(top_party_id, "")[:20]
        
        for model_name, preds in result['individual_predictions'].items():
            model_pred = preds.get(top_party_id, 0)
            print(f"   • {model_name:10}: {top_party_name} = {model_pred:.2f}%")
    
    return result


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Future Election Prediction System'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the prediction model')
    train_parser.add_argument('--data-dir', type=str, default=None,
                             help='Directory containing election datasets')
    train_parser.add_argument('--output-dir', type=str, default=None,
                             help='Directory to save trained models')
    train_parser.add_argument('--lookback', type=int, default=3,
                             help='Number of historical years to use')
    train_parser.add_argument('--no-tft', action='store_true',
                             help='Disable Temporal Fusion Transformer')
    train_parser.add_argument('--no-lstm', action='store_true',
                             help='Disable LSTM')
    train_parser.add_argument('--no-xgboost', action='store_true',
                             help='Disable XGBoost')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Predict future election')
    predict_parser.add_argument('year', type=int, help='Year to predict')
    predict_parser.add_argument('--model-dir', type=str, default=None,
                               help='Directory containing trained models')
    predict_parser.add_argument('--data-dir', type=str, default=None,
                               help='Directory containing historical data')
    
    args = parser.parse_args()
    
    # Default paths
    base_dir = Path(__file__).resolve().parent.parent.parent
    default_data_dir = str(base_dir / 'dataset')
    default_output_dir = str(base_dir / 'election_predictor')
    default_model_dir = str(base_dir / 'election_predictor' / 'trained_models')
    
    if args.command == 'train':
        data_dir = args.data_dir or default_data_dir
        output_dir = args.output_dir or default_output_dir
        
        train_future_predictor(
            data_dir=data_dir,
            output_dir=output_dir,
            lookback_years=args.lookback,
            use_tft=not args.no_tft,
            use_lstm=not args.no_lstm,
            use_xgboost=not args.no_xgboost
        )
    
    elif args.command == 'predict':
        model_dir = args.model_dir or default_model_dir
        data_dir = args.data_dir or default_data_dir
        
        predict_future_election(
            model_dir=model_dir,
            data_dir=data_dir,
            target_year=args.year
        )
    
    else:
        # Default: train and predict 2025
        data_dir = default_data_dir
        output_dir = default_output_dir
        
        predictor = train_future_predictor(
            data_dir=data_dir,
            output_dir=output_dir,
            lookback_years=3
        )
        
        # Predict 2025
        print()
        dataset = load_multi_year_data(data_dir)
        engineer = TemporalFeatureEngineer(dataset)
        
        print("="*60)
        print("🔮 PREDICTING 2025 ELECTION")
        print("="*60)
        
        features_2025 = engineer.create_prediction_features(2025, 3)
        result = predictor.predict(features_2025)
        
        print("\n   Rank | Party                    | Predicted %")
        print("   -----|--------------------------|------------")
        
        sorted_pred = sorted(result['predictions'].items(), key=lambda x: -x[1])[:10]
        for rank, (party_id, pct) in enumerate(sorted_pred, 1):
            name = predictor.party_names.get(party_id, "?")[:24]
            print(f"   {rank:4} | {name:24} | {pct:8.2f}%")


if __name__ == "__main__":
    main()
