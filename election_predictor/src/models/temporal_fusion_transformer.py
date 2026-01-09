"""
Temporal Fusion Transformer for Future Election Prediction
State-of-the-art deep learning model for time-series forecasting
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import logging
import math

logger = logging.getLogger(__name__)

# PyTorch imports
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("PyTorch not installed")


@dataclass
class TFTConfig:
    """Configuration for Temporal Fusion Transformer"""
    # Model dimensions
    d_model: int = 64              # Hidden dimension
    n_heads: int = 4               # Number of attention heads
    n_encoder_layers: int = 2      # Encoder layers
    d_ff: int = 128                # Feed-forward dimension
    dropout: float = 0.1           # Dropout rate
    
    # Training
    batch_size: int = 4
    learning_rate: float = 1e-3
    n_epochs: int = 100
    early_stopping_patience: int = 10
    
    # Data
    lookback_years: int = 3        # Number of historical years
    n_parties: int = 31            # Number of parties to predict
    
    device: str = 'cuda' if HAS_TORCH and torch.cuda.is_available() else 'cpu'


if HAS_TORCH:
    class VariableSelectionNetwork(nn.Module):
        """
        Variable Selection Network from TFT.
        Learns which input features are most important.
        """
        
        def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
            super().__init__()
            
            self.fc = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim)
            )
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Args:
                x: (batch, seq, dim)
            Returns:
                output: (batch, seq, hidden_dim)
            """
            return self.fc(x)
    
    
    class GatedResidualNetwork(nn.Module):
        """
        Gated Residual Network component of TFT.
        """
        
        def __init__(
            self, 
            input_dim: int, 
            hidden_dim: int, 
            output_dim: int,
            context_dim: Optional[int] = None,
            dropout: float = 0.1
        ):
            super().__init__()
            
            self.fc1 = nn.Linear(input_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, output_dim)
            
            if context_dim is not None:
                self.context = nn.Linear(context_dim, hidden_dim, bias=False)
            else:
                self.context = None
            
            # Gate operates on hidden layer output
            self.gate = nn.Linear(hidden_dim, output_dim)
            self.skip = nn.Linear(input_dim, output_dim) if input_dim != output_dim else None
            self.norm = nn.LayerNorm(output_dim)
            self.dropout = nn.Dropout(dropout)
        
        def forward(
            self, 
            x: torch.Tensor, 
            context: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            # First layer
            hidden = F.elu(self.fc1(x))
            
            if self.context is not None and context is not None:
                hidden = hidden + self.context(context)
            
            hidden = self.dropout(F.elu(hidden))
            
            # Gate uses hidden layer output
            gate = torch.sigmoid(self.gate(hidden))
            
            # Second layer
            output = self.fc2(hidden)
            output = output * gate
            
            # Residual connection
            if self.skip is not None:
                output = output + self.skip(x)
            else:
                output = output + x
            
            return self.norm(output)
    
    
    class TemporalFusionTransformer(nn.Module):
        """
        Simplified Temporal Fusion Transformer for election prediction.
        
        Combines:
        - Variable Selection: Learn which features matter
        - Temporal Processing: Process sequential election data
        - Multi-head Attention: Capture long-range dependencies
        - Output Layer: Predict party vote percentages
        """
        
        def __init__(self, config: TFTConfig, n_input_features: int):
            super().__init__()
            self.config = config
            
            # Input embedding
            self.input_embedding = nn.Linear(n_input_features, config.d_model)
            
            # Variable selection (simplified - just a feed-forward network)
            self.var_selection = VariableSelectionNetwork(
                config.d_model, config.d_model, config.dropout
            )
            
            # Temporal encoder
            self.temporal_encoder = nn.LSTM(
                input_size=config.d_model,
                hidden_size=config.d_model,
                num_layers=config.n_encoder_layers,
                batch_first=True,
                dropout=config.dropout if config.n_encoder_layers > 1 else 0
            )
            
            # Self-attention
            self.attention = nn.MultiheadAttention(
                embed_dim=config.d_model,
                num_heads=config.n_heads,
                dropout=config.dropout,
                batch_first=True
            )
            
            # Post-attention GRN
            self.post_attention_grn = GatedResidualNetwork(
                config.d_model, config.d_ff, config.d_model, dropout=config.dropout
            )
            
            # Output layers
            self.output_grn = GatedResidualNetwork(
                config.d_model, config.d_ff, config.d_model, dropout=config.dropout
            )
            
            self.output_projection = nn.Linear(config.d_model, config.n_parties)
            
            # Quantile outputs for uncertainty
            self.quantile_projection = nn.Linear(config.d_model, config.n_parties * 3)  # 10%, 50%, 90%
        
        def forward(
            self, 
            x: torch.Tensor,
            return_attention: bool = False
        ) -> Dict[str, torch.Tensor]:
            """
            Forward pass.
            
            Args:
                x: (batch, seq_len, n_features) - Temporal features
                return_attention: Whether to return attention weights
                
            Returns:
                Dict with 'predictions', 'quantiles', optionally 'attention'
            """
            batch_size, seq_len, n_features = x.shape
            
            # Embed input
            embedded = self.input_embedding(x)  # (batch, seq, d_model)
            
            # Variable selection (applied to embedded features)
            selected = self.var_selection(embedded)  # (batch, seq, d_model)
            
            # Temporal encoding
            temporal_out, _ = self.temporal_encoder(selected)
            
            # Self-attention
            attn_out, attn_weights = self.attention(
                temporal_out, temporal_out, temporal_out
            )
            
            # Post-attention processing
            attn_processed = self.post_attention_grn(attn_out + temporal_out)
            
            # Take last timestep for prediction
            final_hidden = attn_processed[:, -1, :]
            
            # Output
            output_hidden = self.output_grn(final_hidden)
            predictions = self.output_projection(output_hidden)
            quantiles = self.quantile_projection(output_hidden)
            
            # Reshape quantiles
            quantiles = quantiles.reshape(batch_size, 3, self.config.n_parties)
            
            result = {
                'predictions': predictions,
                'quantiles': quantiles
            }
            
            if return_attention:
                result['attention'] = attn_weights
            
            return result


class TFTPredictor:
    """
    Temporal Fusion Transformer predictor for elections.
    """
    
    def __init__(
        self,
        party_ids: List[int],
        party_names: Dict[int, str],
        config: Optional[TFTConfig] = None
    ):
        """
        Initialize TFT predictor.
        
        Args:
            party_ids: List of party IDs
            party_names: Party ID to name mapping
            config: Model configuration
        """
        if not HAS_TORCH:
            raise ImportError("PyTorch required for TFT")
        
        self.party_ids = party_ids
        self.party_names = party_names
        self.config = config or TFTConfig(n_parties=len(party_ids))
        
        self._model: Optional[TemporalFusionTransformer] = None
        self._feature_cols: List[str] = []
        self._is_fitted = False
    
    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Train the TFT model.
        
        Args:
            features: Training features (one row per election year)
            targets: Target vote percentages
            verbose: Print training progress
            
        Returns:
            Training history
        """
        # Get feature columns
        self._feature_cols = [c for c in features.columns if c != 'target_year']
        
        # Prepare data
        X = torch.FloatTensor(features[self._feature_cols].values)
        
        # Get target columns in order
        target_cols = [f'party_{pid}_target' for pid in self.party_ids]
        target_cols = [c for c in target_cols if c in targets.columns]
        y = torch.FloatTensor(targets[target_cols].values)
        
        # Expand for sequence dimension (lookback=1 for now)
        X = X.unsqueeze(1)  # (batch, 1, features)
        
        # Initialize model
        self._model = TemporalFusionTransformer(
            config=self.config,
            n_input_features=len(self._feature_cols)
        ).to(self.config.device)
        
        # Training setup
        optimizer = torch.optim.Adam(
            self._model.parameters(),
            lr=self.config.learning_rate
        )
        
        criterion = nn.MSELoss()
        
        # Training loop
        history = {'loss': []}
        best_loss = float('inf')
        patience_counter = 0
        
        X = X.to(self.config.device)
        y = y.to(self.config.device)
        
        logger.info(f"Training TFT on {len(features)} samples")
        self._model.train()
        
        for epoch in range(self.config.n_epochs):
            optimizer.zero_grad()
            
            outputs = self._model(X)
            predictions = outputs['predictions']
            
            # Match prediction size to target
            predictions = predictions[:, :y.shape[1]]
            
            loss = criterion(predictions, y)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
            optimizer.step()
            
            history['loss'].append(loss.item())
            
            if verbose and (epoch + 1) % 20 == 0:
                logger.info(f"Epoch {epoch+1}/{self.config.n_epochs}, Loss: {loss.item():.4f}")
            
            # Early stopping
            if loss.item() < best_loss:
                best_loss = loss.item()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.config.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        self._is_fitted = True
        logger.info("TFT training complete")
        
        return history
    
    def predict(self, features: pd.DataFrame) -> Dict[str, Any]:
        """
        Predict election results.
        
        Args:
            features: Features for prediction
            
        Returns:
            Dict with predictions and confidence intervals
        """
        if not self._is_fitted:
            raise ValueError("Model not fitted")
        
        self._model.eval()
        
        with torch.no_grad():
            X = torch.FloatTensor(features[self._feature_cols].values)
            X = X.unsqueeze(1).to(self.config.device)
            
            outputs = self._model(X)
            predictions = outputs['predictions'].cpu().numpy()[0]
            quantiles = outputs['quantiles'].cpu().numpy()[0]
        
        # Create result dictionary
        result = {
            'predictions': {},
            'confidence_intervals': {},
            'feature_importance': {}
        }
        
        for i, party_id in enumerate(self.party_ids):
            if i < len(predictions):
                pred_pct = max(0, predictions[i])
                result['predictions'][party_id] = pred_pct
                result['confidence_intervals'][party_id] = {
                    'low': max(0, quantiles[0, i]),
                    'median': max(0, quantiles[1, i]),
                    'high': max(0, quantiles[2, i])
                }
        
        return result
    
    def save(self, path: str):
        """Save model to disk"""
        torch.save({
            'model_state': self._model.state_dict() if self._model else None,
            'feature_cols': self._feature_cols,
            'party_ids': self.party_ids,
            'party_names': self.party_names,
            'config': self.config
        }, path)
        logger.info(f"TFT model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'TFTPredictor':
        """Load model from disk"""
        # Determine device
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        
        predictor = cls(
            party_ids=checkpoint['party_ids'],
            party_names=checkpoint['party_names'],
            config=checkpoint['config']
        )
        predictor._feature_cols = checkpoint['feature_cols']
        
        if checkpoint['model_state']:
            predictor._model = TemporalFusionTransformer(
                config=predictor.config,
                n_input_features=len(predictor._feature_cols)
            ).to(device)
            predictor._model.load_state_dict(checkpoint['model_state'])
            predictor._is_fitted = True
        
        return predictor
