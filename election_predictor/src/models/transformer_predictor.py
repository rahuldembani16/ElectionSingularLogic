"""
Transformer-based Election Prediction Model
Uses attention mechanism to process sequential voting reports
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import logging
import math

logger = logging.getLogger(__name__)

# Try to import PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("PyTorch not installed. Install with: pip install torch")

from .baseline import PredictionResult


@dataclass
class TransformerConfig:
    """Configuration for Transformer model"""
    d_model: int = 128           # Model dimension
    n_heads: int = 4             # Number of attention heads
    n_layers: int = 3            # Number of transformer layers
    d_ff: int = 256              # Feed-forward dimension
    dropout: float = 0.1         # Dropout rate
    max_seq_len: int = 1000      # Maximum sequence length
    batch_size: int = 32         # Training batch size
    learning_rate: float = 1e-4  # Learning rate
    n_epochs: int = 50           # Training epochs
    device: str = 'cuda' if HAS_TORCH and torch.cuda.is_available() else 'cpu'


if HAS_TORCH:
    class PositionalEncoding(nn.Module):
        """Positional encoding for transformer"""
        
        def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
            super().__init__()
            self.dropout = nn.Dropout(p=dropout)
            
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            pe = pe.unsqueeze(0)
            
            self.register_buffer('pe', pe)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.pe[:, :x.size(1)]
            return self.dropout(x)
    
    
    class VenueEmbedding(nn.Module):
        """Embed venue-level features into transformer space"""
        
        def __init__(self, input_dim: int, d_model: int, dropout: float = 0.1):
            super().__init__()
            self.linear = nn.Linear(input_dim, d_model)
            self.norm = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.dropout(self.norm(F.relu(self.linear(x))))
    
    
    class ElectionTransformer(nn.Module):
        """
        Transformer model for election prediction.
        
        Processes sequence of venue reports to predict final vote shares.
        Uses attention to learn which venues are most informative.
        """
        
        def __init__(
            self,
            input_dim: int,
            n_parties: int,
            config: TransformerConfig
        ):
            super().__init__()
            self.config = config
            
            # Input embedding
            self.embedding = VenueEmbedding(input_dim, config.d_model, config.dropout)
            self.pos_encoding = PositionalEncoding(config.d_model, config.max_seq_len, config.dropout)
            
            # Transformer encoder
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.n_heads,
                dim_feedforward=config.d_ff,
                dropout=config.dropout,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.n_layers)
            
            # Aggregation and output
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.output_head = nn.Sequential(
                nn.Linear(config.d_model, config.d_ff),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.d_ff, n_parties)
            )
        
        def forward(
            self,
            x: torch.Tensor,
            mask: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            """
            Forward pass.
            
            Args:
                x: Input tensor of shape (batch, seq_len, input_dim)
                mask: Optional attention mask
                
            Returns:
                Predictions of shape (batch, n_parties)
            """
            # Embed and add positional encoding
            x = self.embedding(x)
            x = self.pos_encoding(x)
            
            # Transform
            x = self.transformer(x, src_key_padding_mask=mask)
            
            # Pool across sequence
            x = x.permute(0, 2, 1)  # (batch, d_model, seq_len)
            x = self.pool(x).squeeze(-1)  # (batch, d_model)
            
            # Output predictions
            return self.output_head(x)
    
    
    class ElectionDataset(Dataset):
        """PyTorch dataset for election sequences"""
        
        def __init__(
            self,
            venue_features: pd.DataFrame,
            targets: pd.DataFrame,
            party_ids: List[int],
            max_seq_len: int = 1000
        ):
            self.venue_features = venue_features
            self.targets = targets
            self.party_ids = party_ids
            self.max_seq_len = max_seq_len
            
            # Sort by reporting time if available
            if 'LastUpdate' in venue_features.columns:
                self.venue_features = venue_features.sort_values('LastUpdate')
            
            # Get feature columns
            exclude = ['TM_ID', 'TM', 'EKD', 'DEN', 'DHM', 'PEN', 'SNOM', 'EP', 'LastUpdate']
            self.feature_cols = [c for c in venue_features.columns 
                               if c not in exclude and 'ID' not in c]
        
        def __len__(self):
            return 1  # Single sample (full dataset)
        
        def __getitem__(self, idx):
            # Get venue features
            X = self.venue_features[self.feature_cols].values[:self.max_seq_len]
            
            # Get targets
            y = np.array([
                self.targets[f'party_{pid}_final_pct'].iloc[0]
                for pid in self.party_ids
            ])
            
            return torch.FloatTensor(X), torch.FloatTensor(y)


class TransformerPredictor:
    """
    Transformer-based election predictor.
    
    Uses attention mechanism to process venue-level reports
    in temporal order and predict final results.
    """
    
    def __init__(
        self,
        party_ids: List[int],
        party_names: Dict[int, str],
        config: Optional[TransformerConfig] = None
    ):
        """
        Initialize transformer predictor.
        
        Args:
            party_ids: List of party IDs
            party_names: Party ID to name mapping
            config: Model configuration
        """
        if not HAS_TORCH:
            raise ImportError("PyTorch not installed. Install with: pip install torch")
        
        self.party_ids = party_ids
        self.party_names = party_names
        self.config = config or TransformerConfig()
        
        self._model: Optional[ElectionTransformer] = None
        self._feature_cols: List[str] = []
        self._is_fitted = False
    
    def fit(
        self,
        venue_features: pd.DataFrame,
        targets: pd.DataFrame,
        verbose: bool = True
    ):
        """
        Train the transformer model.
        
        Args:
            venue_features: Venue-level features
            targets: Final vote percentages
            verbose: Whether to print training progress
        """
        # Create dataset
        dataset = ElectionDataset(
            venue_features, targets, 
            self.party_ids, self.config.max_seq_len
        )
        self._feature_cols = dataset.feature_cols
        
        # Initialize model
        input_dim = len(self._feature_cols)
        self._model = ElectionTransformer(
            input_dim=input_dim,
            n_parties=len(self.party_ids),
            config=self.config
        ).to(self.config.device)
        
        # Training setup
        optimizer = torch.optim.AdamW(
            self._model.parameters(),
            lr=self.config.learning_rate
        )
        criterion = nn.MSELoss()
        
        # Get training data
        X, y = dataset[0]
        X = X.unsqueeze(0).to(self.config.device)
        y = y.unsqueeze(0).to(self.config.device)
        
        # Training loop
        logger.info(f"Training transformer on {X.shape[1]} venues")
        self._model.train()
        
        for epoch in range(self.config.n_epochs):
            optimizer.zero_grad()
            
            # Forward pass with random sampling for augmentation
            if X.shape[1] > 100:
                # Sample random subset each epoch for augmentation
                idx = torch.randperm(X.shape[1])[:int(X.shape[1] * 0.8)]
                X_batch = X[:, idx, :]
            else:
                X_batch = X
            
            pred = self._model(X_batch)
            loss = criterion(pred, y)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
            optimizer.step()
            
            if verbose and (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{self.config.n_epochs}, Loss: {loss.item():.4f}")
        
        self._is_fitted = True
        logger.info("Training complete")
    
    def predict(self, venue_features: pd.DataFrame) -> PredictionResult:
        """
        Predict final results from venue features.
        
        Args:
            venue_features: Venue-level features (partial reporting)
            
        Returns:
            PredictionResult with predictions
        """
        if not self._is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        self._model.eval()
        
        with torch.no_grad():
            # Prepare input
            X = venue_features[self._feature_cols].values
            X = torch.FloatTensor(X).unsqueeze(0).to(self.config.device)
            
            # Predict
            pred = self._model(X).squeeze(0).cpu().numpy()
        
        # Create result
        predicted_pct = {
            party_id: max(0, pred[i])
            for i, party_id in enumerate(self.party_ids)
        }
        
        # Normalize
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
            metadata={
                'model': 'transformer',
                'n_venues': len(venue_features),
                'device': self.config.device
            }
        )
    
    def get_attention_weights(self, venue_features: pd.DataFrame) -> np.ndarray:
        """
        Get attention weights for interpretability.
        
        Args:
            venue_features: Venue-level features
            
        Returns:
            Attention weights array
        """
        if not self._is_fitted:
            raise ValueError("Model not fitted")
        
        # Note: Would need to modify model to expose attention weights
        # For now, return uniform weights
        return np.ones(len(venue_features)) / len(venue_features)
    
    def save(self, path: str):
        """Save model to disk"""
        save_dict = {
            'model_state': self._model.state_dict() if self._model else None,
            'feature_cols': self._feature_cols,
            'party_ids': self.party_ids,
            'party_names': self.party_names,
            'config': self.config
        }
        torch.save(save_dict, path)
        logger.info(f"Model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'TransformerPredictor':
        """Load model from disk"""
        save_dict = torch.load(path)
        
        predictor = cls(
            party_ids=save_dict['party_ids'],
            party_names=save_dict['party_names'],
            config=save_dict['config']
        )
        predictor._feature_cols = save_dict['feature_cols']
        
        if save_dict['model_state']:
            predictor._model = ElectionTransformer(
                input_dim=len(predictor._feature_cols),
                n_parties=len(predictor.party_ids),
                config=predictor.config
            )
            predictor._model.load_state_dict(save_dict['model_state'])
            predictor._is_fitted = True
        
        return predictor
