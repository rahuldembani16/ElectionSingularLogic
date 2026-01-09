"""
LSTM Time-Series Model for Election Prediction
Captures temporal patterns in voting behavior
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class LSTMConfig:
    """Configuration for LSTM model"""
    hidden_size: int = 64
    n_layers: int = 2
    dropout: float = 0.2
    bidirectional: bool = True
    
    # Training
    batch_size: int = 4
    learning_rate: float = 1e-3
    n_epochs: int = 100
    
    device: str = 'cuda' if HAS_TORCH and torch.cuda.is_available() else 'cpu'


if HAS_TORCH:
    class ElectionLSTM(nn.Module):
        """
        Bidirectional LSTM for election prediction.
        
        Processes sequence of election features and predicts next election results.
        """
        
        def __init__(
            self,
            input_size: int,
            hidden_size: int,
            n_layers: int,
            n_outputs: int,
            dropout: float = 0.2,
            bidirectional: bool = True
        ):
            super().__init__()
            
            self.hidden_size = hidden_size
            self.n_layers = n_layers
            self.bidirectional = bidirectional
            
            # Input projection
            self.input_proj = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            
            # LSTM layers
            self.lstm = nn.LSTM(
                input_size=hidden_size,
                hidden_size=hidden_size,
                num_layers=n_layers,
                batch_first=True,
                dropout=dropout if n_layers > 1 else 0,
                bidirectional=bidirectional
            )
            
            # Output size depends on bidirectional
            lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
            
            # Attention for aggregation
            self.attention = nn.Sequential(
                nn.Linear(lstm_output_size, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, 1)
            )
            
            # Output layers
            self.output = nn.Sequential(
                nn.Linear(lstm_output_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, n_outputs)
            )
        
        def forward(
            self, 
            x: torch.Tensor,
            return_attention: bool = False
        ) -> Dict[str, torch.Tensor]:
            """
            Forward pass.
            
            Args:
                x: (batch, seq_len, input_size)
                return_attention: Return attention weights
                
            Returns:
                Dict with predictions and optionally attention weights
            """
            batch_size, seq_len, _ = x.shape
            
            # Project input
            x = self.input_proj(x)
            
            # LSTM encoding
            lstm_out, _ = self.lstm(x)  # (batch, seq, hidden*2)
            
            # Attention-based aggregation
            attn_scores = self.attention(lstm_out).squeeze(-1)  # (batch, seq)
            attn_weights = F.softmax(attn_scores, dim=-1)
            
            # Weighted sum
            context = torch.einsum('bs,bsh->bh', attn_weights, lstm_out)
            
            # Output predictions
            predictions = self.output(context)
            
            result = {'predictions': predictions}
            if return_attention:
                result['attention'] = attn_weights
            
            return result


class LSTMPredictor:
    """
    LSTM-based election predictor.
    
    Learns temporal patterns across elections to predict future results.
    """
    
    def __init__(
        self,
        party_ids: List[int],
        party_names: Dict[int, str],
        config: Optional[LSTMConfig] = None
    ):
        """
        Initialize LSTM predictor.
        
        Args:
            party_ids: List of party IDs
            party_names: Party name mapping
            config: Model configuration
        """
        if not HAS_TORCH:
            raise ImportError("PyTorch required")
        
        self.party_ids = party_ids
        self.party_names = party_names
        self.config = config or LSTMConfig()
        
        self._model: Optional[ElectionLSTM] = None
        self._feature_cols: List[str] = []
        self._is_fitted = False
    
    def _prepare_sequences(
        self,
        features: pd.DataFrame,
        targets: Optional[pd.DataFrame] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Prepare sequential data for LSTM"""
        
        self._feature_cols = [c for c in features.columns if c != 'target_year']
        
        X = torch.FloatTensor(features[self._feature_cols].values)
        X = X.unsqueeze(1)  # (batch, 1, features)
        
        if targets is not None:
            target_cols = [f'party_{pid}_target' for pid in self.party_ids]
            target_cols = [c for c in target_cols if c in targets.columns]
            y = torch.FloatTensor(targets[target_cols].values)
            return X, y
        
        return X, None
    
    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Train the LSTM model.
        
        Args:
            features: Training features
            targets: Target percentages
            verbose: Print progress
            
        Returns:
            Training history
        """
        X, y = self._prepare_sequences(features, targets)
        
        # Initialize model
        self._model = ElectionLSTM(
            input_size=len(self._feature_cols),
            hidden_size=self.config.hidden_size,
            n_layers=self.config.n_layers,
            n_outputs=y.shape[1],
            dropout=self.config.dropout,
            bidirectional=self.config.bidirectional
        ).to(self.config.device)
        
        # Training
        optimizer = torch.optim.Adam(
            self._model.parameters(),
            lr=self.config.learning_rate
        )
        criterion = nn.MSELoss()
        
        X = X.to(self.config.device)
        y = y.to(self.config.device)
        
        history = {'loss': []}
        
        logger.info(f"Training LSTM on {len(features)} samples")
        self._model.train()
        
        for epoch in range(self.config.n_epochs):
            optimizer.zero_grad()
            
            outputs = self._model(X)
            predictions = outputs['predictions']
            
            loss = criterion(predictions, y)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
            optimizer.step()
            
            history['loss'].append(loss.item())
            
            if verbose and (epoch + 1) % 20 == 0:
                logger.info(f"Epoch {epoch+1}/{self.config.n_epochs}, Loss: {loss.item():.4f}")
        
        self._is_fitted = True
        logger.info("LSTM training complete")
        
        return history
    
    def predict(self, features: pd.DataFrame) -> Dict[str, Any]:
        """
        Predict election results.
        
        Args:
            features: Prediction features
            
        Returns:
            Dict with predictions
        """
        if not self._is_fitted:
            raise ValueError("Model not fitted")
        
        self._model.eval()
        
        with torch.no_grad():
            X, _ = self._prepare_sequences(features)
            X = X.to(self.config.device)
            
            outputs = self._model(X, return_attention=True)
            predictions = outputs['predictions'].cpu().numpy()[0]
            attention = outputs['attention'].cpu().numpy()[0]
        
        result = {
            'predictions': {},
            'attention_weights': attention.tolist()
        }
        
        for i, party_id in enumerate(self.party_ids):
            if i < len(predictions):
                result['predictions'][party_id] = max(0, predictions[i])
        
        return result
    
    def save(self, path: str):
        """Save model"""
        torch.save({
            'model_state': self._model.state_dict() if self._model else None,
            'feature_cols': self._feature_cols,
            'party_ids': self.party_ids,
            'party_names': self.party_names,
            'config': self.config
        }, path)
    
    @classmethod
    def load(cls, path: str) -> 'LSTMPredictor':
        """Load model"""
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
            n_features = len(predictor._feature_cols)
            predictor._model = ElectionLSTM(
                input_size=n_features,
                hidden_size=predictor.config.hidden_size,
                n_layers=predictor.config.n_layers,
                n_outputs=len(predictor.party_ids),
                dropout=predictor.config.dropout,
                bidirectional=predictor.config.bidirectional
            ).to(device)
            predictor._model.load_state_dict(checkpoint['model_state'])
            predictor._is_fitted = True
        
        return predictor
