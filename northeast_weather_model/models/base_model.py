"""
Base Weather Model Classes for Northeast US Weather Prediction

This module provides abstract base classes and interfaces for weather models
that can be fine-tuned with additional data.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
import pandas as pd
from pathlib import Path
import json
import joblib


@dataclass
class WeatherPrediction:
    """Container for weather predictions with uncertainty estimates."""
    
    timestamp: datetime
    location: Tuple[float, float]  # (latitude, longitude)
    temperature: float  # Celsius
    temperature_uncertainty: float
    precipitation: float  # mm
    precipitation_uncertainty: float
    humidity: float  # percentage
    wind_speed: float  # m/s
    wind_direction: float  # degrees
    pressure: float  # hPa
    cloud_cover: float  # percentage
    
    # Optional extended predictions
    feels_like: Optional[float] = None
    visibility: Optional[float] = None
    uv_index: Optional[float] = None
    
    def to_dict(self) -> Dict:
        return {
            'timestamp': self.timestamp.isoformat(),
            'location': {'lat': self.location[0], 'lon': self.location[1]},
            'temperature': self.temperature,
            'temperature_uncertainty': self.temperature_uncertainty,
            'precipitation': self.precipitation,
            'precipitation_uncertainty': self.precipitation_uncertainty,
            'humidity': self.humidity,
            'wind_speed': self.wind_speed,
            'wind_direction': self.wind_direction,
            'pressure': self.pressure,
            'cloud_cover': self.cloud_cover,
            'feels_like': self.feels_like,
            'visibility': self.visibility,
            'uv_index': self.uv_index
        }


@dataclass
class TrainingMetrics:
    """Container for model training metrics."""
    
    epoch: int
    train_loss: float
    val_loss: Optional[float] = None
    mae_temperature: Optional[float] = None
    mae_precipitation: Optional[float] = None
    rmse_temperature: Optional[float] = None
    rmse_precipitation: Optional[float] = None
    r2_score: Optional[float] = None
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict:
        return {
            'epoch': self.epoch,
            'train_loss': self.train_loss,
            'val_loss': self.val_loss,
            'mae_temperature': self.mae_temperature,
            'mae_precipitation': self.mae_precipitation,
            'rmse_temperature': self.rmse_temperature,
            'rmse_precipitation': self.rmse_precipitation,
            'r2_score': self.r2_score,
            'timestamp': self.timestamp.isoformat()
        }


@dataclass 
class ModelConfig:
    """Configuration for weather models."""
    
    model_name: str
    model_version: str = "1.0.0"
    target_variables: List[str] = field(default_factory=lambda: [
        'temperature', 'precipitation', 'humidity', 'wind_speed', 
        'wind_direction', 'pressure', 'cloud_cover'
    ])
    feature_columns: List[str] = field(default_factory=list)
    lookback_hours: int = 24
    forecast_hours: int = 24
    spatial_resolution: float = 0.25  # degrees
    
    # Northeast US bounding box
    lat_min: float = 37.0
    lat_max: float = 47.5
    lon_min: float = -80.5
    lon_max: float = -66.5
    
    # Training parameters
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 100
    early_stopping_patience: int = 10
    validation_split: float = 0.2
    
    # Fine-tuning parameters
    fine_tune_learning_rate: float = 0.0001
    fine_tune_epochs: int = 50
    freeze_base_layers: bool = True
    
    def to_dict(self) -> Dict:
        return {
            'model_name': self.model_name,
            'model_version': self.model_version,
            'target_variables': self.target_variables,
            'feature_columns': self.feature_columns,
            'lookback_hours': self.lookback_hours,
            'forecast_hours': self.forecast_hours,
            'spatial_resolution': self.spatial_resolution,
            'bounds': {
                'lat_min': self.lat_min, 'lat_max': self.lat_max,
                'lon_min': self.lon_min, 'lon_max': self.lon_max
            },
            'training': {
                'learning_rate': self.learning_rate,
                'batch_size': self.batch_size,
                'epochs': self.epochs,
                'early_stopping_patience': self.early_stopping_patience,
                'validation_split': self.validation_split
            },
            'fine_tuning': {
                'learning_rate': self.fine_tune_learning_rate,
                'epochs': self.fine_tune_epochs,
                'freeze_base_layers': self.freeze_base_layers
            }
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'ModelConfig':
        flat_config = {
            'model_name': config_dict['model_name'],
            'model_version': config_dict.get('model_version', '1.0.0'),
            'target_variables': config_dict.get('target_variables', []),
            'feature_columns': config_dict.get('feature_columns', []),
            'lookback_hours': config_dict.get('lookback_hours', 24),
            'forecast_hours': config_dict.get('forecast_hours', 24),
            'spatial_resolution': config_dict.get('spatial_resolution', 0.25),
        }
        
        if 'bounds' in config_dict:
            flat_config.update({
                'lat_min': config_dict['bounds']['lat_min'],
                'lat_max': config_dict['bounds']['lat_max'],
                'lon_min': config_dict['bounds']['lon_min'],
                'lon_max': config_dict['bounds']['lon_max'],
            })
            
        if 'training' in config_dict:
            flat_config.update({
                'learning_rate': config_dict['training'].get('learning_rate', 0.001),
                'batch_size': config_dict['training'].get('batch_size', 32),
                'epochs': config_dict['training'].get('epochs', 100),
                'early_stopping_patience': config_dict['training'].get('early_stopping_patience', 10),
                'validation_split': config_dict['training'].get('validation_split', 0.2),
            })
            
        if 'fine_tuning' in config_dict:
            flat_config.update({
                'fine_tune_learning_rate': config_dict['fine_tuning'].get('learning_rate', 0.0001),
                'fine_tune_epochs': config_dict['fine_tuning'].get('epochs', 50),
                'freeze_base_layers': config_dict['fine_tuning'].get('freeze_base_layers', True),
            })
            
        return cls(**flat_config)


class BaseWeatherModel(ABC):
    """
    Abstract base class for weather prediction models.
    
    All weather models should inherit from this class and implement
    the abstract methods for training, prediction, and fine-tuning.
    """
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.is_trained = False
        self.training_history: List[TrainingMetrics] = []
        self.fine_tune_history: List[TrainingMetrics] = []
        self.feature_scaler = None
        self.target_scaler = None
        self._model = None
        
    @abstractmethod
    def build_model(self) -> Any:
        """Build and return the underlying model architecture."""
        pass
    
    @abstractmethod
    def train(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> List[TrainingMetrics]:
        """
        Train the model on the provided data.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            **kwargs: Additional training parameters
            
        Returns:
            List of training metrics for each epoch
        """
        pass
    
    @abstractmethod
    def predict(
        self, 
        X: np.ndarray,
        return_uncertainty: bool = True
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Generate predictions for the input data.
        
        Args:
            X: Input features
            return_uncertainty: Whether to return uncertainty estimates
            
        Returns:
            Predictions, and optionally uncertainty estimates
        """
        pass
    
    @abstractmethod
    def fine_tune(
        self,
        X_new: np.ndarray,
        y_new: np.ndarray,
        freeze_layers: bool = True,
        **kwargs
    ) -> List[TrainingMetrics]:
        """
        Fine-tune the model with new data.
        
        This method allows seamless integration of new data while
        preserving learned patterns from the original training.
        
        Args:
            X_new: New training features
            y_new: New training targets
            freeze_layers: Whether to freeze base layers during fine-tuning
            **kwargs: Additional fine-tuning parameters
            
        Returns:
            List of fine-tuning metrics for each epoch
        """
        pass
    
    def save(self, path: Union[str, Path]) -> None:
        """
        Save the model and its configuration to disk.
        
        Args:
            path: Directory path to save the model
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Save configuration
        config_path = path / 'config.json'
        with open(config_path, 'w') as f:
            json.dump(self.config.to_dict(), f, indent=2)
        
        # Save scalers
        if self.feature_scaler is not None:
            joblib.dump(self.feature_scaler, path / 'feature_scaler.joblib')
        if self.target_scaler is not None:
            joblib.dump(self.target_scaler, path / 'target_scaler.joblib')
        
        # Save training history
        history_path = path / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump({
                'training': [m.to_dict() for m in self.training_history],
                'fine_tuning': [m.to_dict() for m in self.fine_tune_history]
            }, f, indent=2)
        
        # Save model (implementation-specific)
        self._save_model(path)
        
    def load(self, path: Union[str, Path]) -> None:
        """
        Load the model and its configuration from disk.
        
        Args:
            path: Directory path to load the model from
        """
        path = Path(path)
        
        # Load configuration
        config_path = path / 'config.json'
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        self.config = ModelConfig.from_dict(config_dict)
        
        # Load scalers
        scaler_path = path / 'feature_scaler.joblib'
        if scaler_path.exists():
            self.feature_scaler = joblib.load(scaler_path)
        target_scaler_path = path / 'target_scaler.joblib'
        if target_scaler_path.exists():
            self.target_scaler = joblib.load(target_scaler_path)
        
        # Load training history
        history_path = path / 'training_history.json'
        if history_path.exists():
            with open(history_path, 'r') as f:
                history = json.load(f)
            # Simplified loading - just store the dicts
            self.training_history = history.get('training', [])
            self.fine_tune_history = history.get('fine_tuning', [])
        
        # Load model (implementation-specific)
        self._load_model(path)
        self.is_trained = True
    
    @abstractmethod
    def _save_model(self, path: Path) -> None:
        """Implementation-specific model saving."""
        pass
    
    @abstractmethod
    def _load_model(self, path: Path) -> None:
        """Implementation-specific model loading."""
        pass
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """
        Get feature importance scores if available.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        return None
    
    def is_within_bounds(self, lat: float, lon: float) -> bool:
        """Check if a location is within the Northeast US bounds."""
        return (
            self.config.lat_min <= lat <= self.config.lat_max and
            self.config.lon_min <= lon <= self.config.lon_max
        )
