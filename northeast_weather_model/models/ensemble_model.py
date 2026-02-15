"""
Ensemble Weather Model for Northeast US Weather Prediction
Uses only scikit-learn (no XGBoost) for maximum compatibility.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
from pathlib import Path
import joblib

from sklearn.ensemble import (
    RandomForestRegressor, 
    GradientBoostingRegressor,
    ExtraTreesRegressor
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .base_model import BaseWeatherModel, ModelConfig, TrainingMetrics


class EnsembleWeatherModel(BaseWeatherModel):
    """
    Ensemble weather model using scikit-learn models only.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.rf_models = []
        self.gb_models = []
        self.et_models = []
        self.ensemble_weights = {'rf': 0.4, 'gb': 0.35, 'et': 0.25}
        
    def build_model(self) -> Dict[str, Any]:
        return {}
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        fit_scalers: bool = True,
        **kwargs
    ) -> List[TrainingMetrics]:
        
        if fit_scalers:
            self.feature_scaler = StandardScaler()
            self.target_scaler = StandardScaler()
            X_scaled = self.feature_scaler.fit_transform(X_train)
            y_scaled = self.target_scaler.fit_transform(y_train)
        else:
            X_scaled = self.feature_scaler.transform(X_train)
            y_scaled = self.target_scaler.transform(y_train)
        
        if X_val is None or y_val is None:
            X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
                X_scaled, y_scaled, test_size=self.config.validation_split, random_state=42
            )
        else:
            X_train_split, y_train_split = X_scaled, y_scaled
            X_val_split = self.feature_scaler.transform(X_val)
            y_val_split = self.target_scaler.transform(y_val)
        
        n_targets = y_train_split.shape[1]
        self.rf_models = []
        self.gb_models = []
        self.et_models = []
        
        print("Training Random Forest models...")
        for i in range(n_targets):
            rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
            rf.fit(X_train_split, y_train_split[:, i])
            self.rf_models.append(rf)
        
        print("Training Gradient Boosting models...")
        for i in range(n_targets):
            gb = GradientBoostingRegressor(n_estimators=100, max_depth=6, random_state=42)
            gb.fit(X_train_split, y_train_split[:, i])
            self.gb_models.append(gb)
        
        print("Training Extra Trees models...")
        for i in range(n_targets):
            et = ExtraTreesRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
            et.fit(X_train_split, y_train_split[:, i])
            self.et_models.append(et)
        
        y_pred = self._ensemble_predict(X_val_split)
        y_val_orig = self.target_scaler.inverse_transform(y_val_split)
        y_pred_orig = self.target_scaler.inverse_transform(y_pred)
        
        train_loss = mean_squared_error(y_train_split, self._ensemble_predict(X_train_split))
        val_loss = mean_squared_error(y_val_split, y_pred)
        
        metrics = TrainingMetrics(
            epoch=1,
            train_loss=float(train_loss),
            val_loss=float(val_loss),
            mae_temperature=float(mean_absolute_error(y_val_orig[:, 0], y_pred_orig[:, 0])),
            r2_score=float(r2_score(y_val_split, y_pred))
        )
        
        self.training_history.append(metrics)
        self.is_trained = True
        print(f"Training complete. Val Loss: {val_loss:.4f}, R²: {metrics.r2_score:.4f}")
        
        return [metrics]
    
    def _ensemble_predict(self, X: np.ndarray) -> np.ndarray:
        rf_pred = np.column_stack([m.predict(X) for m in self.rf_models])
        gb_pred = np.column_stack([m.predict(X) for m in self.gb_models])
        et_pred = np.column_stack([m.predict(X) for m in self.et_models])
        
        return (
            self.ensemble_weights['rf'] * rf_pred +
            self.ensemble_weights['gb'] * gb_pred +
            self.ensemble_weights['et'] * et_pred
        )
    
    def predict(self, X: np.ndarray, return_uncertainty: bool = True) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        X_scaled = self.feature_scaler.transform(X)
        pred_scaled = self._ensemble_predict(X_scaled)
        predictions = self.target_scaler.inverse_transform(pred_scaled)
        
        if not return_uncertainty:
            return predictions
        
        uncertainties = np.zeros_like(predictions)
        for i, rf in enumerate(self.rf_models):
            tree_preds = np.array([t.predict(X_scaled) for t in rf.estimators_])
            uncertainties[:, i] = np.std(tree_preds, axis=0) * self.target_scaler.scale_[i]
        
        return predictions, uncertainties
    
    def fine_tune(self, X_new: np.ndarray, y_new: np.ndarray, freeze_layers: bool = True, **kwargs) -> List[TrainingMetrics]:
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        print(f"Fine-tuning with {len(X_new)} samples...")
        X_scaled = self.feature_scaler.transform(X_new)
        y_scaled = self.target_scaler.transform(y_new)
        
        X_train, X_val, y_train, y_val = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)
        
        for i, rf in enumerate(self.rf_models):
            new_rf = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
            new_rf.fit(X_train, y_train[:, i])
            rf.estimators_.extend(new_rf.estimators_)
        
        y_pred = self._ensemble_predict(X_val)
        val_loss = mean_squared_error(y_val, y_pred)
        
        metrics = TrainingMetrics(
            epoch=len(self.fine_tune_history) + 1,
            train_loss=float(mean_squared_error(y_train, self._ensemble_predict(X_train))),
            val_loss=float(val_loss),
            r2_score=float(r2_score(y_val, y_pred))
        )
        
        self.fine_tune_history.append(metrics)
        print(f"Fine-tuning complete. R²: {metrics.r2_score:.4f}")
        
        return [metrics]
    
    def get_feature_importance(self) -> Dict[str, float]:
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        n_features = len(self.rf_models[0].feature_importances_)
        importance = np.zeros(n_features)
        
        for rf in self.rf_models:
            importance += rf.feature_importances_ / len(self.rf_models)
        
        if self.config.feature_columns:
            return dict(zip(self.config.feature_columns, importance))
        return {f'feature_{i}': imp for i, imp in enumerate(importance)}
    
    def _save_model(self, path: Path) -> None:
        joblib.dump(self.rf_models, path / 'rf_models.joblib')
        joblib.dump(self.gb_models, path / 'gb_models.joblib')
        joblib.dump(self.et_models, path / 'et_models.joblib')
        joblib.dump(self.ensemble_weights, path / 'weights.joblib')
    
    def _load_model(self, path: Path) -> None:
        self.rf_models = joblib.load(path / 'rf_models.joblib')
        self.gb_models = joblib.load(path / 'gb_models.joblib')
        self.et_models = joblib.load(path / 'et_models.joblib')
        self.ensemble_weights = joblib.load(path / 'weights.joblib')
