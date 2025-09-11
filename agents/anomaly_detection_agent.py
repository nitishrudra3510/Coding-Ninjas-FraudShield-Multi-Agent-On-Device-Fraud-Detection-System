"""
AnomalyDetectionAgent - Applies ML models to detect anomalies in behavioral data
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import logging
import joblib
import json
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

# Make TensorFlow optional to allow running on lightweight environments
try:
    import tensorflow as tf  # type: ignore
    from tensorflow import keras  # type: ignore
    TF_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    tf = None  # type: ignore
    keras = None  # type: ignore
    TF_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AnomalyDetectionAgent:
    """
    Agent responsible for detecting anomalies using various ML models.
    
    This agent applies different anomaly detection algorithms to different
    types of behavioral data to identify potentially fraudulent patterns.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the AnomalyDetectionAgent.
        
        Args:
            config: Configuration dictionary with model parameters
        """
        self.config = config or self._default_config()
        self.models = {}
        self.model_performance = {}
        self.is_trained = False
        
    def _default_config(self) -> Dict:
        """Return default configuration parameters."""
        return {
            'keystroke_model': {
                'type': 'one_class_svm',
                'nu': 0.1,
                'kernel': 'rbf',
                'gamma': 'scale'
            },
            'gesture_model': {
                'type': 'isolation_forest',
                'n_estimators': 100,
                'contamination': 0.1,
                'random_state': 42
            },
            'app_usage_model': {
                'type': 'autoencoder',
                'encoding_dim': 32,
                'epochs': 50,
                'batch_size': 32
            },
            'movement_model': {
                'type': 'cnn',
                'filters': [32, 64],
                'kernel_size': 3,
                'epochs': 30,
                'batch_size': 32
            }
        }
    
    def train_keystroke_model(self, X_train: np.ndarray, y_train: Optional[np.ndarray] = None) -> Dict:
        """
        Train One-Class SVM for keystroke dynamics anomaly detection.
        
        Args:
            X_train: Training features
            y_train: Training labels (optional, for evaluation)
            
        Returns:
            Training results dictionary
        """
        logger.info("Training keystroke anomaly detection model")
        
        config = self.config['keystroke_model']
        model = OneClassSVM(
            nu=config['nu'],
            kernel=config['kernel'],
            gamma=config['gamma']
        )
        
        # Train the model
        model.fit(X_train)
        self.models['keystroke'] = model
        
        # Evaluate performance if labels available
        if y_train is not None:
            train_scores = model.decision_function(X_train)
            auc_score = roc_auc_score(y_train, train_scores)
            self.model_performance['keystroke'] = {'auc': auc_score}
            logger.info(f"Keystroke model AUC: {auc_score:.3f}")
        
        self.is_trained = True
        return {'status': 'success', 'model_type': 'one_class_svm'}
    
    def train_gesture_model(self, X_train: np.ndarray, y_train: Optional[np.ndarray] = None) -> Dict:
        """
        Train Isolation Forest for touch gesture anomaly detection.
        
        Args:
            X_train: Training features
            y_train: Training labels (optional, for evaluation)
            
        Returns:
            Training results dictionary
        """
        logger.info("Training gesture anomaly detection model")
        
        config = self.config['gesture_model']
        model = IsolationForest(
            n_estimators=config['n_estimators'],
            contamination=config['contamination'],
            random_state=config['random_state']
        )
        
        # Train the model
        model.fit(X_train)
        self.models['gesture'] = model
        
        # Evaluate performance if labels available
        if y_train is not None:
            train_scores = model.decision_function(X_train)
            auc_score = roc_auc_score(y_train, train_scores)
            self.model_performance['gesture'] = {'auc': auc_score}
            logger.info(f"Gesture model AUC: {auc_score:.3f}")
        
        self.is_trained = True
        return {'status': 'success', 'model_type': 'isolation_forest'}
    
    def train_app_usage_model(self, X_train: np.ndarray, y_train: Optional[np.ndarray] = None) -> Dict:
        """
        Train Autoencoder for app usage anomaly detection.
        
        Args:
            X_train: Training features
            y_train: Training labels (optional, for evaluation)
            
        Returns:
            Training results dictionary
        """
        if not TF_AVAILABLE:
            raise RuntimeError(
                "TensorFlow/Keras is not available. Cannot train the app usage autoencoder. "
                "Install TensorFlow or pre-load a trained model via load_models()."
            )

        logger.info("Training app usage anomaly detection model")
        
        config = self.config['app_usage_model']
        input_dim = X_train.shape[1]
        encoding_dim = config['encoding_dim']
        
        # Build autoencoder
        input_layer = keras.Input(shape=(input_dim,))
        encoded = keras.layers.Dense(encoding_dim, activation='relu')(input_layer)
        decoded = keras.layers.Dense(input_dim, activation='sigmoid')(encoded)
        
        autoencoder = keras.Model(input_layer, decoded)
        encoder = keras.Model(input_layer, encoded)
        
        autoencoder.compile(optimizer='adam', loss='mse')
        
        # Train the model
        history = autoencoder.fit(
            X_train, X_train,
            epochs=config['epochs'],
            batch_size=config['batch_size'],
            validation_split=0.2,
            verbose=0
        )
        
        self.models['app_usage'] = autoencoder
        self.models['app_usage_encoder'] = encoder
        
        # Evaluate performance if labels available
        if y_train is not None:
            reconstruction_errors = np.mean(np.square(X_train - autoencoder.predict(X_train)), axis=1)
            auc_score = roc_auc_score(y_train, reconstruction_errors)
            self.model_performance['app_usage'] = {'auc': auc_score}
            logger.info(f"App usage model AUC: {auc_score:.3f}")
        
        self.is_trained = True
        return {'status': 'success', 'model_type': 'autoencoder', 'history': history.history}
    
    def train_movement_model(self, X_train: np.ndarray, y_train: Optional[np.ndarray] = None) -> Dict:
        """
        Train CNN for movement pattern anomaly detection.
        
        Args:
            X_train: Training features (reshaped for CNN)
            y_train: Training labels (optional, for evaluation)
            
        Returns:
            Training results dictionary
        """
        if not TF_AVAILABLE:
            raise RuntimeError(
                "TensorFlow/Keras is not available. Cannot train the movement CNN. "
                "Install TensorFlow or pre-load a trained model via load_models()."
            )

        logger.info("Training movement anomaly detection model")
        
        config = self.config['movement_model']
        
        # Reshape data for CNN (assuming 1D CNN)
        if len(X_train.shape) == 2:
            X_train_reshaped = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        else:
            X_train_reshaped = X_train
        
        # Build CNN model
        model = keras.Sequential([
            keras.layers.Conv1D(filters=config['filters'][0], kernel_size=config['kernel_size'], 
                               activation='relu', input_shape=(X_train_reshaped.shape[1], 1)),
            keras.layers.Conv1D(filters=config['filters'][1], kernel_size=config['kernel_size'], 
                               activation='relu'),
            keras.layers.GlobalMaxPooling1D(),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        # Train the model
        history = model.fit(
            X_train_reshaped, y_train if y_train is not None else np.zeros(len(X_train)),
            epochs=config['epochs'],
            batch_size=config['batch_size'],
            validation_split=0.2,
            verbose=0
        )
        
        self.models['movement'] = model
        
        # Evaluate performance if labels available
        if y_train is not None:
            predictions = model.predict(X_train_reshaped)
            auc_score = roc_auc_score(y_train, predictions)
            self.model_performance['movement'] = {'auc': auc_score}
            logger.info(f"Movement model AUC: {auc_score:.3f}")
        
        self.is_trained = True
        return {'status': 'success', 'model_type': 'cnn', 'history': history.history}
    
    def detect_anomalies(self, data: np.ndarray, data_type: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies in the given data using the appropriate model.
        
        Args:
            data: Data to analyze
            data_type: Type of data (keystroke, gesture, app_usage, movement)
            
        Returns:
            Tuple of (anomaly_scores, anomaly_labels)
        """
        if not self.is_trained or data_type not in self.models:
            raise ValueError(f"Model for {data_type} not trained or available")
        
        logger.info(f"Detecting anomalies in {data_type} data")
        
        model = self.models[data_type]
        
        if data_type == 'keystroke':
            # One-Class SVM
            scores = model.decision_function(data)
            labels = model.predict(data)
            # Convert to anomaly scores (higher = more normal)
            anomaly_scores = scores
            anomaly_labels = (labels == -1).astype(int)  # -1 = anomaly, 1 = normal
            
        elif data_type == 'gesture':
            # Isolation Forest
            scores = model.decision_function(data)
            labels = model.predict(data)
            # Convert to anomaly scores (higher = more normal)
            anomaly_scores = scores
            anomaly_labels = (labels == -1).astype(int)  # -1 = anomaly, 1 = normal
            
        elif data_type == 'app_usage':
            # Autoencoder
            reconstructed = model.predict(data)
            mse = np.mean(np.square(data - reconstructed), axis=1)
            # Higher MSE = more anomalous
            anomaly_scores = -mse  # Negative MSE for consistency
            anomaly_labels = (mse > np.percentile(mse, 90)).astype(int)  # Top 10% as anomalies
            
        elif data_type == 'movement':
            # CNN
            if len(data.shape) == 2:
                data_reshaped = data.reshape(data.shape[0], data.shape[1], 1)
            else:
                data_reshaped = data
            
            predictions = model.predict(data_reshaped).flatten()
            # Higher prediction = more normal
            anomaly_scores = predictions
            anomaly_labels = (predictions < 0.5).astype(int)  # Below 0.5 threshold as anomaly
        
        else:
            raise ValueError(f"Unknown data type: {data_type}")
        
        logger.info(f"Detected {anomaly_labels.sum()} anomalies out of {len(data)} samples")
        return anomaly_scores, anomaly_labels
    
    def get_anomaly_explanations(self, data: np.ndarray, data_type: str, 
                                anomaly_indices: List[int]) -> List[str]:
        """
        Generate explanations for detected anomalies.
        
        Args:
            data: Original data
            data_type: Type of data
            anomaly_indices: Indices of detected anomalies
            
        Returns:
            List of explanation strings
        """
        explanations = []
        
        for idx in anomaly_indices:
            if data_type == 'keystroke':
                explanations.append(f"Unusual keystroke pattern detected at sample {idx}")
            elif data_type == 'gesture':
                explanations.append(f"Abnormal touch gesture detected at sample {idx}")
            elif data_type == 'app_usage':
                explanations.append(f"Anomalous app usage pattern detected at sample {idx}")
            elif data_type == 'movement':
                explanations.append(f"Unusual movement pattern detected at sample {idx}")
        
        return explanations
    
    def save_models(self, save_path: Path):
        """Save trained models and performance metrics."""
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save sklearn models
        for model_name, model in self.models.items():
            if hasattr(model, 'predict'):  # sklearn models
                joblib.dump(model, save_path / f"{model_name}_model.joblib")
        
        # Save keras models
        for model_name, model in self.models.items():
            if hasattr(model, 'save'):  # keras models
                model.save(save_path / f"{model_name}_model.keras")
        
        # Save performance metrics
        with open(save_path / "model_performance.json", "w") as f:
            json.dump(self.model_performance, f, indent=2)
        
        # Save configuration
        with open(save_path / "detection_config.json", "w") as f:
            json.dump(self.config, f, indent=2)
        
        logger.info(f"Models saved to {save_path}")
    
    def load_models(self, load_path: Path):
        """Load trained models and performance metrics."""
        # Load sklearn models
        for model_file in load_path.glob("*_model.joblib"):
            model_name = model_file.stem.replace("_model", "")
            self.models[model_name] = joblib.load(model_file)
        
        # Load keras models (only if TensorFlow is available)
        if TF_AVAILABLE:
            for model_file in load_path.glob("*_model.keras"):
                model_name = model_file.stem.replace("_model", "")
                self.models[model_name] = keras.models.load_model(model_file)
        else:
            logger.warning(
                "TensorFlow/Keras not available; skipping loading of .keras models. "
                "Sklearn models (if any) have been loaded."
            )
        
        # Load performance metrics
        perf_file = load_path / "model_performance.json"
        if perf_file.exists():
            with open(perf_file, "r") as f:
                self.model_performance = json.load(f)
        
        # Load configuration
        config_file = load_path / "detection_config.json"
        if config_file.exists():
            with open(config_file, "r") as f:
                self.config = json.load(f)
        
        self.is_trained = True
        logger.info(f"Models loaded from {load_path}")
    
    def get_model_summary(self) -> Dict:
        """Get summary of all trained models."""
        summary = {
            'trained_models': list(self.models.keys()),
            'is_trained': self.is_trained,
            'performance': self.model_performance,
            'config': self.config
        }
        return summary
