"""
DataPreprocessingAgent - Handles data cleaning, normalization, and feature extraction
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import joblib
import json
from typing import Dict, Tuple, Any, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessingAgent:
    """
    Agent responsible for data cleaning, normalization, and feature extraction.
    
    This agent handles the first stage of the fraud detection pipeline,
    ensuring that raw behavioral data is properly prepared for analysis.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the DataPreprocessingAgent.
        
        Args:
            config: Configuration dictionary with preprocessing parameters
        """
        # Merge provided config with defaults to avoid missing-key errors
        default_cfg = self._default_config()
        self.config = {**default_cfg, **(config or {})}
        self.scalers = {}
        self.imputers = {}
        self.feature_stats = {}
        self.is_fitted = False
        
    def _default_config(self) -> Dict:
        """Return default configuration parameters."""
        return {
            'missing_value_strategy': 'median',
            'outlier_method': 'iqr',
            'outlier_threshold': 1.5,
            'normalize_features': True,
            'feature_selection': True,
            'correlation_threshold': 0.95
        }
    
    def clean_data(self, data: pd.DataFrame, data_type: str) -> pd.DataFrame:
        """
        Clean raw behavioral data by handling missing values and outliers.
        
        Args:
            data: Raw behavioral data
            data_type: Type of data (keystroke, gesture, app_usage, movement)
            
        Returns:
            Cleaned data as pandas DataFrame
        """
        logger.info(f"Cleaning {data_type} data with shape {data.shape}")
        
        # Create a copy to avoid modifying original data
        cleaned_data = data.copy()
        
        # Handle missing values
        if cleaned_data.isnull().any().any():
            logger.info(f"Found missing values in {data_type} data")
            imputer = SimpleImputer(strategy=self.config['missing_value_strategy'])
            cleaned_data = pd.DataFrame(
                imputer.fit_transform(cleaned_data),
                columns=cleaned_data.columns,
                index=cleaned_data.index
            )
            self.imputers[data_type] = imputer
        
        # Handle outliers using IQR method
        if self.config['outlier_method'] == 'iqr':
            cleaned_data = self._handle_outliers_iqr(cleaned_data, data_type)
        
        logger.info(f"Cleaned {data_type} data: {cleaned_data.shape}")
        return cleaned_data
    
    def _handle_outliers_iqr(self, data: pd.DataFrame, data_type: str) -> pd.DataFrame:
        """Handle outliers using Interquartile Range method."""
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - self.config['outlier_threshold'] * IQR
        upper_bound = Q3 + self.config['outlier_threshold'] * IQR
        
        # Cap outliers instead of removing them
        for column in data.columns:
            data[column] = data[column].clip(lower=lower_bound[column], upper=upper_bound[column])
        
        return data
    
    def extract_features(self, data: pd.DataFrame, data_type: str) -> pd.DataFrame:
        """
        Extract relevant features from cleaned behavioral data.
        
        Args:
            data: Cleaned behavioral data
            data_type: Type of data (keystroke, gesture, app_usage, movement)
            
        Returns:
            DataFrame with extracted features
        """
        logger.info(f"Extracting features from {data_type} data")
        
        features = data.copy()
        
        # Data type specific feature extraction
        if data_type == 'keystroke':
            features = self._extract_keystroke_features(features)
        elif data_type == 'gesture':
            features = self._extract_gesture_features(features)
        elif data_type == 'app_usage':
            features = self._extract_app_usage_features(features)
        elif data_type == 'movement':
            features = self._extract_movement_features(features)
        
        # Remove highly correlated features
        if self.config['feature_selection']:
            features = self._remove_correlated_features(features)
        
        logger.info(f"Extracted {features.shape[1]} features for {data_type}")
        return features
    
    def _extract_keystroke_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract features specific to keystroke dynamics."""
        features = data.copy()
        
        # Calculate timing statistics
        if 'dwell_time' in features.columns:
            features['dwell_time_mean'] = features['dwell_time'].rolling(window=5).mean()
            features['dwell_time_std'] = features['dwell_time'].rolling(window=5).std()
        
        if 'flight_time' in features.columns:
            features['flight_time_mean'] = features['flight_time'].rolling(window=5).mean()
            features['flight_time_std'] = features['flight_time'].rolling(window=5).std()
        
        return features
    
    def _extract_gesture_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract features specific to touch gestures."""
        features = data.copy()
        
        # Calculate gesture statistics
        if 'pressure' in features.columns:
            features['pressure_mean'] = features['pressure'].rolling(window=3).mean()
            features['pressure_std'] = features['pressure'].rolling(window=3).std()
        
        if 'velocity' in features.columns:
            features['velocity_mean'] = features['velocity'].rolling(window=3).mean()
            features['velocity_std'] = features['velocity'].rolling(window=3).std()
        
        return features
    
    def _extract_app_usage_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract features specific to app usage patterns."""
        features = data.copy()
        
        # Calculate usage statistics
        if 'session_duration' in features.columns:
            features['session_duration_mean'] = features['session_duration'].rolling(window=10).mean()
            features['session_duration_std'] = features['session_duration'].rolling(window=10).std()
        
        if 'app_switches' in features.columns:
            features['app_switches_rate'] = features['app_switches'] / (features['session_duration'] + 1e-6)
        
        return features
    
    def _extract_movement_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract features specific to movement patterns."""
        features = data.copy()
        
        # Calculate movement statistics
        if 'speed' in features.columns:
            features['speed_mean'] = features['speed'].rolling(window=5).mean()
            features['speed_std'] = features['speed'].rolling(window=5).std()
        
        if 'acceleration' in features.columns:
            features['acceleration_mean'] = features['acceleration'].rolling(window=5).mean()
            features['acceleration_std'] = features['acceleration'].rolling(window=5).std()
        
        return features
    
    def _remove_correlated_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Remove highly correlated features to reduce redundancy."""
        corr_matrix = data.corr().abs()
        upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        to_drop = [column for column in upper_tri.columns 
                  if any(upper_tri[column] > self.config['correlation_threshold'])]
        
        if to_drop:
            logger.info(f"Removing {len(to_drop)} highly correlated features")
            data = data.drop(columns=to_drop)
        
        return data
    
    def normalize_data(self, data: pd.DataFrame, data_type: str, fit: bool = True) -> pd.DataFrame:
        """
        Normalize data using StandardScaler.
        
        Args:
            data: Data to normalize
            data_type: Type of data for scaler identification
            fit: Whether to fit the scaler or use existing one
            
        Returns:
            Normalized data
        """
        if self.config['normalize_features']:
            if fit:
                scaler = StandardScaler()
                normalized_data = scaler.fit_transform(data)
                self.scalers[data_type] = scaler
                self.is_fitted = True
            else:
                if data_type in self.scalers:
                    normalized_data = self.scalers[data_type].transform(data)
                else:
                    logger.warning(f"No scaler found for {data_type}, returning original data")
                    normalized_data = data.values
        else:
            normalized_data = data.values
        
        return pd.DataFrame(normalized_data, columns=data.columns, index=data.index)
    
    def process_data(self, data: pd.DataFrame, data_type: str, fit: bool = True) -> Tuple[pd.DataFrame, Dict]:
        """
        Complete data preprocessing pipeline.
        
        Args:
            data: Raw behavioral data
            data_type: Type of data (keystroke, gesture, app_usage, movement)
            fit: Whether to fit preprocessing parameters
            
        Returns:
            Tuple of (processed_data, processing_stats)
        """
        logger.info(f"Starting preprocessing pipeline for {data_type} data")
        
        # Clean data
        cleaned_data = self.clean_data(data, data_type)
        
        # Extract features
        features = self.extract_features(cleaned_data, data_type)
        
        # Normalize data
        normalized_data = self.normalize_data(features, data_type, fit)
        
        # Calculate processing statistics
        stats = {
            'original_shape': data.shape,
            'processed_shape': normalized_data.shape,
            'missing_values_removed': data.isnull().sum().sum(),
            'features_extracted': normalized_data.shape[1],
            'data_type': data_type
        }
        
        logger.info(f"Preprocessing completed for {data_type}: {stats}")
        return normalized_data, stats
    
    def save_preprocessing_artifacts(self, save_path: Path):
        """Save preprocessing artifacts (scalers, imputers, stats)."""
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save scalers
        for data_type, scaler in self.scalers.items():
            joblib.dump(scaler, save_path / f"{data_type}_scaler.joblib")
        
        # Save imputers
        for data_type, imputer in self.imputers.items():
            joblib.dump(imputer, save_path / f"{data_type}_imputer.joblib")
        
        # Save configuration
        with open(save_path / "preprocessing_config.json", "w") as f:
            json.dump(self.config, f, indent=2)
        
        logger.info(f"Preprocessing artifacts saved to {save_path}")
    
    def load_preprocessing_artifacts(self, load_path: Path):
        """Load preprocessing artifacts."""
        # Load scalers
        for scaler_file in load_path.glob("*_scaler.joblib"):
            data_type = scaler_file.stem.replace("_scaler", "")
            self.scalers[data_type] = joblib.load(scaler_file)
        
        # Load imputers
        for imputer_file in load_path.glob("*_imputer.joblib"):
            data_type = imputer_file.stem.replace("_imputer", "")
            self.imputers[data_type] = joblib.load(imputer_file)
        
        # Load configuration
        config_file = load_path / "preprocessing_config.json"
        if config_file.exists():
            with open(config_file, "r") as f:
                self.config = json.load(f)
        
        self.is_fitted = True
        logger.info(f"Preprocessing artifacts loaded from {load_path}")
