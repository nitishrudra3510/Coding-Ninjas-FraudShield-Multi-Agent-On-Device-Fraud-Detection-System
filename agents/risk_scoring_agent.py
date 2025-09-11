"""
RiskScoringAgent - Converts anomaly detections to risk scores and probabilities
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import logging
from scipy import stats
from sklearn.preprocessing import MinMaxScaler
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RiskScoringAgent:
    """
    Agent responsible for converting anomaly detection results into risk scores.
    
    This agent takes raw anomaly scores from different detection models and
    converts them into normalized, interpretable risk probabilities.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the RiskScoringAgent.
        
        Args:
            config: Configuration dictionary with scoring parameters
        """
        # Merge provided config with defaults to ensure required keys are present
        default_cfg = self._default_config()
        self.config = {**default_cfg, **(config or {})}
        self.scalers = {}
        self.score_distributions = {}
        self.is_fitted = False
        
    def _default_config(self) -> Dict:
        """Return default configuration parameters."""
        return {
            'normalization_method': 'minmax',  # 'minmax', 'zscore', 'robust'
            'risk_thresholds': {
                'low': 0.3,
                'medium': 0.6,
                'high': 0.8
            },
            'confidence_intervals': {
                'low': 0.8,
                'medium': 0.9,
                'high': 0.95
            },
            'domain_weights': {
                'keystroke': 1.0,
                'gesture': 1.0,
                'app_usage': 1.0,
                'movement': 1.0
            },
            'temporal_decay': 0.1,  # Decay factor for historical scores
            'ensemble_method': 'weighted_average'  # 'weighted_average', 'max', 'min'
        }
    
    def normalize_scores(self, scores: np.ndarray, data_type: str, fit: bool = True) -> np.ndarray:
        """
        Normalize anomaly scores to [0, 1] range.
        
        Args:
            scores: Raw anomaly scores
            data_type: Type of data (keystroke, gesture, app_usage, movement)
            fit: Whether to fit the scaler or use existing one
            
        Returns:
            Normalized scores in [0, 1] range
        """
        method = self.config['normalization_method']
        
        if fit:
            if method == 'minmax':
                scaler = MinMaxScaler()
            elif method == 'zscore':
                scaler = StandardScaler()
            elif method == 'robust':
                scaler = RobustScaler()
            else:
                raise ValueError(f"Unknown normalization method: {method}")
            
            normalized_scores = scaler.fit_transform(scores.reshape(-1, 1)).flatten()
            self.scalers[data_type] = scaler
        else:
            if data_type in self.scalers:
                normalized_scores = self.scalers[data_type].transform(scores.reshape(-1, 1)).flatten()
            else:
                logger.warning(f"No scaler found for {data_type}, using raw scores")
                normalized_scores = scores
        
        return normalized_scores
    
    def calculate_risk_probability(self, normalized_scores: np.ndarray, 
                                 data_type: str) -> np.ndarray:
        """
        Convert normalized scores to risk probabilities.
        
        Args:
            normalized_scores: Normalized scores in [0, 1]
            data_type: Type of data
            
        Returns:
            Risk probabilities
        """
        # Apply sigmoid transformation for better probability distribution
        risk_probs = 1 / (1 + np.exp(-10 * (normalized_scores - 0.5)))
        
        # Apply domain-specific weighting
        domain_weight = self.config['domain_weights'].get(data_type, 1.0)
        risk_probs = risk_probs * domain_weight
        
        # Ensure probabilities are in [0, 1] range
        risk_probs = np.clip(risk_probs, 0, 1)
        
        return risk_probs
    
    def calculate_confidence_intervals(self, risk_probs: np.ndarray, 
                                     confidence_level: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate confidence intervals for risk probabilities.
        
        Args:
            risk_probs: Risk probabilities
            confidence_level: Confidence level (e.g., 0.95 for 95%)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        n = len(risk_probs)
        if n < 2:
            return risk_probs, risk_probs
        
        # Calculate standard error
        se = np.sqrt(risk_probs * (1 - risk_probs) / n)
        
        # Calculate z-score for confidence level
        alpha = 1 - confidence_level
        z_score = stats.norm.ppf(1 - alpha/2)
        
        # Calculate confidence intervals
        margin_error = z_score * se
        lower_bound = np.maximum(0, risk_probs - margin_error)
        upper_bound = np.minimum(1, risk_probs + margin_error)
        
        return lower_bound, upper_bound
    
    def classify_risk_level(self, risk_probs: np.ndarray) -> np.ndarray:
        """
        Classify risk probabilities into risk levels.
        
        Args:
            risk_probs: Risk probabilities
            
        Returns:
            Array of risk level classifications
        """
        thresholds = self.config['risk_thresholds']
        
        risk_levels = np.zeros_like(risk_probs, dtype=int)
        risk_levels[risk_probs >= thresholds['high']] = 3  # High risk
        risk_levels[(risk_probs >= thresholds['medium']) & 
                   (risk_probs < thresholds['high'])] = 2  # Medium risk
        risk_levels[(risk_probs >= thresholds['low']) & 
                   (risk_probs < thresholds['medium'])] = 1  # Low risk
        risk_levels[risk_probs < thresholds['low']] = 0  # Very low risk
        
        return risk_levels
    
    def apply_temporal_decay(self, current_scores: np.ndarray, 
                           historical_scores: Optional[np.ndarray] = None,
                           time_decay: float = 0.1) -> np.ndarray:
        """
        Apply temporal decay to incorporate historical context.
        
        Args:
            current_scores: Current risk scores
            historical_scores: Historical risk scores
            time_decay: Decay factor for historical influence
            
        Returns:
            Adjusted scores with temporal context
        """
        if historical_scores is None or len(historical_scores) == 0:
            return current_scores
        
        # Calculate weighted average with temporal decay
        decay_factor = np.exp(-time_decay * np.arange(len(historical_scores), 0, -1))
        decay_factor = decay_factor / np.sum(decay_factor)
        
        historical_weighted = np.average(historical_scores, weights=decay_factor)
        current_weight = 1 - np.sum(decay_factor)
        
        adjusted_scores = (current_weight * current_scores + 
                          np.sum(decay_factor) * historical_weighted)
        
        return adjusted_scores
    
    def ensemble_scores(self, score_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Combine scores from multiple data types using ensemble methods.
        
        Args:
            score_dict: Dictionary mapping data_type to risk scores
            
        Returns:
            Ensemble risk scores
        """
        method = self.config['ensemble_method']
        
        if method == 'weighted_average':
            # Weighted average based on domain weights
            weights = []
            scores = []
            
            for data_type, score_array in score_dict.items():
                weight = self.config['domain_weights'].get(data_type, 1.0)
                weights.append(weight)
                scores.append(score_array)
            
            weights = np.array(weights)
            weights = weights / np.sum(weights)  # Normalize weights
            
            ensemble_scores = np.zeros_like(scores[0])
            for i, score_array in enumerate(scores):
                ensemble_scores += weights[i] * score_array
            
        elif method == 'max':
            # Take maximum score across all data types
            scores = list(score_dict.values())
            ensemble_scores = np.maximum.reduce(scores)
            
        elif method == 'min':
            # Take minimum score across all data types
            scores = list(score_dict.values())
            ensemble_scores = np.minimum.reduce(scores)
            
        else:
            raise ValueError(f"Unknown ensemble method: {method}")
        
        return ensemble_scores
    
    def process_scores(self, anomaly_scores: Dict[str, np.ndarray], 
                      data_types: List[str], fit: bool = True) -> Dict[str, Any]:
        """
        Complete risk scoring pipeline.
        
        Args:
            anomaly_scores: Dictionary mapping data_type to anomaly scores
            data_types: List of data types to process
            fit: Whether to fit scalers or use existing ones
            
        Returns:
            Dictionary containing processed risk scores and metadata
        """
        logger.info("Starting risk scoring pipeline")
        
        results = {
            'normalized_scores': {},
            'risk_probabilities': {},
            'risk_levels': {},
            'confidence_intervals': {},
            'ensemble_scores': None,
            'processing_stats': {}
        }
        
        # Process each data type
        for data_type in data_types:
            if data_type not in anomaly_scores:
                logger.warning(f"No scores found for {data_type}")
                continue
            
            scores = anomaly_scores[data_type]
            
            # Normalize scores
            normalized = self.normalize_scores(scores, data_type, fit)
            results['normalized_scores'][data_type] = normalized
            
            # Calculate risk probabilities
            risk_probs = self.calculate_risk_probability(normalized, data_type)
            results['risk_probabilities'][data_type] = risk_probs
            
            # Classify risk levels
            risk_levels = self.classify_risk_level(risk_probs)
            results['risk_levels'][data_type] = risk_levels
            
            # Calculate confidence intervals
            lower, upper = self.calculate_confidence_intervals(risk_probs)
            results['confidence_intervals'][data_type] = {
                'lower': lower,
                'upper': upper
            }
            
            # Store processing statistics
            results['processing_stats'][data_type] = {
                'mean_risk': np.mean(risk_probs),
                'std_risk': np.std(risk_probs),
                'high_risk_count': np.sum(risk_levels >= 3),
                'medium_risk_count': np.sum(risk_levels == 2),
                'low_risk_count': np.sum(risk_levels == 1),
                'very_low_risk_count': np.sum(risk_levels == 0)
            }
        
        # Calculate ensemble scores if multiple data types
        if len(data_types) > 1:
            ensemble_scores = self.ensemble_scores(results['risk_probabilities'])
            results['ensemble_scores'] = ensemble_scores
            results['ensemble_risk_levels'] = self.classify_risk_level(ensemble_scores)
        
        self.is_fitted = True
        logger.info("Risk scoring pipeline completed")
        
        return results
    
    def get_risk_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate summary statistics for risk assessment.
        
        Args:
            results: Results from process_scores method
            
        Returns:
            Summary dictionary
        """
        summary = {
            'overall_risk': {},
            'data_type_risks': {},
            'recommendations': []
        }
        
        # Overall risk assessment
        if results['ensemble_scores'] is not None:
            ensemble_scores = results['ensemble_scores']
            summary['overall_risk'] = {
                'mean_risk': float(np.mean(ensemble_scores)),
                'max_risk': float(np.max(ensemble_scores)),
                'high_risk_percentage': float(np.mean(ensemble_scores >= 0.8) * 100),
                'risk_distribution': {
                    'very_low': int(np.sum(results['ensemble_risk_levels'] == 0)),
                    'low': int(np.sum(results['ensemble_risk_levels'] == 1)),
                    'medium': int(np.sum(results['ensemble_risk_levels'] == 2)),
                    'high': int(np.sum(results['ensemble_risk_levels'] == 3))
                }
            }
        
        # Data type specific risks
        for data_type, stats in results['processing_stats'].items():
            summary['data_type_risks'][data_type] = {
                'mean_risk': stats['mean_risk'],
                'high_risk_count': stats['high_risk_count'],
                'risk_level_distribution': {
                    'very_low': stats['very_low_risk_count'],
                    'low': stats['low_risk_count'],
                    'medium': stats['medium_risk_count'],
                    'high': stats['high_risk_count']
                }
            }
        
        # Generate recommendations
        if results['ensemble_scores'] is not None:
            mean_risk = np.mean(results['ensemble_scores'])
            if mean_risk > 0.8:
                summary['recommendations'].append("Immediate investigation required - high risk detected")
            elif mean_risk > 0.6:
                summary['recommendations'].append("Enhanced monitoring recommended - elevated risk")
            elif mean_risk > 0.3:
                summary['recommendations'].append("Standard monitoring - low to medium risk")
            else:
                summary['recommendations'].append("Normal operation - very low risk")
        
        return summary
    
    def save_scoring_artifacts(self, save_path: str):
        """Save scoring artifacts (scalers, distributions, config)."""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # Save scalers
        import joblib
        for data_type, scaler in self.scalers.items():
            joblib.dump(scaler, os.path.join(save_path, f"{data_type}_scaler.joblib"))
        
        # Save configuration
        with open(os.path.join(save_path, "scoring_config.json"), "w") as f:
            json.dump(self.config, f, indent=2)
        
        logger.info(f"Scoring artifacts saved to {save_path}")
    
    def load_scoring_artifacts(self, load_path: str):
        """Load scoring artifacts."""
        import os
        import joblib
        
        # Load scalers
        for file in os.listdir(load_path):
            if file.endswith("_scaler.joblib"):
                data_type = file.replace("_scaler.joblib", "")
                self.scalers[data_type] = joblib.load(os.path.join(load_path, file))
        
        # Load configuration
        config_file = os.path.join(load_path, "scoring_config.json")
        if os.path.exists(config_file):
            with open(config_file, "r") as f:
                self.config = json.load(f)
        
        self.is_fitted = True
        logger.info(f"Scoring artifacts loaded from {load_path}")


# Import StandardScaler and RobustScaler for normalization
from sklearn.preprocessing import StandardScaler, RobustScaler
