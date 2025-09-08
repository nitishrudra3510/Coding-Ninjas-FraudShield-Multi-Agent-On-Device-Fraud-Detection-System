"""
DecisionAgent - Fuses multi-agent scores and makes final fraud classification
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import logging
from sklearn.metrics import precision_score, recall_score, f1_score
import json
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DecisionAgent:
    """
    Agent responsible for fusing multi-agent scores and making final fraud decisions.
    
    This agent combines risk scores from different behavioral biometrics and
    applies decision logic to classify transactions as Safe, Suspicious, or Fraudulent.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the DecisionAgent.
        
        Args:
            config: Configuration dictionary with decision parameters
        """
        # Merge provided config with defaults to ensure required keys exist
        default_cfg = self._default_config()
        self.config = {**default_cfg, **(config or {})}
        self.decision_history = []
        self.performance_metrics = {}
        self.is_configured = False
        
    def _default_config(self) -> Dict:
        """Return default configuration parameters."""
        return {
            'fusion_method': 'weighted_average',  # 'weighted_average', 'voting', 'stacking'
            'agent_weights': {
                'keystroke': 0.25,
                'gesture': 0.25,
                'app_usage': 0.25,
                'movement': 0.25
            },
            'decision_thresholds': {
                'safe': 0.3,
                'suspicious': 0.7,
                'fraudulent': 0.9
            },
            'confidence_thresholds': {
                'high': 0.8,
                'medium': 0.6,
                'low': 0.4
            },
            'ensemble_parameters': {
                'min_agents_required': 2,
                'consensus_threshold': 0.6,
                'veto_power': False
            },
            'adaptive_weights': {
                'enabled': True,
                'learning_rate': 0.01,
                'performance_window': 100
            }
        }
    
    def fuse_scores(self, risk_scores: Dict[str, np.ndarray], 
                   data_types: List[str]) -> np.ndarray:
        """
        Fuse risk scores from multiple agents using specified method.
        
        Args:
            risk_scores: Dictionary mapping data_type to risk scores
            data_types: List of available data types
            
        Returns:
            Fused risk scores
        """
        method = self.config['fusion_method']
        
        if method == 'weighted_average':
            return self._weighted_average_fusion(risk_scores, data_types)
        elif method == 'voting':
            return self._voting_fusion(risk_scores, data_types)
        elif method == 'stacking':
            return self._stacking_fusion(risk_scores, data_types)
        else:
            raise ValueError(f"Unknown fusion method: {method}")
    
    def _weighted_average_fusion(self, risk_scores: Dict[str, np.ndarray], 
                               data_types: List[str]) -> np.ndarray:
        """Fuse scores using weighted average."""
        weights = []
        scores = []
        
        for data_type in data_types:
            if data_type in risk_scores and data_type in self.config['agent_weights']:
                weight = self.config['agent_weights'][data_type]
                weights.append(weight)
                scores.append(risk_scores[data_type])
        
        if not scores:
            raise ValueError("No valid scores found for fusion")
        
        weights = np.array(weights)
        weights = weights / np.sum(weights)  # Normalize weights
        
        # Calculate weighted average
        fused_scores = np.zeros_like(scores[0])
        for i, score_array in enumerate(scores):
            fused_scores += weights[i] * score_array
        
        return fused_scores
    
    def _voting_fusion(self, risk_scores: Dict[str, np.ndarray], 
                      data_types: List[str]) -> np.ndarray:
        """Fuse scores using majority voting."""
        votes = []
        
        for data_type in data_types:
            if data_type in risk_scores:
                # Convert risk scores to votes (0 or 1)
                threshold = self.config['decision_thresholds']['suspicious']
                votes.append((risk_scores[data_type] >= threshold).astype(int))
        
        if not votes:
            raise ValueError("No valid scores found for voting")
        
        # Calculate majority vote
        votes_array = np.array(votes)
        fused_scores = np.mean(votes_array, axis=0)
        
        return fused_scores
    
    def _stacking_fusion(self, risk_scores: Dict[str, np.ndarray], 
                        data_types: List[str]) -> np.ndarray:
        """Fuse scores using stacking ensemble (simplified version)."""
        # For simplicity, use weighted average with learned weights
        # In a full implementation, this would use a meta-learner
        return self._weighted_average_fusion(risk_scores, data_types)
    
    def make_decisions(self, fused_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Make final fraud decisions based on fused scores.
        
        Args:
            fused_scores: Fused risk scores
            
        Returns:
            Tuple of (decisions, confidence_scores, decision_labels)
        """
        thresholds = self.config['decision_thresholds']
        
        # Classify decisions
        decisions = np.zeros_like(fused_scores, dtype=int)
        decisions[fused_scores >= thresholds['fraudulent']] = 3  # Fraudulent
        decisions[(fused_scores >= thresholds['suspicious']) & 
                 (fused_scores < thresholds['fraudulent'])] = 2  # Suspicious
        decisions[(fused_scores >= thresholds['safe']) & 
                 (fused_scores < thresholds['suspicious'])] = 1  # Safe
        decisions[fused_scores < thresholds['safe']] = 0  # Very Safe
        
        # Calculate confidence scores
        confidence_scores = self._calculate_confidence(fused_scores, decisions)
        
        # Generate decision labels
        decision_labels = self._generate_decision_labels(decisions)
        
        return decisions, confidence_scores, decision_labels
    
    def _calculate_confidence(self, fused_scores: np.ndarray, 
                            decisions: np.ndarray) -> np.ndarray:
        """Calculate confidence scores for decisions."""
        # Confidence based on distance from decision boundaries
        thresholds = self.config['decision_thresholds']
        
        confidence = np.zeros_like(fused_scores)
        
        for i, (score, decision) in enumerate(zip(fused_scores, decisions)):
            if decision == 0:  # Very Safe
                confidence[i] = 1 - score / thresholds['safe']
            elif decision == 1:  # Safe
                confidence[i] = 1 - abs(score - thresholds['safe']) / (thresholds['suspicious'] - thresholds['safe'])
            elif decision == 2:  # Suspicious
                confidence[i] = 1 - abs(score - thresholds['suspicious']) / (thresholds['fraudulent'] - thresholds['suspicious'])
            else:  # Fraudulent
                confidence[i] = (score - thresholds['fraudulent']) / (1 - thresholds['fraudulent'])
        
        return np.clip(confidence, 0, 1)
    
    def _generate_decision_labels(self, decisions: np.ndarray) -> List[str]:
        """Generate human-readable decision labels."""
        label_map = {
            0: "Very Safe",
            1: "Safe", 
            2: "Suspicious",
            3: "Fraudulent"
        }
        
        return [label_map[decision] for decision in decisions]
    
    def apply_consensus_logic(self, individual_decisions: Dict[str, np.ndarray], 
                            data_types: List[str]) -> np.ndarray:
        """
        Apply consensus logic for multi-agent decision making.
        
        Args:
            individual_decisions: Dictionary mapping data_type to individual decisions
            data_types: List of available data types
            
        Returns:
            Consensus decisions
        """
        consensus_threshold = self.config['ensemble_parameters']['consensus_threshold']
        min_agents = self.config['ensemble_parameters']['min_agents_required']
        
        if len(data_types) < min_agents:
            logger.warning(f"Insufficient agents for consensus: {len(data_types)} < {min_agents}")
            return np.zeros(len(list(individual_decisions.values())[0]))
        
        # Calculate consensus for each sample
        consensus_decisions = []
        for i in range(len(list(individual_decisions.values())[0])):
            agent_votes = []
            for data_type in data_types:
                if data_type in individual_decisions:
                    agent_votes.append(individual_decisions[data_type][i])
            
            if len(agent_votes) >= min_agents:
                # Calculate consensus
                vote_counts = np.bincount(agent_votes)
                majority_vote = np.argmax(vote_counts)
                consensus_ratio = vote_counts[majority_vote] / len(agent_votes)
                
                if consensus_ratio >= consensus_threshold:
                    consensus_decisions.append(majority_vote)
                else:
                    # No consensus - mark as suspicious
                    consensus_decisions.append(2)
            else:
                consensus_decisions.append(0)  # Default to safe
        
        return np.array(consensus_decisions)
    
    def update_adaptive_weights(self, performance_feedback: Dict[str, float]):
        """
        Update agent weights based on performance feedback.
        
        Args:
            performance_feedback: Dictionary mapping data_type to performance score
        """
        if not self.config['adaptive_weights']['enabled']:
            return
        
        learning_rate = self.config['adaptive_weights']['learning_rate']
        
        for data_type, performance in performance_feedback.items():
            if data_type in self.config['agent_weights']:
                # Update weight based on performance
                weight_change = learning_rate * (performance - 0.5)  # 0.5 is neutral
                self.config['agent_weights'][data_type] += weight_change
                
                # Ensure weights stay positive and normalized
                self.config['agent_weights'][data_type] = max(0, self.config['agent_weights'][data_type])
        
        # Normalize weights
        total_weight = sum(self.config['agent_weights'].values())
        for data_type in self.config['agent_weights']:
            self.config['agent_weights'][data_type] /= total_weight
        
        logger.info(f"Updated adaptive weights: {self.config['agent_weights']}")
    
    def evaluate_performance(self, decisions: np.ndarray, 
                           true_labels: np.ndarray) -> Dict[str, float]:
        """
        Evaluate decision performance using standard metrics.
        
        Args:
            decisions: Predicted decisions
            true_labels: True labels
            
        Returns:
            Dictionary of performance metrics
        """
        # Convert to binary classification (fraud vs non-fraud)
        binary_decisions = (decisions >= 2).astype(int)  # Suspicious or Fraudulent
        binary_labels = (true_labels >= 2).astype(int)
        
        metrics = {
            'precision': precision_score(binary_labels, binary_decisions, zero_division=0),
            'recall': recall_score(binary_labels, binary_decisions, zero_division=0),
            'f1_score': f1_score(binary_labels, binary_decisions, zero_division=0),
            'accuracy': np.mean(decisions == true_labels)
        }
        
        self.performance_metrics = metrics
        return metrics
    
    def process_decisions(self, risk_scores: Dict[str, np.ndarray], 
                         data_types: List[str]) -> Dict[str, Any]:
        """
        Complete decision processing pipeline.
        
        Args:
            risk_scores: Dictionary mapping data_type to risk scores
            data_types: List of available data types
            
        Returns:
            Dictionary containing decisions and metadata
        """
        logger.info("Starting decision processing pipeline")
        
        # Fuse scores from multiple agents
        fused_scores = self.fuse_scores(risk_scores, data_types)
        
        # Make final decisions
        decisions, confidence_scores, decision_labels = self.make_decisions(fused_scores)
        
        # Store decision history
        decision_record = {
            'timestamp': pd.Timestamp.now(),
            'fused_scores': fused_scores.tolist(),
            'decisions': decisions.tolist(),
            'confidence_scores': confidence_scores.tolist(),
            'data_types_used': data_types
        }
        self.decision_history.append(decision_record)
        
        # Generate results
        results = {
            'fused_scores': fused_scores,
            'decisions': decisions,
            'confidence_scores': confidence_scores,
            'decision_labels': decision_labels,
            'decision_summary': self._generate_decision_summary(decisions, decision_labels),
            'agent_weights': self.config['agent_weights'].copy(),
            'fusion_method': self.config['fusion_method']
        }
        
        self.is_configured = True
        logger.info("Decision processing pipeline completed")
        
        return results
    
    def _generate_decision_summary(self, decisions: np.ndarray, 
                                 decision_labels: List[str]) -> Dict[str, Any]:
        """Generate summary statistics for decisions."""
        unique, counts = np.unique(decisions, return_counts=True)
        
        summary = {
            'total_samples': len(decisions),
            'decision_distribution': dict(zip(unique, counts)),
            'label_distribution': {},
            'risk_percentages': {}
        }
        
        # Count by labels
        for label in set(decision_labels):
            summary['label_distribution'][label] = decision_labels.count(label)
        
        # Calculate percentages
        for decision, count in zip(unique, counts):
            percentage = (count / len(decisions)) * 100
            summary['risk_percentages'][decision] = percentage
        
        return summary
    
    def get_decision_explanations(self, decisions: np.ndarray, 
                                confidence_scores: np.ndarray,
                                decision_labels: List[str]) -> List[str]:
        """
        Generate explanations for decisions.
        
        Args:
            decisions: Decision array
            confidence_scores: Confidence scores
            decision_labels: Decision labels
            
        Returns:
            List of explanation strings
        """
        explanations = []
        
        for i, (decision, confidence, label) in enumerate(zip(decisions, confidence_scores, decision_labels)):
            if confidence >= self.config['confidence_thresholds']['high']:
                conf_level = "high"
            elif confidence >= self.config['confidence_thresholds']['medium']:
                conf_level = "medium"
            else:
                conf_level = "low"
            
            explanation = f"Sample {i}: {label} (confidence: {conf_level}, score: {confidence:.3f})"
            explanations.append(explanation)
        
        return explanations
    
    def save_decision_config(self, save_path: str):
        """Save decision configuration and history."""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # Save configuration
        with open(os.path.join(save_path, "decision_config.json"), "w") as f:
            json.dump(self.config, f, indent=2)
        
        # Save performance metrics
        if self.performance_metrics:
            with open(os.path.join(save_path, "performance_metrics.json"), "w") as f:
                json.dump(self.performance_metrics, f, indent=2)
        
        # Save decision history (last 1000 records)
        recent_history = self.decision_history[-1000:]
        with open(os.path.join(save_path, "decision_history.json"), "w") as f:
            json.dump(recent_history, f, indent=2, default=str)
        
        logger.info(f"Decision configuration saved to {save_path}")
    
    def load_decision_config(self, load_path: str):
        """Load decision configuration and history."""
        import os
        
        # Load configuration
        config_file = os.path.join(load_path, "decision_config.json")
        if os.path.exists(config_file):
            with open(config_file, "r") as f:
                self.config = json.load(f)
        
        # Load performance metrics
        perf_file = os.path.join(load_path, "performance_metrics.json")
        if os.path.exists(perf_file):
            with open(perf_file, "r") as f:
                self.performance_metrics = json.load(f)
        
        # Load decision history
        history_file = os.path.join(load_path, "decision_history.json")
        if os.path.exists(history_file):
            with open(history_file, "r") as f:
                self.decision_history = json.load(f)
        
        self.is_configured = True
        logger.info(f"Decision configuration loaded from {load_path}")
