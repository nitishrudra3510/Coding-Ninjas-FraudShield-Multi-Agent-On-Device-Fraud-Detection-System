"""
Multi-Agent AI System for On-Device Fraud Detection

This package contains five specialized agents that work together to detect
fraudulent behavior using behavioral biometrics and machine learning.

Agents:
- DataPreprocessingAgent: Handles data cleaning and feature extraction
- AnomalyDetectionAgent: Applies ML models to detect anomalies
- RiskScoringAgent: Converts detections to risk scores
- DecisionAgent: Fuses scores and makes final classification
- ReportingAgent: Generates human-readable output and explanations
"""

from .data_preprocessing_agent import DataPreprocessingAgent
from .anomaly_detection_agent import AnomalyDetectionAgent
from .risk_scoring_agent import RiskScoringAgent
from .decision_agent import DecisionAgent
from .reporting_agent import ReportingAgent

__all__ = [
    'DataPreprocessingAgent',
    'AnomalyDetectionAgent', 
    'RiskScoringAgent',
    'DecisionAgent',
    'ReportingAgent'
]
