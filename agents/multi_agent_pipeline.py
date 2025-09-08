"""
Multi-Agent Pipeline - Orchestrates all agents for fraud detection
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import logging
import json
from datetime import datetime
import time

from .data_preprocessing_agent import DataPreprocessingAgent
from .anomaly_detection_agent import AnomalyDetectionAgent
from .risk_scoring_agent import RiskScoringAgent
from .decision_agent import DecisionAgent
from .reporting_agent import ReportingAgent

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultiAgentPipeline:
    """
    Main pipeline that orchestrates all agents for fraud detection.
    
    This class coordinates the workflow between all five agents:
    1. DataPreprocessingAgent - Cleans and prepares data
    2. AnomalyDetectionAgent - Detects anomalies using ML models
    3. RiskScoringAgent - Converts detections to risk scores
    4. DecisionAgent - Makes final fraud decisions
    5. ReportingAgent - Generates human-readable reports
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the Multi-Agent Pipeline.
        
        Args:
            config: Configuration dictionary for all agents
        """
        self.config = config or self._default_config()
        self.agents = {}
        self.pipeline_history = []
        self.is_initialized = False
        
        # Initialize all agents
        self._initialize_agents()
    
    def _default_config(self) -> Dict:
        """Return default configuration for all agents."""
        return {
            'data_preprocessing': {
                'missing_value_strategy': 'median',
                'outlier_method': 'iqr',
                'normalize_features': True
            },
            'anomaly_detection': {
                'keystroke_model': {'type': 'one_class_svm', 'nu': 0.1},
                'gesture_model': {'type': 'isolation_forest', 'contamination': 0.1},
                'app_usage_model': {'type': 'autoencoder', 'encoding_dim': 32},
                'movement_model': {'type': 'cnn', 'filters': [32, 64]}
            },
            'risk_scoring': {
                'normalization_method': 'minmax',
                'risk_thresholds': {'low': 0.3, 'medium': 0.6, 'high': 0.8}
            },
            'decision': {
                'fusion_method': 'weighted_average',
                'agent_weights': {'keystroke': 0.25, 'gesture': 0.25, 'app_usage': 0.25, 'movement': 0.25}
            },
            'reporting': {
                'llm_provider': 'openai',
                'llm_model': 'gpt-3.5-turbo',
                'explanation_style': 'technical'
            }
        }
    
    def _initialize_agents(self):
        """Initialize all agents with their configurations."""
        logger.info("Initializing multi-agent system...")
        
        # Initialize each agent
        self.agents['preprocessing'] = DataPreprocessingAgent(
            self.config.get('data_preprocessing', {})
        )
        
        self.agents['detection'] = AnomalyDetectionAgent(
            self.config.get('anomaly_detection', {})
        )
        
        self.agents['scoring'] = RiskScoringAgent(
            self.config.get('risk_scoring', {})
        )
        
        self.agents['decision'] = DecisionAgent(
            self.config.get('decision', {})
        )
        
        self.agents['reporting'] = ReportingAgent(
            self.config.get('reporting', {})
        )
        
        # Initialize reporting agent
        self.agents['reporting'].initialize()
        
        self.is_initialized = True
        logger.info("Multi-agent system initialized successfully")
    
    def process_transaction(self, transaction_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """
        Process a single transaction through the entire pipeline.
        
        Args:
            transaction_data: Dictionary mapping data_type to DataFrame
            
        Returns:
            Complete processing results
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        logger.info("Starting transaction processing pipeline")
        start_time = time.time()
        
        pipeline_results = {
            'transaction_id': f"txn_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
            'timestamp': datetime.now().isoformat(),
            'processing_steps': {},
            'final_decision': None,
            'explanation': None,
            'processing_time': 0
        }
        
        try:
            # Step 1: Data Preprocessing
            logger.info("Step 1: Data Preprocessing")
            preprocessing_results = self._run_preprocessing_step(transaction_data)
            pipeline_results['processing_steps']['preprocessing'] = preprocessing_results
            
            # Step 2: Anomaly Detection
            logger.info("Step 2: Anomaly Detection")
            detection_results = self._run_detection_step(preprocessing_results)
            pipeline_results['processing_steps']['detection'] = detection_results
            
            # Step 3: Risk Scoring
            logger.info("Step 3: Risk Scoring")
            scoring_results = self._run_scoring_step(detection_results)
            pipeline_results['processing_steps']['scoring'] = scoring_results
            
            # Step 4: Decision Making
            logger.info("Step 4: Decision Making")
            decision_results = self._run_decision_step(scoring_results)
            pipeline_results['processing_steps']['decision'] = decision_results
            
            # Step 5: Reporting
            logger.info("Step 5: Reporting")
            reporting_results = self._run_reporting_step(decision_results, transaction_data)
            pipeline_results['processing_steps']['reporting'] = reporting_results
            
            # Final results
            pipeline_results['final_decision'] = decision_results.get('decision_labels', ['Unknown'])[0]
            pipeline_results['explanation'] = reporting_results.get('explanation', 'No explanation available')
            
        except Exception as e:
            logger.error(f"Pipeline processing failed: {e}")
            pipeline_results['error'] = str(e)
            pipeline_results['final_decision'] = 'Error'
            pipeline_results['explanation'] = f'Processing failed: {e}'
        
        finally:
            pipeline_results['processing_time'] = time.time() - start_time
            self.pipeline_history.append(pipeline_results)
            logger.info(f"Transaction processing completed in {pipeline_results['processing_time']:.3f}s")
        
        return pipeline_results
    
    def _run_preprocessing_step(self, transaction_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Run data preprocessing step."""
        preprocessing_agent = self.agents['preprocessing']
        processed_data = {}
        processing_stats = {}
        
        for data_type, data in transaction_data.items():
            if data.empty:
                logger.warning(f"No data available for {data_type}")
                continue
            
            # Process data
            processed_df, stats = preprocessing_agent.process_data(data, data_type, fit=False)
            processed_data[data_type] = processed_df
            processing_stats[data_type] = stats
        
        return {
            'processed_data': processed_data,
            'processing_stats': processing_stats,
            'data_types': list(processed_data.keys())
        }
    
    def _run_detection_step(self, preprocessing_results: Dict[str, Any]) -> Dict[str, Any]:
        """Run anomaly detection step."""
        detection_agent = self.agents['detection']
        processed_data = preprocessing_results['processed_data']
        data_types = preprocessing_results['data_types']
        
        anomaly_scores = {}
        anomaly_labels = {}
        detection_explanations = {}
        
        for data_type in data_types:
            if data_type not in processed_data:
                continue
            
            data = processed_data[data_type].values
            
            try:
                # Detect anomalies
                scores, labels = detection_agent.detect_anomalies(data, data_type)
                anomaly_scores[data_type] = scores
                anomaly_labels[data_type] = labels
                
                # Generate explanations for anomalies
                anomaly_indices = np.where(labels == 1)[0].tolist()
                if anomaly_indices:
                    explanations = detection_agent.get_anomaly_explanations(data, data_type, anomaly_indices)
                    detection_explanations[data_type] = explanations
                
            except Exception as e:
                logger.error(f"Anomaly detection failed for {data_type}: {e}")
                anomaly_scores[data_type] = np.zeros(len(data))
                anomaly_labels[data_type] = np.zeros(len(data))
        
        return {
            'anomaly_scores': anomaly_scores,
            'anomaly_labels': anomaly_labels,
            'detection_explanations': detection_explanations,
            'data_types': data_types
        }
    
    def _run_scoring_step(self, detection_results: Dict[str, Any]) -> Dict[str, Any]:
        """Run risk scoring step."""
        scoring_agent = self.agents['scoring']
        anomaly_scores = detection_results['anomaly_scores']
        data_types = detection_results['data_types']
        
        # Process scores
        scoring_results = scoring_agent.process_scores(anomaly_scores, data_types, fit=False)
        
        return scoring_results
    
    def _run_decision_step(self, scoring_results: Dict[str, Any]) -> Dict[str, Any]:
        """Run decision making step."""
        decision_agent = self.agents['decision']
        risk_probabilities = scoring_results['risk_probabilities']
        data_types = list(risk_probabilities.keys())
        
        # Process decisions
        decision_results = decision_agent.process_decisions(risk_probabilities, data_types)
        
        return decision_results
    
    def _run_reporting_step(self, decision_results: Dict[str, Any], 
                          transaction_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Run reporting step."""
        reporting_agent = self.agents['reporting']
        
        # Generate explanation for the decision with robust handling
        try:
            fused_scores_value = decision_results.get('fused_scores')
            decision_labels_value = decision_results.get('decision_labels')

            has_fused = fused_scores_value is not None
            has_labels = decision_labels_value is not None

            if has_fused and has_labels:
                # Handle numpy arrays safely
                try:
                    fused_len = len(fused_scores_value)
                except TypeError:
                    fused_len = 1
                fused_score = float(fused_scores_value[0]) if fused_len > 0 else 0.5

                try:
                    label_len = len(decision_labels_value)
                except TypeError:
                    label_len = 1
                decision_label = decision_labels_value[0] if label_len > 0 else 'Unknown'

                # Create transaction summary for explanation
                transaction_summary = self._create_transaction_summary(transaction_data)

                explanation = reporting_agent.generate_explanation(
                    transaction_summary, fused_score, decision_label
                )
            else:
                explanation = "Unable to generate explanation - insufficient data"

            # Generate audit report
            processing_stats = decision_results.get('decision_summary', {})
            audit_report = reporting_agent.generate_audit_report(decision_results, processing_stats)
        except Exception as e:
            logger.error(f"Reporting step failed: {e}")
            explanation = f"Reporting failed: {e}"
            audit_report = {'error': str(e)}
        
        return {
            'explanation': explanation,
            'audit_report': audit_report,
            'decision_summary': decision_results.get('decision_summary', {})
        }
    
    def _create_transaction_summary(self, transaction_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Create a summary of transaction data for reporting."""
        summary = {}
        
        for data_type, data in transaction_data.items():
            if data.empty:
                continue
            
            # Calculate basic statistics
            summary[data_type] = {
                'record_count': len(data),
                'feature_count': len(data.columns),
                'mean_values': data.mean().to_dict() if not data.empty else {},
                'has_anomalies': False  # Will be updated by detection step
            }
        
        return summary
    
    def batch_process(self, batch_data: List[Dict[str, pd.DataFrame]]) -> List[Dict[str, Any]]:
        """
        Process multiple transactions in batch.
        
        Args:
            batch_data: List of transaction data dictionaries
            
        Returns:
            List of processing results
        """
        logger.info(f"Starting batch processing of {len(batch_data)} transactions")
        
        results = []
        for i, transaction_data in enumerate(batch_data):
            logger.info(f"Processing transaction {i+1}/{len(batch_data)}")
            result = self.process_transaction(transaction_data)
            results.append(result)
        
        logger.info("Batch processing completed")
        return results
    
    def train_models(self, training_data: Dict[str, pd.DataFrame], 
                    labels: Optional[Dict[str, np.ndarray]] = None):
        """
        Train all ML models using provided training data.
        
        Args:
            training_data: Dictionary mapping data_type to training DataFrame
            labels: Optional labels for supervised learning
        """
        logger.info("Starting model training")
        
        # Preprocess training data
        preprocessing_agent = self.agents['preprocessing']
        processed_training_data = {}
        
        for data_type, data in training_data.items():
            processed_df, _ = preprocessing_agent.process_data(data, data_type, fit=True)
            processed_training_data[data_type] = processed_df
        
        # Train detection models
        detection_agent = self.agents['detection']
        
        for data_type, data in processed_training_data.items():
            logger.info(f"Training {data_type} model")
            
            data_array = data.values
            data_labels = labels.get(data_type) if labels else None
            
            if data_type == 'keystroke':
                detection_agent.train_keystroke_model(data_array, data_labels)
            elif data_type == 'gesture':
                detection_agent.train_gesture_model(data_array, data_labels)
            elif data_type == 'app_usage':
                detection_agent.train_app_usage_model(data_array, data_labels)
            elif data_type == 'movement':
                detection_agent.train_movement_model(data_array, data_labels)
        
        logger.info("Model training completed")
    
    def save_pipeline(self, save_path: str):
        """Save the entire pipeline configuration and models."""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save agent configurations and models
        for agent_name, agent in self.agents.items():
            agent_save_path = save_path / agent_name
            agent_save_path.mkdir(parents=True, exist_ok=True)
            
            if hasattr(agent, 'save_preprocessing_artifacts'):
                agent.save_preprocessing_artifacts(agent_save_path)
            elif hasattr(agent, 'save_models'):
                agent.save_models(agent_save_path)
            elif hasattr(agent, 'save_scoring_artifacts'):
                agent.save_scoring_artifacts(str(agent_save_path))
            elif hasattr(agent, 'save_decision_config'):
                agent.save_decision_config(str(agent_save_path))
        
        # Save pipeline configuration
        with open(save_path / "pipeline_config.json", "w") as f:
            json.dump(self.config, f, indent=2)
        
        # Save pipeline history
        with open(save_path / "pipeline_history.json", "w") as f:
            json.dump(self.pipeline_history, f, indent=2, default=str)
        
        logger.info(f"Pipeline saved to {save_path}")
    
    def load_pipeline(self, load_path: str):
        """Load pipeline configuration and models."""
        load_path = Path(load_path)
        
        # Load pipeline configuration
        config_file = load_path / "pipeline_config.json"
        if config_file.exists():
            with open(config_file, "r") as f:
                self.config = json.load(f)
        
        # Reinitialize agents with loaded config
        self._initialize_agents()
        
        # Load agent-specific data
        for agent_name, agent in self.agents.items():
            agent_load_path = load_path / agent_name
            if agent_load_path.exists():
                if hasattr(agent, 'load_preprocessing_artifacts'):
                    agent.load_preprocessing_artifacts(agent_load_path)
                elif hasattr(agent, 'load_models'):
                    agent.load_models(agent_load_path)
                elif hasattr(agent, 'load_scoring_artifacts'):
                    agent.load_scoring_artifacts(str(agent_load_path))
                elif hasattr(agent, 'load_decision_config'):
                    agent.load_decision_config(str(agent_load_path))
        
        # Load pipeline history
        history_file = load_path / "pipeline_history.json"
        if history_file.exists():
            with open(history_file, "r") as f:
                self.pipeline_history = json.load(f)
        
        logger.info(f"Pipeline loaded from {load_path}")
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current status of the pipeline."""
        status = {
            'is_initialized': self.is_initialized,
            'agents_status': {},
            'total_transactions_processed': len(self.pipeline_history),
            'last_processing_time': self.pipeline_history[-1]['processing_time'] if self.pipeline_history else 0
        }
        
        # Check agent status
        for agent_name, agent in self.agents.items():
            if hasattr(agent, 'is_fitted'):
                status['agents_status'][agent_name] = agent.is_fitted
            elif hasattr(agent, 'is_trained'):
                status['agents_status'][agent_name] = agent.is_trained
            elif hasattr(agent, 'is_configured'):
                status['agents_status'][agent_name] = agent.is_configured
            else:
                status['agents_status'][agent_name] = True
        
        return status
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get performance metrics from pipeline history."""
        if not self.pipeline_history:
            return {'error': 'No processing history available'}
        
        processing_times = [record['processing_time'] for record in self.pipeline_history]
        decisions = [record.get('final_decision', 'Unknown') for record in self.pipeline_history]
        
        metrics = {
            'total_transactions': len(self.pipeline_history),
            'average_processing_time': np.mean(processing_times),
            'min_processing_time': np.min(processing_times),
            'max_processing_time': np.max(processing_times),
            'decision_distribution': {
                decision: decisions.count(decision) for decision in set(decisions)
            },
            'success_rate': sum(1 for record in self.pipeline_history if 'error' not in record) / len(self.pipeline_history)
        }
        
        return metrics
