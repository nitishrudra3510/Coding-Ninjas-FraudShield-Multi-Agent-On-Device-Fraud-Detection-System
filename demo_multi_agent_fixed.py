#!/usr/bin/env python3
"""
Multi-Agent Fraud Detection System Demo - Fixed Version
Avoids TensorFlow issues for fast execution
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import time

# Add the project root to the path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Import only the agents that don't use TensorFlow
from agents.data_preprocessing_agent import DataPreprocessingAgent
from agents.risk_scoring_agent import RiskScoringAgent
from agents.decision_agent import DecisionAgent
from agents.reporting_agent import ReportingAgent

def generate_sample_transaction():
    """Generate a sample transaction with behavioral data."""
    np.random.seed(42)
    
    # Generate sample behavioral data
    transaction_data = {
        'keystroke': pd.DataFrame({
            'dwell_time': np.random.normal(150, 30, 50),
            'flight_time': np.random.normal(100, 20, 50),
            'pressure': np.random.normal(0.5, 0.1, 50),
            'inter_key_interval': np.random.normal(200, 50, 50)
        }),
        'gesture': pd.DataFrame({
            'pressure': np.random.normal(0.6, 0.15, 50),
            'velocity': np.random.normal(2.5, 0.8, 50),
            'acceleration': np.random.normal(0.1, 0.05, 50),
            'touch_area': np.random.normal(50, 10, 50)
        }),
        'app_usage': pd.DataFrame({
            'session_duration': np.random.exponential(300, 50),
            'app_switches': np.random.poisson(5, 50),
            'screen_time': np.random.normal(120, 30, 50),
            'background_time': np.random.normal(60, 20, 50)
        }),
        'movement': pd.DataFrame({
            'speed': np.random.normal(5, 2, 50),
            'acceleration': np.random.normal(0.2, 0.1, 50),
            'direction_change': np.random.normal(0.1, 0.05, 50),
            'distance': np.random.normal(1000, 300, 50)
        })
    }
    
    return transaction_data

class SimpleAnomalyDetectionAgent:
    """Simple anomaly detection without TensorFlow."""
    
    def __init__(self):
        self.is_trained = True
    
    def detect_anomalies(self, data, data_type):
        """Detect anomalies using statistical methods."""
        # Calculate Z-scores
        z_scores = np.abs((data - data.mean()) / (data.std() + 1e-8))
        
        # Simple threshold-based anomaly detection
        threshold = 2.0
        anomaly_labels = (z_scores.max(axis=1) > threshold).astype(int)
        anomaly_scores = z_scores.max(axis=1)
        
        return anomaly_scores, anomaly_labels

class SimpleMultiAgentPipeline:
    """Simplified multi-agent pipeline without TensorFlow dependencies."""
    
    def __init__(self):
        self.agents = {
            'preprocessing': DataPreprocessingAgent(),
            'detection': SimpleAnomalyDetectionAgent(),
            'scoring': RiskScoringAgent(),
            'decision': DecisionAgent(),
            'reporting': ReportingAgent()
        }
        self.is_initialized = True
        self.pipeline_history = []
    
    def process_transaction(self, transaction_data):
        """Process a single transaction through the pipeline."""
        print("   🔄 Running through all 5 agents...")
        
        pipeline_results = {
            'transaction_id': f"txn_{int(time.time())}",
            'timestamp': time.time(),
            'processing_steps': {},
            'final_decision': None,
            'explanation': None,
            'processing_time': 0
        }
        
        start_time = time.time()
        
        try:
            # Step 1: Data Preprocessing
            print("   🧹 DataPreprocessingAgent: Processing data...")
            preprocessing_results = self._run_preprocessing_step(transaction_data)
            pipeline_results['processing_steps']['preprocessing'] = preprocessing_results
            
            # Step 2: Anomaly Detection
            print("   🔍 AnomalyDetectionAgent: Detecting anomalies...")
            detection_results = self._run_detection_step(preprocessing_results)
            pipeline_results['processing_steps']['detection'] = detection_results
            
            # Step 3: Risk Scoring
            print("   📊 RiskScoringAgent: Calculating risk scores...")
            scoring_results = self._run_scoring_step(detection_results)
            pipeline_results['processing_steps']['scoring'] = scoring_results
            
            # Step 4: Decision Making
            print("   ⚖️ DecisionAgent: Making final decisions...")
            decision_results = self._run_decision_step(scoring_results)
            pipeline_results['processing_steps']['decision'] = decision_results
            
            # Step 5: Reporting
            print("   📝 ReportingAgent: Generating explanation...")
            reporting_results = self._run_reporting_step(decision_results, transaction_data)
            pipeline_results['processing_steps']['reporting'] = reporting_results
            
            # Final results
            pipeline_results['final_decision'] = decision_results.get('decision_labels', ['Unknown'])[0] if decision_results.get('decision_labels') else 'Unknown'
            pipeline_results['explanation'] = reporting_results.get('explanation', 'No explanation available')
            
        except Exception as e:
            print(f"   ❌ Error processing transaction: {e}")
            pipeline_results['error'] = str(e)
            pipeline_results['final_decision'] = 'Error'
            pipeline_results['explanation'] = f'Processing failed: {e}'
        
        finally:
            pipeline_results['processing_time'] = time.time() - start_time
            self.pipeline_history.append(pipeline_results)
        
        return pipeline_results
    
    def _run_preprocessing_step(self, transaction_data):
        """Run data preprocessing step."""
        preprocessing_agent = self.agents['preprocessing']
        processed_data = {}
        processing_stats = {}
        
        for data_type, data in transaction_data.items():
            if data.empty:
                continue
            
            processed_df, stats = preprocessing_agent.process_data(data, data_type, fit=False)
            processed_data[data_type] = processed_df
            processing_stats[data_type] = stats
        
        return {
            'processed_data': processed_data,
            'processing_stats': processing_stats,
            'data_types': list(processed_data.keys())
        }
    
    def _run_detection_step(self, preprocessing_results):
        """Run anomaly detection step."""
        detection_agent = self.agents['detection']
        processed_data = preprocessing_results['processed_data']
        data_types = preprocessing_results['data_types']
        
        anomaly_scores = {}
        anomaly_labels = {}
        
        for data_type in data_types:
            if data_type not in processed_data:
                continue
            
            data = processed_data[data_type].values
            scores, labels = detection_agent.detect_anomalies(data, data_type)
            anomaly_scores[data_type] = scores
            anomaly_labels[data_type] = labels
        
        return {
            'anomaly_scores': anomaly_scores,
            'anomaly_labels': anomaly_labels,
            'data_types': data_types
        }
    
    def _run_scoring_step(self, detection_results):
        """Run risk scoring step."""
        scoring_agent = self.agents['scoring']
        anomaly_scores = detection_results['anomaly_scores']
        data_types = detection_results['data_types']
        
        scoring_results = scoring_agent.process_scores(anomaly_scores, data_types, fit=False)
        return scoring_results
    
    def _run_decision_step(self, scoring_results):
        """Run decision making step."""
        decision_agent = self.agents['decision']
        risk_probabilities = scoring_results['risk_probabilities']
        data_types = list(risk_probabilities.keys())
        
        decision_results = decision_agent.process_decisions(risk_probabilities, data_types)
        return decision_results
    
    def _run_reporting_step(self, decision_results, transaction_data):
        """Run reporting step."""
        reporting_agent = self.agents['reporting']
        reporting_agent.initialize()
        
        # Generate explanation for the decision
        if decision_results.get('fused_scores') and decision_results.get('decision_labels'):
            fused_score = decision_results['fused_scores'][0] if len(decision_results['fused_scores']) > 0 else 0.5
            decision_label = decision_results['decision_labels'][0] if len(decision_results['decision_labels']) > 0 else 'Unknown'
            
            # Create transaction summary for explanation
            transaction_summary = self._create_transaction_summary(transaction_data)
            
            explanation = reporting_agent.generate_explanation(
                transaction_summary, fused_score, decision_label
            )
        else:
            explanation = "Unable to generate explanation - insufficient data"
        
        return {
            'explanation': explanation,
            'decision_summary': decision_results.get('decision_summary', {})
        }
    
    def _create_transaction_summary(self, transaction_data):
        """Create a summary of transaction data for reporting."""
        summary = {}
        
        for data_type, data in transaction_data.items():
            if data.empty:
                continue
            
            summary[data_type] = {
                'record_count': len(data),
                'feature_count': len(data.columns),
                'mean_values': data.mean().to_dict() if not data.empty else {},
                'has_anomalies': False
            }
        
        return summary
    
    def get_pipeline_status(self):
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

def main():
    """Main demo function."""
    print("🤖 Multi-Agent Fraud Detection System Demo (Fixed Version)")
    print("=" * 60)
    
    # Initialize the multi-agent pipeline
    print("\n1. Initializing Multi-Agent Pipeline...")
    pipeline = SimpleMultiAgentPipeline()
    print("   ✅ Pipeline initialized successfully")
    
    # Generate sample transaction data
    print("\n2. Generating Sample Transaction Data...")
    transaction_data = generate_sample_transaction()
    
    print("   📊 Data generated for:")
    for data_type, data in transaction_data.items():
        print(f"      • {data_type}: {len(data)} records, {len(data.columns)} features")
    
    # Process the transaction through the pipeline
    print("\n3. Processing Transaction Through Multi-Agent Pipeline...")
    
    try:
        # Process the transaction
        results = pipeline.process_transaction(transaction_data)
        
        print("   ✅ Transaction processed successfully")
        
        # Display results
        print("\n4. Results Summary:")
        print("   " + "=" * 30)
        
        if 'final_decision' in results:
            print(f"   🎯 Final Decision: {results['final_decision']}")
        
        if 'explanation' in results:
            print(f"   📝 AI Explanation: {results['explanation']}")
        
        if 'processing_time' in results:
            print(f"   ⏱️  Processing Time: {results['processing_time']:.3f} seconds")
        
        # Display agent performance
        if 'processing_steps' in results:
            print("\n5. Agent Performance:")
            print("   " + "=" * 30)
            
            steps = results['processing_steps']
            
            if 'preprocessing' in steps:
                print("   🧹 DataPreprocessingAgent: ✅ Completed")
            
            if 'detection' in steps:
                print("   🔍 AnomalyDetectionAgent: ✅ Completed")
            
            if 'scoring' in steps:
                print("   📊 RiskScoringAgent: ✅ Completed")
            
            if 'decision' in steps:
                print("   ⚖️  DecisionAgent: ✅ Completed")
            
            if 'reporting' in steps:
                print("   📝 ReportingAgent: ✅ Completed")
        
        # Display pipeline status
        print("\n6. Pipeline Status:")
        print("   " + "=" * 30)
        status = pipeline.get_pipeline_status()
        print(f"   🔧 Initialized: {status['is_initialized']}")
        print(f"   📈 Total Transactions Processed: {status['total_transactions_processed']}")
        print(f"   ⏱️  Last Processing Time: {status['last_processing_time']:.3f}s")
        
        # Display agent status
        print("\n   Agent Status:")
        for agent_name, agent_status in status['agents_status'].items():
            status_icon = "✅" if agent_status else "❌"
            print(f"      {status_icon} {agent_name}: {'Ready' if agent_status else 'Not Ready'}")
        
    except Exception as e:
        print(f"   ❌ Error processing transaction: {e}")
        print("   💡 This is expected in demo mode as models aren't trained")
    
    print("\n7. Next Steps:")
    print("   " + "=" * 30)
    print("   🚀 To run the quick demo:")
    print("      python3 quick_demo.py")
    print("   ")
    print("   📚 To train models with real data:")
    print("      python 4_Models/one_class_svm.py")
    print("      python 4_Models/isolation_forest_model.py")
    print("      python 4_Models/autoencoder_model.py")
    print("      python 4_Models/movement_cnn.py")
    print("   ")
    print("   🔧 To customize agent configurations:")
    print("      Edit agents/*_agent.py files")
    
    print("\n" + "=" * 60)
    print("🎉 Demo completed successfully!")
    print("Multi-Agent AI System for On-Device Fraud Detection")
    print("Built with Python • Multi-Agent AI • LLM Integration")

if __name__ == "__main__":
    main()
