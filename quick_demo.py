#!/usr/bin/env python3
"""
Quick Multi-Agent Fraud Detection Demo
Optimized for fast execution without heavy dependencies
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import time
import json

# Add the project root to the path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def generate_sample_data():
    """Generate sample behavioral data for demonstration."""
    np.random.seed(42)
    n_samples = 50  # Reduced for faster execution
    
    return {
        'keystroke': pd.DataFrame({
            'dwell_time': np.random.normal(150, 30, n_samples),
            'flight_time': np.random.normal(100, 20, n_samples),
            'pressure': np.random.normal(0.5, 0.1, n_samples),
            'inter_key_interval': np.random.normal(200, 50, n_samples)
        }),
        'gesture': pd.DataFrame({
            'pressure': np.random.normal(0.6, 0.15, n_samples),
            'velocity': np.random.normal(2.5, 0.8, n_samples),
            'acceleration': np.random.normal(0.1, 0.05, n_samples),
            'touch_area': np.random.normal(50, 10, n_samples)
        }),
        'app_usage': pd.DataFrame({
            'session_duration': np.random.exponential(300, n_samples),
            'app_switches': np.random.poisson(5, n_samples),
            'screen_time': np.random.normal(120, 30, n_samples),
            'background_time': np.random.normal(60, 20, n_samples)
        }),
        'movement': pd.DataFrame({
            'speed': np.random.normal(5, 2, n_samples),
            'acceleration': np.random.normal(0.2, 0.1, n_samples),
            'direction_change': np.random.normal(0.1, 0.05, n_samples),
            'distance': np.random.normal(1000, 300, n_samples)
        })
    }

class QuickDataPreprocessingAgent:
    """Fast data preprocessing agent."""
    
    def __init__(self):
        self.is_fitted = True
    
    def process_data(self, data, data_type):
        """Process data with basic normalization."""
        # Basic cleaning and normalization
        cleaned_data = data.fillna(data.median())
        normalized_data = (cleaned_data - cleaned_data.mean()) / (cleaned_data.std() + 1e-8)
        
        stats = {
            'original_shape': data.shape,
            'processed_shape': normalized_data.shape,
            'data_type': data_type
        }
        
        return normalized_data, stats

class QuickAnomalyDetectionAgent:
    """Fast anomaly detection using statistical methods."""
    
    def __init__(self):
        self.is_trained = True
    
    def detect_anomalies(self, data, data_type):
        """Detect anomalies using Z-score method."""
        # Calculate Z-scores
        z_scores = np.abs((data - data.mean()) / (data.std() + 1e-8))
        
        # Simple threshold-based anomaly detection
        threshold = 2.0  # Lower threshold for more sensitivity
        anomaly_labels = (z_scores.max(axis=1) > threshold).astype(int)
        anomaly_scores = z_scores.max(axis=1)
        
        return anomaly_scores, anomaly_labels

class QuickRiskScoringAgent:
    """Fast risk scoring agent."""
    
    def __init__(self):
        self.is_fitted = True
    
    def process_scores(self, anomaly_scores, data_types):
        """Convert anomaly scores to risk probabilities."""
        results = {
            'risk_probabilities': {},
            'processing_stats': {}
        }
        
        for data_type, scores in anomaly_scores.items():
            # Simple sigmoid normalization
            risk_probs = 1 / (1 + np.exp(-scores))
            results['risk_probabilities'][data_type] = risk_probs
            
            results['processing_stats'][data_type] = {
                'mean_risk': np.mean(risk_probs),
                'max_risk': np.max(risk_probs),
                'high_risk_count': np.sum(risk_probs > 0.7)
            }
        
        return results

class QuickDecisionAgent:
    """Fast decision agent."""
    
    def __init__(self):
        self.is_configured = True
    
    def process_decisions(self, risk_scores, data_types):
        """Make final fraud decisions."""
        # Simple weighted average
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        scores_list = list(risk_scores.values())
        
        if len(scores_list) > 0:
            fused_scores = np.average(scores_list, axis=0, weights=weights[:len(scores_list)])
            
            # Simple threshold-based decisions
            decisions = np.zeros_like(fused_scores, dtype=int)
            decisions[fused_scores > 0.8] = 3  # Fraudulent
            decisions[(fused_scores > 0.6) & (fused_scores <= 0.8)] = 2  # Suspicious
            decisions[(fused_scores > 0.3) & (fused_scores <= 0.6)] = 1  # Safe
            decisions[fused_scores <= 0.3] = 0  # Very Safe
            
            decision_labels = ['Very Safe', 'Safe', 'Suspicious', 'Fraudulent']
            labels = [decision_labels[d] for d in decisions]
        else:
            fused_scores = np.array([])
            decisions = np.array([])
            labels = []
        
        return {
            'fused_scores': fused_scores,
            'decisions': decisions,
            'decision_labels': labels,
            'decision_summary': {
                'total_samples': len(decisions),
                'fraudulent_count': np.sum(decisions == 3),
                'suspicious_count': np.sum(decisions == 2),
                'safe_count': np.sum(decisions <= 1)
            }
        }

class QuickReportingAgent:
    """Fast reporting agent."""
    
    def __init__(self):
        self.is_configured = True
    
    def generate_explanation(self, transaction_data, risk_score, decision):
        """Generate simple explanation."""
        if decision == "Fraudulent":
            return f"🚨 High risk detected (score: {risk_score:.3f}). Multiple behavioral anomalies suggest fraudulent activity."
        elif decision == "Suspicious":
            return f"⚠️ Suspicious activity detected (score: {risk_score:.3f}). Unusual patterns warrant review."
        elif decision == "Safe":
            return f"✅ Normal behavior detected (score: {risk_score:.3f}). Patterns appear consistent."
        else:
            return f"ℹ️ Very low risk (score: {risk_score:.3f}). No concerning patterns detected."

class QuickMultiAgentPipeline:
    """Fast multi-agent pipeline."""
    
    def __init__(self):
        self.agents = {
            'preprocessing': QuickDataPreprocessingAgent(),
            'detection': QuickAnomalyDetectionAgent(),
            'scoring': QuickRiskScoringAgent(),
            'decision': QuickDecisionAgent(),
            'reporting': QuickReportingAgent()
        }
        self.is_initialized = True
    
    def process_transaction(self, transaction_data):
        """Process a transaction through the pipeline."""
        results = {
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
            processed_data = {}
            for data_type, data in transaction_data.items():
                processed_data[data_type], stats = self.agents['preprocessing'].process_data(data, data_type)
            
            results['processing_steps']['preprocessing'] = {'status': 'completed'}
            
            # Step 2: Anomaly Detection
            anomaly_scores = {}
            for data_type, data in processed_data.items():
                scores, labels = self.agents['detection'].detect_anomalies(data, data_type)
                anomaly_scores[data_type] = scores
            
            results['processing_steps']['detection'] = {'status': 'completed'}
            
            # Step 3: Risk Scoring
            scoring_results = self.agents['scoring'].process_scores(anomaly_scores, list(anomaly_scores.keys()))
            results['processing_steps']['scoring'] = {'status': 'completed'}
            
            # Step 4: Decision Making
            decision_results = self.agents['decision'].process_decisions(
                scoring_results['risk_probabilities'], 
                list(scoring_results['risk_probabilities'].keys())
            )
            results['processing_steps']['decision'] = {'status': 'completed'}
            
            # Step 5: Reporting
            if len(decision_results['fused_scores']) > 0:
                avg_score = np.mean(decision_results['fused_scores'])
                most_common_decision = max(set(decision_results['decision_labels']), 
                                         key=decision_results['decision_labels'].count)
                explanation = self.agents['reporting'].generate_explanation(
                    transaction_data, avg_score, most_common_decision
                )
                results['final_decision'] = most_common_decision
                results['explanation'] = explanation
            else:
                results['final_decision'] = 'Unknown'
                results['explanation'] = 'No data available for analysis'
            
            results['processing_steps']['reporting'] = {'status': 'completed'}
            
        except Exception as e:
            results['error'] = str(e)
            results['final_decision'] = 'Error'
            results['explanation'] = f'Processing failed: {e}'
        
        finally:
            results['processing_time'] = time.time() - start_time
        
        return results

def main():
    """Main demo function."""
    print("🤖 Quick Multi-Agent Fraud Detection Demo")
    print("=" * 60)
    
    # Initialize pipeline
    print("\n1. Initializing Multi-Agent Pipeline...")
    pipeline = QuickMultiAgentPipeline()
    print("   ✅ Pipeline initialized successfully")
    
    # Generate sample data
    print("\n2. Generating Sample Data...")
    transaction_data = generate_sample_data()
    print(f"   📊 Generated data for {len(transaction_data)} behavioral types")
    
    # Process transaction
    print("\n3. Processing Transaction...")
    results = pipeline.process_transaction(transaction_data)
    
    # Display results
    print("\n4. Results Summary:")
    print("   " + "=" * 40)
    
    if 'error' not in results:
        print(f"   🎯 Final Decision: {results['final_decision']}")
        print(f"   ⏱️ Processing Time: {results['processing_time']:.3f} seconds")
        print(f"   📝 Explanation: {results['explanation']}")
        
        # Display processing steps
        print("\n5. Processing Steps:")
        print("   " + "=" * 40)
        for step, info in results['processing_steps'].items():
            print(f"   ✅ {step.title()}: {info['status']}")
    else:
        print(f"   ❌ Error: {results['error']}")
    
    print("\n" + "=" * 60)
    print("🎉 Quick demo completed successfully!")
    print("Multi-Agent AI System for On-Device Fraud Detection")
    print("Built with Python • Multi-Agent AI • Quick Demo")

if __name__ == "__main__":
    main()
