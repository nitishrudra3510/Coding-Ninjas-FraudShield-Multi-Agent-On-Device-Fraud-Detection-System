#!/usr/bin/env python3
"""
Simplified Multi-Agent Fraud Detection Demo
Runs without heavy dependencies like TensorFlow
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import time

# Add the project root to the path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def generate_sample_data():
    """Generate sample behavioral data for demonstration."""
    np.random.seed(42)
    n_samples = 100
    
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

class SimpleDataPreprocessingAgent:
    """Simplified data preprocessing agent."""
    
    def __init__(self):
        self.is_fitted = False
    
    def process_data(self, data, data_type):
        """Process data with basic normalization."""
        print(f"   🧹 Processing {data_type} data...")
        
        # Basic cleaning
        cleaned_data = data.fillna(data.median())
        
        # Simple normalization
        normalized_data = (cleaned_data - cleaned_data.mean()) / cleaned_data.std()
        
        stats = {
            'original_shape': data.shape,
            'processed_shape': normalized_data.shape,
            'data_type': data_type
        }
        
        return normalized_data, stats

class SimpleAnomalyDetectionAgent:
    """Simplified anomaly detection using statistical methods."""
    
    def __init__(self):
        self.is_trained = False
    
    def detect_anomalies(self, data, data_type):
        """Detect anomalies using Z-score method."""
        print(f"   🔍 Detecting anomalies in {data_type} data...")
        
        # Calculate Z-scores
        z_scores = np.abs((data - data.mean()) / data.std())
        
        # Simple threshold-based anomaly detection
        threshold = 2.5
        anomaly_labels = (z_scores.max(axis=1) > threshold).astype(int)
        anomaly_scores = z_scores.max(axis=1)
        
        return anomaly_scores, anomaly_labels

class SimpleRiskScoringAgent:
    """Simplified risk scoring agent."""
    
    def __init__(self):
        self.is_fitted = False
    
    def process_scores(self, anomaly_scores, data_types):
        """Convert anomaly scores to risk probabilities."""
        print("   📊 Converting to risk scores...")
        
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

class SimpleDecisionAgent:
    """Simplified decision agent."""
    
    def __init__(self):
        self.is_configured = False
    
    def process_decisions(self, risk_scores, data_types):
        """Make final fraud decisions."""
        print("   ⚖️ Making final decisions...")
        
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

class SimpleReportingAgent:
    """Simplified reporting agent."""
    
    def __init__(self):
        self.is_configured = False
    
    def generate_explanation(self, transaction_data, risk_score, decision):
        """Generate simple explanation."""
        print("   📝 Generating explanation...")
        
        if decision == "Fraudulent":
            return f"🚨 High risk detected (score: {risk_score:.3f}). Multiple behavioral anomalies suggest fraudulent activity."
        elif decision == "Suspicious":
            return f"⚠️ Suspicious activity detected (score: {risk_score:.3f}). Unusual patterns warrant review."
        elif decision == "Safe":
            return f"✅ Normal behavior detected (score: {risk_score:.3f}). Patterns appear consistent."
        else:
            return f"ℹ️ Very low risk (score: {risk_score:.3f}). No concerning patterns detected."

def main():
    """Main demo function."""
    print("🤖 Simplified Multi-Agent Fraud Detection Demo")
    print("=" * 60)
    
    # Initialize agents
    print("\n1. Initializing Agents...")
    preprocessing_agent = SimpleDataPreprocessingAgent()
    detection_agent = SimpleAnomalyDetectionAgent()
    scoring_agent = SimpleRiskScoringAgent()
    decision_agent = SimpleDecisionAgent()
    reporting_agent = SimpleReportingAgent()
    print("   ✅ All agents initialized successfully")
    
    # Generate sample data
    print("\n2. Generating Sample Data...")
    transaction_data = generate_sample_data()
    print(f"   📊 Generated data for {len(transaction_data)} behavioral types")
    
    # Process through pipeline
    print("\n3. Processing Through Multi-Agent Pipeline...")
    start_time = time.time()
    
    # Step 1: Preprocessing
    print("\n   Step 1: Data Preprocessing")
    processed_data = {}
    for data_type, data in transaction_data.items():
        processed_data[data_type], _ = preprocessing_agent.process_data(data, data_type)
    
    # Step 2: Anomaly Detection
    print("\n   Step 2: Anomaly Detection")
    anomaly_scores = {}
    anomaly_labels = {}
    for data_type, data in processed_data.items():
        scores, labels = detection_agent.detect_anomalies(data, data_type)
        anomaly_scores[data_type] = scores
        anomaly_labels[data_type] = labels
    
    # Step 3: Risk Scoring
    print("\n   Step 3: Risk Scoring")
    scoring_results = scoring_agent.process_scores(anomaly_scores, list(anomaly_scores.keys()))
    
    # Step 4: Decision Making
    print("\n   Step 4: Decision Making")
    decision_results = decision_agent.process_decisions(
        scoring_results['risk_probabilities'], 
        list(scoring_results['risk_probabilities'].keys())
    )
    
    # Step 5: Reporting
    print("\n   Step 5: Reporting")
    if len(decision_results['fused_scores']) > 0:
        avg_score = np.mean(decision_results['fused_scores'])
        most_common_decision = max(set(decision_results['decision_labels']), 
                                 key=decision_results['decision_labels'].count)
        explanation = reporting_agent.generate_explanation(
            transaction_data, avg_score, most_common_decision
        )
    else:
        explanation = "No data available for analysis"
    
    processing_time = time.time() - start_time
    
    # Display results
    print("\n4. Results Summary:")
    print("   " + "=" * 40)
    
    if decision_results['decision_summary']['total_samples'] > 0:
        summary = decision_results['decision_summary']
        print(f"   📊 Total Samples: {summary['total_samples']}")
        print(f"   🚨 Fraudulent: {summary['fraudulent_count']}")
        print(f"   ⚠️ Suspicious: {summary['suspicious_count']}")
        print(f"   ✅ Safe: {summary['safe_count']}")
        print(f"   ⏱️ Processing Time: {processing_time:.3f} seconds")
        print(f"   📝 Explanation: {explanation}")
    else:
        print("   ❌ No results generated")
    
    # Display agent performance
    print("\n5. Agent Performance:")
    print("   " + "=" * 40)
    print("   🧹 DataPreprocessingAgent: ✅ Completed")
    print("   🔍 AnomalyDetectionAgent: ✅ Completed")
    print("   📊 RiskScoringAgent: ✅ Completed")
    print("   ⚖️ DecisionAgent: ✅ Completed")
    print("   📝 ReportingAgent: ✅ Completed")
    
    print("\n" + "=" * 60)
    print("🎉 Demo completed successfully!")
    print("Multi-Agent AI System for On-Device Fraud Detection")
    print("Built with Python • Multi-Agent AI • Simplified Demo")

if __name__ == "__main__":
    main()
