#!/usr/bin/env python3
"""
Multi-Agent Fraud Detection System Demo

This script demonstrates how to use the multi-agent system for fraud detection.
It shows the complete workflow from data preprocessing to final decision making.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add the project root to the path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from agents.multi_agent_pipeline import MultiAgentPipeline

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

def main():
    """Main demo function."""
    print("🤖 Multi-Agent Fraud Detection System Demo")
    print("=" * 50)
    
    # Initialize the multi-agent pipeline
    print("\n1. Initializing Multi-Agent Pipeline...")
    pipeline = MultiAgentPipeline()
    print("✅ Pipeline initialized successfully")
    
    # Generate sample transaction data
    print("\n2. Generating Sample Transaction Data...")
    transaction_data = generate_sample_transaction()
    
    print("   📊 Data generated for:")
    for data_type, data in transaction_data.items():
        print(f"      • {data_type}: {len(data)} records, {len(data.columns)} features")
    
    # Process the transaction through the pipeline
    print("\n3. Processing Transaction Through Multi-Agent Pipeline...")
    print("   🔄 Running through all 5 agents...")
    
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
    print("   🚀 To run the full interactive demo:")
    print("      ./run_multi_agent_app.sh")
    print("   ")
    print("   📚 To train models with real data:")
    print("      python 4_Models/one_class_svm.py")
    print("      python 4_Models/isolation_forest_model.py")
    print("      python 4_Models/autoencoder_model.py")
    print("      python 4_Models/movement_cnn.py")
    print("   ")
    print("   🔧 To customize agent configurations:")
    print("      Edit agents/*_agent.py files")
    
    print("\n" + "=" * 50)
    print("🎉 Demo completed successfully!")
    print("Multi-Agent AI System for On-Device Fraud Detection")
    print("Built with Python • Multi-Agent AI • LLM Integration")

if __name__ == "__main__":
    main()
