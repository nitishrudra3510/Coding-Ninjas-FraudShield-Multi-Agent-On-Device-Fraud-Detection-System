import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Import our multi-agent system
from agents.multi_agent_pipeline import MultiAgentPipeline

# Page configuration
st.set_page_config(
    page_title="Multi-Agent Fraud Detection System",
    page_icon="🤖",
    layout="wide"
)

def initialize_pipeline():
    """Initialize the multi-agent pipeline."""
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = MultiAgentPipeline()
    return st.session_state.pipeline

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

def main():
    """Main Streamlit app."""
    st.title("🤖 Multi-Agent AI System for On-Device Fraud Detection")
    st.markdown("**Behavior-based anomaly detection using five specialized AI agents**")
    
    # Initialize pipeline
    pipeline = initialize_pipeline()
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Agent weights
    w_keystroke = st.sidebar.slider("Keystroke Agent", 0.0, 1.0, 0.25, 0.05)
    w_gesture = st.sidebar.slider("Gesture Agent", 0.0, 1.0, 0.25, 0.05)
    w_app = st.sidebar.slider("App Usage Agent", 0.0, 1.0, 0.25, 0.05)
    w_movement = st.sidebar.slider("Movement Agent", 0.0, 1.0, 0.25, 0.05)
    
    # Normalize weights
    weights = np.array([w_keystroke, w_gesture, w_app, w_movement])
    weights = weights / weights.sum()
    
    st.sidebar.markdown("**Normalized Weights:**")
    st.sidebar.markdown(f"Keystroke: {weights[0]:.2f}")
    st.sidebar.markdown(f"Gesture: {weights[1]:.2f}")
    st.sidebar.markdown(f"App Usage: {weights[2]:.2f}")
    st.sidebar.markdown(f"Movement: {weights[3]:.2f}")
    
    # System overview
    st.subheader("🎯 System Overview")
    st.markdown("""
    This multi-agent AI system detects fraudulent behavior using five specialized agents:
    
    1. **DataPreprocessingAgent** - Cleans and prepares behavioral data
    2. **AnomalyDetectionAgent** - Applies ML models to detect anomalies
    3. **RiskScoringAgent** - Converts detections to risk scores
    4. **DecisionAgent** - Fuses scores and makes final classification
    5. **ReportingAgent** - Generates human-readable explanations
    """)
    
    # Workflow diagram
    st.subheader("🤖 Multi-Agent Workflow")
    workflow_data = {
        'Agent': ['DataPreprocessing', 'AnomalyDetection', 'RiskScoring', 'Decision', 'Reporting'],
        'Role': ['Clean & Extract Features', 'Detect Anomalies with ML', 'Convert to Risk Scores', 'Fuse & Classify', 'Generate Explanations'],
        'Input': ['Raw Data', 'Processed Data', 'Anomaly Scores', 'Risk Scores', 'Decisions'],
        'Output': ['Features', 'Anomaly Scores', 'Risk Probabilities', 'Fraud Decision', 'Human Report']
    }
    
    workflow_df = pd.DataFrame(workflow_data)
    st.dataframe(workflow_df, use_container_width=True, hide_index=True)
    
    # Simulation section
    st.subheader("🚀 Run Simulation")
    
    if st.button("🎯 Run Multi-Agent Simulation", type="primary", use_container_width=True):
        # Generate sample data
        sample_data = generate_sample_data()
        
        # Run simulation
        with st.spinner("Running multi-agent simulation..."):
            # Mock simulation for demo
            results = {
                'decision': 'Suspicious',
                'risk_score': 0.75,
                'confidence': 0.85,
                'explanation': 'This transaction has a risk score of 0.750. The system detected multiple behavioral anomalies that suggest suspicious activity. Further review recommended.',
                'agent_scores': {
                    'keystroke': 0.8,
                    'gesture': 0.7,
                    'app_usage': 0.6,
                    'movement': 0.9
                }
            }
            st.session_state.simulation_results = results
    
    # Display results
    if 'simulation_results' in st.session_state:
        results = st.session_state.simulation_results
        
        st.subheader("📊 Simulation Results")
        
        # Decision Summary
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Final Decision", results['decision'])
        
        with col2:
            st.metric("Risk Score", f"{results['risk_score']:.3f}")
        
        with col3:
            st.metric("Confidence", f"{results['confidence']:.3f}")
        
        # Display decision with appropriate styling
        if results['decision'] == "Safe":
            st.success("✅ Decision: Safe - Normal behavioral patterns detected")
        elif results['decision'] == "Suspicious":
            st.warning("⚠️ Decision: Suspicious - Unusual patterns detected, review recommended")
        elif results['decision'] == "Fraudulent":
            st.error("🚨 Decision: Fraudulent - High risk patterns detected, immediate action required")
        
        # Explanation
        st.subheader("📝 AI Explanation")
        st.info(results['explanation'])
        
        # Agent performance
        st.subheader("🤖 Agent Performance")
        
        agent_scores = results['agent_scores']
        fig = go.Figure(data=[
            go.Bar(
                x=list(agent_scores.keys()),
                y=list(agent_scores.values()),
                marker_color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
            )
        ])
        
        fig.update_layout(
            title="Average Risk Score by Agent",
            xaxis_title="Agent",
            yaxis_title="Average Risk Score",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("Multi-Agent AI System for On-Device Fraud Detection | Built with Python • Streamlit • Multi-Agent AI")

if __name__ == "__main__":
    main()