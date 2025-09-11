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

# Multi-agent system demo mode
MULTI_AGENT_AVAILABLE = False

# Page configuration with beautiful styling
st.set_page_config(
    page_title="🤖 FraudShield AI - Multi-Agent System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful styling
st.markdown("""
<style>
    .main-header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 3rem; border-radius: 20px; margin-bottom: 2rem; text-align: center; color: white; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2); }
    .agent-card { background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); padding: 2rem; border-radius: 20px; margin: 1rem 0; box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1); border-left: 6px solid #667eea; transition: all 0.3s ease; }
    .agent-card:hover { transform: translateY(-8px); box-shadow: 0 15px 35px rgba(0, 0, 0, 0.2); }
    .workflow-card { background: white; padding: 2rem; border-radius: 15px; margin: 1rem 0; box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1); border: 1px solid #e0e0e0; }
    .metric-card { background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); padding: 1.5rem; border-radius: 15px; margin: 1rem 0; box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1); text-align: center; }
    .success-box { background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); padding: 1.5rem; border-radius: 15px; border-left: 6px solid #00d4aa; margin: 1rem 0; box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1); }
    .warning-box { background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%); padding: 1.5rem; border-radius: 15px; border-left: 6px solid #ff6b6b; margin: 1rem 0; box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1); }
    .stButton > button { background: linear-gradient(45deg, #667eea, #764ba2); color: white; border: none; border-radius: 30px; padding: 0.8rem 3rem; font-weight: bold; font-size: 1.1rem; transition: all 0.3s ease; box-shadow: 0 8px 20px rgba(0, 0, 0, 0.2); }
    .stButton > button:hover { transform: translateY(-3px); box-shadow: 0 12px 25px rgba(0, 0, 0, 0.3); }
    .stSlider > div > div > div > div { background: linear-gradient(90deg, #667eea, #764ba2); }
    .chart-container { background: white; padding: 2rem; border-radius: 20px; box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1); margin: 1rem 0; }
    .sidebar .sidebar-content { background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%); }
</style>
""", unsafe_allow_html=True)

def initialize_pipeline():
    """Initialize the multi-agent pipeline."""
    return None  # Demo mode

def generate_sample_data():
    """Generate sample behavioral data for demonstration."""
    np.random.seed(42)
    n_samples = 100
    data_configs = {
        'keystroke': [('dwell_time', 150, 30), ('flight_time', 100, 20), ('pressure', 0.5, 0.1), ('inter_key_interval', 200, 50)],
        'gesture': [('pressure', 0.6, 0.15), ('velocity', 2.5, 0.8), ('acceleration', 0.1, 0.05), ('touch_area', 50, 10)],
        'app_usage': [('session_duration', 300, 300), ('app_switches', 5, 5), ('screen_time', 120, 30), ('background_time', 60, 20)],
        'movement': [('speed', 5, 2), ('acceleration', 0.2, 0.1), ('direction_change', 0.1, 0.05), ('distance', 1000, 300)]
    }
    
    return {name: pd.DataFrame({col: np.random.normal(mean, std, n_samples) if name != 'app_usage' and col == 'session_duration' 
                               else np.random.exponential(mean, n_samples) if name == 'app_usage' and col == 'session_duration'
                               else np.random.poisson(mean, n_samples) if name == 'app_usage' and col == 'app_switches'
                               else np.random.normal(mean, std, n_samples) 
                               for col, mean, std in configs}) 
            for name, configs in data_configs.items()}

def create_agent_card(name, role, input_type, output_type, color="#667eea"):
    """Create a beautiful agent card"""
    return f'''
    <div class="agent-card" style="border-left-color: {color};">
        <h3>🧹 {name}</h3>
        <p><strong>Role:</strong> {role}</p>
        <p><strong>Input:</strong> {input_type}</p>
        <p><strong>Output:</strong> {output_type}</p>
        <p><strong>Status:</strong> ✅ Active</p>
    </div>
    '''

def create_chart(agent_scores):
    """Create beautiful bar chart for agent performance"""
    fig = go.Figure(data=[go.Bar(
        x=list(agent_scores.keys()),
        y=list(agent_scores.values()),
        marker=dict(color=['#667eea', '#764ba2', '#f093fb', '#4facfe'], line=dict(color='white', width=2)),
        text=[f"{score:.3f}" for score in agent_scores.values()],
        textposition='auto',
    )])
    fig.update_layout(title="Agent Performance Scores", xaxis_title="AI Agent", yaxis_title="Risk Score", height=500, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(size=14), showlegend=False)
    return fig

def main():
    """Main Streamlit app."""
    # Beautiful header
    st.markdown("""
    <div class="main-header">
        <h1>🤖 FraudShield AI</h1>
        <h3>Multi-Agent On-Device Fraud Detection System</h3>
        <p>Advanced behavioral analysis using five specialized AI agents</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize pipeline
    pipeline = initialize_pipeline()
    
    # Demo mode message
    st.markdown('<div class="success-box">', unsafe_allow_html=True)
    st.markdown("🎯 **Demo Mode Active** - Explore the multi-agent system interface!")
    st.markdown('</div>', unsafe_allow_html=True)
    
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
    st.markdown("## 🎯 System Overview")
    
    # Agent cards
    col1, col2 = st.columns(2)
    agents = [
        ("DataPreprocessingAgent", "Cleans and prepares behavioral data", "Raw behavioral data", "Clean, normalized features", "#667eea"),
        ("AnomalyDetectionAgent", "Applies ML models to detect anomalies", "Processed features", "Anomaly scores and labels", "#764ba2"),
        ("RiskScoringAgent", "Converts detections to risk scores", "Anomaly scores", "Risk probabilities", "#f093fb")
    ]
    
    with col1:
        for name, role, input_type, output_type, color in agents:
            st.markdown(create_agent_card(name, role, input_type, output_type, color), unsafe_allow_html=True)
    
    with col2:
        agents2 = [
            ("DecisionAgent", "Fuses scores and makes final classification", "Risk scores from all agents", "Final fraud decision", "#4facfe"),
            ("ReportingAgent", "Generates human-readable explanations", "Final decisions and scores", "Detailed reports and insights", "#43e97b")
        ]
        for name, role, input_type, output_type, color in agents2:
            st.markdown(create_agent_card(name, role, input_type, output_type, color), unsafe_allow_html=True)
        
        st.markdown('<div class="workflow-card">', unsafe_allow_html=True)
        st.markdown("### 🔄 Workflow Process")
        workflow_steps = ["Data Collection → Raw behavioral data", "Preprocessing → Clean, normalized features", "Anomaly Detection → ML-based analysis", "Risk Scoring → Probability calculation", "Decision Fusion → Final classification", "Report Generation → Human-readable output"]
        for i, step in enumerate(workflow_steps, 1):
            st.markdown(f"{i}. **{step}**")
        st.markdown('</div>', unsafe_allow_html=True)
    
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
        
        st.markdown("## 📊 Simulation Results")
        
        # Decision Summary with beautiful cards
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("🎯 Final Decision", results['decision'])
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("📊 Risk Score", f"{results['risk_score']:.3f}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("🎯 Confidence", f"{results['confidence']:.3f}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Display decision with appropriate styling
        if results['decision'] == "Safe":
            st.markdown('<div class="success-box">', unsafe_allow_html=True)
            st.markdown("✅ **Decision: Safe** - Normal behavioral patterns detected")
            st.markdown('</div>', unsafe_allow_html=True)
        elif results['decision'] == "Suspicious":
            st.markdown('<div class="warning-box">', unsafe_allow_html=True)
            st.markdown("⚠️ **Decision: Suspicious** - Unusual patterns detected, review recommended")
            st.markdown('</div>', unsafe_allow_html=True)
        elif results['decision'] == "Fraudulent":
            st.markdown('<div class="warning-box">', unsafe_allow_html=True)
            st.markdown("🚨 **Decision: Fraudulent** - High risk patterns detected, immediate action required")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Explanation
        st.markdown("## 📝 AI Explanation")
        st.markdown('<div class="workflow-card">', unsafe_allow_html=True)
        st.markdown(results['explanation'])
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Agent performance with beautiful charts
        st.markdown("## 🤖 Agent Performance Analysis")
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.plotly_chart(create_chart(results['agent_scores']), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Agent performance cards
        st.markdown("### 🎯 Individual Agent Analysis")
        
        agent_cols = st.columns(4)
        agent_names = list(agent_scores.keys())
        agent_values = list(agent_scores.values())
        agent_colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe']
        
        for i, (name, score, color) in enumerate(zip(agent_names, agent_values, agent_colors)):
            with agent_cols[i]:
                st.markdown(f'''
                <div class="agent-card" style="border-left-color: {color};">
                    <h4 style="color: {color}; margin: 0;">{name.replace('_', ' ').title()}</h4>
                    <h2 style="color: {color}; margin: 0.5rem 0;">{score:.3f}</h2>
                    <p style="margin: 0; color: #666;">Risk Score</p>
                </div>
                ''', unsafe_allow_html=True)
    
    # Beautiful footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 3rem; background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); border-radius: 20px; margin-top: 2rem;">
        <h3 style="color: #667eea; margin-bottom: 1rem;">🛡️ FraudShield AI</h3>
        <p style="font-size: 1.1rem; margin-bottom: 0.5rem;"><strong>Multi-Agent On-Device Fraud Detection System</strong></p>
        <p style="margin: 0;">Built with Python • Streamlit • Advanced AI Agents • Beautiful Interface</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()