import streamlit as st
import numpy as np
import json
import random
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set random seed for reproducibility
random.seed(42)

# Page configuration with custom styling
st.set_page_config(
    page_title="🤖 FraudShield AI", 
    page_icon="🛡️", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful styling
st.markdown("""
<style>
    .main-header { background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); padding: 2rem; border-radius: 10px; margin-bottom: 2rem; text-align: center; color: white; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); }
    .metric-card { background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); padding: 1.5rem; border-radius: 15px; margin: 1rem 0; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); border-left: 5px solid #667eea; }
    .agent-card { background: white; padding: 1.5rem; border-radius: 15px; margin: 1rem 0; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); border: 1px solid #e0e0e0; transition: transform 0.3s ease; }
    .agent-card:hover { transform: translateY(-5px); box-shadow: 0 8px 15px rgba(0, 0, 0, 0.2); }
    .success-box { background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); padding: 1rem; border-radius: 10px; border-left: 5px solid #00d4aa; margin: 1rem 0; }
    .warning-box { background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%); padding: 1rem; border-radius: 10px; border-left: 5px solid #ff6b6b; margin: 1rem 0; }
    .sidebar .sidebar-content { background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%); }
    .stButton > button { background: linear-gradient(45deg, #667eea, #764ba2); color: white; border: none; border-radius: 25px; padding: 0.5rem 2rem; font-weight: bold; transition: all 0.3s ease; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); }
    .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 6px 12px rgba(0, 0, 0, 0.2); }
    .stSlider > div > div > div > div { background: linear-gradient(90deg, #667eea, #764ba2); }
    .stSelectbox > div > div { background: white; border-radius: 10px; border: 2px solid #e0e0e0; }
    .chart-container { background: white; padding: 1.5rem; border-radius: 15px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); margin: 1rem 0; }
</style>
""", unsafe_allow_html=True)

# Beautiful header
st.markdown("""
<div class="main-header">
    <h1>🛡️ FraudShield AI</h1>
    <h3>Multi-Agent On-Device Fraud Detection System</h3>
    <p>Advanced behavioral analysis using specialized AI agents</p>
</div>
""", unsafe_allow_html=True)


def load_agents():
    """Load mock agents for demonstration"""
    agents = {}
    
    # Mock sklearn models
    class MockModel:
        def decision_function(self, X):
            return np.random.normal(0, 1, len(X))
    
    agents["typing_ocsvm"] = MockModel()
    agents["gesture_isoforest"] = MockModel()
    
    # Mock autoencoder
    class MockAutoencoder:
        def predict(self, X, verbose=0):
            return X + np.random.normal(0, 0.1, X.shape)
    
    agents["app_autoenc"] = MockAutoencoder()
    
    # Mock movement model
    class MockMovementModel:
        def predict(self, X, verbose=0):
            return np.random.uniform(0, 1, len(X))
    
    agents["movement"] = MockMovementModel()
    return agents


def load_features():
    """Load mock features for demonstration"""
    # Generate mock data
    n_samples = 200
    ks_X = np.random.normal(0, 1, (n_samples, 4))
    ks_y = np.random.randint(0, 2, n_samples)
    tg_X = np.random.normal(0, 1, (n_samples, 4))
    tg_y = np.random.randint(0, 2, n_samples)
    au_X = np.random.normal(0, 1, (n_samples, 4))
    au_y = np.random.randint(0, 2, n_samples)
    mv_X = np.random.normal(0, 1, (n_samples, 4))
    mv_y = np.random.randint(0, 2, n_samples)
    return ks_X, ks_y, tg_X, tg_y, au_X, au_y, mv_X, mv_y


def sigmoid_normalize(score: np.ndarray):
    return 1.0 / (1.0 + np.exp(-score))


def compute_scores(agents, ks_X, tg_X, au_X, mv_X, window=10):
    s_typing = sigmoid_normalize(agents["typing_ocsvm"].decision_function(ks_X))
    s_gesture = sigmoid_normalize(agents["gesture_isoforest"].decision_function(tg_X))
    recon = agents["app_autoenc"].predict(au_X, verbose=0)
    mse = np.mean((au_X - recon) ** 2, axis=1)
    s_app = 1 - (mse - mse.min()) / (np.ptp(mse) + 1e-6)
    n = (len(mv_X) // window) * window
    s_movement = agents["movement"].predict(mv_X[:n].reshape(-1, window, mv_X.shape[1]), verbose=0).ravel()
    min_len = min(len(s_typing), len(s_gesture), len(s_app), len(s_movement))
    return s_typing[:min_len], s_gesture[:min_len], s_app[:min_len], s_movement[:min_len]

def create_charts(results):
    """Create beautiful interactive charts"""
    # Line chart
    fig1 = go.Figure()
    colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe', '#43e97b']
    names = ['Keystroke', 'Gesture', 'App Usage', 'Movement', 'Fused']
    scores = [results['s_typ'], results['s_gst'], results['s_app'], results['s_mov'], results['fused']]
    
    for name, score, color in zip(names, scores, colors):
        fig1.add_trace(go.Scatter(y=score, mode='lines+markers', name=name, line=dict(color=color, width=3), marker=dict(size=6)))
    
    fig1.update_layout(title="Real-time Agent Performance", xaxis_title="Sample Index", yaxis_title="Confidence Score", height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    
    # Histogram
    fig2 = go.Figure()
    fig2.add_trace(go.Histogram(x=results['fused'], nbinsx=20, name='Score Distribution', marker_color='rgba(102, 126, 234, 0.7)', marker_line=dict(color='#667eea', width=2)))
    fig2.update_layout(title="Fused Score Distribution", xaxis_title="Score Value", yaxis_title="Frequency", height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    
    return fig1, fig2


# Create beautiful sidebar
with st.sidebar:
    st.markdown("## ⚙️ Control Panel")
    st.markdown("---")
    
    # Agent weights section
    st.markdown("### 🎯 Agent Weights")
    w_typ = st.slider("⌨️ Keystroke Agent", 0.0, 1.0, 0.25, 0.05, help="Analyzes typing patterns and timing")
    w_gst = st.slider("👆 Gesture Agent", 0.0, 1.0, 0.25, 0.05, help="Monitors touch gestures and pressure")
    w_app = st.slider("📱 App Usage Agent", 0.0, 1.0, 0.25, 0.05, help="Tracks application usage patterns")
    w_mov = st.slider("🏃 Movement Agent", 0.0, 1.0, 0.25, 0.05, help="Analyzes device movement patterns")
    
    st.markdown("---")
    
    # System settings
    st.markdown("### 🔧 System Settings")
    thr = st.slider("🚨 Decision Threshold", 0.0, 1.0, 0.6, 0.01, help="Lower = more sensitive detection")
    num = st.number_input("📊 Samples to Analyze", min_value=50, max_value=1000, value=200, step=50, help="More samples = more accurate results")
    
    st.markdown("---")
    
    # Normalize weights display
    weights = np.array([w_typ, w_gst, w_app, w_mov])
    weights = weights / (weights.sum() + 1e-9)
    
    st.markdown("### 📈 Normalized Weights")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Keystroke", f"{weights[0]:.2f}")
        st.metric("Gesture", f"{weights[1]:.2f}")
    with col2:
        st.metric("App Usage", f"{weights[2]:.2f}")
        st.metric("Movement", f"{weights[3]:.2f}")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("## 🚀 Real-Time Analysis")
    
    # Beautiful run button
    if st.button("🎯 Run Fraud Detection Analysis", type="primary", use_container_width=True):
        with st.spinner("🔄 Analyzing behavioral patterns..."):
            agents = load_agents()
            ks_X, ks_y, tg_X, tg_y, au_X, au_y, mv_X, mv_y = load_features()
        
        s_typ, s_gst, s_app, s_mov = compute_scores(
            agents, ks_X[:num], tg_X[:num], au_X[:num], mv_X[:num]
        )
        
        # Calculate fused scores
        fused = weights[0] * s_typ + weights[1] * s_gst + weights[2] * s_app + weights[3] * s_mov
        decisions = (fused >= thr).astype(int)
        
        # Store results in session state
        st.session_state.analysis_results = {
            's_typ': s_typ, 's_gst': s_gst, 's_app': s_app, 's_mov': s_mov,
            'fused': fused, 'decisions': decisions, 'weights': weights
        }

with col2:
    st.markdown("## 📊 Quick Stats")
    
    if 'analysis_results' in st.session_state:
        results = st.session_state.analysis_results
        decisions = results['decisions']
        
        normal_pct = (decisions==1).mean()*100
        suspicious_pct = (decisions==0).mean()*100
        
        # Beautiful metrics
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("✅ Normal Behavior", f"{normal_pct:.1f}%", f"{normal_pct-50:.1f}%")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("⚠️ Suspicious Activity", f"{suspicious_pct:.1f}%", f"{suspicious_pct-50:.1f}%")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Risk level indicator
        if suspicious_pct > 70:
            st.markdown('<div class="warning-box">', unsafe_allow_html=True)
            st.markdown("🚨 **HIGH RISK** - Immediate attention required!")
            st.markdown('</div>', unsafe_allow_html=True)
        elif suspicious_pct > 30:
            st.markdown('<div class="warning-box">', unsafe_allow_html=True)
            st.markdown("⚠️ **MEDIUM RISK** - Monitor closely")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="success-box">', unsafe_allow_html=True)
            st.markdown("✅ **LOW RISK** - Normal behavior patterns")
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("👆 Click 'Run Analysis' to see results")

# Display results if available
if 'analysis_results' in st.session_state:
    results = st.session_state.analysis_results
    
    st.markdown("---")
    st.markdown("## 📈 Detailed Analysis")
    
    # Create beautiful charts
    col1, col2 = st.columns(2)
    fig1, fig2 = create_charts(results)
    
    with col1:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.markdown("### 🎯 Agent Performance Scores")
        st.plotly_chart(fig1, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="chart-container">', unsafe_allow_html=True)
        st.markdown("### 📊 Score Distribution")
        fig2.add_vline(x=thr, line_dash="dash", line_color="red", annotation_text=f"Threshold: {thr:.2f}")
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Agent performance summary
    st.markdown("## 🤖 Agent Performance Summary")
    
    agent_cols = st.columns(4)
    agent_names = ['Keystroke', 'Gesture', 'App Usage', 'Movement']
    agent_scores = [results['s_typ'].mean(), results['s_gst'].mean(), 
                   results['s_app'].mean(), results['s_mov'].mean()]
    agent_colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe']
    
    for i, (name, score, color) in enumerate(zip(agent_names, agent_scores, agent_colors)):
        with agent_cols[i]:
            st.markdown(f'''
            <div class="agent-card" style="border-left-color: {color};">
                <h4 style="color: {color}; margin: 0;">{name}</h4>
                <h2 style="color: {color}; margin: 0.5rem 0;">{score:.3f}</h2>
                <p style="margin: 0; color: #666;">Average Score</p>
            </div>
            ''', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>🛡️ <strong>FraudShield AI</strong> - Multi-Agent On-Device Fraud Detection System</p>
    <p>Built with Python • Streamlit • Advanced AI Agents</p>
</div>
""", unsafe_allow_html=True)


