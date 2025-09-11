#!/bin/bash

# Multi-Agent Fraud Detection System Startup Script
# This script starts the new multi-agent Streamlit application

echo "🤖 Starting Multi-Agent Fraud Detection System..."
echo "================================================"

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate

# Install/update requirements
echo "Installing requirements..."
pip install -r requirements.txt

# Start the multi-agent Streamlit app
echo "Starting Multi-Agent Streamlit App..."
echo "Access the app at: http://localhost:8501"
echo ""
echo "Features:"
echo "• Five specialized AI agents"
echo "• Real-time fraud detection simulation"
echo "• Interactive agent workflow visualization"
echo "• LLM-powered explanations"
echo ""

streamlit run 8_Streamlit_App/app.py --server.port 8501 --server.enableCORS false --server.enableXsrfProtection false
