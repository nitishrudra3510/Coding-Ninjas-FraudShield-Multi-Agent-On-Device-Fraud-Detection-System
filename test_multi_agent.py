#!/usr/bin/env python3
"""
Simple test script for Multi-Agent System
Tests basic functionality without external dependencies
"""

import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_imports():
    """Test that all agent modules can be imported."""
    print("🧪 Testing Multi-Agent System Imports...")
    print("=" * 50)
    
    try:
        # Test individual agent imports
        print("1. Testing DataPreprocessingAgent...")
        from agents.data_preprocessing_agent import DataPreprocessingAgent
        print("   ✅ DataPreprocessingAgent imported successfully")
        
        print("2. Testing AnomalyDetectionAgent...")
        from agents.anomaly_detection_agent import AnomalyDetectionAgent
        print("   ✅ AnomalyDetectionAgent imported successfully")
        
        print("3. Testing RiskScoringAgent...")
        from agents.risk_scoring_agent import RiskScoringAgent
        print("   ✅ RiskScoringAgent imported successfully")
        
        print("4. Testing DecisionAgent...")
        from agents.decision_agent import DecisionAgent
        print("   ✅ DecisionAgent imported successfully")
        
        print("5. Testing ReportingAgent...")
        from agents.reporting_agent import ReportingAgent
        print("   ✅ ReportingAgent imported successfully")
        
        print("6. Testing MultiAgentPipeline...")
        from agents.multi_agent_pipeline import MultiAgentPipeline
        print("   ✅ MultiAgentPipeline imported successfully")
        
        print("\n🎉 All imports successful!")
        return True
        
    except ImportError as e:
        print(f"   ❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"   ❌ Unexpected error: {e}")
        return False

def test_agent_initialization():
    """Test that agents can be initialized."""
    print("\n🔧 Testing Agent Initialization...")
    print("=" * 50)
    
    try:
        from agents.data_preprocessing_agent import DataPreprocessingAgent
        from agents.anomaly_detection_agent import AnomalyDetectionAgent
        from agents.risk_scoring_agent import RiskScoringAgent
        from agents.decision_agent import DecisionAgent
        from agents.reporting_agent import ReportingAgent
        from agents.multi_agent_pipeline import MultiAgentPipeline
        
        # Test individual agent initialization
        print("1. Initializing DataPreprocessingAgent...")
        prep_agent = DataPreprocessingAgent()
        print("   ✅ DataPreprocessingAgent initialized")
        
        print("2. Initializing AnomalyDetectionAgent...")
        det_agent = AnomalyDetectionAgent()
        print("   ✅ AnomalyDetectionAgent initialized")
        
        print("3. Initializing RiskScoringAgent...")
        score_agent = RiskScoringAgent()
        print("   ✅ RiskScoringAgent initialized")
        
        print("4. Initializing DecisionAgent...")
        dec_agent = DecisionAgent()
        print("   ✅ DecisionAgent initialized")
        
        print("5. Initializing ReportingAgent...")
        rep_agent = ReportingAgent()
        print("   ✅ ReportingAgent initialized")
        
        print("6. Initializing MultiAgentPipeline...")
        pipeline = MultiAgentPipeline()
        print("   ✅ MultiAgentPipeline initialized")
        
        print("\n🎉 All agents initialized successfully!")
        return True
        
    except Exception as e:
        print(f"   ❌ Initialization error: {e}")
        return False

def test_basic_functionality():
    """Test basic functionality of agents."""
    print("\n⚙️ Testing Basic Functionality...")
    print("=" * 50)
    
    try:
        from agents.data_preprocessing_agent import DataPreprocessingAgent
        from agents.risk_scoring_agent import RiskScoringAgent
        from agents.decision_agent import DecisionAgent
        from agents.reporting_agent import ReportingAgent
        
        # Test DataPreprocessingAgent
        print("1. Testing DataPreprocessingAgent...")
        prep_agent = DataPreprocessingAgent()
        print("   ✅ DataPreprocessingAgent created")
        
        # Test RiskScoringAgent
        print("2. Testing RiskScoringAgent...")
        score_agent = RiskScoringAgent()
        print("   ✅ RiskScoringAgent created")
        
        # Test DecisionAgent
        print("3. Testing DecisionAgent...")
        dec_agent = DecisionAgent()
        print("   ✅ DecisionAgent created")
        
        # Test ReportingAgent
        print("4. Testing ReportingAgent...")
        rep_agent = ReportingAgent()
        rep_agent.initialize()
        print("   ✅ ReportingAgent created and initialized")
        
        # Test explanation generation
        print("5. Testing explanation generation...")
        explanation = rep_agent.generate_explanation(
            {'test': 'data'}, 0.75, 'Suspicious'
        )
        print(f"   ✅ Explanation generated: {explanation[:50]}...")
        
        print("\n🎉 Basic functionality tests passed!")
        return True
        
    except Exception as e:
        print(f"   ❌ Functionality error: {e}")
        return False

def main():
    """Main test function."""
    print("🤖 Multi-Agent System Test Suite")
    print("=" * 50)
    
    # Run tests
    tests = [
        ("Import Test", test_imports),
        ("Initialization Test", test_agent_initialization),
        ("Functionality Test", test_basic_functionality)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        if test_func():
            passed += 1
        else:
            print(f"❌ {test_name} failed")
    
    # Summary
    print(f"\n{'='*50}")
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Multi-Agent System is ready.")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run full demo: python3 demo_multi_agent.py")
        print("3. Start web app: ./run_multi_agent_app.sh")
    else:
        print("❌ Some tests failed. Please check the errors above.")
    
    print("\n" + "="*50)

if __name__ == "__main__":
    main()
