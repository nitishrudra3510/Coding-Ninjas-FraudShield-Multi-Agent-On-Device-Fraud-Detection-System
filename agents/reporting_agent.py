"""
ReportingAgent - Generates human-readable output and explanations using LLM integration
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import logging
import json
from datetime import datetime
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ReportingAgent:
    """
    Agent responsible for generating human-readable reports and explanations.
    
    This agent converts technical ML outputs into interpretable reports and
    provides natural language explanations for fraud detection decisions.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the ReportingAgent.
        
        Args:
            config: Configuration dictionary with reporting parameters
        """
        self.config = config or self._default_config()
        self.report_history = []
        self.llm_client = None
        self.is_configured = False
        
    def _default_config(self) -> Dict:
        """Return default configuration parameters."""
        return {
            'llm_provider': 'openai',  # 'openai', 'huggingface', 'local'
            'llm_model': 'gpt-3.5-turbo',  # 'gpt-4', 'gpt-3.5-turbo', 'mistral-7b'
            'api_key': None,  # Will be set via environment variable
            'explanation_style': 'technical',  # 'technical', 'business', 'user_friendly'
            'report_formats': ['json', 'text', 'html'],
            'include_confidence': True,
            'include_recommendations': True,
            'audit_logging': True,
            'max_explanation_length': 500
        }
    
    def initialize_llm(self):
        """Initialize LLM client based on configuration."""
        provider = self.config['llm_provider']
        model = self.config['llm_model']
        
        if provider == 'openai':
            self._initialize_openai_client(model)
        elif provider == 'huggingface':
            self._initialize_huggingface_client(model)
        elif provider == 'local':
            self._initialize_local_client(model)
        else:
            logger.warning(f"Unknown LLM provider: {provider}, using placeholder")
            self.llm_client = None
    
    def _initialize_openai_client(self, model: str):
        """Initialize OpenAI client."""
        try:
            import openai
            api_key = self.config.get('api_key') or os.getenv('OPENAI_API_KEY')
            if not api_key:
                logger.warning("OpenAI API key not found, using placeholder")
                self.llm_client = None
                return
            
            openai.api_key = api_key
            self.llm_client = openai
            logger.info(f"OpenAI client initialized with model: {model}")
        except ImportError:
            logger.warning("OpenAI library not installed, using placeholder")
            self.llm_client = None
    
    def _initialize_huggingface_client(self, model: str):
        """Initialize Hugging Face client."""
        try:
            from transformers import pipeline
            self.llm_client = pipeline('text-generation', model=model)
            logger.info(f"Hugging Face client initialized with model: {model}")
        except ImportError:
            logger.warning("Transformers library not installed, using placeholder")
            self.llm_client = None
    
    def _initialize_local_client(self, model: str):
        """Initialize local LLM client."""
        # Placeholder for local model initialization
        logger.info(f"Local client placeholder for model: {model}")
        self.llm_client = None
    
    def generate_explanation(self, transaction_data: Dict[str, Any], 
                           risk_score: float, decision: str) -> str:
        """
        Generate natural language explanation for fraud detection decision.
        
        Args:
            transaction_data: Transaction or behavioral data
            risk_score: Computed risk score
            decision: Final decision (Safe, Suspicious, Fraudulent)
            
        Returns:
            Natural language explanation
        """
        if self.llm_client is None:
            return self._generate_placeholder_explanation(transaction_data, risk_score, decision)
        
        try:
            return self._generate_llm_explanation(transaction_data, risk_score, decision)
        except Exception as e:
            logger.error(f"LLM explanation generation failed: {e}")
            return self._generate_placeholder_explanation(transaction_data, risk_score, decision)
    
    def _generate_placeholder_explanation(self, transaction_data: Dict[str, Any], 
                                        risk_score: float, decision: str) -> str:
        """Generate placeholder explanation when LLM is not available."""
        base_explanation = f"This transaction has a risk score of {risk_score:.3f} and has been classified as {decision}."
        
        if decision == "Fraudulent":
            explanation = f"🚨 {base_explanation} The system detected multiple behavioral anomalies that strongly suggest fraudulent activity. Immediate investigation is recommended."
        elif decision == "Suspicious":
            explanation = f"⚠️ {base_explanation} Some unusual patterns were detected that warrant additional monitoring. Review recommended."
        elif decision == "Safe":
            explanation = f"✅ {base_explanation} The behavioral patterns appear normal and consistent with expected user behavior."
        else:
            explanation = f"ℹ️ {base_explanation} The transaction shows very low risk indicators."
        
        return explanation
    
    def _generate_llm_explanation(self, transaction_data: Dict[str, Any], 
                                risk_score: float, decision: str) -> str:
        """Generate explanation using LLM."""
        provider = self.config['llm_provider']
        
        if provider == 'openai':
            return self._generate_openai_explanation(transaction_data, risk_score, decision)
        elif provider == 'huggingface':
            return self._generate_huggingface_explanation(transaction_data, risk_score, decision)
        else:
            return self._generate_placeholder_explanation(transaction_data, risk_score, decision)
    
    def _generate_openai_explanation(self, transaction_data: Dict[str, Any], 
                                   risk_score: float, decision: str) -> str:
        """Generate explanation using OpenAI API."""
        prompt = self._build_explanation_prompt(transaction_data, risk_score, decision)
        
        try:
            response = self.llm_client.ChatCompletion.create(
                model=self.config['llm_model'],
                messages=[
                    {"role": "system", "content": "You are an expert fraud detection analyst. Provide clear, concise explanations for fraud detection decisions."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.config['max_explanation_length'],
                temperature=0.7
            )
            
            explanation = response.choices[0].message.content.strip()
            return explanation
            
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            return self._generate_placeholder_explanation(transaction_data, risk_score, decision)
    
    def _generate_huggingface_explanation(self, transaction_data: Dict[str, Any], 
                                        risk_score: float, decision: str) -> str:
        """Generate explanation using Hugging Face transformers."""
        prompt = self._build_explanation_prompt(transaction_data, risk_score, decision)
        
        try:
            response = self.llm_client(
                prompt,
                max_length=self.config['max_explanation_length'],
                temperature=0.7,
                do_sample=True
            )
            
            explanation = response[0]['generated_text'].replace(prompt, "").strip()
            return explanation
            
        except Exception as e:
            logger.error(f"Hugging Face API error: {e}")
            return self._generate_placeholder_explanation(transaction_data, risk_score, decision)
    
    def _build_explanation_prompt(self, transaction_data: Dict[str, Any], 
                                risk_score: float, decision: str) -> str:
        """Build prompt for LLM explanation generation."""
        style = self.config['explanation_style']
        
        if style == 'technical':
            prompt = f"""
            As a fraud detection expert, explain this decision:
            
            Risk Score: {risk_score:.3f}
            Decision: {decision}
            Data Summary: {self._summarize_transaction_data(transaction_data)}
            
            Provide a technical explanation of why this decision was made, including:
            1. Key risk factors identified
            2. Behavioral patterns that influenced the decision
            3. Confidence level in the assessment
            """
        elif style == 'business':
            prompt = f"""
            Explain this fraud detection decision for business stakeholders:
            
            Risk Score: {risk_score:.3f}
            Decision: {decision}
            
            Provide a business-focused explanation covering:
            1. Financial risk implications
            2. Recommended actions
            3. Impact on customer experience
            """
        else:  # user_friendly
            prompt = f"""
            Explain this fraud detection result in simple terms:
            
            Risk Score: {risk_score:.3f}
            Decision: {decision}
            
            Provide a user-friendly explanation that:
            1. Explains what the decision means
            2. Describes why it was made
            3. Suggests next steps if needed
            """
        
        return prompt
    
    def _summarize_transaction_data(self, transaction_data: Dict[str, Any]) -> str:
        """Summarize transaction data for LLM prompt."""
        summary_parts = []
        
        for key, value in transaction_data.items():
            if isinstance(value, (int, float)):
                summary_parts.append(f"{key}: {value:.3f}")
            elif isinstance(value, str):
                summary_parts.append(f"{key}: {value}")
            elif isinstance(value, list) and len(value) > 0:
                summary_parts.append(f"{key}: {len(value)} items")
        
        return ", ".join(summary_parts)
    
    def generate_audit_report(self, decision_results: Dict[str, Any], 
                            processing_stats: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate comprehensive audit report.
        
        Args:
            decision_results: Results from decision processing
            processing_stats: Statistics from data processing
            
        Returns:
            Comprehensive audit report
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'report_id': f"audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'summary': self._generate_report_summary(decision_results),
            'decision_analysis': self._analyze_decisions(decision_results),
            'performance_metrics': self._extract_performance_metrics(processing_stats),
            'recommendations': self._generate_recommendations(decision_results),
            'technical_details': self._extract_technical_details(decision_results)
        }
        
        # Store in history
        self.report_history.append(report)
        
        return report
    
    def _generate_report_summary(self, decision_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate executive summary of the report."""
        decisions = decision_results.get('decisions', [])
        decision_labels = decision_results.get('decision_labels', [])
        
        try:
            has_decisions = len(decisions) > 0
        except TypeError:
            has_decisions = decisions is not None
        
        if not has_decisions:
            return {'error': 'No decision data available'}
        
        summary = {
            'total_transactions': len(decisions),
            'fraudulent_count': sum(1 for d in decisions if d >= 3),
            'suspicious_count': sum(1 for d in decisions if d == 2),
            'safe_count': sum(1 for d in decisions if d <= 1),
            'fraud_rate': sum(1 for d in decisions if d >= 3) / len(decisions) * 100,
            'average_confidence': np.mean(decision_results.get('confidence_scores', [0])) if 'confidence_scores' in decision_results else 0
        }
        
        return summary
    
    def _analyze_decisions(self, decision_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze decision patterns and trends."""
        decisions = decision_results.get('decisions', [])
        confidence_scores = decision_results.get('confidence_scores', [])
        
        try:
            has_decisions = len(decisions) > 0
        except TypeError:
            has_decisions = decisions is not None
        
        if not has_decisions:
            return {'error': 'No decision data available'}
        
        analysis = {
            'decision_distribution': {
                'very_safe': sum(1 for d in decisions if d == 0),
                'safe': sum(1 for d in decisions if d == 1),
                'suspicious': sum(1 for d in decisions if d == 2),
                'fraudulent': sum(1 for d in decisions if d == 3)
            },
            'confidence_analysis': {
                'high_confidence': sum(1 for c in confidence_scores if c >= 0.8),
                'medium_confidence': sum(1 for c in confidence_scores if 0.6 <= c < 0.8),
                'low_confidence': sum(1 for c in confidence_scores if c < 0.6)
            },
            'risk_trends': self._analyze_risk_trends(decisions)
        }
        
        return analysis
    
    def _analyze_risk_trends(self, decisions: List[int]) -> Dict[str, Any]:
        """Analyze risk trends over time."""
        if len(decisions) < 10:
            return {'trend': 'insufficient_data'}
        
        # Simple trend analysis
        recent_decisions = decisions[-10:]
        earlier_decisions = decisions[-20:-10] if len(decisions) >= 20 else decisions[:-10]
        
        recent_risk_rate = sum(1 for d in recent_decisions if d >= 2) / len(recent_decisions)
        earlier_risk_rate = sum(1 for d in earlier_decisions if d >= 2) / len(earlier_decisions) if earlier_decisions else 0
        
        if recent_risk_rate > earlier_risk_rate * 1.2:
            trend = 'increasing'
        elif recent_risk_rate < earlier_risk_rate * 0.8:
            trend = 'decreasing'
        else:
            trend = 'stable'
        
        return {
            'trend': trend,
            'recent_risk_rate': recent_risk_rate,
            'earlier_risk_rate': earlier_risk_rate
        }
    
    def _extract_performance_metrics(self, processing_stats: Dict[str, Any]) -> Dict[str, Any]:
        """Extract performance metrics from processing statistics."""
        metrics = {}
        
        for data_type, stats in processing_stats.items():
            if isinstance(stats, dict):
                metrics[data_type] = {
                    'mean_risk': stats.get('mean_risk', 0),
                    'high_risk_count': stats.get('high_risk_count', 0),
                    'processing_time': stats.get('processing_time', 0)
                }
        
        return metrics
    
    def _generate_recommendations(self, decision_results: Dict[str, Any]) -> List[str]:
        """Generate actionable recommendations based on results."""
        recommendations = []
        
        decisions = decision_results.get('decisions', [])
        try:
            has_decisions = len(decisions) > 0
        except TypeError:
            has_decisions = decisions is not None
        if not has_decisions:
            return ["No data available for recommendations"]
        
        fraud_count = sum(1 for d in decisions if d >= 3)
        suspicious_count = sum(1 for d in decisions if d == 2)
        total_count = len(decisions)
        
        fraud_rate = fraud_count / total_count if total_count > 0 else 0
        
        if fraud_rate > 0.1:  # More than 10% fraud
            recommendations.append("High fraud rate detected - immediate investigation required")
            recommendations.append("Consider implementing additional security measures")
        elif fraud_rate > 0.05:  # More than 5% fraud
            recommendations.append("Elevated fraud rate - enhanced monitoring recommended")
        elif suspicious_count / total_count > 0.2:  # More than 20% suspicious
            recommendations.append("High suspicious activity rate - review detection thresholds")
        else:
            recommendations.append("Normal risk levels - continue standard monitoring")
        
        # Add model-specific recommendations
        if 'agent_weights' in decision_results:
            weights = decision_results['agent_weights']
            max_weight_agent = max(weights, key=weights.get)
            recommendations.append(f"Consider reviewing {max_weight_agent} agent performance - highest weight")
        
        return recommendations
    
    def _extract_technical_details(self, decision_results: Dict[str, Any]) -> Dict[str, Any]:
        """Extract technical details for debugging and analysis."""
        return {
            'fusion_method': decision_results.get('fusion_method', 'unknown'),
            'agent_weights': decision_results.get('agent_weights', {}),
            'data_types_used': decision_results.get('data_types_used', []),
            'confidence_scores_stats': {
                'mean': np.mean(decision_results.get('confidence_scores', [0])),
                'std': np.std(decision_results.get('confidence_scores', [0])),
                'min': np.min(decision_results.get('confidence_scores', [0])),
                'max': np.max(decision_results.get('confidence_scores', [0]))
            } if 'confidence_scores' in decision_results else {}
        }
    
    def export_report(self, report: Dict[str, Any], format: str = 'json') -> str:
        """
        Export report in specified format.
        
        Args:
            report: Report dictionary
            format: Export format ('json', 'text', 'html')
            
        Returns:
            Formatted report string
        """
        if format == 'json':
            return json.dumps(report, indent=2, default=str)
        elif format == 'text':
            return self._format_text_report(report)
        elif format == 'html':
            return self._format_html_report(report)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def _format_text_report(self, report: Dict[str, Any]) -> str:
        """Format report as plain text."""
        lines = [
            f"FRAUD DETECTION AUDIT REPORT",
            f"Report ID: {report.get('report_id', 'N/A')}",
            f"Generated: {report.get('timestamp', 'N/A')}",
            "=" * 50,
            ""
        ]
        
        # Summary
        summary = report.get('summary', {})
        lines.extend([
            "EXECUTIVE SUMMARY",
            "-" * 20,
            f"Total Transactions: {summary.get('total_transactions', 0)}",
            f"Fraudulent: {summary.get('fraudulent_count', 0)}",
            f"Suspicious: {summary.get('suspicious_count', 0)}",
            f"Safe: {summary.get('safe_count', 0)}",
            f"Fraud Rate: {summary.get('fraud_rate', 0):.2f}%",
            f"Average Confidence: {summary.get('average_confidence', 0):.3f}",
            ""
        ])
        
        # Recommendations
        recommendations = report.get('recommendations', [])
        if recommendations:
            lines.extend([
                "RECOMMENDATIONS",
                "-" * 20
            ])
            for i, rec in enumerate(recommendations, 1):
                lines.append(f"{i}. {rec}")
            lines.append("")
        
        return "\n".join(lines)
    
    def _format_html_report(self, report: Dict[str, Any]) -> str:
        """Format report as HTML."""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Fraud Detection Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 10px; border-radius: 5px; }}
                .section {{ margin: 20px 0; }}
                .metric {{ display: inline-block; margin: 10px; padding: 10px; background-color: #e8f4f8; border-radius: 3px; }}
                .recommendation {{ margin: 5px 0; padding: 5px; background-color: #fff3cd; border-left: 3px solid #ffc107; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Fraud Detection Audit Report</h1>
                <p>Report ID: {report.get('report_id', 'N/A')}</p>
                <p>Generated: {report.get('timestamp', 'N/A')}</p>
            </div>
            
            <div class="section">
                <h2>Executive Summary</h2>
                <div class="metric">Total: {report.get('summary', {}).get('total_transactions', 0)}</div>
                <div class="metric">Fraudulent: {report.get('summary', {}).get('fraudulent_count', 0)}</div>
                <div class="metric">Suspicious: {report.get('summary', {}).get('suspicious_count', 0)}</div>
                <div class="metric">Safe: {report.get('summary', {}).get('safe_count', 0)}</div>
            </div>
            
            <div class="section">
                <h2>Recommendations</h2>
        """
        
        for rec in report.get('recommendations', []):
            html += f'<div class="recommendation">{rec}</div>'
        
        html += """
            </div>
        </body>
        </html>
        """
        
        return html
    
    def save_report(self, report: Dict[str, Any], save_path: str, format: str = 'json'):
        """Save report to file."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        content = self.export_report(report, format)
        
        with open(save_path, 'w') as f:
            f.write(content)
        
        logger.info(f"Report saved to {save_path}")
    
    def initialize(self):
        """Initialize the reporting agent."""
        self.initialize_llm()
        self.is_configured = True
        logger.info("ReportingAgent initialized successfully")
