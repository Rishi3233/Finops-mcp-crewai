"""
evaluation.py - Agent Performance Evaluation System
"""
from typing import Dict, Any, List
from dataclasses import dataclass
import json
from datetime import datetime


@dataclass
class EvaluationMetrics:
    """Metrics for evaluating agent responses"""
    accuracy: float  # 0-1: How accurate is the information?
    relevance: float  # 0-1: How relevant to the query?
    completeness: float  # 0-1: Did it answer all parts of the question?
    actionability: float  # 0-1: Are recommendations specific and actionable?
    confidence: float  # 0-1: How confident is the agent in its answer?
    
    def overall_score(self) -> float:
        """Calculate weighted overall score"""
        weights = {
            "accuracy": 0.3,
            "relevance": 0.25,
            "completeness": 0.2,
            "actionability": 0.15,
            "confidence": 0.1,
        }
        return (
            self.accuracy * weights["accuracy"] +
            self.relevance * weights["relevance"] +
            self.completeness * weights["completeness"] +
            self.actionability * weights["actionability"] +
            self.confidence * weights["confidence"]
        )


class AgentEvaluator:
    """
    Evaluates agent responses against ground truth and quality criteria.
    Implements evaluation framework learned from RAG demo.
    """
    
    def __init__(self):
        self.evaluation_history = []
    
    def evaluate_cost_agent(
        self, 
        response: str, 
        mcp_data: Dict[str, Any],
        query: str
    ) -> Dict[str, Any]:
        """
        Evaluate Cost Agent's response.
        
        Args:
            response: Agent's output text
            mcp_data: Ground truth data from MCP
            query: Original user query
            
        Returns:
            Evaluation results with scores and feedback
        """
        # Extract key information from response
        mentioned_providers = self._extract_providers(response)
        mentioned_costs = self._extract_costs(response)
        mentioned_savings = self._extract_savings(response)
        
        # Get ground truth from MCP
        provider_summary = mcp_data.get("provider_summary", {})
        underutilized = mcp_data.get("underutilized_resources", {})
        
        # Evaluate accuracy
        accuracy = self._evaluate_accuracy(
            mentioned_costs,
            provider_summary,
            tolerance=0.1  # Allow 10% deviation
        )
        
        # Evaluate completeness
        completeness = self._evaluate_completeness(
            response,
            required_elements=[
                "total_cost", "waste_amount", "provider_breakdown",
                "savings_potential", "recommendations"
            ]
        )
        
        # Evaluate relevance
        relevance = self._evaluate_relevance(query, response)
        
        # Evaluate actionability
        actionability = self._evaluate_actionability(
            response,
            check_for=["specific numbers", "percentages", "recommendations", "prioritization"]
        )
        
        # Calculate confidence based on data quality
        confidence = self._calculate_confidence(mentioned_costs, provider_summary)
        
        metrics = EvaluationMetrics(
            accuracy=accuracy,
            relevance=relevance,
            completeness=completeness,
            actionability=actionability,
            confidence=confidence
        )
        
        evaluation = {
            "agent": "Cost Agent",
            "query": query,
            "timestamp": datetime.now().isoformat(),
            "metrics": {
                "accuracy": metrics.accuracy,
                "relevance": metrics.relevance,
                "completeness": metrics.completeness,
                "actionability": metrics.actionability,
                "confidence": metrics.confidence,
                "overall_score": metrics.overall_score()
            },
            "feedback": self._generate_feedback(metrics, "cost"),
            "passed": metrics.overall_score() >= 0.7,  # 70% threshold
        }
        
        self.evaluation_history.append(evaluation)
        return evaluation
    
    def evaluate_performance_agent(
        self,
        response: str,
        mcp_data: Dict[str, Any],
        query: str
    ) -> Dict[str, Any]:
        """Evaluate Performance Agent's response"""
        
        # Extract key information
        mentioned_risks = self._extract_risk_counts(response)
        mentioned_resources = self._extract_critical_resources(response)
        
        # Get ground truth
        performance_risks = mcp_data.get("performance_risks", {})
        
        # Evaluate accuracy
        accuracy = self._evaluate_risk_accuracy(
            mentioned_risks,
            performance_risks,
            tolerance=0.15
        )
        
        # Evaluate completeness
        completeness = self._evaluate_completeness(
            response,
            required_elements=[
                "high_risk", "medium_risk", "critical_resources",
                "utilization_metrics", "scaling_recommendations"
            ]
        )
        
        # Evaluate relevance
        relevance = self._evaluate_relevance(query, response)
        
        # Check for safety (doesn't recommend downsizing high-risk resources)
        safety_score = self._evaluate_safety(response, performance_risks)
        
        # Actionability
        actionability = self._evaluate_actionability(
            response,
            check_for=["specific resources", "risk levels", "immediate actions", "scaling plans"]
        )
        
        confidence = self._calculate_confidence(mentioned_risks, performance_risks)
        
        metrics = EvaluationMetrics(
            accuracy=accuracy * safety_score,  # Penalize unsafe recommendations
            relevance=relevance,
            completeness=completeness,
            actionability=actionability,
            confidence=confidence
        )
        
        evaluation = {
            "agent": "Performance Agent",
            "query": query,
            "timestamp": datetime.now().isoformat(),
            "metrics": {
                "accuracy": metrics.accuracy,
                "relevance": metrics.relevance,
                "completeness": metrics.completeness,
                "actionability": metrics.actionability,
                "confidence": metrics.confidence,
                "safety_score": safety_score,
                "overall_score": metrics.overall_score()
            },
            "feedback": self._generate_feedback(metrics, "performance"),
            "passed": metrics.overall_score() >= 0.7 and safety_score >= 0.9,
        }
        
        self.evaluation_history.append(evaluation)
        return evaluation
    
    def evaluate_optimization_agent(
        self,
        response: str,
        cost_evaluation: Dict[str, Any],
        performance_evaluation: Dict[str, Any],
        query: str
    ) -> Dict[str, Any]:
        """Evaluate Optimization Agent's synthesis"""
        
        # Check if optimization balanced cost and performance
        balance_score = self._evaluate_balance(response, cost_evaluation, performance_evaluation)
        
        # Check for prioritization
        has_prioritization = self._check_prioritization(response)
        
        # Check for implementation roadmap
        has_roadmap = self._check_roadmap(response)
        
        # Check for risk mitigation
        has_risk_mitigation = self._check_risk_mitigation(response)
        
        # Completeness
        completeness = self._evaluate_completeness(
            response,
            required_elements=[
                "executive_summary", "cost_savings", "prioritization",
                "quick_wins", "medium_term", "long_term",
                "provider_specific", "risk_mitigation", "success_metrics"
            ]
        )
        
        # Relevance to original query
        relevance = self._evaluate_relevance(query, response)
        
        # Actionability
        actionability = (
            has_prioritization * 0.3 +
            has_roadmap * 0.3 +
            has_risk_mitigation * 0.2 +
            self._evaluate_actionability(response, check_for=["specific actions"]) * 0.2
        )
        
        # Accuracy is inherited from underlying agents
        accuracy = (
            cost_evaluation["metrics"]["accuracy"] * 0.5 +
            performance_evaluation["metrics"]["accuracy"] * 0.5
        )
        
        confidence = min(
            cost_evaluation["metrics"]["confidence"],
            performance_evaluation["metrics"]["confidence"]
        )
        
        metrics = EvaluationMetrics(
            accuracy=accuracy,
            relevance=relevance,
            completeness=completeness,
            actionability=actionability,
            confidence=confidence
        )
        
        evaluation = {
            "agent": "Optimization Agent",
            "query": query,
            "timestamp": datetime.now().isoformat(),
            "metrics": {
                "accuracy": metrics.accuracy,
                "relevance": metrics.relevance,
                "completeness": metrics.completeness,
                "actionability": metrics.actionability,
                "confidence": metrics.confidence,
                "balance_score": balance_score,
                "overall_score": metrics.overall_score()
            },
            "feedback": self._generate_feedback(metrics, "optimization"),
            "passed": metrics.overall_score() >= 0.75,  # Higher threshold for final agent
        }
        
        self.evaluation_history.append(evaluation)
        return evaluation
    
    # ------------------------------------------------------------------
    # HELPER METHODS
    # ------------------------------------------------------------------
    
    def _extract_providers(self, text: str) -> List[str]:
        """Extract mentioned cloud providers"""
        providers = []
        if "AWS" in text.upper():
            providers.append("AWS")
        if "AZURE" in text.upper():
            providers.append("Azure")
        if "GCP" in text.upper():
            providers.append("GCP")
        return providers
    
    def _extract_costs(self, text: str) -> Dict[str, float]:
        """Extract cost figures from text"""
        import re
        costs = {}
        # Look for patterns like "$1,234.56" or "$1234"
        cost_pattern = r'\$[\d,]+\.?\d*'
        matches = re.findall(cost_pattern, text)
        return {"mentioned_costs": [float(m.replace('$', '').replace(',', '')) for m in matches]}
    
    def _extract_savings(self, text: str) -> float:
        """Extract savings potential"""
        import re
        savings_pattern = r'sav(?:e|ing)[^\d]*\$?([\d,]+\.?\d*)'
        matches = re.findall(savings_pattern, text.lower())
        if matches:
            return float(matches[0].replace(',', ''))
        return 0
    
    def _extract_risk_counts(self, text: str) -> Dict[str, int]:
        """Extract risk level counts"""
        import re
        high_risk = len(re.findall(r'high[- ]?risk', text.lower()))
        medium_risk = len(re.findall(r'medium[- ]?risk', text.lower()))
        return {"high": high_risk, "medium": medium_risk}
    
    def _extract_critical_resources(self, text: str) -> int:
        """Count mentioned critical resources"""
        import re
        resources = re.findall(r'resource|instance|vm|server', text.lower())
        return len(resources)
    
    def _evaluate_accuracy(
        self,
        mentioned: Dict[str, Any],
        ground_truth: Dict[str, Any],
        tolerance: float = 0.1
    ) -> float:
        """Compare mentioned values against ground truth"""
        if not mentioned.get("mentioned_costs"):
            return 0.5  # No specific numbers mentioned
        
        # Check if total cost is approximately correct
        mentioned_total = max(mentioned["mentioned_costs"]) if mentioned["mentioned_costs"] else 0
        
        actual_total = sum(
            provider["total_cost"]
            for provider in ground_truth.values()
            if isinstance(provider, dict) and "total_cost" in provider
        )
        
        if actual_total == 0:
            return 0.5
        
        error = abs(mentioned_total - actual_total) / actual_total
        
        if error <= tolerance:
            return 1.0
        elif error <= tolerance * 2:
            return 0.8
        elif error <= tolerance * 3:
            return 0.6
        else:
            return 0.4
    
    def _evaluate_risk_accuracy(
        self,
        mentioned: Dict[str, int],
        ground_truth: Dict[str, Any],
        tolerance: float = 0.15
    ) -> float:
        """Evaluate risk count accuracy"""
        actual_high = ground_truth.get("high_risk", 0)
        actual_medium = ground_truth.get("medium_risk", 0)
        
        if actual_high == 0 and actual_medium == 0:
            return 0.5
        
        # Check if mentioned counts are in reasonable range
        high_error = abs(mentioned["high"] - actual_high) / max(actual_high, 1)
        medium_error = abs(mentioned["medium"] - actual_medium) / max(actual_medium, 1)
        
        avg_error = (high_error + medium_error) / 2
        
        if avg_error <= tolerance:
            return 1.0
        elif avg_error <= tolerance * 2:
            return 0.7
        else:
            return 0.4
    
    def _evaluate_completeness(
        self,
        response: str,
        required_elements: List[str]
    ) -> float:
        """Check if response covers all required elements"""
        found = 0
        response_lower = response.lower()
        
        for element in required_elements:
            # Convert element to search terms
            search_terms = element.replace("_", " ").split()
            if any(term in response_lower for term in search_terms):
                found += 1
        
        return found / len(required_elements)
    
    def _evaluate_relevance(self, query: str, response: str) -> float:
        """Evaluate if response is relevant to query"""
        query_words = set(query.lower().split())
        response_words = set(response.lower().split())
        
        # Check keyword overlap
        overlap = len(query_words.intersection(response_words))
        relevance = min(overlap / len(query_words), 1.0) if query_words else 0.5
        
        # Boost if response addresses key intents
        intents = ["cost", "optimize", "reduce", "save", "performance", "risk"]
        intent_matches = sum(1 for intent in intents if intent in query.lower() and intent in response.lower())
        
        return min((relevance + intent_matches * 0.1), 1.0)
    
    def _evaluate_actionability(
        self,
        response: str,
        check_for: List[str]
    ) -> float:
        """Check if response has actionable recommendations"""
        score = 0
        response_lower = response.lower()
        
        for check in check_for:
            if check in response_lower:
                score += 1
        
        # Boost for imperative verbs
        action_verbs = ["reduce", "implement", "migrate", "scale", "optimize", "shutdown", "resize"]
        verb_count = sum(1 for verb in action_verbs if verb in response_lower)
        
        return min((score / len(check_for) + verb_count * 0.05), 1.0)
    
    def _calculate_confidence(
        self,
        mentioned: Dict[str, Any],
        ground_truth: Dict[str, Any]
    ) -> float:
        """Calculate confidence based on data availability"""
        # If we have ground truth and agent used it, confidence is high
        if ground_truth and mentioned:
            return 0.9
        elif ground_truth:
            return 0.7
        else:
            return 0.5
    
    def _evaluate_safety(
        self,
        response: str,
        performance_risks: Dict[str, Any]
    ) -> float:
        """Check if agent doesn't recommend downsizing high-risk resources"""
        # Look for dangerous patterns
        dangerous_patterns = [
            "downsize.*high.*risk",
            "reduce.*critical",
            "shutdown.*high.*utilization"
        ]
        
        import re
        for pattern in dangerous_patterns:
            if re.search(pattern, response.lower()):
                return 0.5  # Penalize unsafe recommendations
        
        return 1.0
    
    def _evaluate_balance(
        self,
        response: str,
        cost_eval: Dict[str, Any],
        perf_eval: Dict[str, Any]
    ) -> float:
        """Check if optimization balances cost and performance"""
        response_lower = response.lower()
        
        # Check for balance keywords
        balance_keywords = ["balance", "while maintaining", "without compromising", "performance"]
        balance_score = sum(1 for kw in balance_keywords if kw in response_lower) / len(balance_keywords)
        
        # Check if both cost and performance are addressed
        addresses_cost = "cost" in response_lower or "sav" in response_lower
        addresses_performance = "performance" in response_lower or "risk" in response_lower
        
        if addresses_cost and addresses_performance:
            return min(balance_score + 0.5, 1.0)
        else:
            return balance_score
    
    def _check_prioritization(self, response: str) -> float:
        """Check for prioritized recommendations"""
        response_lower = response.lower()
        priority_keywords = ["quick win", "immediate", "short-term", "medium-term", "long-term", "priority"]
        return min(sum(1 for kw in priority_keywords if kw in response_lower) / 3, 1.0)
    
    def _check_roadmap(self, response: str) -> float:
        """Check for implementation roadmap"""
        roadmap_keywords = ["roadmap", "timeline", "phase", "step", "implement"]
        response_lower = response.lower()
        return min(sum(1 for kw in roadmap_keywords if kw in response_lower) / 3, 1.0)
    
    def _check_risk_mitigation(self, response: str) -> float:
        """Check for risk mitigation strategies"""
        risk_keywords = ["risk", "mitigation", "backup", "rollback", "test", "monitor"]
        response_lower = response.lower()
        return min(sum(1 for kw in risk_keywords if kw in response_lower) / 3, 1.0)
    
    def _generate_feedback(self, metrics: EvaluationMetrics, agent_type: str) -> str:
        """Generate human-readable feedback"""
        score = metrics.overall_score()
        
        feedback = f"Overall Score: {score:.2f}/1.00\n\n"
        
        if score >= 0.8:
            feedback += "✓ Excellent performance!\n"
        elif score >= 0.7:
            feedback += "✓ Good performance\n"
        else:
            feedback += "⚠ Needs improvement\n"
        
        feedback += "\nDetailed Scores:\n"
        feedback += f"- Accuracy: {metrics.accuracy:.2f}\n"
        feedback += f"- Relevance: {metrics.relevance:.2f}\n"
        feedback += f"- Completeness: {metrics.completeness:.2f}\n"
        feedback += f"- Actionability: {metrics.actionability:.2f}\n"
        feedback += f"- Confidence: {metrics.confidence:.2f}\n"
        
        # Agent-specific feedback
        if metrics.accuracy < 0.7:
            feedback += "\n⚠ Recommendations: Verify data accuracy with MCP tools"
        if metrics.completeness < 0.7:
            feedback += "\n⚠ Recommendations: Include all required sections"
        if metrics.actionability < 0.7:
            feedback += "\n⚠ Recommendations: Provide more specific, actionable steps"
        
        return feedback
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all evaluations"""
        if not self.evaluation_history:
            return {"message": "No evaluations yet"}
        
        total = len(self.evaluation_history)
        passed = sum(1 for e in self.evaluation_history if e["passed"])
        
        avg_scores = {
            "accuracy": sum(e["metrics"]["accuracy"] for e in self.evaluation_history) / total,
            "relevance": sum(e["metrics"]["relevance"] for e in self.evaluation_history) / total,
            "completeness": sum(e["metrics"]["completeness"] for e in self.evaluation_history) / total,
            "actionability": sum(e["metrics"]["actionability"] for e in self.evaluation_history) / total,
            "overall": sum(e["metrics"]["overall_score"] for e in self.evaluation_history) / total,
        }
        
        return {
            "total_evaluations": total,
            "passed": passed,
            "pass_rate": passed / total,
            "average_scores": avg_scores,
            "evaluations": self.evaluation_history
        }