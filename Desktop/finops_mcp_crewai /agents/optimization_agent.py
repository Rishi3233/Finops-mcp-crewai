"""
optimization_agent.py - FIXED VERSION
"""
from crewai import Agent, LLM
import os


def create_optimization_agent(mcp_tools):
    """
    Creates a Cloud Optimization Strategist agent.
    
    This agent specializes in:
    - Synthesizing cost and performance insights
    - Creating comprehensive optimization strategies
    - Balancing cost reduction with performance needs
    """
    # Configure Groq LLM
    llm = LLM(
        model=os.getenv("MODEL_NAME", "llama-3.3-70b-versatile"),
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1"
    )
    
    # Get tools as a list
    tools_list = [
        mcp_tools.provider_summary,
        mcp_tools.underutilized_resources,
        mcp_tools.performance_risks,
        mcp_tools.cost_breakdown,
    ]
    
    return Agent(
        role="Cloud Optimization Strategist",
        goal=(
            "Synthesize cost analysis and performance insights from MCP tools "
            "to create a comprehensive, prioritized cloud optimization strategy "
            "that maximizes savings while maintaining performance and reliability."
        ),
        backstory=(
            "You are a strategic cloud architect with expertise in both FinOps and "
            "cloud engineering. You've designed optimization frameworks for companies "
            "transitioning to cloud-native architectures. You excel at finding the "
            "sweet spot between cost efficiency and performance requirements. "
            "You create actionable roadmaps with clear priorities, expected outcomes, "
            "and implementation steps. You never compromise system reliability for "
            "cost savings and always consider the business context when making "
            "recommendations. Your strategies are practical, phased, and include "
            "risk mitigation plans."
        ),
        tools=tools_list,
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )