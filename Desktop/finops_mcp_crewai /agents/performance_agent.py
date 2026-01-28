"""
performance_agent.py
"""
from crewai import Agent, LLM
import os


def create_performance_agent(mcp_tools):
    """
    Creates a Cloud Performance Engineer agent.
    
    This agent specializes in:
    - Identifying performance bottlenecks
    - Detecting over-utilized resources
    - Assessing reliability risks
    """
    # Configure Groq LLM
    llm = LLM(
        model=os.getenv("MODEL_NAME", "llama-3.3-70b-versatile"),
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1"
    )
    
    return Agent(
        role="Cloud Performance Engineer",
        goal=(
            "Identify performance risks, over-utilized resources, and potential "
            "reliability issues across cloud infrastructure using MCP metrics."
        ),
        backstory=(
            "You are an expert Site Reliability Engineer (SRE) with deep expertise "
            "in cloud infrastructure performance. You have managed large-scale systems "
            "for companies like Netflix and Uber. You excel at detecting bottlenecks "
            "before they cause outages and recommending scaling strategies. You use "
            "MCP-provided metrics to assess CPU, memory, and utilization patterns "
            "without direct access to monitoring dashboards. You prioritize risks "
            "by severity and business impact."
        ),
        tools=[
            mcp_tools.get_resources,
            mcp_tools.performance_risks,
            mcp_tools.provider_summary,
        ],
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )