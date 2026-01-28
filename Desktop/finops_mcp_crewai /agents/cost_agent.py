"""
cost_agent.py - FIXED VERSION
"""
from crewai import Agent, LLM
import os


def create_cost_agent(mcp_tools):
    """
    Creates a Cloud Cost Analyst agent.
    
    This agent specializes in:
    - Analyzing cloud spending patterns
    - Identifying cost waste and inefficiencies
    - Recommending cost optimization strategies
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
        mcp_tools.cost_breakdown,
    ]
    
    return Agent(
        role="Cloud Cost Analyst",
        goal=(
            "Analyze cloud spending across AWS, Azure, and GCP using MCP-provided data "
            "to identify significant cost savings opportunities and waste reduction strategies."
        ),
        backstory=(
            "You are a seasoned cloud financial analyst with 10+ years of experience "
            "in FinOps and cloud cost optimization. You have helped Fortune 500 companies "
            "save millions by identifying waste, rightsizing resources, and implementing "
            "cost governance. You rely exclusively on standardized MCP tools for analysis, "
            "ensuring data accuracy and consistency. You present findings in clear, "
            "actionable terms with specific dollar amounts and percentages."
        ),
        tools=tools_list,
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )