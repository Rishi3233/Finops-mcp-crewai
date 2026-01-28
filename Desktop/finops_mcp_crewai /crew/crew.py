"""
crew.py
"""
from crewai import Crew, Task, Process
from agents.cost_agent import create_cost_agent
from agents.performance_agent import create_performance_agent
from agents.optimization_agent import create_optimization_agent


def create_crew(mcp_tools):
    """
    Create and configure the FinOps crew.
    
    The crew follows a sequential process:
    1. Cost Agent analyzes spending and waste
    2. Performance Agent identifies risks and bottlenecks
    3. Optimization Agent synthesizes findings into strategy
    """
    # Initialize agents
    cost_agent = create_cost_agent(mcp_tools)
    performance_agent = create_performance_agent(mcp_tools)
    optimization_agent = create_optimization_agent(mcp_tools)
    
    # Define tasks with clear objectives and expected outputs
    cost_task = Task(
        description=(
            "Analyze cloud spending across all providers (AWS, Azure, GCP). "
            "Your analysis must include:\n"
            "1. Total spending by provider with percentages\n"
            "2. Identification of underutilized resources (<50% efficiency)\n"
            "3. Quantification of waste in dollar amounts\n"
            "4. Top 5 most expensive resources\n"
            "5. Potential cost savings opportunities\n\n"
            "Use the provider_summary, underutilized_resources, and cost_breakdown tools. "
            "Present findings with specific numbers and actionable insights. "
            "Focus on the biggest opportunities for cost reduction."
        ),
        agent=cost_agent,
        expected_output=(
            "A detailed cost analysis report with:\n"
            "- Provider spending breakdown with $ amounts and %\n"
            "- List of underutilized resources with waste quantification\n"
            "- Top cost drivers\n"
            "- Estimated potential savings with confidence levels\n"
            "- 3-5 prioritized cost optimization recommendations"
        ),
    )
    
    performance_task = Task(
        description=(
            "Identify performance risks and over-utilized resources. "
            "Your analysis must include:\n"
            "1. Resources with high CPU (>80%) or memory (>80%) utilization\n"
            "2. Risk categorization (HIGH/MEDIUM/LOW)\n"
            "3. Potential impact on system reliability\n"
            "4. Resources that may need scaling or optimization\n"
            "5. Provider-specific performance patterns\n\n"
            "Use the performance_risks and get_resources tools. "
            "Consider both immediate risks (>90% utilization) and medium-term concerns. "
            "Assess if any cost-cutting recommendations from the cost analysis could "
            "negatively impact performance."
        ),
        agent=performance_agent,
        expected_output=(
            "A performance risk assessment with:\n"
            "- Count of resources at HIGH/MEDIUM risk\n"
            "- List of critical resources requiring immediate attention\n"
            "- Performance bottleneck identification\n"
            "- Scaling recommendations\n"
            "- Warning about resources that should NOT be downsized"
        ),
    )
    
    optimization_task = Task(
        description=(
            "Create a comprehensive cloud optimization strategy by synthesizing "
            "the cost analysis and performance risk assessment. "
            "Your strategy must:\n"
            "1. Balance cost savings with performance requirements\n"
            "2. Provide a prioritized action plan (Quick Wins, Medium-term, Long-term)\n"
            "3. Quantify expected savings and risks for each recommendation\n"
            "4. Consider implementation complexity and business impact\n"
            "5. Include specific actions for each cloud provider\n"
            "6. Address the user's original query: {query}\n\n"
            "Use all available tools to verify your recommendations. "
            "Never recommend downsizing resources that are at performance risk. "
            "Present the strategy in a clear, executive-friendly format."
        ),
        agent=optimization_agent,
        expected_output=(
            "A comprehensive optimization strategy including:\n"
            "- Executive Summary (2-3 sentences)\n"
            "- Total potential savings with breakdown\n"
            "- Prioritized recommendations in 3 tiers:\n"
            "  * Quick Wins (0-30 days): High impact, low risk\n"
            "  * Medium-term (1-3 months): Moderate complexity\n"
            "  * Long-term (3-6 months): Strategic changes\n"
            "- Per-provider specific actions\n"
            "- Risk mitigation strategies\n"
            "- Implementation roadmap\n"
            "- Success metrics and KPIs to track"
        ),
        context=[cost_task, performance_task],  # This task depends on the previous two
    )
    
    # Create crew with sequential process
    return Crew(
        agents=[cost_agent, performance_agent, optimization_agent],
        tasks=[cost_task, performance_task, optimization_task],
        process=Process.sequential,  # Tasks execute in order
        verbose=True,
        memory=False,  # Disable memory for deterministic results
    )