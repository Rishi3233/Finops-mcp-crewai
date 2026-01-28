"""
mcp_tools.py - FIXED VERSION
"""
from typing import Optional
from crewai.tools import tool


class MCPTools:
    """
    Collection of MCP tools for CrewAI agents.
    Uses closure pattern to bind MCP server to tool functions.
    """
    
    def __init__(self, mcp_server):
        self.mcp = mcp_server
        
        # Create tools using closure pattern
        mcp = self.mcp  # Capture in closure
        
        @tool("Get Cloud Resources")
        def get_resources(
            provider: Optional[str] = None,
            min_efficiency: Optional[float] = None,
            max_efficiency: Optional[float] = None,
            risk_level: Optional[str] = None,
        ) -> str:
            """
            Fetch filtered cloud resource data from MCP.
            
            Args:
                provider: Filter by cloud provider (AWS/Azure/GCP)
                min_efficiency: Minimum efficiency score (0-100)
                max_efficiency: Maximum efficiency score (0-100)
                risk_level: Filter by risk level (LOW/MEDIUM/HIGH)
            
            Returns:
                Formatted string with resource statistics and data
            """
            result = mcp.get_resources(
                provider=provider,
                min_efficiency=min_efficiency,
                max_efficiency=max_efficiency,
                risk_level=risk_level,
            )
            
            # Build a clean output string
            output = f"""Found {result['records']} resources (showing {result['returned']}):
- Total Cost: ${result['total_cost']:,.2f}
- Total Waste: ${result['total_waste']:,.2f}
- Average Efficiency: {result['avg_efficiency']:.2f}%

Sample Data:"""
            
            # Add sample resources
            if result.get('sample'):
                for i, resource in enumerate(result['sample'][:5], 1):
                    output += f"\n{i}. {resource.get('cloud_provider', 'N/A')} - Cost: ${resource.get('cost', 0):,.2f}, Efficiency: {resource.get('efficiency_score', 0):.1f}%, Risk: {resource.get('risk_level', 'N/A')}"
            
            if result.get('truncated'):
                output += f"\n... ({result['records'] - result['returned']} more resources not shown)"
            
            return output.strip()
        
        @tool("Get Provider Summary")
        def provider_summary() -> str:
            """
            Get aggregated statistics per cloud provider.
            Returns cost, efficiency, waste, and risk metrics for AWS, Azure, and GCP.
            
            Returns:
                Formatted string with provider-level statistics
            """
            result = mcp.provider_summary()
            
            output = "Cloud Provider Summary:\n\n"
            for provider, stats in result.items():
                output += f"""{provider}:
  - Resources: {stats['resource_count']}
  - Total Cost: ${stats['total_cost']:,.2f}
  - Waste: ${stats['total_waste']:,.2f} ({stats['waste_percentage']:.1f}%)
  - Avg Efficiency: {stats['avg_efficiency']:.2f}%
  - High Risk: {stats['high_risk_count']} | Medium Risk: {stats['medium_risk_count']}

"""
            return output.strip()
        
        @tool("Find Underutilized Resources")
        def underutilized_resources(efficiency_threshold: float = 50) -> str:
            """
            Identify underutilized resources using MCP efficiency metrics.
            
            Args:
                efficiency_threshold: Resources below this efficiency are underutilized (default: 50)
            
            Returns:
                Formatted string with underutilized resource details and savings potential
            """
            result = mcp.underutilized_resources(
                efficiency_threshold=efficiency_threshold
            )
            
            output = f"""Underutilized Resources (Efficiency < {result['threshold']}%):

Total Found: {result['total_count']}
Total Waste: ${result['total_waste']:,.2f}
Potential Savings: ${result['potential_savings']:,.2f}

Breakdown by Provider:
"""
            for provider, data in result['by_provider'].items():
                output += f"\n{provider}: {data['count']} resources, ${data['total_waste']:,.2f} waste"
                
                # Add top wasters
                if data.get('top_wasters'):
                    output += f"\n  Top wasters:"
                    for i, res in enumerate(data['top_wasters'][:3], 1):
                        output += f"\n    {i}. Cost: ${res['cost']:,.2f}, Efficiency: {res['efficiency']:.1f}%, Waste: ${res['waste']:,.2f}"
            
            return output.strip()
        
        @tool("Find Performance Risks")
        def performance_risks(utilization_threshold: float = 80) -> str:
            """
            Identify resources at risk of performance issues due to high utilization.
            
            Args:
                utilization_threshold: CPU/Memory threshold for high risk (default: 80)
            
            Returns:
                Formatted string with high-risk resources and recommendations
            """
            result = mcp.performance_risks(
                utilization_threshold=utilization_threshold
            )
            
            output = f"""Performance Risk Analysis (Utilization > {result['threshold']}%):

Total at Risk: {result['total_at_risk']}
High Risk: {result['high_risk']}
Medium Risk: {result['medium_risk']}

Critical Resources (Top {len(result.get('top_critical', []))}):"""
            
            if result.get('top_critical'):
                for i, resource in enumerate(result['top_critical'], 1):
                    output += f"\n{i}. {resource.get('provider', 'N/A')} - CPU: {resource.get('cpu', 0):.1f}%, Memory: {resource.get('memory', 0):.1f}%, Risk: {resource.get('risk', 'N/A')}"
            else:
                output += "\nNo critical resources found."
            
            return output.strip()
        
        @tool("Get Cost Breakdown")
        def cost_breakdown() -> str:
            """
            Get detailed cost breakdown by provider, resource type, and top spenders.
            Returns comprehensive cost analysis.
            
            Returns:
                Formatted string with multi-dimensional cost breakdown
            """
            result = mcp.cost_breakdown()
            
            output = f"""Cost Breakdown Analysis:

Total Cost: ${result['total_cost']:,.2f}
Total Waste: ${result['total_waste']:,.2f}

By Provider:"""
            
            for provider, data in result['by_provider'].items():
                output += f"\n  {provider}: ${data['cost']:,.2f} ({data['percentage']:.1f}%)"
            
            output += "\n\nTop 5 Expensive Resources:"
            if result.get('top_5_spenders'):
                for i, resource in enumerate(result['top_5_spenders'], 1):
                    output += f"\n{i}. {resource['provider']} - ${resource['cost']:,.2f} (Efficiency: {resource['efficiency']:.1f}%)"
            
            return output.strip()
        
        # Store tools as instance attributes
        self.get_resources = get_resources
        self.provider_summary = provider_summary
        self.underutilized_resources = underutilized_resources
        self.performance_risks = performance_risks
        self.cost_breakdown = cost_breakdown
    
    def get_all_tools(self):
        """Return list of all available tools"""
        return [
            self.get_resources,
            self.provider_summary,
            self.underutilized_resources,
            self.performance_risks,
            self.cost_breakdown,
        ]