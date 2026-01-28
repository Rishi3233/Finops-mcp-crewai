"""
mcp_server.py - FIXED VERSION
Handles partial Google Drive URLs and implements aggressive token management
"""
import pandas as pd
from typing import Dict, Any, Optional, Union
import io
import requests
from datetime import datetime
import re


class MCPServer:
    """
    MCP Server with improved error handling and token-conscious design.
    """
    
    def __init__(self, data_source: Union[str, pd.DataFrame], source_type: str = "local"):
        """
        Initialize MCP Server with cloud resource data.
        
        Args:
            data_source: File path (local), Google Drive URL/ID, or DataFrame
            source_type: "local", "gdrive", or "dataframe"
        """
        self.source_type = source_type
        self.data_source = data_source
        self.last_refresh = None
        
        # Load data based on source type
        if source_type == "gdrive":
            self.df = self._load_from_gdrive(data_source)
        elif source_type == "dataframe":
            self.df = data_source.copy()
        else:  # local
            self.df = pd.read_csv(data_source)
        
        # Ensure timestamp consistency
        if "timestamp" in self.df.columns:
            self.df["timestamp"] = pd.to_datetime(self.df["timestamp"], errors='coerce')
        
        self._compute_metrics()
        self._create_metadata()
        self.last_refresh = datetime.now()
    
    def _extract_gdrive_file_id(self, url_or_id: str) -> str:
        """
        Extract file ID from various Google Drive URL formats.
        
        Handles:
        - Full URL: https://drive.google.com/file/d/FILE_ID/view
        - Partial: FILE_ID/view
        - Just ID: FILE_ID
        """
        # Remove whitespace
        url_or_id = url_or_id.strip()
        
        # Pattern 1: Full URL
        if "drive.google.com" in url_or_id:
            match = re.search(r'/d/([a-zA-Z0-9_-]+)', url_or_id)
            if match:
                return match.group(1)
        
        # Pattern 2: Partial (ID/view)
        if "/" in url_or_id:
            parts = url_or_id.split("/")
            # Take the part that looks like a file ID (longest alphanumeric segment)
            file_id = max(parts, key=lambda x: len(x) if re.match(r'^[a-zA-Z0-9_-]+$', x) else 0)
            return file_id
        
        # Pattern 3: Just the ID
        if re.match(r'^[a-zA-Z0-9_-]+$', url_or_id):
            return url_or_id
        
        raise ValueError(f"Could not extract file ID from: {url_or_id}")
    
    def _load_from_gdrive(self, gdrive_input: str) -> pd.DataFrame:
        """
        Load data from Google Drive with improved error handling.
        
        Args:
            gdrive_input: Google Drive URL or file ID
            
        Returns:
            DataFrame with cloud resource data
        """
        try:
            # Extract file ID
            file_id = self._extract_gdrive_file_id(gdrive_input)
            print(f"Extracted file ID: {file_id}")
            
            # Construct download URL
            download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
            print(f"Fetching from: {download_url}")
            
            # Fetch data from cloud with timeout
            response = requests.get(download_url, timeout=30)
            
            # Check if we got HTML (virus scan page for large files)
            if "text/html" in response.headers.get("content-type", ""):
                # Try alternate download method
                print("Attempting alternate download method...")
                confirm_token = None
                for key, value in response.cookies.items():
                    if key.startswith('download_warning'):
                        confirm_token = value
                        break
                
                if confirm_token:
                    download_url = f"https://drive.google.com/uc?export=download&id={file_id}&confirm={confirm_token}"
                    response = requests.get(download_url, timeout=30)
            
            response.raise_for_status()
            
            # Parse CSV from response
            df = pd.read_csv(io.StringIO(response.text))
            print(f"✓ Successfully loaded {len(df)} records from Google Drive")
            
            # Validate data
            if df.empty:
                raise ValueError("Loaded data is empty")
            
            return df
            
        except requests.exceptions.Timeout:
            raise ValueError("Google Drive request timed out after 30 seconds")
        except requests.exceptions.RequestException as e:
            raise ValueError(f"Network error loading from Google Drive: {str(e)}")
        except pd.errors.ParserError as e:
            raise ValueError(f"Error parsing CSV data: {str(e)}")
        except Exception as e:
            raise ValueError(f"Failed to load data from Google Drive: {str(e)}")
    
    def refresh_data(self):
        """Refresh data from external source"""
        if self.source_type == "gdrive":
            print("Refreshing data from Google Drive...")
            self.df = self._load_from_gdrive(self.data_source)
            self._compute_metrics()
            self._create_metadata()
            self.last_refresh = datetime.now()
            print(f"✓ Data refreshed at {self.last_refresh}")
    
    def _create_metadata(self):
        """
        Create metadata summaries to avoid token limits.
        THIS IS CRITICAL for staying within rate limits.
        """
        self.metadata = {
            "total_records": len(self.df),
            "total_cost": float(self.df["cost"].sum()),
            "date_range": {
                "start": str(self.df["timestamp"].min()) if "timestamp" in self.df.columns else "N/A",
                "end": str(self.df["timestamp"].max()) if "timestamp" in self.df.columns else "N/A",
            },
            "providers": self.df["cloud_provider"].unique().tolist(),
            "regions": self.df["region"].unique().tolist() if "region" in self.df.columns else [],
            "avg_efficiency": float(self.df["efficiency_score"].mean()),
            "high_risk_count": int(len(self.df[self.df["risk_level"] == "HIGH"])),
            "data_source": self.source_type,
            "last_refresh": str(self.last_refresh),
        }
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Return metadata summary (lightweight, avoids token limits).
        Agents should ALWAYS call this FIRST before requesting detailed data.
        """
        return self.metadata
    
    # ------------------------------------------------------------------
    # INTERNAL: METRICS
    # ------------------------------------------------------------------
    def _compute_metrics(self) -> None:
        """Compute derived metrics"""
        required_cols = ['cpu_usage', 'memory_usage', 'utilization', 'cost']
        for col in required_cols:
            if col not in self.df.columns:
                self.df[col] = 0
        
        self.df[required_cols] = self.df[required_cols].fillna(0)
        
        # Calculate efficiency score (0-100)
        self.df["efficiency_score"] = (
            self.df["cpu_usage"] * 0.4
            + self.df["memory_usage"] * 0.4
            + self.df["utilization"] * 0.2
        )
        
        # Calculate waste amount
        self.df["waste_amount"] = self.df.apply(
            lambda r: r["cost"] * (1 - r["efficiency_score"] / 100)
            if r["efficiency_score"] < 70
            else 0,
            axis=1,
        )
        
        # Calculate risk level
        self.df["risk_level"] = self.df.apply(self._calculate_risk, axis=1)
    
    def _calculate_risk(self, row: pd.Series) -> str:
        """Calculate risk level"""
        cpu = row.get('cpu_usage', 0)
        memory = row.get('memory_usage', 0)
        
        if cpu > 85 or memory > 85:
            return "HIGH"
        elif cpu > 70 or memory > 70:
            return "MEDIUM"
        else:
            return "LOW"
    
    # ------------------------------------------------------------------
    # TOKEN-CONSCIOUS TOOL IMPLEMENTATIONS
    # ------------------------------------------------------------------
    
    def get_resources(
        self,
        provider: Optional[str] = None,
        min_efficiency: Optional[float] = None,
        max_efficiency: Optional[float] = None,
        risk_level: Optional[str] = None,
        limit: int = 50,  # REDUCED from 100 to save tokens
    ) -> Dict[str, Any]:
        """
        Get filtered resources with AGGRESSIVE token management.
        Default limit reduced to 50 records.
        """
        data = self.df.copy()
        
        if provider:
            data = data[data["cloud_provider"].str.upper() == provider.upper()]
        
        if min_efficiency is not None:
            data = data[data["efficiency_score"] >= min_efficiency]
        
        if max_efficiency is not None:
            data = data[data["efficiency_score"] <= max_efficiency]
        
        if risk_level:
            data = data[data["risk_level"] == risk_level.upper()]
        
        total_matches = len(data)
        data_limited = data.head(limit)
        
        # Return minimal data structure
        return {
            "records": int(total_matches),
            "returned": int(len(data_limited)),
            "total_cost": float(data["cost"].sum()),
            "total_waste": float(data["waste_amount"].sum()),
            "avg_efficiency": float(data["efficiency_score"].mean()) if len(data) > 0 else 0,
            "sample": data_limited[["cloud_provider", "cost", "efficiency_score", "risk_level"]].to_dict("records"),
            "truncated": total_matches > limit,
        }
    
    def provider_summary(self) -> Dict[str, Any]:
        """
        Provider summary (aggregated only - minimal tokens).
        """
        summary = {}
        
        for provider in self.df["cloud_provider"].unique():
            subset = self.df[self.df["cloud_provider"] == provider]
            
            summary[provider] = {
                "resource_count": int(len(subset)),
                "total_cost": float(subset["cost"].sum()),
                "avg_efficiency": float(subset["efficiency_score"].mean()),
                "total_waste": float(subset["waste_amount"].sum()),
                "waste_percentage": float(
                    (subset["waste_amount"].sum() / subset["cost"].sum() * 100)
                    if subset["cost"].sum() > 0 else 0
                ),
                "high_risk_count": int(len(subset[subset["risk_level"] == "HIGH"])),
                "medium_risk_count": int(len(subset[subset["risk_level"] == "MEDIUM"])),
            }
        
        return summary
    
    def underutilized_resources(
        self, 
        efficiency_threshold: float = 50,
        limit_per_provider: int = 5  # REDUCED from 10 to save tokens
    ) -> Dict[str, Any]:
        """
        Underutilized resources with MINIMAL data return.
        Only returns top 5 per provider.
        """
        underutilized = self.df[
            self.df["efficiency_score"] < efficiency_threshold
        ]
        
        by_provider = {}
        for provider in underutilized["cloud_provider"].unique():
            provider_data = underutilized[underutilized["cloud_provider"] == provider]
            provider_data_sorted = provider_data.nlargest(limit_per_provider, "waste_amount")
            
            # MINIMAL resource info
            resources_list = []
            for _, row in provider_data_sorted.iterrows():
                resources_list.append({
                    "provider": row.get("cloud_provider", "Unknown"),
                    "cost": float(row.get("cost", 0)),
                    "efficiency": float(row.get("efficiency_score", 0)),
                    "waste": float(row.get("waste_amount", 0)),
                })
            
            by_provider[provider] = {
                "count": int(len(provider_data)),
                "total_waste": float(provider_data["waste_amount"].sum()),
                "top_wasters": resources_list
            }
        
        return {
            "threshold": efficiency_threshold,
            "total_count": int(len(underutilized)),
            "total_waste": float(underutilized["waste_amount"].sum()),
            "potential_savings": float(underutilized["waste_amount"].sum() * 0.7),
            "by_provider": by_provider,
        }
    
    def performance_risks(
        self, 
        utilization_threshold: float = 80,
        limit: int = 10  # REDUCED from 20 to save tokens
    ) -> Dict[str, Any]:
        """
        Performance risks with MINIMAL data return.
        Only returns top 10 critical resources.
        """
        at_risk = self.df[
            (self.df["cpu_usage"] > utilization_threshold) |
            (self.df["memory_usage"] > utilization_threshold)
        ]
        
        at_risk_sorted = at_risk.sort_values(
            by=["cpu_usage", "memory_usage"], 
            ascending=False
        ).head(limit)
        
        # MINIMAL critical resource info
        critical = []
        for _, row in at_risk_sorted.iterrows():
            critical.append({
                "provider": row.get("cloud_provider", "Unknown"),
                "cpu": float(row.get("cpu_usage", 0)),
                "memory": float(row.get("memory_usage", 0)),
                "risk": row.get("risk_level", "UNKNOWN")
            })
        
        return {
            "threshold": utilization_threshold,
            "total_at_risk": int(len(at_risk)),
            "high_risk": int(len(at_risk[at_risk["risk_level"] == "HIGH"])),
            "medium_risk": int(len(at_risk[at_risk["risk_level"] == "MEDIUM"])),
            "top_critical": critical,
        }
    
    def cost_breakdown(self) -> Dict[str, Any]:
        """
        Cost breakdown (aggregated only - NO raw records).
        """
        total_cost = float(self.df["cost"].sum())
        
        breakdown = {
            "total_cost": total_cost,
            "total_waste": float(self.df["waste_amount"].sum()),
            "by_provider": {},
            "top_5_spenders": [],  # REDUCED from 10 to 5
        }
        
        # By provider
        for provider in self.df["cloud_provider"].unique():
            provider_data = self.df[self.df["cloud_provider"] == provider]
            breakdown["by_provider"][provider] = {
                "cost": float(provider_data["cost"].sum()),
                "percentage": float(provider_data["cost"].sum() / total_cost * 100) if total_cost > 0 else 0,
            }
        
        # Top 5 spenders (MINIMAL info)
        top_resources = self.df.nlargest(5, "cost")
        for idx, row in top_resources.iterrows():
            breakdown["top_5_spenders"].append({
                "provider": str(row.get("cloud_provider", "Unknown")),
                "cost": float(row.get("cost", 0)),
                "efficiency": float(row.get("efficiency_score", 0)),
            })
        
        return breakdown