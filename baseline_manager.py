"""
Baseline Manager - Calculate and maintain baseline metrics from good model
"""
import pandas as pd
import json
import os
from datetime import datetime
from typing import Dict, Optional

BASELINE_FILE = "baseline_metrics.json"
LOG_FILE = os.path.join("logs", "prediction_logs.csv")

class BaselineManager:
    """Manages baseline metrics calculation and storage"""
    
    def __init__(self):
        self.baseline = self.load_baseline()
    
    def calculate_baseline_from_logs(self, min_predictions: int = 5) -> Optional[Dict]:
        """
        Calculate baseline metrics from good model predictions in logs
        
        Args:
            min_predictions: Minimum number of predictions required
            
        Returns:
            Dictionary with baseline metrics or None if insufficient data
        """
        if not os.path.exists(LOG_FILE):
            print(f"Log file not found: {LOG_FILE}")
            return None
        
        try:
            df = pd.read_csv(LOG_FILE)
            
            # Filter for good model predictions only
            if 'model_type' in df.columns:
                good_df = df[df['model_type'] == 'good']
            else:
                # If no model_type column, use all data
                good_df = df
            
            if len(good_df) < min_predictions:
                print(f"Insufficient good model predictions: {len(good_df)} < {min_predictions}")
                return None
            
            # Calculate baseline metrics
            baseline = {
                "avg_confidence": float(good_df['confidence'].mean()),
                "std_confidence": float(good_df['confidence'].std()),
                "min_confidence": float(good_df['confidence'].min()),
                "max_confidence": float(good_df['confidence'].max()),
                "avg_latency": float(good_df['latency'].mean()),
                "std_latency": float(good_df['latency'].std()),
                "prediction_count": len(good_df),
                "last_updated": datetime.now().isoformat(),
                "model_type": "good"
            }
            
            print(f"✅ Baseline calculated from {len(good_df)} good model predictions")
            print(f"   Avg Confidence: {baseline['avg_confidence']:.2%}")
            print(f"   Avg Latency: {baseline['avg_latency']*1000:.2f}ms")
            
            return baseline
            
        except Exception as e:
            print(f"Error calculating baseline: {e}")
            return None
    
    def load_baseline(self) -> Optional[Dict]:
        """Load baseline from JSON file"""
        if os.path.exists(BASELINE_FILE):
            try:
                with open(BASELINE_FILE, 'r') as f:
                    baseline = json.load(f)
                print(f"✅ Loaded baseline from {BASELINE_FILE}")
                return baseline
            except Exception as e:
                print(f"Error loading baseline: {e}")
                return None
        return None
    
    def save_baseline(self, baseline: Dict) -> bool:
        """Save baseline to JSON file"""
        try:
            with open(BASELINE_FILE, 'w') as f:
                json.dump(baseline, indent=2, fp=f)
            print(f"✅ Saved baseline to {BASELINE_FILE}")
            return True
        except Exception as e:
            print(f"Error saving baseline: {e}")
            return False
    
    def update_baseline(self, force: bool = False) -> Optional[Dict]:
        """
        Update baseline from logs
        
        Args:
            force: Force update even if baseline exists
            
        Returns:
            Updated baseline or None
        """
        # Only update if no baseline exists or force=True
        if self.baseline is not None and not force:
            print("Baseline already exists. Use force=True to recalculate.")
            return self.baseline
        
        baseline = self.calculate_baseline_from_logs()
        if baseline:
            self.baseline = baseline
            self.save_baseline(baseline)
        return baseline
    
    def get_baseline(self) -> Optional[Dict]:
        """Get current baseline, calculate if doesn't exist"""
        if self.baseline is None:
            self.baseline = self.update_baseline()
        return self.baseline
    
    def calculate_degradation(self, current_metrics: Dict) -> Dict:
        """
        Calculate degradation score comparing current metrics to baseline
        
        Args:
            current_metrics: Dict with avg_confidence, avg_latency, psi_score
            
        Returns:
            Dict with degradation scores and overall degradation
        """
        baseline = self.get_baseline()
        
        if baseline is None:
            return {
                "overall_degradation": 0.0,
                "confidence_drop": 0.0,
                "psi_increase": 0.0,
                "risk_level": "UNKNOWN",
                "message": "No baseline available"
            }
        
        # Get baseline and current values
        baseline_conf = baseline.get('avg_confidence', 0.8)
        current_conf = current_metrics.get('avg_confidence', 0.0)
        
        baseline_psi = 0.0  # Baseline PSI is 0 (no drift from itself)
        current_psi = current_metrics.get('psi_score', 0.0)
        
        # Calculate degradation components (CRITICAL FIX)
        # Confidence drop: how much confidence decreased from baseline
        confidence_drop = max(0, baseline_conf - current_conf)
        
        # PSI increase: how much drift increased from baseline
        psi_increase = max(0, current_psi - baseline_psi)
        
        # Overall degradation score (weighted)
        overall_degradation = (
            0.6 * confidence_drop +
            0.4 * psi_increase
        )
        
        # Determine risk level based on degradation (UPDATED THRESHOLDS)
        if overall_degradation > 0.25:
            risk_level = "HIGH"
        elif overall_degradation > 0.12:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        return {
            "overall_degradation": float(overall_degradation),
            "confidence_drop": float(confidence_drop),
            "psi_increase": float(psi_increase),
            "risk_level": risk_level,
            "baseline": {
                "avg_confidence": baseline_conf,
                "psi_score": baseline_psi
            },
            "current": {
                "avg_confidence": current_conf,
                "psi_score": current_psi
            }
        }

# Global instance
baseline_manager = BaselineManager()
