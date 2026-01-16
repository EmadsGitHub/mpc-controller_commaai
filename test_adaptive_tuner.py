#!/usr/bin/env python3
"""
Quick test of the adaptive MPC auto-tuner with minimal trials.
"""

import sys
sys.path.append('.')
from mpc_auto_tuner import MPCAutoTuner

def test_adaptive():
    """Test the adaptive tuner with 5 trials."""
    
    print("Testing Adaptive MPC Auto-Tuner")
    print("="*60)
    print("Running 5 trials: 3 random + 2 adaptive")
    print("="*60)
    
    # Create tuner with minimal trials
    tuner = MPCAutoTuner(
        num_trials=5,
        data_files=["./data/00000.csv"],
        results_dir="tuning_results_test",
        exploration_rate=0.0,  # No random exploration after initial phase
        initial_random_trials=3
    )
    
    tuner.run_tuning()
    
    print("\nTest complete!")

if __name__ == "__main__":
    test_adaptive()
