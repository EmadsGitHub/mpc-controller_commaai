#!/usr/bin/env python3
"""
Small test of the MPC auto-tuner to verify parameter replacement works.
"""

import sys
sys.path.append('.')
from mpc_auto_tuner import MPCAutoTuner, ParameterSet

def test_parameter_replacement():
    """Test that parameter replacement works correctly."""
    
    print("Testing parameter replacement...")
    
    # Create tuner instance
    tuner = MPCAutoTuner(num_trials=1)
    
    # Create test parameters
    test_params = ParameterSet(
        Q=1234.5,
        R=67.8,
        jerk_weight=9876.5,
        horizon=15,
        max_iterations=150
    )
    
    print(f"Test parameters:")
    print(f"  Q={test_params.Q}")
    print(f"  R={test_params.R}")
    print(f"  jerk_weight={test_params.jerk_weight}")
    print(f"  horizon={test_params.horizon}")
    print(f"  max_iterations={test_params.max_iterations}")
    
    # Update MPC parameters
    tuner.update_mpc_params(test_params)
    
    # Read the updated file to verify
    with open("controllers/mpc.py", "r") as f:
        content = f.read()
    
    # Check if parameters were updated correctly
    lines = content.split('\n')
    for line in lines[40:60]:  # Check around where parameters are defined
        if 'self.horizon' in line or 'self.Q' in line or 'self.R' in line or 'self.jerk_weight' in line or 'self.max_iterations' in line:
            print(f"  {line.strip()}")
    
    print("Parameter replacement test complete!")

if __name__ == "__main__":
    test_parameter_replacement()