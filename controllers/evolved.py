"""
Evolved controller using parameters found by genetic algorithm.
Load parameters from evolved_params.npy
"""
from . import BaseController
import numpy as np
import os

class Controller(BaseController):
    """
    Controller with evolved parameters from genetic algorithm
    """
    def __init__(self):
        # Load evolved parameters
        param_file = os.path.join(os.path.dirname(__file__), '..', 'evolved_params.npy')
        if os.path.exists(param_file):
            self.params = np.load(param_file)
        else:
            # Default parameters if file doesn't exist
            self.params = np.array([0.195, 0.100, -0.053, -0.1, 0.01, 0.05])
        
        self.error_integral = 0
        self.prev_error = 0
    
    def update(self, target_lataccel, current_lataccel, state, future_plan):
        error = target_lataccel - current_lataccel
        self.error_integral += error
        error_diff = error - self.prev_error
        self.prev_error = error
        
        # Extract parameters
        p, i, d, roll_gain, speed_gain, future_weight = self.params[:6]
        
        # PID terms
        pid_term = p * error + i * self.error_integral + d * error_diff
        
        # State compensation
        roll_comp = roll_gain * state.roll_lataccel
        speed_factor = 1.0 + speed_gain * state.v_ego
        
        # Future lookahead
        future_error = 0
        if len(future_plan.lataccel) > 10:
            future_error = future_plan.lataccel[10] - current_lataccel
        future_term = future_weight * future_error
        
        return speed_factor * (pid_term + roll_comp + future_term)
    
    def reset(self):
        """Reset internal state (called between rollouts)"""
        self.error_integral = 0
        self.prev_error = 0
