#!/usr/bin/env python3
"""
MPC Auto-Tuner with Random Search
Automatically finds optimal MPC parameters by testing random combinations.
"""

import os
import sys
import json
import time
import random
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from skopt import Optimizer
from skopt.space import Real, Integer

@dataclass
class ParameterSet:
    """Container for MPC parameters"""
    Q: float
    R: float
    jerk_weight: float
    horizon: int
    max_iterations: int = 100

@dataclass
class PerformanceMetrics:
    """Container for performance results"""
    total_cost: float
    lataccel_cost: float
    jerk_cost: float
    avg_steering: float
    max_steering: float
    optimization_failures: int
    runtime_seconds: float

class MPCAutoTuner:
    """
    Automatic MPC parameter tuner using adaptive optimization.
    Uses random exploration initially, then learns from results to select better parameters.
    """
    
    def __init__(self, 
                 num_trials: int = 50,
                 data_files: List[str] = None,
                 results_dir: str = "tuning_results",
                 exploration_rate: float = 0.2,
                 initial_random_trials: int = 5,
                 baseline_params: Optional[ParameterSet] = None,
                 variation_factor: float = 0.4):
        """
        Initialize the auto-tuner.
        
        Args:
            num_trials: Number of parameter combinations to test
            data_files: List of CSV files to test on (for robustness)
            results_dir: Directory to save results
            exploration_rate: Probability of random exploration (0.2 = 20%)
            initial_random_trials: Number of initial trials before adaptation
            baseline_params: Starting point for initial trials (if None, uses random)
            variation_factor: How much to vary from baseline (0.4 = ±40% for weights)
        """
        self.num_trials = num_trials
        self.results_dir = results_dir
        self.results = []
        self.exploration_rate = exploration_rate
        self.initial_random_trials = initial_random_trials
        self.baseline_params = baseline_params
        self.variation_factor = variation_factor
        
        # Default to first data file if none specified
        if data_files is None:
            data_files = ["./data/00000.csv"]
        self.data_files = data_files
        
        # Parameter ranges (log-scale for weights, linear for others)
        self.param_ranges = {
            'Q': (10, 100000),           # Tracking error weight
            'R': (1, 10000),             # Control effort weight  
            'jerk_weight': (10, 100000), # Jerk penalty weight
            'horizon': (5, 15),          # Prediction horizon steps (capped at 15 to avoid timeouts)
            'max_iterations': (50, 200)  # Optimizer iterations
        }
        
        # Bayesian optimization components
        self.predictor = None  # Keep for backward compatibility
        self.scaler = StandardScaler()
        self.best_cost_so_far = float('inf')
        
        # Define search space for Bayesian optimization (log-scale for weights)
        self.search_space = [
            Real(np.log(self.param_ranges['Q'][0]), np.log(self.param_ranges['Q'][1]), 
                 name='log_Q', prior='uniform'),
            Real(np.log(self.param_ranges['R'][0]), np.log(self.param_ranges['R'][1]), 
                 name='log_R', prior='uniform'),
            Real(np.log(self.param_ranges['jerk_weight'][0]), np.log(self.param_ranges['jerk_weight'][1]), 
                 name='log_jerk_weight', prior='uniform'),
            Integer(self.param_ranges['horizon'][0], self.param_ranges['horizon'][1], 
                    name='horizon'),
            Integer(self.param_ranges['max_iterations'][0], self.param_ranges['max_iterations'][1], 
                    name='max_iterations')
        ]
        
        # Store optimization history for Bayesian optimizer
        self.bayesian_X = []  # Parameter history
        self.bayesian_y = []  # Cost history
        self.bayesian_optimizer = None  # Persistent optimizer instance
        
        # Counters for adaptive strategy
        self.bayesian_trials_count = 0
        self.trials_since_improvement = 0
        
        # Create results directory
        os.makedirs(results_dir, exist_ok=True)
        
        print(f"Bayesian MPC Auto-Tuner initialized")
        print(f"   Total trials: {num_trials}")
        print(f"   Initial trials: {initial_random_trials} ({'baseline variations' if baseline_params else 'random exploration'})")
        print(f"   Exploration: Automatic (Bayesian Expected Improvement)")
        print(f"   Data files: {len(self.data_files)}")
        print(f"   Results dir: {results_dir}")
        print(f"   Horizon range: {self.param_ranges['horizon'][0]}-{self.param_ranges['horizon'][1]} (capped to prevent timeouts)")
        
        if baseline_params:
            print(f"\n   Baseline parameters provided:")
            print(f"     Q={baseline_params.Q:.1f}, R={baseline_params.R:.1f}, jerk={baseline_params.jerk_weight:.1f}")
            print(f"     horizon={baseline_params.horizon}, max_iter={baseline_params.max_iterations}")
            print(f"   Initial trials will vary ±{variation_factor*100:.0f}% around baseline")
    
    def generate_random_params(self) -> ParameterSet:
        """Generate a random parameter set within defined ranges."""
        
        # Use log-uniform distribution for weights (they span orders of magnitude)
        Q = np.exp(np.random.uniform(np.log(self.param_ranges['Q'][0]), 
                                   np.log(self.param_ranges['Q'][1])))
        R = np.exp(np.random.uniform(np.log(self.param_ranges['R'][0]), 
                                   np.log(self.param_ranges['R'][1])))
        jerk_weight = np.exp(np.random.uniform(np.log(self.param_ranges['jerk_weight'][0]), 
                                             np.log(self.param_ranges['jerk_weight'][1])))
        
        # Use uniform distribution for discrete/bounded parameters
        horizon = np.random.randint(self.param_ranges['horizon'][0], 
                                  self.param_ranges['horizon'][1] + 1)
        max_iterations = np.random.randint(self.param_ranges['max_iterations'][0], 
                                         self.param_ranges['max_iterations'][1] + 1)
        
        return ParameterSet(
            Q=float(Q),
            R=float(R), 
            jerk_weight=float(jerk_weight),
            horizon=int(horizon),
            max_iterations=int(max_iterations)
        )
    
    def generate_variation_params(self, trial_index: int) -> ParameterSet:
        """
        Generate parameters as moderate variations around baseline.
        
        Args:
            trial_index: Which variation trial (0-4 for first 5 trials)
        
        Returns:
            ParameterSet with moderate variations from baseline
        """
        if self.baseline_params is None:
            # Fallback to random if no baseline
            return self.generate_random_params()
        
        # Use deterministic but varied random seed for reproducible variations
        np.random.seed(trial_index * 42 + 123)
        
        # For trial 0, use exact baseline
        if trial_index == 0:
            return ParameterSet(
                Q=self.baseline_params.Q,
                R=self.baseline_params.R,
                jerk_weight=self.baseline_params.jerk_weight,
                horizon=self.baseline_params.horizon,
                max_iterations=self.baseline_params.max_iterations
            )
        
        # For other trials, create variations
        # Weights: multiply by factor between (1-variation_factor) and (1+variation_factor)
        Q_factor = np.random.uniform(1 - self.variation_factor, 1 + self.variation_factor)
        R_factor = np.random.uniform(1 - self.variation_factor, 1 + self.variation_factor)
        jerk_factor = np.random.uniform(1 - self.variation_factor, 1 + self.variation_factor)
        
        Q = self.baseline_params.Q * Q_factor
        R = self.baseline_params.R * R_factor
        jerk_weight = self.baseline_params.jerk_weight * jerk_factor
        
        # Horizon: vary by ±2 steps
        horizon_variation = np.random.randint(-2, 3)  # -2 to +2
        horizon = int(np.clip(
            self.baseline_params.horizon + horizon_variation,
            self.param_ranges['horizon'][0],
            self.param_ranges['horizon'][1]
        ))
        
        # Max iterations: vary by ±20
        max_iter_variation = np.random.randint(-20, 21)  # -20 to +20
        max_iterations = int(np.clip(
            self.baseline_params.max_iterations + max_iter_variation,
            self.param_ranges['max_iterations'][0],
            self.param_ranges['max_iterations'][1]
        ))
        
        # Ensure weights stay within bounds
        Q = np.clip(Q, self.param_ranges['Q'][0], self.param_ranges['Q'][1])
        R = np.clip(R, self.param_ranges['R'][0], self.param_ranges['R'][1])
        jerk_weight = np.clip(jerk_weight, self.param_ranges['jerk_weight'][0], self.param_ranges['jerk_weight'][1])
        
        return ParameterSet(
            Q=float(Q),
            R=float(R),
            jerk_weight=float(jerk_weight),
            horizon=int(horizon),
            max_iterations=int(max_iterations)
        )
    
    def params_to_array(self, params: ParameterSet, use_log: bool = True) -> np.ndarray:
        """
        Convert parameter set to numpy array for model training.
        
        Args:
            params: ParameterSet to convert
            use_log: If True, use log scale for weights (better for prediction)
        
        Returns:
            Array of [log(Q), log(R), log(jerk_weight), horizon, max_iterations]
        """
        if use_log:
            return np.array([
                np.log(params.Q),
                np.log(params.R),
                np.log(params.jerk_weight),
                params.horizon,
                params.max_iterations
            ])
        else:
            return np.array([
                params.Q,
                params.R,
                params.jerk_weight,
                params.horizon,
                params.max_iterations
            ])
    
    def array_to_params(self, arr: np.ndarray, use_log: bool = True) -> ParameterSet:
        """
        Convert numpy array back to ParameterSet.
        
        Args:
            arr: Array of parameters
            use_log: If True, first 3 values are log-scale and need to be exponentiated
        
        Returns:
            ParameterSet object
        """
        if use_log:
            return ParameterSet(
                Q=float(np.exp(arr[0])),
                R=float(np.exp(arr[1])),
                jerk_weight=float(np.exp(arr[2])),
                horizon=int(np.round(arr[3])),
                max_iterations=int(np.round(arr[4]))
            )
        else:
            return ParameterSet(
                Q=float(arr[0]),
                R=float(arr[1]),
                jerk_weight=float(arr[2]),
                horizon=int(np.round(arr[3])),
                max_iterations=int(np.round(arr[4]))
            )
    
    def train_predictor(self) -> None:
        """Update Bayesian optimizer with latest results."""
        
        if len(self.results) < 3:
            print("   Not enough data for Bayesian optimization")
            return
        
        # Update Bayesian optimization history
        self.bayesian_X = []
        self.bayesian_y = []
        
        for result in self.results:
            params = ParameterSet(**result['params'])
            # Convert to log-scale array matching search_space
            param_array = [
                np.log(params.Q),
                np.log(params.R),
                np.log(params.jerk_weight),
                params.horizon,
                params.max_iterations
            ]
            self.bayesian_X.append(param_array)
            self.bayesian_y.append(result['metrics']['total_cost'])
        
        # Create or reinitialize persistent optimizer
        if self.bayesian_optimizer is None:
            self.bayesian_optimizer = Optimizer(
                dimensions=self.search_space,
                base_estimator='GP',
                acq_func='EI',  # Expected Improvement
                acq_func_kwargs={'xi': 0.01},  # Lower xi = more exploitation
                acq_optimizer='auto',
                random_state=None
            )
            print(f"   Initialized Bayesian optimizer with tuned acquisition function")
        
        # Update optimizer with all trials
        for x, y in zip(self.bayesian_X, self.bayesian_y):
            try:
                self.bayesian_optimizer.tell(x, y)
            except:
                pass  # Skip if point was already told
        
        # Report optimizer status
        best_cost = min(self.bayesian_y)
        print(f"   Bayesian optimizer updated with {len(self.results)} trials")
        print(f"   Best cost so far: {best_cost:.3f}")
    
    def generate_local_search_params(self, center_params: ParameterSet, radius: float = 0.15) -> ParameterSet:
        """Generate parameters near a promising point for fine-tuning."""
        
        # Convert center to log-scale
        center_log_Q = np.log(center_params.Q)
        center_log_R = np.log(center_params.R)
        center_log_jerk = np.log(center_params.jerk_weight)
        
        # Generate small random variations (normal distribution)
        Q = np.exp(center_log_Q + np.random.normal(0, radius * 0.5))
        R = np.exp(center_log_R + np.random.normal(0, radius * 0.5))
        jerk_weight = np.exp(center_log_jerk + np.random.normal(0, radius * 0.5))
        horizon = int(center_params.horizon + np.random.randint(-1, 2))
        max_iterations = int(center_params.max_iterations + np.random.randint(-10, 11))
        
        # Clip to valid ranges
        return ParameterSet(
            Q=float(np.clip(Q, self.param_ranges['Q'][0], self.param_ranges['Q'][1])),
            R=float(np.clip(R, self.param_ranges['R'][0], self.param_ranges['R'][1])),
            jerk_weight=float(np.clip(jerk_weight, self.param_ranges['jerk_weight'][0], self.param_ranges['jerk_weight'][1])),
            horizon=int(np.clip(horizon, self.param_ranges['horizon'][0], self.param_ranges['horizon'][1])),
            max_iterations=int(np.clip(max_iterations, self.param_ranges['max_iterations'][0], self.param_ranges['max_iterations'][1]))
        )
    
    def check_duplicate(self, suggested: list, min_distance: float = 0.05) -> bool:
        """Check if suggested parameters are too close to any previous trial."""
        for prev_x in self.bayesian_X:
            distances = []
            # Calculate normalized distance for each parameter
            for i in range(len(suggested)):
                if i < 3:  # Log-scale parameters (Q, R, jerk_weight)
                    param_name = ['Q', 'R', 'jerk_weight'][i]
                    log_range = np.log(self.param_ranges[param_name][1]) - np.log(self.param_ranges[param_name][0])
                    dist = abs(suggested[i] - prev_x[i]) / log_range
                else:  # Integer parameters (horizon, max_iterations)
                    param_name = ['horizon', 'max_iterations'][i-3]
                    int_range = self.param_ranges[param_name][1] - self.param_ranges[param_name][0]
                    dist = abs(suggested[i] - prev_x[i]) / int_range
                distances.append(dist)
            
            # Calculate Euclidean distance
            total_distance = np.sqrt(sum(d**2 for d in distances))
            if total_distance < min_distance:
                return True  # Is a duplicate
        return False  # Not a duplicate
    
    def generate_smart_params(self, num_candidates: int = 100) -> ParameterSet:
        """
        Generate parameter set using adaptive strategy.
        
        Uses Bayesian optimization with automatic switching to local search
        when appropriate. Includes duplicate detection and convergence handling.
        
        Returns:
            ParameterSet selected by adaptive strategy
        """
        
        if self.bayesian_optimizer is None or len(self.bayesian_X) < 3:
            # Fallback to random if not enough data
            print("   Not enough data for Bayesian optimization, using random")
            return self.generate_random_params()
        
        self.bayesian_trials_count += 1
        
        # Adaptive strategy selection
        # Check if we should do local search instead of Bayesian
        
        # Strategy 1: Every 4th trial, do local search around best result
        if self.bayesian_trials_count % 4 == 0:
            best_result = min(self.results, key=lambda x: x['metrics']['total_cost'])
            best_params = ParameterSet(**best_result['params'])
            print(f"   Strategy: Local search around best (cost={best_result['metrics']['total_cost']:.3f})")
            return self.generate_local_search_params(best_params, radius=0.12)
        
        # Strategy 2: If no improvement in recent trials, intensify local search
        if len(self.bayesian_y) >= 6:
            recent_best = min(self.bayesian_y[-5:])
            overall_best = min(self.bayesian_y)
            improvement = (overall_best - recent_best) / overall_best if overall_best > 0 else 0
            
            if improvement < 0.01:  # Less than 1% improvement in last 5 trials
                best_result = min(self.results, key=lambda x: x['metrics']['total_cost'])
                best_params = ParameterSet(**best_result['params'])
                print(f"   Strategy: Intensive local search (convergence detected)")
                return self.generate_local_search_params(best_params, radius=0.08)
        
        # Strategy 3: Use Bayesian optimization with duplicate detection
        try:
            max_attempts = 15
            suggested = None
            
            for attempt in range(max_attempts):
                # Ask optimizer for next point
                suggested = self.bayesian_optimizer.ask()
                
                # Check if it's a duplicate
                if not self.check_duplicate(suggested, min_distance=0.05):
                    break
                
                if attempt < max_attempts - 1:
                    # Tell optimizer this is a bad point to discourage duplicates
                    # Use a high cost to push it away
                    self.bayesian_optimizer.tell(suggested, max(self.bayesian_y) * 1.5)
            
            if suggested is None:
                print("   Could not find diverse point, using random")
                return self.generate_random_params()
            
            # Convert from log-scale back to actual parameters
            Q = np.exp(suggested[0])
            R = np.exp(suggested[1])
            jerk_weight = np.exp(suggested[2])
            horizon = int(suggested[3])
            max_iterations = int(suggested[4])
            
            # Estimate potential improvement
            current_best = min(self.bayesian_y)
            
            # Get GP model's prediction at the suggested point
            try:
                gp_model = self.bayesian_optimizer.models[-1]
                predicted_cost_mean, predicted_std = gp_model.predict([suggested], return_std=True)
                predicted_cost = predicted_cost_mean[0]
                uncertainty = predicted_std[0]
                
                if predicted_cost < current_best:
                    predicted_improvement = ((current_best - predicted_cost) / current_best * 100)
                    print(f"   Bayesian optimizer suggests (exploitation)")
                    print(f"   Expected improvement: {predicted_improvement:.1f}% (uncertainty: ±{uncertainty:.2f})")
                else:
                    print(f"   Bayesian optimizer suggests (exploration)")
                    print(f"   High uncertainty region (uncertainty: ±{uncertainty:.2f})")
            except:
                print(f"   Bayesian optimizer suggests next point")
            
            return ParameterSet(
                Q=float(Q),
                R=float(R),
                jerk_weight=float(jerk_weight),
                horizon=int(horizon),
                max_iterations=int(max_iterations)
            )
            
        except Exception as e:
            print(f"   Bayesian optimization failed: {e}, using random fallback")
            return self.generate_random_params()
    
    def update_mpc_params(self, params: ParameterSet) -> None:
        """Update the MPC controller with new parameters."""
        
        # Read current MPC file
        with open("controllers/mpc.py", "r") as f:
            content = f.read()
        
        # Replace parameter values using regex for more robust replacement
        import re
        
        # Replace each parameter using regex to match the full line
        content = re.sub(r'self\.horizon = \d+', f'self.horizon = {params.horizon}', content)
        content = re.sub(r'self\.Q = [\d.]+', f'self.Q = {params.Q:.1f}', content)
        content = re.sub(r'self\.R = [\d.]+', f'self.R = {params.R:.1f}', content)
        content = re.sub(r'self\.jerk_weight\s*=\s*[\d.]+', f'self.jerk_weight = {params.jerk_weight:.1f}', content)
        
        # Scale max_iterations based on horizon to prevent excessive computation time
        # Larger horizons need more iterations but we cap it to avoid timeouts
        scaled_max_iter = min(params.max_iterations, max(50, 200 - (params.horizon - 5) * 10))
        content = re.sub(r'self\.max_iterations = \d+', f'self.max_iterations = {scaled_max_iter}', content)
        
        # Write updated file
        with open("controllers/mpc.py", "w") as f:
            f.write(content)
    
    def run_simulation(self, data_file: str, params: ParameterSet = None) -> Optional[Dict]:
        """Run a single simulation and extract performance metrics."""
        
        try:
            # Run tinyphysics with MPC controller
            cmd = [
                "python", "tinyphysics.py",
                "--model_path", "./models/tinyphysics.onnx",
                "--data_path", data_file,
                "--controller", "mpc"
            ]
            
            # Adaptive timeout based on horizon size (larger horizons need more time)
            base_timeout = 120
            if params is not None:
                # Add extra time for larger horizons: +10s per horizon step above 10
                extra_time = max(0, (params.horizon - 10) * 10)
                timeout = base_timeout + extra_time
            else:
                timeout = base_timeout
            
            start_time = time.time()
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            runtime = time.time() - start_time
            
            if result.returncode != 0:
                print(f"Simulation failed: {result.stderr}")
                return None
            
            # Parse output for performance metrics
            output_lines = result.stdout.strip().split('\n')
            
            # Look for cost metrics in output
            total_cost = None
            lataccel_cost = None
            jerk_cost = None
            
            for line in output_lines:
                if "total_cost:" in line:
                    total_cost = float(line.split("total_cost:")[1].strip())
                elif "lataccel_cost:" in line:
                    lataccel_cost = float(line.split("lataccel_cost:")[1].strip())
                elif "jerk_cost:" in line:
                    jerk_cost = float(line.split("jerk_cost:")[1].strip())
            
            # If we can't parse costs from output, return None
            if total_cost is None:
                print(f"Could not parse costs from simulation output")
                return None
            
            return {
                'total_cost': total_cost,
                'lataccel_cost': lataccel_cost or 0.0,
                'jerk_cost': jerk_cost or 0.0,
                'runtime_seconds': runtime,
                'success': True
            }
            
        except subprocess.TimeoutExpired:
            timeout_msg = f"Simulation timed out (timeout={timeout}s)"
            if params is not None:
                timeout_msg += f" with horizon={params.horizon}"
            print(timeout_msg)
            return None
        except Exception as e:
            print(f"Simulation error: {e}")
            return None
    
    def evaluate_params(self, params: ParameterSet) -> Optional[PerformanceMetrics]:
        """Evaluate a parameter set across all data files."""
        
        # Update MPC with new parameters
        self.update_mpc_params(params)
        
        # Run simulations on all data files
        results = []
        for data_file in self.data_files:
            sim_result = self.run_simulation(data_file, params)
            if sim_result is not None:
                results.append(sim_result)
        
        if not results:
            return None
        
        # Aggregate results across files
        total_costs = [r['total_cost'] for r in results]
        lataccel_costs = [r['lataccel_cost'] for r in results]
        jerk_costs = [r['jerk_cost'] for r in results]
        runtimes = [r['runtime_seconds'] for r in results]
        
        return PerformanceMetrics(
            total_cost=np.mean(total_costs),
            lataccel_cost=np.mean(lataccel_costs),
            jerk_cost=np.mean(jerk_costs),
            avg_steering=0.0,  # TODO: Extract from simulation
            max_steering=0.0,  # TODO: Extract from simulation  
            optimization_failures=len(self.data_files) - len(results),
            runtime_seconds=np.mean(runtimes)
        )
    
    def run_tuning(self) -> None:
        """Run the complete adaptive parameter tuning process."""
        
        print(f"\nStarting Bayesian MPC parameter tuning...")
        print(f"   Phase 1: {self.initial_random_trials} successful baseline variation trials")
        print(f"   Phase 2: {self.num_trials - self.initial_random_trials} successful Bayesian optimization trials")
        print(f"   Note: Failed trials (timeouts, errors) will be retried and don't count toward the total")
        print(f"   Bayesian optimizer uses Gaussian Process with Expected Improvement")
        print(f"   Exploration is automatic - no random trials needed")
        
        best_cost = float('inf')
        best_params = None
        initial_best_cost = None
        
        successful_trials = 0
        total_attempts = 0
        
        while successful_trials < self.num_trials:
            total_attempts += 1
            print(f"\n{'='*60}")
            print(f"Attempt {total_attempts} | Successful trials: {successful_trials}/{self.num_trials}")
            
            # Determine which phase we're in based on successful trials
            in_initial_phase = successful_trials < self.initial_random_trials
            
            # Decide whether to use random or smart parameter selection
            # With Bayesian optimization, we don't need random exploration (EI handles it)
            use_random = (in_initial_phase or 
                         len(self.bayesian_X) < 3)  # Only use random if not enough data for Bayesian
            
            if use_random:
                if in_initial_phase:
                    if self.baseline_params is not None:
                        print(f"   Strategy: Baseline variation (trial {successful_trials + 1}/{self.initial_random_trials})")
                        params = self.generate_variation_params(successful_trials)
                    else:
                        print(f"   Strategy: Random exploration (initial phase)")
                        params = self.generate_random_params()
                else:
                    # Fallback to random only if Bayesian optimizer doesn't have enough data
                    print(f"   Strategy: Random exploration (fallback - not enough data for Bayesian)")
                    params = self.generate_random_params()
            else:
                print(f"   Strategy: Bayesian optimization (Gaussian Process + EI)")
                params = self.generate_smart_params(num_candidates=100)
            
            print(f"   Parameters: Q={params.Q:.1f}, R={params.R:.1f}, jerk={params.jerk_weight:.1f}")
            
            # Calculate scaled max_iterations for display
            scaled_max_iter = min(params.max_iterations, max(50, 200 - (params.horizon - 5) * 10))
            horizon_info = f"horizon={params.horizon}"
            if scaled_max_iter != params.max_iterations:
                horizon_info += f" (scaled max_iter: {params.max_iterations}→{scaled_max_iter})"
            
            print(f"               {horizon_info}, max_iter={params.max_iterations}")
            
            # Evaluate performance
            metrics = self.evaluate_params(params)
            
            if metrics is not None:
                # Trial succeeded - increment successful trial counter
                successful_trials += 1
                
                # Store results
                result = {
                    'trial': successful_trials,  # Use successful_trials, not total_attempts
                    'attempt': total_attempts,  # Track which attempt this was
                    'params': params.__dict__,
                    'metrics': metrics.__dict__,
                    'strategy': 'baseline' if (use_random and in_initial_phase) else ('random' if use_random else 'bayesian'),
                    'timestamp': time.time()
                }
                self.results.append(result)
                
                # Update best cost tracking
                if metrics.total_cost < best_cost:
                    improvement = ((best_cost - metrics.total_cost) / best_cost * 100) if best_cost < float('inf') else 0
                    best_cost = metrics.total_cost
                    best_params = params
                    self.best_cost_so_far = best_cost
                    print(f"   Result: SUCCESS! NEW BEST! Cost = {metrics.total_cost:.3f}")
                    if improvement > 0:
                        print(f"           Improvement: {improvement:.1f}% better than previous best")
                else:
                    diff = ((metrics.total_cost - best_cost) / best_cost * 100)
                    print(f"   Result: SUCCESS! Cost = {metrics.total_cost:.3f} ({diff:+.1f}% vs best)")
                
                # Track improvement from initial random phase
                if successful_trials == self.initial_random_trials:
                    initial_best_cost = best_cost
                    print(f"\n   --- End of random exploration phase ---")
                    print(f"   Best cost from random search: {initial_best_cost:.3f}")
                
                # Update Bayesian optimizer after initial trials
                if successful_trials == self.initial_random_trials:
                    print(f"\n   Initializing Bayesian optimizer...")
                    self.train_predictor()
                elif successful_trials > self.initial_random_trials and (successful_trials - self.initial_random_trials) % 3 == 0:
                    # Update every 3 Bayesian trials
                    print(f"   Updating Bayesian optimizer with new data...")
                    self.train_predictor()
                
                # Save intermediate results
                self.save_results()
                
            else:
                print(f"   Result: Trial FAILED (timeout or error) - will retry with new parameters")
                print(f"   This attempt does not count toward the {self.num_trials} successful trials required")
        
        print(f"\n{'='*60}")
        print(f"\nTuning complete!")
        print(f"   Successful trials: {successful_trials}/{self.num_trials}")
        print(f"   Total attempts: {total_attempts}")
        if total_attempts > successful_trials:
            failed_count = total_attempts - successful_trials
            print(f"   Failed attempts (retried): {failed_count}")
        
        if best_params:
            print(f"\nBest parameters found:")
            print(f"   Q = {best_params.Q:.1f}")
            print(f"   R = {best_params.R:.1f}") 
            print(f"   jerk_weight = {best_params.jerk_weight:.1f}")
            print(f"   horizon = {best_params.horizon}")
            print(f"   max_iterations = {best_params.max_iterations}")
            print(f"\nPerformance:")
            print(f"   Best total cost: {best_cost:.3f}")
            
            if initial_best_cost is not None:
                adaptive_improvement = ((initial_best_cost - best_cost) / initial_best_cost * 100)
                print(f"   Improvement over random search: {adaptive_improvement:.1f}%")
            
            # Apply best parameters to MPC
            self.update_mpc_params(best_params)
            print(f"\nApplied best parameters to controllers/mpc.py")
        
        # Generate final analysis
        self.analyze_results()
    
    def save_results(self) -> None:
        """Save current results to JSON file."""
        results_file = os.path.join(self.results_dir, "tuning_results.json")
        with open(results_file, "w") as f:
            json.dump(self.results, f, indent=2)
    
    def analyze_results(self) -> None:
        """Generate analysis plots and summary statistics."""
        
        if not self.results:
            print("No results to analyze")
            return
        
        print(f"\nGenerating analysis...")
        
        # Extract data for plotting
        trials = [r['trial'] for r in self.results]
        costs = [r['metrics']['total_cost'] for r in self.results]
        Q_values = [r['params']['Q'] for r in self.results]
        R_values = [r['params']['R'] for r in self.results]
        jerk_weights = [r['params']['jerk_weight'] for r in self.results]
        horizons = [r['params']['horizon'] for r in self.results]
        
        # Create analysis plots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('MPC Parameter Tuning Results', fontsize=16)
        
        # 1. Cost over trials
        axes[0, 0].plot(trials, costs, 'b-', alpha=0.7)
        axes[0, 0].scatter(trials, costs, c=costs, cmap='viridis', s=20)
        axes[0, 0].set_xlabel('Trial')
        axes[0, 0].set_ylabel('Total Cost')
        axes[0, 0].set_title('Cost vs Trial')
        axes[0, 0].grid(True)
        
        # 2. Cost vs Q
        axes[0, 1].scatter(Q_values, costs, c=costs, cmap='viridis', alpha=0.7)
        axes[0, 1].set_xlabel('Q (Tracking Weight)')
        axes[0, 1].set_ylabel('Total Cost')
        axes[0, 1].set_title('Cost vs Q')
        axes[0, 1].set_xscale('log')
        axes[0, 1].grid(True)
        
        # 3. Cost vs R  
        axes[0, 2].scatter(R_values, costs, c=costs, cmap='viridis', alpha=0.7)
        axes[0, 2].set_xlabel('R (Control Weight)')
        axes[0, 2].set_ylabel('Total Cost')
        axes[0, 2].set_title('Cost vs R')
        axes[0, 2].set_xscale('log')
        axes[0, 2].grid(True)
        
        # 4. Cost vs jerk_weight
        axes[1, 0].scatter(jerk_weights, costs, c=costs, cmap='viridis', alpha=0.7)
        axes[1, 0].set_xlabel('Jerk Weight')
        axes[1, 0].set_ylabel('Total Cost')
        axes[1, 0].set_title('Cost vs Jerk Weight')
        axes[1, 0].set_xscale('log')
        axes[1, 0].grid(True)
        
        # 5. Cost vs horizon
        axes[1, 1].scatter(horizons, costs, c=costs, cmap='viridis', alpha=0.7)
        axes[1, 1].set_xlabel('Horizon')
        axes[1, 1].set_ylabel('Total Cost')
        axes[1, 1].set_title('Cost vs Horizon')
        axes[1, 1].grid(True)
        
        # 6. Parameter correlation heatmap
        df = pd.DataFrame({
            'Q': Q_values,
            'R': R_values, 
            'jerk_weight': jerk_weights,
            'horizon': horizons,
            'cost': costs
        })
        corr = df.corr()
        im = axes[1, 2].imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
        axes[1, 2].set_xticks(range(len(corr.columns)))
        axes[1, 2].set_yticks(range(len(corr.columns)))
        axes[1, 2].set_xticklabels(corr.columns, rotation=45)
        axes[1, 2].set_yticklabels(corr.columns)
        axes[1, 2].set_title('Parameter Correlations')
        
        # Add correlation values to heatmap
        for i in range(len(corr.columns)):
            for j in range(len(corr.columns)):
                axes[1, 2].text(j, i, f'{corr.iloc[i, j]:.2f}', 
                               ha='center', va='center', fontsize=8)
        
        plt.tight_layout()
        
        # Save plot
        plot_file = os.path.join(self.results_dir, "tuning_analysis.png")
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Analysis plot saved: {plot_file}")
        
        # Print summary statistics
        print(f"\nSummary Statistics:")
        print(f"   Successful trials: {len(self.results)}")
        print(f"   Best cost: {min(costs):.3f}")
        print(f"   Worst cost: {max(costs):.3f}")
        print(f"   Mean cost: {np.mean(costs):.3f}")
        print(f"   Std cost: {np.std(costs):.3f}")
        
        # Find and display top 5 results
        sorted_results = sorted(self.results, key=lambda x: x['metrics']['total_cost'])
        print(f"\nTop 5 Parameter Sets:")
        for i, result in enumerate(sorted_results[:5]):
            params = result['params']
            cost = result['metrics']['total_cost']
            strategy = result.get('strategy', 'unknown')
            print(f"   {i+1}. Cost={cost:.3f} [{strategy}]: Q={params['Q']:.1f}, R={params['R']:.1f}, "
                  f"jerk={params['jerk_weight']:.1f}, horizon={params['horizon']}")
        
        # Compare baseline vs Bayesian performance
        baseline_results = [r for r in self.results if r.get('strategy') == 'baseline']
        bayesian_results = [r for r in self.results if r.get('strategy') == 'bayesian']
        random_results = [r for r in self.results if r.get('strategy') == 'random']
        
        if baseline_results and bayesian_results:
            baseline_costs = [r['metrics']['total_cost'] for r in baseline_results]
            bayesian_costs = [r['metrics']['total_cost'] for r in bayesian_results]
            
            print(f"\nBaseline vs Bayesian Performance:")
            print(f"   Baseline trials: {len(baseline_results)}, Best: {min(baseline_costs):.3f}, Avg: {np.mean(baseline_costs):.3f}")
            print(f"   Bayesian trials: {len(bayesian_results)}, Best: {min(bayesian_costs):.3f}, Avg: {np.mean(bayesian_costs):.3f}")
            
            if min(bayesian_costs) < min(baseline_costs):
                improvement = ((min(baseline_costs) - min(bayesian_costs)) / min(baseline_costs) * 100)
                print(f"   Bayesian optimization found {improvement:.1f}% better parameters than baseline!")
            
            if random_results:
                random_costs = [r['metrics']['total_cost'] for r in random_results]
                print(f"   Random exploration trials: {len(random_results)}, Best: {min(random_costs):.3f}")


def main():
    """Main function to run the adaptive auto-tuner."""
    
    # Configuration
    NUM_TRIALS = 50  # 50 trials with Bayesian optimization
    INITIAL_BASELINE = 5  # First 5 trials are baseline variations
    EXPLORATION_RATE = 0.0  # No random exploration - Bayesian EI handles exploration automatically
    DATA_FILES = ["./data/00000.csv"]  # Can add more files for robustness
    
    # Baseline parameters from mpc_original.py (lines 41-48)
    BASELINE_PARAMS = ParameterSet(
        Q=541.1,           # Tracking error weight (matches lataccel_cost * 100)
        R=769.0,           # Control effort weight (steering penalty)
        jerk_weight=215.2, # Jerk cost weight (matches jerk_cost * 100)
        horizon=14,        # Prediction horizon
        max_iterations=100 # Optimizer iterations
    )
    
    print("Bayesian MPC Parameter Tuner")
    print("="*60)
    print(f"Configuration:")
    print(f"  Total trials: {NUM_TRIALS}")
    print(f"  Initial baseline variations: {INITIAL_BASELINE} trials")
    print(f"  Bayesian optimization: {NUM_TRIALS - INITIAL_BASELINE} trials")
    print(f"  Exploration: Automatic (via Expected Improvement)")
    print(f"  Algorithm: Gaussian Process with Expected Improvement")
    print("="*60)
    
    # Create and run tuner
    tuner = MPCAutoTuner(
        num_trials=NUM_TRIALS,
        data_files=DATA_FILES,
        results_dir="tuning_results",
        exploration_rate=EXPLORATION_RATE,
        initial_random_trials=INITIAL_BASELINE,
        baseline_params=BASELINE_PARAMS,
        variation_factor=0.4  # ±40% variation around baseline
    )
    
    tuner.run_tuning()


if __name__ == "__main__":
    main()