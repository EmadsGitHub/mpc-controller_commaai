"""
Model Predictive Control (MPC) Controller

This controller uses a simplified plant model to predict future lateral acceleration
and optimizes steering commands over a prediction horizon.
"""
import numpy as np
import os
import sys
from pathlib import Path
from scipy.optimize import minimize

# Add parent directory to path so we can import generate_mpc_model
# This handles the case where mpc.py is in controllers/ subdirectory
_controller_dir = Path(__file__).parent
_project_root = _controller_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# Import BaseController - handle both module import and direct execution
try:
    from . import BaseController
except ImportError:
    # When running directly (python controllers/mpc.py), use absolute import
    from controllers import BaseController


class Controller(BaseController):
    """
    MPC Controller that uses a simplified plant model for predictions.
    """
    
    def __init__(self):
        """
        Initialize the MPC controller.
        """
        # Load the simplified plant model
        self.plant_model = self._load_plant_model()
        
        # MPC parameters (we'll tune these later)
        self.horizon = 13  # Prediction horizon (start small)
        self.dt = 0.1      # Time step (10 Hz)
        
        # Cost function weights (matching evaluation criteria)
        # BASELINE WEIGHTS - prioritize tracking
        self.Q = 581.6  # Tracking error weight (matches lataccel_cost * 100)
        self.R = 735.4  # Control effort weight (steering penalty)
        self.jerk_weight = 233.4  # Jerk cost weight (matches jerk_cost * 100)
        
        # Optimization parameters
        self.max_iterations = 110  # Maximum optimizer iterations
        self.tolerance = 1e-6      # Convergence tolerance
        self.use_warm_start = True # Enable warm starting
        
        # State for smoothness calculation and warm start
        self.prev_steering = 0.0
        self.prev_solution = None  # Store previous solution for warm start
        self.optimization_stats = {'successes': 0, 'failures': 0, 'avg_iterations': 0}
        
        # Integration state tracking
        self.step_count = 0
        self.last_target = None
        self.last_current = None
        self.last_state = None
        
        print(f"MPC Controller initialized:")
        print(f"  Horizon: {self.horizon} steps ({self.horizon * self.dt:.1f}s)")
        print(f"  Weights: Q={self.Q}, R={self.R}, Jerk={self.jerk_weight}")
        print(f"  Optimizer: L-BFGS-B (max_iter={self.max_iterations})")
        print(f"  Plant model loaded: {self.plant_model is not None}")
    
    def _load_plant_model(self):
        """
        Load the simplified plant model from the saved pickle file.
        """
        # Get project root directory (parent of controllers/)
        project_root = Path(__file__).parent.parent
        
        # Look for the model file in various locations
        model_paths = [
            project_root / "models" / "simplified_plant.pkl",
            Path("./models/simplified_plant.pkl"),
            Path("../models/simplified_plant.pkl"),
            Path("models/simplified_plant.pkl")
        ]
        
        for model_path in model_paths:
            if model_path.exists():
                try:
                    # Import here to avoid circular imports
                    # Now that we've added project_root to sys.path, this should work
                    from generate_mpc_model import SimplifiedPlantModel
                    plant_model = SimplifiedPlantModel(model_path=str(model_path))
                    print(f"Loaded plant model from: {model_path}")
                    return plant_model
                except Exception as e:
                    print(f"Error loading model from {model_path}: {e}")
                    continue
        
        # If no model found, return None and we'll handle it gracefully
        print("WARNING: No simplified plant model found. MPC will not work properly.")
        print("Please run: python generate_mpc_model.py")
        return None
    
    def update(self, target_lataccel, current_lataccel, state, future_plan):
        """
        MPC update step - this is where the magic happens.
        
        Args:
            target_lataccel: The target lateral acceleration
            current_lataccel: The current lateral acceleration  
            state: The current state of the vehicle (roll_lataccel, v_ego, a_ego)
            future_plan: The future plan for the next N frames
        
        Returns:
            The optimal steering command (float)
        """
        # Update integration tracking
        self.step_count += 1
        self.last_target = target_lataccel
        self.last_current = current_lataccel
        self.last_state = state
        
        # Validate inputs
        if not self._validate_inputs(target_lataccel, current_lataccel, state):
            print("Invalid inputs detected, using fallback control")
            return self._fallback_control(target_lataccel, current_lataccel)
        
        if self.plant_model is None:
            return self._fallback_control(target_lataccel, current_lataccel)
        
        # Extract target sequence from future_plan
        target_sequence = self._extract_target_sequence(target_lataccel, future_plan)
        
        # Define the cost function for optimization
        def cost_function(steering_sequence):
            return self._compute_cost(
                steering_sequence, 
                current_lataccel, 
                state, 
                target_sequence
            )
        
        # Define gradient function for faster optimization (optional)
        def cost_gradient(steering_sequence):
            return self._compute_cost_gradient(
                steering_sequence,
                current_lataccel,
                state,
                target_sequence
            )
        
        # Initial guess for steering sequence
        initial_guess = self._get_initial_guess()
        
        # Bounds: steering must be in [-2, 2] radians
        bounds = [(-2.0, 2.0)] * self.horizon
        
        # Optimize steering sequence using L-BFGS-B
        optimal_sequence, optimization_info = self._optimize_steering_sequence(
            cost_function, initial_guess, bounds, cost_gradient
        )
        
        # Extract first command (receding horizon principle)
        steering_command = optimal_sequence[0]
        
        # Update previous steering for smoothness
        self.prev_steering = steering_command
        
        # Validate output
        steering_command = self._validate_output(steering_command)
        
        # Debug output (can be disabled for performance)
        if self.step_count % 50 == 0:  # Print every 50 steps
            self._print_debug_info(target_lataccel, current_lataccel, steering_command, optimization_info)
        
        # #region agent log
        # CRITICAL DEBUG: Log to see if different weights produce different steering
        if self.step_count % 10 == 0:
            import json, time
            # Compute cost breakdown for the OPTIMAL solution
            opt_cost_breakdown = self._compute_cost_breakdown(optimal_sequence, current_lataccel, state, target_sequence)
            # Create unique run identifier based on weights
            run_id = f"Q{int(self.Q)}_R{int(self.R)}_J{int(self.jerk_weight)}"
            log_data = {
                'location': 'mpc.py:176',
                'message': 'Final steering decision',
                'data': {
                    'step': self.step_count,
                    'weights': {'Q': float(self.Q), 'R': float(self.R), 'jerk': float(self.jerk_weight)},
                    'steering_command': float(steering_command),
                    'optimal_first5': [float(x) for x in optimal_sequence[:5]],
                    'tracking_cost': float(opt_cost_breakdown['tracking']),
                    'control_cost': float(opt_cost_breakdown['control']),
                    'jerk_cost': float(opt_cost_breakdown['jerk']),
                    'total_cost': float(opt_cost_breakdown['total']),
                    'iterations': int(optimization_info.get('iterations', 0))
                },
                'timestamp': int(time.time() * 1000),
                'sessionId': 'debug-session',
                'runId': run_id,
                'hypothesisId': 'FINAL'
            }
            with open(r'c:\Users\emad_\Downloads\controls_challenge\.cursor\debug.log', 'a') as f:
                f.write(json.dumps(log_data) + '\n')
        # #endregion
        
        return steering_command
    
    def _extract_target_sequence(self, target_lataccel, future_plan):
        """
        Extract target lateral acceleration sequence for the prediction horizon.
        Uses future_plan if available, otherwise assumes constant target.
        """
        target_sequence = [target_lataccel]  # Start with current target
        
        if future_plan is not None and hasattr(future_plan, 'lataccel') and len(future_plan.lataccel) > 0:
            # Use future plan if available
            available_targets = min(len(future_plan.lataccel), self.horizon - 1)
            future_targets = future_plan.lataccel[:available_targets]
            target_sequence.extend(future_targets)
            
            # Debug info (only for very verbose debugging)
            # if len(future_targets) > 0:
            #     print(f"Using {len(future_targets)} future targets from plan")
        
        # Pad with the last target if we don't have enough future targets
        while len(target_sequence) < self.horizon:
            target_sequence.append(target_sequence[-1])
        
        return target_sequence[:self.horizon]
    
    def _get_initial_guess(self):
        """
        Get initial guess for steering sequence optimization.
        """
        if self.prev_solution is not None:
            # Warm start: shift previous solution and add zero at the end
            initial_guess = np.append(self.prev_solution[1:], 0.0)
        else:
            # Cold start: all zeros
            initial_guess = np.zeros(self.horizon)
        
        return initial_guess
    
    def _validate_inputs(self, target_lataccel, current_lataccel, state):
        """
        Validate input parameters for safety and correctness.
        """
        # Check for NaN or infinite values
        if (np.isnan(target_lataccel) or np.isinf(target_lataccel) or
            np.isnan(current_lataccel) or np.isinf(current_lataccel)):
            return False
        
        # Check state validity
        if state is None:
            return False
        
        if (np.isnan(state.roll_lataccel) or np.isinf(state.roll_lataccel) or
            np.isnan(state.v_ego) or np.isinf(state.v_ego) or
            np.isnan(state.a_ego) or np.isinf(state.a_ego)):
            return False
        
        # Check reasonable ranges
        if abs(target_lataccel) > 10.0 or abs(current_lataccel) > 10.0:  # Extreme values
            return False
        
        if state.v_ego < 0 or state.v_ego > 100:  # Unrealistic speeds
            return False
        
        return True
    
    def _fallback_control(self, target_lataccel, current_lataccel):
        """
        Fallback control when MPC fails or inputs are invalid.
        """
        error = target_lataccel - current_lataccel
        steering = 0.5 * error  # Simple P controller
        return np.clip(steering, -2.0, 2.0)
    
    def _validate_output(self, steering_command):
        """
        Validate and sanitize the output steering command.
        """
        # Check for NaN or infinite values
        if np.isnan(steering_command) or np.isinf(steering_command):
            print("Invalid steering command detected, using zero")
            return 0.0
        
        # Clip to safe bounds
        return np.clip(steering_command, -2.0, 2.0)
    
    def _print_debug_info(self, target_lataccel, current_lataccel, steering_command, optimization_info):
        """
        Print debug information for monitoring MPC performance.
        """
        error = target_lataccel - current_lataccel
        print(f"MPC Step {self.step_count}: "
              f"target={target_lataccel:.3f}, current={current_lataccel:.3f}, "
              f"error={error:.3f}, steering={steering_command:.3f}, "
              f"opt_success={optimization_info.get('success', False)}, "
              f"iterations={optimization_info.get('iterations', 0)}")
    
    def _optimize_steering_sequence(self, cost_function, initial_guess, bounds, gradient_function=None):
        """
        Optimize steering sequence using L-BFGS-B method.
        """
        optimization_info = {'method_used': 'L-BFGS-B', 'iterations': 0, 'success': False}
        
        try:
            # Configure L-BFGS-B options
            options = {
                'maxiter': self.max_iterations,
                'ftol': self.tolerance,
                'gtol': 1e-5,  # Gradient tolerance
                'eps': 1e-8,   # Step size for finite differences
                'disp': False  # Suppress verbose output
            }
            
            # Run L-BFGS-B optimization with gradient if available
            if gradient_function is not None:
                result = minimize(
                    cost_function,
                    initial_guess,
                    method='L-BFGS-B',
                    jac=gradient_function,
                    bounds=bounds,
                    options=options
                )
            else:
                result = minimize(
                    cost_function,
                    initial_guess,
                    method='L-BFGS-B',
                    bounds=bounds,
                    options=options
                )
            
            # Update optimization info
            optimization_info = {
                'method_used': 'L-BFGS-B',
                'iterations': result.get('nit', 0),
                'success': result.success,
                'cost': result.fun
            }
            
        except Exception as e:
            print(f"L-BFGS-B optimization failed: {e}")
            # Try to provide more specific error information
            if "LinAlgError" in str(e):
                print("  Likely cause: Numerical instability in optimization")
            elif "ValueError" in str(e):
                print("  Likely cause: Invalid input values")
            result = None
        
        # Update statistics
        if result is not None and result.success:
            self.optimization_stats['successes'] += 1
            # Update running average of iterations
            total_calls = self.optimization_stats['successes'] + self.optimization_stats['failures']
            old_avg = self.optimization_stats['avg_iterations']
            self.optimization_stats['avg_iterations'] = (old_avg * (total_calls - 1) + optimization_info['iterations']) / total_calls
            
            # Store solution for warm start
            optimal_sequence = result.x
            if self.use_warm_start:
                self.prev_solution = optimal_sequence
        else:
            self.optimization_stats['failures'] += 1
            print("L-BFGS-B optimization failed, using initial guess")
            optimal_sequence = initial_guess
            optimization_info['success'] = False
        
        return optimal_sequence, optimization_info
    
    
    def _validate_solution(self, solution, bounds):
        """
        Validate that the solution satisfies constraints.
        """
        if solution is None:
            return False
        
        # Check bounds
        for i, (lower, upper) in enumerate(bounds):
            if not (lower <= solution[i] <= upper):
                return False
        
        # Check for NaN or infinite values
        if np.any(np.isnan(solution)) or np.any(np.isinf(solution)):
            return False
        
        return True
    
    def tune_optimizer(self, **kwargs):
        """
        Dynamically tune L-BFGS-B optimizer parameters.
        
        Args:
            max_iterations: Maximum iterations
            tolerance: Convergence tolerance
            use_warm_start: Enable/disable warm starting
        """
        if 'max_iterations' in kwargs:
            self.max_iterations = kwargs['max_iterations']
        if 'tolerance' in kwargs:
            self.tolerance = kwargs['tolerance']
        if 'use_warm_start' in kwargs:
            self.use_warm_start = kwargs['use_warm_start']
        
        print(f"Optimizer tuned: L-BFGS-B, max_iter={self.max_iterations}, tol={self.tolerance}")
    
    def set_cost_weights(self, Q=None, R=None, jerk_weight=None):
        """
        Update cost function weights dynamically.
        """
        if Q is not None:
            self.Q = Q
        if R is not None:
            self.R = R
        if jerk_weight is not None:
            self.jerk_weight = jerk_weight
        
        print(f"Cost weights updated: Q={self.Q}, R={self.R}, Jerk={self.jerk_weight}")
    
    def _compute_cost_breakdown(self, steering_sequence, current_lataccel, state, target_sequence):
        """Helper to compute cost with breakdown for debugging."""
        predicted_lataccels = []
        lataccel = current_lataccel
        for k in range(self.horizon):
            predicted_lataccel = self.plant_model.predict(
                roll_lataccel=state.roll_lataccel,
                v_ego=state.v_ego,
                a_ego=state.a_ego,
                steering=steering_sequence[k],
                current_lataccel=lataccel
            )
            predicted_lataccels.append(predicted_lataccel)
            lataccel = predicted_lataccel
        
        tracking_errors = [(target_sequence[k] - predicted_lataccels[k])**2 
                          for k in range(self.horizon)]
        tracking_cost = self.Q * np.mean(tracking_errors)
        control_cost = self.R * np.mean([u**2 for u in steering_sequence])
        
        if len(predicted_lataccels) > 1:
            jerk_values = [(predicted_lataccels[k] - predicted_lataccels[k-1]) / self.dt 
                          for k in range(1, len(predicted_lataccels))]
            jerk_cost = self.jerk_weight * np.mean([j**2 for j in jerk_values])
        else:
            jerk_cost = 0.0
        
        steering_smoothness = 0.0
        if len(steering_sequence) > 1:
            steering_changes = [steering_sequence[k] - steering_sequence[k-1] 
                              for k in range(1, len(steering_sequence))]
            steering_smoothness = 0.1 * np.mean([ds**2 for ds in steering_changes])
        
        return {
            'tracking': tracking_cost,
            'control': control_cost,
            'jerk': jerk_cost,
            'smoothness': steering_smoothness,
            'total': tracking_cost + control_cost + jerk_cost + steering_smoothness
        }
    
    def _compute_cost(self, steering_sequence, current_lataccel, state, target_sequence):
        """
        Compute the cost for a given steering sequence.
        This matches the evaluation criteria from README.md.
        """
        breakdown = self._compute_cost_breakdown(steering_sequence, current_lataccel, state, target_sequence)
        return breakdown['total']
    
    def _compute_cost_gradient(self, steering_sequence, current_lataccel, state, target_sequence):
        """
        Compute gradient of cost function using finite differences.
        This can significantly speed up optimization.
        """
        gradient = np.zeros_like(steering_sequence)
        eps = 1e-6  # Small perturbation for finite differences
        
        # Base cost
        base_cost = self._compute_cost(steering_sequence, current_lataccel, state, target_sequence)
        
        # Compute partial derivatives
        for i in range(len(steering_sequence)):
            # Perturb the i-th element
            steering_perturbed = steering_sequence.copy()
            steering_perturbed[i] += eps
            
            # Compute perturbed cost
            perturbed_cost = self._compute_cost(steering_perturbed, current_lataccel, state, target_sequence)
            
            # Finite difference approximation
            gradient[i] = (perturbed_cost - base_cost) / eps
        
        return gradient
    
    def get_optimization_stats(self):
        """
        Get optimization performance statistics.
        """
        total_calls = self.optimization_stats['successes'] + self.optimization_stats['failures']
        if total_calls == 0:
            return "No optimization calls made yet"
        
        success_rate = self.optimization_stats['successes'] / total_calls * 100
        return {
            'total_calls': total_calls,
            'successes': self.optimization_stats['successes'],
            'failures': self.optimization_stats['failures'],
            'success_rate': f"{success_rate:.1f}%",
            'avg_iterations': f"{self.optimization_stats['avg_iterations']:.1f}"
        }
    
    def reset(self):
        """
        Reset the controller state (called between rollouts).
        """
        self.prev_steering = 0.0
        self.prev_solution = None
        self.step_count = 0
        self.last_target = None
        self.last_current = None
        self.last_state = None
        # Don't reset optimization stats - keep them for analysis
        print("MPC controller reset")
    
    def get_controller_status(self):
        """
        Get comprehensive controller status for debugging and monitoring.
        """
        stats = self.get_optimization_stats()
        
        return {
            'step_count': self.step_count,
            'plant_model_loaded': self.plant_model is not None,
            'warm_start_enabled': self.use_warm_start,
            'has_previous_solution': self.prev_solution is not None,
            'last_steering': self.prev_steering,
            'optimization_stats': stats,
            'parameters': {
                'horizon': self.horizon,
                'dt': self.dt,
                'Q': self.Q,
                'R': self.R,
                'jerk_weight': self.jerk_weight,
                'max_iterations': self.max_iterations,
                'tolerance': self.tolerance
            }
        }


# Test the controller if run directly
if __name__ == "__main__":
    print("Testing MPC Controller...")
    print(f"Running from: {os.getcwd()}")
    print(f"Project root: {_project_root}")
    
    # Create controller
    controller = Controller()
    
    # Test with dummy data
    from tinyphysics import State, FuturePlan
    
    print("Running integration tests...")
    
    # Test 1: Basic functionality
    test_state = State(roll_lataccel=0.1, v_ego=30.0, a_ego=0.0)
    test_future_plan = None
    
    steering = controller.update(
        target_lataccel=2.0,
        current_lataccel=1.5, 
        state=test_state,
        future_plan=test_future_plan
    )
    print(f"Test 1 - Basic: steering={steering:.3f} rad")
    
    # Test 2: With future plan
    future_targets = [2.0, 1.8, 1.6, 1.4, 1.2] * 10  # 50 values
    test_future_plan = FuturePlan(
        lataccel=future_targets[:50],
        roll_lataccel=[0.1] * 50,
        v_ego=[30.0] * 50,
        a_ego=[0.0] * 50
    )
    
    steering2 = controller.update(
        target_lataccel=2.0,
        current_lataccel=1.5,
        state=test_state,
        future_plan=test_future_plan
    )
    print(f"Test 2 - With future plan: steering={steering2:.3f} rad")
    
    # Test 3: Edge case - large error
    steering3 = controller.update(
        target_lataccel=4.0,
        current_lataccel=-2.0,
        state=test_state,
        future_plan=None
    )
    print(f"Test 3 - Large error: steering={steering3:.3f} rad")
    
    # Show controller status
    status = controller.get_controller_status()
    print(f"\nController Status:")
    print(f"  Steps processed: {status['step_count']}")
    print(f"  Plant model loaded: {status['plant_model_loaded']}")
    print(f"  Warm start enabled: {status['warm_start_enabled']}")
    
    # Show optimization statistics
    stats = controller.get_optimization_stats()
    if isinstance(stats, dict):
        print(f"  Optimization: {stats['success_rate']} success, avg {stats['avg_iterations']} iterations")
    
    print("\nPhase 4 complete! MPC integration enhanced.")