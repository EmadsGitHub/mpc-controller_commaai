"""
Create a simplified plant model for MPC by learning from the black box model.
"""
import numpy as np
from tinyphysics import TinyPhysicsModel, State, CONTEXT_LENGTH
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import pickle
from pathlib import Path

def collect_training_data_from_simulations(model_path, data_files, num_samples=50000):
    """
    Collect input-output pairs from real simulation trajectories.
    This uses the same data that TinyPhysicsSimulator uses.
    """
    from tinyphysics import TinyPhysicsSimulator
    from controllers.zero import Controller as ZeroController
    from pathlib import Path
    
    model = TinyPhysicsModel(model_path, debug=False)
    X = []  # Simplified inputs
    y = []  # Lateral acceleration outputs
    
    print(f"Collecting {num_samples} samples from real simulation data...")
    
    # Get data files if not provided
    if not data_files:
        data_path = Path("./data")
        if data_path.exists():
            data_files = list(data_path.glob("*.csv"))[:50]  # Use first 50 files
        else:
            raise FileNotFoundError("No data directory found. Please download the dataset first.")
    
    samples_collected = 0
    
    for data_file in data_files:
        if samples_collected >= num_samples:
            break
            
        print(f"  Processing {data_file.name}...")
        
        try:
            # Create simulator with real data (same as TinyPhysicsSimulator.reset())
            sim = TinyPhysicsSimulator(model, str(data_file), ZeroController(), debug=False)
            
            # Collect samples from the simulation trajectory
            # Start from CONTEXT_LENGTH (20) since that's when real history is available
            for step_idx in range(CONTEXT_LENGTH, min(len(sim.data), 500)):  # Don't go beyond 500 steps
                if samples_collected >= num_samples:
                    break
                
                # Get the real history (same as what the model sees)
                states = sim.state_history[-CONTEXT_LENGTH:]  # Last 20 states
                actions = sim.action_history[-CONTEXT_LENGTH:]  # Last 20 actions  
                past_preds = sim.current_lataccel_history[-CONTEXT_LENGTH:]  # Last 20 predictions
                
                # Get the black box prediction (ground truth)
                pred = model.get_current_lataccel(states, actions, past_preds)
                
                # Extract current values for simplified model
                current_state = states[-1]  # Most recent state
                current_steering = actions[-1]  # Most recent steering
                current_lataccel = past_preds[-1]  # Most recent lateral acceleration
                
                # Simplified feature vector for MPC (5 inputs instead of 100)
                features = [
                    current_state.roll_lataccel,
                    current_state.v_ego,
                    current_state.a_ego,
                    current_steering,
                    current_lataccel,
                ]
                
                X.append(features)
                y.append(pred)
                samples_collected += 1
                
                # Advance the simulation by one step to get new history
                sim.step()
                
                if samples_collected % 1000 == 0:
                    print(f"    Collected {samples_collected}/{num_samples} samples")
        
        except Exception as e:
            print(f"  Error processing {data_file}: {e}")
            continue
    
    print(f"Total samples collected: {samples_collected}")
    return np.array(X), np.array(y)


def collect_training_data(model_path, num_samples=50000, random_seed=42):
    """
    Fallback method: Collect input-output pairs using artificial data.
    Use collect_training_data_from_simulations() for better results.
    """
    model = TinyPhysicsModel(model_path, debug=False)
    np.random.seed(random_seed)
    
    X = []  # Simplified inputs
    y = []  # Lateral acceleration outputs
    
    print(f"Collecting {num_samples} samples from plant model (artificial data)...")
    print("WARNING: Using artificial data. Use collect_training_data_from_simulations() for better results.")
    
    for i in range(num_samples):
        # Generate random but realistic inputs
        current_state = State(
            roll_lataccel=np.random.uniform(-2, 2),
            v_ego=np.random.uniform(20, 40),
            a_ego=np.random.uniform(-1, 1)
        )
        current_steering = np.random.uniform(-2, 2)
        current_lataccel = np.random.uniform(-5, 5)
        
        # Create minimal history (we'll try to capture dynamics with just a few lags)
        # Option A: Use only recent values
        states = [current_state] * CONTEXT_LENGTH
        actions = [current_steering] * CONTEXT_LENGTH
        past_preds = [current_lataccel] * CONTEXT_LENGTH
        
        # Get prediction from black box
        pred = model.get_current_lataccel(states, actions, past_preds)
        
        # Simplified feature vector for MPC:
        # - Current state (3 vars)
        # - Current steering (1 var)
        # - Current lataccel (1 var) - this captures some dynamics
        # - Maybe 1-2 lagged values to capture momentum
        features = [
            current_state.roll_lataccel,
            current_state.v_ego,
            current_state.a_ego,
            current_steering,
            current_lataccel,
        ]
        
        X.append(features)
        y.append(pred)
        
        if (i + 1) % 1000 == 0:
            print(f"  Collected {i+1}/{num_samples} samples")
    
    return np.array(X), np.array(y)


def train_simplified_model(X, y, model_type='linear'):
    """
    Train a simplified model (linear or polynomial).
    """
    if model_type == 'linear':
        model = LinearRegression()
        model.fit(X, y)
        print(f"Linear model R²: {model.score(X, y):.4f}")
        return model
    
    elif model_type == 'polynomial':
        # Polynomial features (degree 2)
        poly = PolynomialFeatures(degree=2, include_bias=False)
        X_poly = poly.fit_transform(X)
        model = LinearRegression()
        model.fit(X_poly, y)
        print(f"Polynomial model R²: {model.score(X_poly, y):.4f}")
        return model, poly
    
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


class SimplifiedPlantModel:
    """
    Simplified plant model for MPC.
    Takes only current state + steering + current lataccel.
    """
    def __init__(self, model_path=None, poly_features=None):
        if model_path:
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.poly_features = data.get('poly_features', None)
                self.model_type = data.get('model_type', 'linear')
        else:
            self.model = None
            self.poly_features = poly_features
    
    def predict(self, roll_lataccel, v_ego, a_ego, steering, current_lataccel):
        """
        Predict lateral acceleration from simplified inputs.
        
        Args:
            roll_lataccel: Road roll lateral acceleration
            v_ego: Vehicle velocity
            a_ego: Forward acceleration
            steering: Steering command
            current_lataccel: Current lateral acceleration (for dynamics)
        
        Returns:
            Predicted lateral acceleration
        """
        features = np.array([[roll_lataccel, v_ego, a_ego, steering, current_lataccel]])
        
        if self.poly_features:
            features = self.poly_features.transform(features)
        
        return self.model.predict(features)[0]
    
    def save(self, save_path):
        """Save the simplified model."""
        data = {
            'model': self.model,
            'poly_features': self.poly_features,
            'model_type': 'polynomial' if self.poly_features else 'linear'
        }
        with open(save_path, 'wb') as f:
            pickle.dump(data, f)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    
    parser = argparse.ArgumentParser(description="Create simplified plant model for MPC")
    parser.add_argument("--model_path", type=str, default="./models/tinyphysics.onnx",
                        help="Path to original tinyphysics.onnx")
    parser.add_argument("--data_path", type=str, default="./data",
                        help="Path to directory containing CSV data files")
    parser.add_argument("--output_path", type=str, default="./models/simplified_plant.pkl",
                        help="Path to save simplified model")
    parser.add_argument("--num_samples", type=int, default=50000,
                        help="Number of training samples")
    parser.add_argument("--model_type", type=str, choices=['linear', 'polynomial'], 
                        default='polynomial', help="Type of simplified model")
    parser.add_argument("--use_real_data", action='store_true', default=True,
                        help="Use real simulation data (recommended)")
    parser.add_argument("--use_artificial_data", action='store_true',
                        help="Use artificial data instead of real simulations")
    
    args = parser.parse_args()
    
    # Collect data
    if args.use_artificial_data:
        print("Using artificial data generation...")
        X, y = collect_training_data(args.model_path, args.num_samples)
    else:
        print("Using real simulation data...")
        data_path = Path(args.data_path)
        if not data_path.exists():
            print(f"Data path {data_path} not found. Downloading dataset...")
            from tinyphysics import download_dataset
            download_dataset()
        
        data_files = list(data_path.glob("*.csv"))
        if not data_files:
            raise FileNotFoundError(f"No CSV files found in {data_path}")
        
        print(f"Found {len(data_files)} data files")
        X, y = collect_training_data_from_simulations(args.model_path, data_files, args.num_samples)
    
    # Train model
    if args.model_type == 'polynomial':
        model, poly = train_simplified_model(X, y, 'polynomial')
        simplified = SimplifiedPlantModel(poly_features=poly)
        simplified.model = model
    else:
        model = train_simplified_model(X, y, 'linear')
        simplified = SimplifiedPlantModel()
        simplified.model = model
    
    # Save
    simplified.save(args.output_path)
    print(f"\nSimplified model saved to {args.output_path}")
    print(f"Input features: [roll_lataccel, v_ego, a_ego, steering, current_lataccel]")
    print(f"Output: lateral_acceleration")
    print(f"Training samples used: {len(X)}")
    
    # Print some statistics
    print(f"\nModel performance:")
    if hasattr(simplified.model, 'score'):
        print(f"R² score: {simplified.model.score(X if not simplified.poly_features else simplified.poly_features.transform(X), y):.4f}")
    
    print(f"\nFeature ranges in training data:")
    feature_names = ['roll_lataccel', 'v_ego', 'a_ego', 'steering', 'current_lataccel']
    for i, name in enumerate(feature_names):
        print(f"  {name}: [{X[:, i].min():.3f}, {X[:, i].max():.3f}]")
    print(f"Target (lataccel): [{y.min():.3f}, {y.max():.3f}]")