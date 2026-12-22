"""
AI/ML Models for Traffic Prediction and Optimization.

This module contains machine learning models for traffic flow prediction,
route optimization, and traffic light control optimization.
"""

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Union
import random
from pathlib import Path
import pickle
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from ..config.settings import VEHICLE_CONFIGS, SimulationConfig

class TrafficDataset(Dataset):
    """PyTorch Dataset for traffic data."""
    
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """Initialize dataset with features and targets.
        
        Args:
            X: Input features (n_samples, n_features)
            y: Target values (n_samples, n_outputs)
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]

class TrafficPredictor(nn.Module):
    """Neural network model for traffic prediction."""
    
    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int):
        """Initialize the neural network.
        
        Args:
            input_size: Number of input features
            hidden_sizes: List of hidden layer sizes
            output_size: Number of output features
        """
        super().__init__()
        
        # Create layers
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, output_size))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.model(x)

class TrafficFlowPredictor:
    """Traffic flow prediction model using machine learning."""
    
    def __init__(self, model_type: str = 'lstm', input_size: int = 10, 
                 output_size: int = 1, hidden_size: int = 64):
        """Initialize the traffic flow predictor.
        
        Args:
            model_type: Type of model to use ('lstm', 'gru', or 'mlp')
            input_size: Number of input features
            output_size: Number of output features
            hidden_size: Size of hidden layers
        """
        self.model_type = model_type
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.scaler = StandardScaler()
        
        if model_type == 'lstm':
            self.model = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=2,
                batch_first=True,
                dropout=0.2
            )
            self.fc = nn.Linear(hidden_size, output_size)
        elif model_type == 'gru':
            self.model = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=2,
                batch_first=True,
                dropout=0.2
            )
            self.fc = nn.Linear(hidden_size, output_size)
        else:  # MLP
            self.model = TrafficPredictor(
                input_size=input_size,
                hidden_sizes=[hidden_size, hidden_size//2],
                output_size=output_size
            )
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = 100, batch_size: int = 32) -> Dict:
        """Train the model.
        
        Args:
            X_train: Training features (n_samples, seq_len, n_features) for RNNs
                     or (n_samples, n_features) for MLP
            y_train: Training targets (n_samples, output_size)
            X_val: Validation features
            y_val: Validation targets
            epochs: Number of training epochs
            batch_size: Batch size
            
        Returns:
            Dictionary containing training history
        """
        # Scale the data
        if self.model_type in ['lstm', 'gru']:
            # For RNNs, we need to reshape for scaling
            n_samples, seq_len, n_features = X_train.shape
            X_train_2d = X_train.reshape(-1, n_features)
            self.scaler.fit(X_train_2d)
            X_train_scaled = self.scaler.transform(X_train_2d).reshape(n_samples, seq_len, n_features)
            
            if X_val is not None:
                n_val = X_val.shape[0]
                X_val_2d = X_val.reshape(-1, n_features)
                X_val_scaled = self.scaler.transform(X_val_2d).reshape(n_val, seq_len, n_features)
        else:
            # For MLP
            self.scaler.fit(X_train)
            X_train_scaled = self.scaler.transform(X_train)
            
            if X_val is not None:
                X_val_scaled = self.scaler.transform(X_val)
        
        # Create datasets and data loaders
        train_dataset = TrafficDataset(X_train_scaled, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        if X_val is not None and y_val is not None:
            val_dataset = TrafficDataset(X_val_scaled, y_val)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Training loop
        history = {'train_loss': [], 'val_loss': []}
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.dev)
                
                self.optimizer.zero_grad()
                
                if self.model_type in ['lstm', 'gru']:
                    # Initialize hidden state
                    hidden = self._init_hidden(batch_size=batch_X.size(0))
                    if isinstance(hidden, tuple):  # LSTM
                        hidden = (hidden[0].to(self.device), hidden[1].to(self.device))
                    else:  # GRU
                        hidden = hidden.to(self.device)
                    
                    # Forward pass
                    output, _ = self.model(batch_X, hidden)
                    output = self.fc(output[:, -1, :])
                else:
                    # MLP forward pass
                    output = self.model(batch_X)
                
                loss = self.criterion(output, batch_y)
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item() * batch_X.size(0)
            
            # Calculate average training loss
            train_loss /= len(train_loader.dataset)
            history['train_loss'].append(train_loss)
            
            # Validation
            if X_val is not None and y_val is not None:
                val_loss = self.evaluate(X_val_scaled, y_val, batch_size)
                history['val_loss'].append(val_loss)
                
                print(f'Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
            else:
                print(f'Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}')
        
        return history
    
    def evaluate(self, X: np.ndarray, y: np.ndarray, batch_size: int = 32) -> float:
        """Evaluate the model on test data.
        
        Args:
            X: Input features
            y: Target values
            batch_size: Batch size
            
        Returns:
            Average loss on the test set
        """
        self.model.eval()
        test_loss = 0.0
        
        dataset = TrafficDataset(X, y)
        data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        with torch.no_grad():
            for batch_X, batch_y in data_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                if self.model_type in ['lstm', 'gru']:
                    hidden = self._init_hidden(batch_size=batch_X.size(0))
                    if isinstance(hidden, tuple):
                        hidden = (hidden[0].to(self.device), hidden[1].to(self.device))
                    else:
                        hidden = hidden.to(self.device)
                    
                    output, _ = self.model(batch_X, hidden)
                    output = self.fc(output[:, -1, :])
                else:
                    output = self.model(batch_X)
                
                loss = self.criterion(output, batch_y)
                test_loss += loss.item() * batch_X.size(0)
        
        return test_loss / len(dataset)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions.
        
        Args:
            X: Input features
            
        Returns:
            Predictions
        """
        self.model.eval()
        
        # Scale the input
        if self.model_type in ['lstm', 'gru']:
            n_samples, seq_len, n_features = X.shape
            X_2d = X.reshape(-1, n_features)
            X_scaled = self.scaler.transform(X_2d).reshape(n_samples, seq_len, n_features)
        else:
            X_scaled = self.scaler.transform(X)
        
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        with torch.no_grad():
            if self.model_type in ['lstm', 'gru']:
                hidden = self._init_hidden(batch_size=X_tensor.size(0))
                if isinstance(hidden, tuple):
                    hidden = (hidden[0].to(self.device), hidden[1].to(self.device))
                else:
                    hidden = hidden.to(self.device)
                
                output, _ = self.model(X_tensor, hidden)
                predictions = self.fc(output[:, -1, :])
            else:
                predictions = self.model(X_tensor)
        
        return predictions.cpu().numpy()
    
    def save(self, filepath: Union[str, Path]) -> None:
        """Save the model to a file.
        
        Args:
            filepath: Path to save the model
        """
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'input_size': self.input_size,
            'output_size': self.output_size,
            'hidden_size': self.hidden_size,
            'model_type': self.model_type,
            'scaler': self.scaler
        }
        
        if self.model_type in ['lstm', 'gru']:
            checkpoint['fc_state_dict'] = self.fc.state_dict()
        
        torch.save(checkpoint, filepath)
    
    @classmethod
    def load(cls, filepath: Union[str, Path]):
        """Load a model from a file.
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            Loaded TrafficFlowPredictor instance
        """
        checkpoint = torch.load(filepath, map_location='cpu')
        
        model_type = checkpoint.get('model_type', 'mlp')
        input_size = checkpoint['input_size']
        output_size = checkpoint['output_size']
        hidden_size = checkpoint.get('hidden_size', 64)
        
        predictor = cls(
            model_type=model_type,
            input_size=input_size,
            output_size=output_size,
            hidden_size=hidden_size
        )
        
        predictor.model.load_state_dict(checkpoint['model_state_dict'])
        
        if model_type in ['lstm', 'gru']:
            predictor.fc.load_state_dict(checkpoint['fc_state_dict'])
        
        predictor.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        predictor.scaler = checkpoint['scaler']
        
        return predictor
    
    def _init_hidden(self, batch_size: int = 1):
        """Initialize hidden state for RNNs."""
        if self.model_type == 'lstm':
            return (
                torch.zeros(2, batch_size, self.hidden_size),
                torch.zeros(2, batch_size, self.hidden_size)
            )
        elif self.model_type == 'gru':
            return torch.zeros(2, batch_size, self.hidden_size)
        return None

class RouteOptimizer:
    """Route optimization using reinforcement learning."""
    
    def __init__(self, road_network, traffic_predictor=None):
        """Initialize the route optimizer.
        
        Args:
            road_network: NetworkX graph representing the road network
            traffic_predictor: Optional traffic flow predictor
        """
        self.road_network = road_network
        self.traffic_predictor = traffic_predictor
        
        # Precompute shortest paths between all pairs of nodes
        self.shortest_paths = dict(nx.all_pairs_dijkstra_path(road_network, weight='travel_time'))
    
    def optimize_route(self, origin, destination, current_time=None, vehicle_type='car'):
        """Find the optimal route between origin and destination.
        
        Args:
            origin: Starting node
            destination: Destination node
            current_time: Current time for time-dependent routing
            vehicle_type: Type of vehicle
            
        Returns:
            List of nodes representing the optimal route
        """
        # Simple implementation using Dijkstra's algorithm
        # In a real implementation, we would use the traffic predictor
        # to estimate travel times and find the fastest route
        
        try:
            return self.shortest_paths[origin][destination]
        except KeyError:
            return nx.shortest_path(self.road_network, origin, destination, weight='travel_time')
    
    def update_traffic_conditions(self, traffic_data):
        """Update the road network with current traffic conditions.
        
        Args:
            traffic_data: Dictionary mapping edges to traffic conditions
        """
        for (u, v), data in self.road_network.edges(data=True):
            if (u, v) in traffic_data:
                # Update edge weights based on traffic conditions
                data['travel_time'] = data['length'] / max(1, traffic_data[(u, v)])
        
        # Recompute shortest paths
        self.shortest_paths = dict(nx.all_pairs_dijkstra_path(self.road_network, weight='travel_time'))

class TrafficLightOptimizer:
    """Traffic light optimization using reinforcement learning."""
    
    def __init__(self, intersections, traffic_predictor=None):
        """Initialize the traffic light optimizer.
        
        Args:
            intersections: List of intersections with traffic lights
            traffic_predictor: Optional traffic flow predictor
        """
        self.intersections = intersections
        self.traffic_predictor = traffic_predictor
        self.policies = {intersection: self._default_policy for intersection in intersections}
    
    def optimize_cycle(self, intersection_id, traffic_data):
        """Optimize the traffic light cycle for an intersection.
        
        Args:
            intersection_id: ID of the intersection
            traffic_data: Current traffic data
            
        Returns:
            Dictionary with optimized light timings
        """
        # Simple implementation - in a real system, this would use RL
        # to optimize the traffic light timings based on current traffic
        
        # Get queue lengths for each approach
        queue_lengths = traffic_data.get(intersection_id, {})
        
        if not queue_lengths:
            return {'green_time': 30, 'yellow_time': 5, 'cycle_time': 60}
        
        # Simple proportional control - more vehicles = more green time
        total_vehicles = sum(queue_lengths.values())
        
        if total_vehicles == 0:
            return {'green_time': 30, 'yellow_time': 5, 'cycle_time': 60}
        
        # Distribute green time proportionally to queue lengths
        green_times = {}
        for approach, count in queue_lengths.items():
            green_times[approach] = max(10, min(60, int(90 * count / total_vehicles)))
        
        # Ensure minimum green time for all approaches
        min_green_time = 10
        for approach in queue_lengths:
            if green_times.get(approach, 0) < min_green_time and queue_lengths[approach] > 0:
                green_times[approach] = min_green_time
        
        # Calculate total cycle time
        cycle_time = sum(green_times.values()) + 5 * len(green_times)  # 5s yellow time per phase
        
        return {
            'green_times': green_times,
            'yellow_time': 5,
            'cycle_time': cycle_time
        }
    
    def _default_policy(self, state):
        """Default policy for traffic light control."""
        # In a real implementation, this would be a learned policy
        return {'green_time': 30, 'yellow_time': 5, 'cycle_time': 60}

def train_traffic_prediction_model(X_train, y_train, X_val=None, y_val=None, 
                                 model_type='lstm', epochs=100, batch_size=32):
    """Train a traffic prediction model.
    
    Args:
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        model_type: Type of model to train ('lstm', 'gru', or 'mlp')
        epochs: Number of training epochs
        batch_size: Batch size
        
    Returns:
        Trained model and training history
    """
    input_size = X_train.shape[-1]  # Number of features
    output_size = y_train.shape[-1]  # Number of output dimensions
    
    model = TrafficFlowPredictor(
        model_type=model_type,
        input_size=input_size,
        output_size=output_size,
        hidden_size=64
    )
    
    history = model.train(
        X_train, y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=epochs,
        batch_size=batch_size
    )
    
    return model, history

def evaluate_model(model, X_test, y_test, scaler=None):
    """Evaluate a trained model on test data.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test targets
        scaler: Optional scaler for inverse transformation
        
    Returns:
        Dictionary of evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Inverse transform if scaler is provided
    if scaler is not None:
        y_test = scaler.inverse_transform(y_test)
        y_pred = scaler.inverse_transform(y_pred)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'y_true': y_test,
        'y_pred': y_pred
    }
