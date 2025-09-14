"""
Tests for AI/ML models in RoadGenius AI.
"""

import os
import sys
import unittest
import numpy as np
import torch
import networkx as nx
from pathlib import Path

# Add the parent directory to the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ai.traffic_predictor import (
    TrafficDataset, 
    TrafficFlowPredictor,
    RouteOptimizer,
    TrafficLightOptimizer,
    train_traffic_prediction_model,
    evaluate_model
)

class TestTrafficDataset(unittest.TestCase):
    """Test cases for TrafficDataset class."""
    
    def setUp(self):
        """Set up test data."""
        self.X = np.random.rand(100, 10)  # 100 samples, 10 features
        self.y = np.random.rand(100, 1)   # 100 samples, 1 target
        self.dataset = TrafficDataset(self.X, self.y)
    
    def test_length(self):
        """Test dataset length."""
        self.assertEqual(len(self.dataset), 100)
    
    def test_getitem(self):
        """Test getting an item from the dataset."""
        x, y = self.dataset[0]
        self.assertIsInstance(x, torch.Tensor)
        self.assertIsInstance(y, torch.Tensor)
        self.assertEqual(x.shape, (10,))
        self.assertEqual(y.shape, (1,))

class TestTrafficFlowPredictor(unittest.TestCase):
    """Test cases for TrafficFlowPredictor class."""
    
    def setUp(self):
        """Set up test data and model."""
        # Generate synthetic time series data
        np.random.seed(42)
        self.n_samples = 1000
        self.seq_len = 10
        self.n_features = 5
        self.n_outputs = 2
        
        # Create synthetic data with some pattern
        t = np.linspace(0, 20, self.n_samples)
        noise = 0.1 * np.random.randn(self.n_samples, self.n_features)
        
        # Create features with some patterns
        self.X = np.zeros((self.n_samples, self.n_features))
        for i in range(self.n_features):
            freq = 0.5 + i * 0.1
            self.X[:, i] = np.sin(2 * np.pi * freq * t) + noise[:, i]
        
        # Create targets as functions of the features
        self.y = np.column_stack([
            self.X[:, 0] + 0.5 * self.X[:, 1] + 0.3 * self.X[:, 2],
            0.3 * self.X[:, 2] + 0.7 * self.X[:, 3] - 0.2 * self.X[:, 4]
        ])
        
        # Reshape for sequence prediction
        self.X_seq = np.zeros((self.n_samples - self.seq_len, self.seq_len, self.n_features))
        self.y_seq = np.zeros((self.n_samples - self.seq_len, self.n_outputs))
        
        for i in range(len(self.X_seq)):
            self.X_seq[i] = self.X[i:i+self.seq_len]
            self.y_seq[i] = self.y[i+self.seq_len-1]
        
        # Split into train/validation/test
        n = len(self.X_seq)
        self.X_train = self.X_seq[:int(0.7*n)]
        self.y_train = self.y_seq[:int(0.7*n)]
        self.X_val = self.X_seq[int(0.7*n):int(0.85*n)]
        self.y_val = self.y_seq[int(0.7*n):int(0.85*n)]
        self.X_test = self.X_seq[int(0.85*n):]
        self.y_test = self.y_seq[int(0.85*n):]
        
        # Create model
        self.model = TrafficFlowPredictor(
            model_type='lstm',
            input_size=self.n_features,
            output_size=self.n_outputs,
            hidden_size=32
        )
    
    def test_model_initialization(self):
        """Test model initialization."""
        self.assertIsNotNone(self.model.model)
        self.assertEqual(self.model.model_type, 'lstm')
        self.assertEqual(self.model.input_size, self.n_features)
        self.assertEqual(self.model.output_size, self.n_outputs)
    
    def test_training(self):
        """Test model training."""
        # Train for a small number of epochs
        history = self.model.train(
            self.X_train, 
            self.y_train,
            X_val=self.X_val,
            y_val=self.y_val,
            epochs=5,
            batch_size=32
        )
        
        # Check that training history was recorded
        self.assertIn('train_loss', history)
        self.assertIn('val_loss', history)
        self.assertEqual(len(history['train_loss']), 5)
        self.assertEqual(len(history['val_loss']), 5)
        
        # Check that loss decreased
        self.assertLess(history['train_loss'][-1], history['train_loss'][0])
    
    def test_prediction(self):
        """Test model prediction."""
        # Train the model first
        self.model.train(
            self.X_train, 
            self.y_train,
            epochs=5,
            batch_size=32
        )
        
        # Make predictions
        y_pred = self.model.predict(self.X_test)
        
        # Check predictions shape
        self.assertEqual(y_pred.shape, self.y_test.shape)
    
    def test_save_load(self, tmp_path):
        """Test saving and loading the model."""
        # Train the model first
        self.model.train(
            self.X_train, 
            self.y_train,
            epochs=2,
            batch_size=32
        )
        
        # Save the model
        model_path = tmp_path / "test_model.pt"
        self.model.save(model_path)
        
        # Check that the file was created
        self.assertTrue(model_path.exists())
        
        # Load the model
        loaded_model = TrafficFlowPredictor.load(model_path)
        
        # Check that the loaded model has the same architecture
        self.assertEqual(loaded_model.model_type, self.model.model_type)
        self.assertEqual(loaded_model.input_size, self.model.input_size)
        self.assertEqual(loaded_model.output_size, self.model.output_size)
        
        # Make predictions with both models and compare
        y_pred_original = self.model.predict(self.X_test[:10])
        y_pred_loaded = loaded_model.predict(self.X_test[:10])
        
        np.testing.assert_array_almost_equal(y_pred_original, y_pred_loaded, decimal=4)

class TestRouteOptimizer(unittest.TestCase):
    """Test cases for RouteOptimizer class."""
    
    def setUp(self):
        """Set up test data and optimizer."""
        # Create a simple road network
        self.road_network = nx.DiGraph()
        
        # Add nodes (intersections)
        for i in range(5):
            self.road_network.add_node(i, pos=(i, 0))
        
        # Add edges (roads) with travel times
        self.road_network.add_edge(0, 1, length=100, travel_time=10)
        self.road_network.add_edge(1, 2, length=150, travel_time=15)
        self.road_network.add_edge(2, 3, length=200, travel_time=20)
        self.road_network.add_edge(3, 4, length=100, travel_time=10)
        self.road_network.add_edge(0, 2, length=300, travel_time=30)  # Alternative route
        
        # Create route optimizer
        self.optimizer = RouteOptimizer(self.road_network)
    
    def test_optimize_route(self):
        """Test route optimization."""
        # Test shortest path
        route = self.optimizer.optimize_route(0, 4)
        self.assertEqual(route, [0, 1, 2, 3, 4])  # Should take the direct route
        
        # Test with updated traffic conditions
        traffic_data = {(1, 2): 5}  # Heavy traffic on road 1->2
        self.optimizer.update_traffic_conditions(traffic_data)
        
        # Now should take the alternative route
        route = self.optimizer.optimize_route(0, 4)
        self.assertEqual(route, [0, 2, 3, 4])
    
    def test_update_traffic_conditions(self):
        """Test updating traffic conditions."""
        # Initial travel time
        initial_time = self.road_network[0][1]['travel_time']
        
        # Update with traffic data
        traffic_data = {(0, 1): 10}  # Traffic condition (e.g., vehicles per minute)
        self.optimizer.update_traffic_conditions(traffic_data)
        
        # Check that travel time was updated
        updated_time = self.road_network[0][1]['travel_time']
        self.assertNotEqual(initial_time, updated_time)
        self.assertGreater(updated_time, initial_time)  # Should be slower with traffic

class TestTrafficLightOptimizer(unittest.TestCase):
    """Test cases for TrafficLightOptimizer class."""
    
    def setUp(self):
        """Set up test data and optimizer."""
        self.intersections = [1, 2, 3]
        self.optimizer = TrafficLightOptimizer(self.intersections)
    
    def test_optimize_cycle(self):
        """Test traffic light cycle optimization."""
        # Test with no traffic data
        result = self.optimizer.optimize_cycle(1, {})
        self.assertEqual(result, {'green_time': 30, 'yellow_time': 5, 'cycle_time': 60})
        
        # Test with traffic data
        traffic_data = {
            1: {'north': 10, 'south': 5, 'east': 2, 'west': 3}
        }
        
        result = self.optimizer.optimize_cycle(1, traffic_data)
        
        # Check that result has expected structure
        self.assertIn('green_times', result)
        self.assertIn('yellow_time', result)
        self.assertIn('cycle_time', result)
        
        # Check that green times are proportional to traffic
        green_times = result['green_times']
        self.assertGreater(green_times['north'], green_times['south'])
        self.assertGreater(green_times['south'], green_times['east'])
        
        # Check that cycle time is reasonable
        self.assertGreater(result['cycle_time'], 0)
        self.assertLess(result['cycle_time'], 300)  # Less than 5 minutes

class TestHelperFunctions(unittest.TestCase):
    """Test cases for helper functions."""
    
    def test_train_traffic_prediction_model(self):
        """Test the train_traffic_prediction_model function."""
        # Create synthetic data
        np.random.seed(42)
        X_train = np.random.rand(100, 10, 5)  # 100 samples, 10 time steps, 5 features
        y_train = np.random.rand(100, 2)      # 100 samples, 2 targets
        
        # Train model
        model, history = train_traffic_prediction_model(
            X_train, y_train,
            model_type='lstm',
            epochs=3,
            batch_size=16
        )
        
        # Check that model was trained
        self.assertIsNotNone(model)
        self.assertIn('train_loss', history)
        self.assertEqual(len(history['train_loss']), 3)
    
    def test_evaluate_model(self):
        """Test the evaluate_model function."""
        # Create synthetic data
        np.random.seed(42)
        X_test = np.random.rand(20, 10, 5)  # 20 samples, 10 time steps, 5 features
        y_test = np.random.rand(20, 2)      # 20 samples, 2 targets
        
        # Create a dummy model that returns random predictions
        class DummyModel:
            def predict(self, X):
                return np.random.rand(X.shape[0], 2)
        
        model = DummyModel()
        
        # Evaluate model
        metrics = evaluate_model(model, X_test, y_test)
        
        # Check that metrics were calculated
        self.assertIn('mse', metrics)
        self.assertIn('rmse', metrics)
        self.assertIn('mae', metrics)
        self.assertIn('y_true', metrics)
        self.assertIn('y_pred', metrics)
        
        # Check shapes
        self.assertEqual(metrics['y_true'].shape, (20, 2))
        self.assertEqual(metrics['y_pred'].shape, (20, 2))

if __name__ == '__main__':
    unittest.main()
