"""
Configuration settings for RoadGenius AI.

This module contains all the configuration settings for the RoadGenius AI system,
including file paths, model parameters, and simulation settings.
"""

import os
from pathlib import Path
from typing import Dict, List, Union, Optional
from dataclasses import dataclass, field
from enum import Enum

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'
LOGS_DIR = BASE_DIR / 'logs'
RESULTS_DIR = BASE_DIR / 'results'

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

class VehicleType(str, Enum):
    """Enumeration of vehicle types."""
    CAR = 'car'
    MOTORCYCLE = 'motorcycle'
    BUS = 'bus'
    TRUCK = 'truck'
    AUTO_RICKSHAW = 'auto_rickshaw'
    BICYCLE = 'bicycle'
    PEDESTRIAN = 'pedestrian'

class TrafficLightState(str, Enum):
    """Enumeration of traffic light states."""
    RED = 'red'
    YELLOW = 'yellow'
    GREEN = 'green'

@dataclass
class VehicleConfig:
    """Configuration for a vehicle type."""
    length: float  # meters
    width: float   # meters
    max_speed: float  # km/h
    acceleration: float  # m/s²
    deceleration: float  # m/s²
    color: str  # RGB hex code or named color

# Vehicle configurations
VEHICLE_CONFIGS: Dict[VehicleType, VehicleConfig] = {
    VehicleType.CAR: VehicleConfig(
        length=4.5,
        width=1.8,
        max_speed=120.0,
        acceleration=2.5,
        deceleration=4.5,
        color='#3498db'  # Blue
    ),
    VehicleType.MOTORCYCLE: VehicleConfig(
        length=2.0,
        width=0.8,
        max_speed=100.0,
        acceleration=3.0,
        deceleration=6.0,
        color='#2ecc71'  # Green
    ),
    VehicleType.BUS: VehicleConfig(
        length=12.0,
        width=2.5,
        max_speed=80.0,
        acceleration=1.5,
        deceleration=3.0,
        color='#e74c3c'  # Red
    ),
    VehicleType.TRUCK: VehicleConfig(
        length=15.0,
        width=2.55,
        max_speed=90.0,
        acceleration=1.2,
        deceleration=2.5,
        color='#9b59b6'  # Purple
    ),
    VehicleType.AUTO_RICKSHAW: VehicleConfig(
        length=2.8,
        width=1.5,
        max_speed=60.0,
        acceleration=2.0,
        deceleration=4.0,
        color='#f39c12'  # Orange
    ),
    VehicleType.BICYCLE: VehicleConfig(
        length=1.8,
        width=0.6,
        max_speed=30.0,
        acceleration=1.0,
        deceleration=3.0,
        color='#f1c40f'  # Yellow
    ),
    VehicleType.PEDESTRIAN: VehicleConfig(
        length=0.5,
        width=0.5,
        max_speed=5.0,
        acceleration=1.5,
        deceleration=2.0,
        color='#7f8c8d'  # Gray
    )
}

@dataclass
class SimulationConfig:
    """Configuration for the simulation."""
    time_step: float = 0.1  # seconds
    simulation_speed: float = 1.0  # 1.0 = real-time
    max_vehicles: int = 1000
    spawn_rate: float = 0.1  # vehicles per second
    random_seed: Optional[int] = 42
    
    # Road network settings
    default_lane_width: float = 3.5  # meters
    default_speed_limit: float = 50.0  # km/h
    default_lanes: int = 2
    
    # Traffic light settings
    traffic_light_cycle: Dict[TrafficLightState, float] = field(
        default_factory=lambda: {
            TrafficLightState.RED: 30.0,
            TrafficLightState.GREEN: 25.0,
            TrafficLightState.YELLOW: 5.0
        }
    )
    
    # Visualization settings
    visualization: bool = True
    visualization_fps: int = 30
    save_visualization: bool = False
    visualization_dir: Path = RESULTS_DIR / 'visualizations'
    
    # Logging settings
    log_level: str = 'INFO'
    log_file: Path = LOGS_DIR / 'simulation.log'
    
    def __post_init__(self):
        """Post-initialization processing."""
        # Create visualization directory if it doesn't exist
        if self.save_visualization:
            self.visualization_dir.mkdir(parents=True, exist_ok=True)
        
        # Create logs directory if it doesn't exist
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

@dataclass
class AIConfig:
    """Configuration for AI models."""
    # Computer vision settings
    use_gpu: bool = True
    detection_confidence_threshold: float = 0.5
    tracking_iou_threshold: float = 0.3
    
    # Reinforcement learning settings
    rl_algorithm: str = 'PPO'  # PPO, DQN, A2C, etc.
    learning_rate: float = 0.0003
    gamma: float = 0.99
    batch_size: int = 64
    buffer_size: int = 100000
    learning_starts: int = 1000
    train_freq: int = 4
    gradient_steps: int = 1
    target_update_interval: int = 1000
    
    # Model saving/loading
    save_model: bool = True
    save_freq: int = 10000  # Save model every N steps
    model_dir: Path = MODELS_DIR / 'rl_models'
    
    def __post_init__(self):
        """Post-initialization processing."""
        # Create model directory if it doesn't exist
        if self.save_model:
            self.model_dir.mkdir(parents=True, exist_ok=True)

@dataclass
class CityConfig:
    """Configuration for city-specific settings."""
    name: str
    location: str  # City name or coordinates
    timezone: str = 'Asia/Kolkata'
    
    # Traffic behavior parameters
    avg_speed_limit: float = 50.0  # km/h
    max_speed_limit: float = 80.0  # km/h
    min_speed_limit: float = 20.0  # km/h
    
    # Traffic composition (percentage)
    vehicle_composition: Dict[VehicleType, float] = field(
        default_factory=lambda: {
            VehicleType.CAR: 0.4,
            VehicleType.MOTORCYCLE: 0.3,
            VehicleType.BUS: 0.05,
            VehicleType.TRUCK: 0.05,
            VehicleType.AUTO_RICKSHAW: 0.15,
            VehicleType.BICYCLE: 0.03,
            VehicleType.PEDESTRIAN: 0.02
        }
    )
    
    # Peak hours (24-hour format)
    peak_hours: List[Dict[str, float]] = field(
        default_factory=lambda: [
            {'start': 7, 'end': 10, 'intensity': 0.8},  # Morning peak
            {'start': 17, 'end': 20, 'intensity': 0.9}  # Evening peak
        ]
    )

# Default configurations
DEFAULT_SIMULATION_CONFIG = SimulationConfig()
DEFAULT_AI_CONFIG = AIConfig()
DEFAULT_CITY_CONFIG = CityConfig(
    name='Bangalore',
    location='12.9716° N, 77.5946° E',
    timezone='Asia/Kolkata'
)

def get_city_config(city_name: str) -> CityConfig:
    """Get configuration for a specific city."""
    city_configs = {
        'bangalore': CityConfig(
            name='Bangalore',
            location='12.9716° N, 77.5946° E',
            timezone='Asia/Kolkata',
            avg_speed_limit=45.0,
            max_speed_limit=70.0,
            vehicle_composition={
                VehicleType.CAR: 0.35,
                VehicleType.MOTORCYCLE: 0.35,
                VehicleType.BUS: 0.06,
                VehicleType.TRUCK: 0.04,
                VehicleType.AUTO_RICKSHAW: 0.15,
                VehicleType.BICYCLE: 0.03,
                VehicleType.PEDESTRIAN: 0.02
            }
        ),
        'delhi': CityConfig(
            name='Delhi',
            location='28.6139° N, 77.2090° E',
            timezone='Asia/Kolkata',
            avg_speed_limit=40.0,
            max_speed_limit=70.0,
            vehicle_composition={
                VehicleType.CAR: 0.3,
                VehicleType.MOTORCYCLE: 0.4,
                VehicleType.BUS: 0.08,
                VehicleType.TRUCK: 0.05,
                VehicleType.AUTO_RICKSHAW: 0.12,
                VehicleType.BICYCLE: 0.03,
                VehicleType.PEDESTRIAN: 0.02
            }
        ),
        'mumbai': CityConfig(
            name='Mumbai',
            location='19.0760° N, 72.8777° E',
            timezone='Asia/Kolkata',
            avg_speed_limit=35.0,
            max_speed_limit=60.0,
            vehicle_composition={
                VehicleType.CAR: 0.4,
                VehicleType.MOTORCYCLE: 0.25,
                VehicleType.BUS: 0.1,
                VehicleType.TRUCK: 0.05,
                VehicleType.AUTO_RICKSHAW: 0.15,
                VehicleType.BICYCLE: 0.03,
                VehicleType.PEDESTRIAN: 0.02
            }
        )
    }
    
    return city_configs.get(city_name.lower(), DEFAULT_CITY_CONFIG)

def load_config(config_path: Union[str, Path] = None) -> Dict:
    """Load configuration from a YAML or JSON file."""
    import yaml
    import json
    
    if config_path is None:
        config_path = BASE_DIR / 'config' / 'config.yaml'
    
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        if config_path.suffix.lower() == '.yaml':
            config = yaml.safe_load(f)
        elif config_path.suffix.lower() == '.json':
            config = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")
    
    return config

def save_config(config: Dict, config_path: Union[str, Path] = None) -> None:
    """Save configuration to a YAML or JSON file."""
    import yaml
    import json
    
    if config_path is None:
        config_path = BASE_DIR / 'config' / 'config.yaml'
    
    config_path = Path(config_path)
    
    with open(config_path, 'w') as f:
        if config_path.suffix.lower() == '.yaml':
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        elif config_path.suffix.lower() == '.json':
            json.dump(config, f, indent=4)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")

# Example usage
if __name__ == "__main__":
    # Create a sample config
    config = {
        'simulation': {
            'time_step': 0.1,
            'simulation_speed': 1.0,
            'max_vehicles': 1000,
            'spawn_rate': 0.1
        },
        'ai': {
            'use_gpu': True,
            'rl_algorithm': 'PPO',
            'learning_rate': 0.0003
        },
        'city': {
            'name': 'Bangalore',
            'location': '12.9716° N, 77.5946° E',
            'timezone': 'Asia/Kolkata'
        }
    }
    
    # Save the sample config
    save_config(config, 'sample_config.yaml')
    print("Sample configuration saved to 'sample_config.yaml'")
