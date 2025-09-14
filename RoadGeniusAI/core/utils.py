"""
Utility functions for RoadGenius AI.

This module contains helper functions used throughout the RoadGenius AI system,
including data processing, visualization, and other common operations.
"""

import os
import json
import yaml
import logging
import random
import numpy as np
from typing import Any, Dict, List, Tuple, Union, Optional
from pathlib import Path
from datetime import datetime
from enum import Enum
import cv2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle, Circle, Arrow
import networkx as nx

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class Color(Enum):
    """Common colors used in visualizations."""
    RED = (255, 0, 0)
    GREEN = (0, 255, 0)
    BLUE = (0, 0, 255)
    YELLOW = (255, 255, 0)
    CYAN = (0, 255, 255)
    MAGENTA = (255, 0, 255)
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GRAY = (128, 128, 128)
    ORANGE = (255, 165, 0)
    PURPLE = (128, 0, 128)
    
    @classmethod
    def random(cls) -> 'Color':
        """Return a random color."""
        return random.choice(list(cls))
    
    @classmethod
    def hex_to_rgb(cls, hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color code to RGB tuple."""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    @classmethod
    def rgb_to_hex(cls, rgb: Tuple[int, int, int]) -> str:
        """Convert RGB tuple to hex color code."""
        return '#{:02x}{:02x}{:02x}'.format(*rgb)

def setup_logging(log_file: Optional[Union[str, Path]] = None, 
                 log_level: str = 'INFO', 
                 console: bool = True) -> None:
    """Configure logging for the application.
    
    Args:
        log_file: Path to the log file. If None, logs will only be printed to console.
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        console: Whether to log to console.
    """
    log_level = getattr(logging, log_level.upper(), logging.INFO)
    
    # Clear existing handlers
    logger.handlers = []
    
    # Set log level
    logger.setLevel(log_level)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Add console handler
    if console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # Add file handler if log file is provided
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from a YAML or JSON file.
    
    Args:
        config_path: Path to the configuration file.
        
    Returns:
        Dictionary containing the configuration.
        
    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the config file format is not supported.
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        if config_path.suffix.lower() == '.yaml':
            return yaml.safe_load(f)
        elif config_path.suffix.lower() == '.json':
            return json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")

def save_config(config: Dict[str, Any], config_path: Union[str, Path]) -> None:
    """Save configuration to a YAML or JSON file.
    
    Args:
        config: Dictionary containing the configuration.
        config_path: Path to save the configuration file.
        
    Raises:
        ValueError: If the config file format is not supported.
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        if config_path.suffix.lower() == '.yaml':
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        elif config_path.suffix.lower() == '.json':
            json.dump(config, f, indent=4)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")

def create_timestamped_dir(base_dir: Union[str, Path], 
                         prefix: str = '') -> Path:
    """Create a timestamped directory.
    
    Args:
        base_dir: Base directory where the timestamped directory will be created.
        prefix: Optional prefix for the directory name.
        
    Returns:
        Path to the created directory.
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    dir_name = f"{prefix}_{timestamp}" if prefix else timestamp
    dir_path = Path(base_dir) / dir_name
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path

def ensure_dir(dir_path: Union[str, Path]) -> Path:
    """Ensure that a directory exists, creating it if necessary.
    
    Args:
        dir_path: Path to the directory.
        
    Returns:
        Path to the directory.
    """
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path

def get_relative_path(path: Union[str, Path], 
                    base: Optional[Union[str, Path]] = None) -> Path:
    """Get the path relative to the base directory.
    
    Args:
        path: Path to convert to relative.
        base: Base directory. If None, use the current working directory.
        
    Returns:
        Relative path.
    """
    path = Path(path)
    base = Path(base) if base is not None else Path.cwd()
    return path.relative_to(base)

def get_absolute_path(path: Union[str, Path], 
                    base: Optional[Union[str, Path]] = None) -> Path:
    """Get the absolute path.
    
    Args:
        path: Path to convert to absolute.
        base: Base directory if path is relative. If None, use the current working directory.
        
    Returns:
        Absolute path.
    """
    path = Path(path)
    if path.is_absolute():
        return path
    base = Path(base) if base is not None else Path.cwd()
    return (base / path).resolve()

def random_color() -> Tuple[int, int, int]:
    """Generate a random RGB color.
    
    Returns:
        Tuple of (R, G, B) values in the range [0, 255].
    """
    return (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

def draw_vehicle(image: np.ndarray, 
                position: Tuple[float, float], 
                angle: float, 
                length: float, 
                width: float,
                color: Tuple[int, int, int] = (0, 255, 0),
                alpha: float = 1.0) -> np.ndarray:
    """Draw a vehicle on an image.
    
    Args:
        image: Input image (BGR format).
        position: (x, y) coordinates of the vehicle's center.
        angle: Orientation angle in radians.
        length: Length of the vehicle.
        width: Width of the vehicle.
        color: Color of the vehicle (BGR format).
        alpha: Opacity of the vehicle (0.0 to 1.0).
        
    Returns:
        Image with the vehicle drawn.
    """
    # Create a copy of the image to avoid modifying the original
    img = image.copy()
    
    # Convert position to integers
    x, y = int(position[0]), int(position[1])
    
    # Calculate the four corners of the vehicle
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    
    half_length = length / 2
    half_width = width / 2
    
    corners = [
        (-half_length, -half_width),  # Top-left
        (half_length, -half_width),   # Top-right
        (half_length, half_width),    # Bottom-right
        (-half_length, half_width)    # Bottom-left
    ]
    
    # Rotate and translate corners
    rotated_corners = []
    for dx, dy in corners:
        rx = x + (dx * cos_a - dy * sin_a)
        ry = y + (dx * sin_a + dy * cos_a)
        rotated_corners.append((rx, ry))
    
    # Convert to numpy array for OpenCV
    pts = np.array(rotated_corners, np.int32)
    pts = pts.reshape((-1, 1, 2))
    
    # Draw the vehicle
    if alpha < 1.0:
        # Create a transparent overlay
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    else:
        cv2.fillPoly(img, [pts], color)
    
    # Draw the front of the vehicle
    front_x = x + (half_length * cos_a)
    front_y = y + (half_length * sin_a)
    cv2.line(img, (x, y), (int(front_x), int(front_y)), (0, 0, 0), 1)
    
    return img

def draw_traffic_light(image: np.ndarray, 
                      position: Tuple[int, int], 
                      state: str,
                      radius: int = 10) -> np.ndarray:
    """Draw a traffic light on an image.
    
    Args:
        image: Input image (BGR format).
        position: (x, y) coordinates of the traffic light's center.
        state: Current state of the traffic light ('red', 'yellow', 'green').
        radius: Radius of the traffic light circles.
        
    Returns:
        Image with the traffic light drawn.
    """
    # Define colors for each state
    colors = {
        'red': (0, 0, 255),
        'yellow': (0, 255, 255),
        'green': (0, 255, 0)
    }
    
    # Draw the traffic light box
    x, y = position
    box_width = radius * 2 + 10
    box_height = radius * 6 + 20
    cv2.rectangle(
        image, 
        (x - box_width // 2, y - box_height // 2),
        (x + box_width // 2, y + box_height // 2),
        (50, 50, 50), -1
    )
    
    # Draw the three lights
    light_states = ['red', 'yellow', 'green']
    for i, light_state in enumerate(light_states):
        light_y = y - box_height // 2 + (i * 2 + 1) * radius + 10
        color = colors[light_state] if state == light_state else (100, 100, 100)
        cv2.circle(image, (x, light_y), radius, color, -1)
        cv2.circle(image, (x, light_y), radius, (0, 0, 0), 1)
    
    return image

def plot_road_network(graph: nx.Graph, 
                     ax=None, 
                     node_size: int = 50,
                     node_color: str = 'blue',
                     edge_color: str = 'gray',
                     edge_width: float = 1.0,
                     with_labels: bool = True) -> None:
    """Plot a road network using NetworkX.
    
    Args:
        graph: NetworkX graph representing the road network.
        ax: Matplotlib axis to plot on. If None, a new figure will be created.
        node_size: Size of the nodes.
        node_color: Color of the nodes.
        edge_color: Color of the edges.
        edge_width: Width of the edges.
        with_labels: Whether to display node labels.
    """
    if ax is None:
        plt.figure(figsize=(12, 8))
        ax = plt.gca()
    
    # Get node positions (must be stored as node attributes 'x' and 'y')
    pos = {node: (data['x'], data['y']) for node, data in graph.nodes(data=True)}
    
    # Draw the graph
    nx.draw_networkx_nodes(
        graph, pos, 
        node_size=node_size, 
        node_color=node_color,
        ax=ax
    )
    
    nx.draw_networkx_edges(
        graph, pos, 
        edge_color=edge_color,
        width=edge_width,
        ax=ax
    )
    
    if with_labels:
        nx.draw_networkx_labels(graph, pos, ax=ax)
    
    ax.set_aspect('equal')
    ax.axis('on')
    ax.grid(True, which='both')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('Road Network')

class Timer:
    """A simple timer class for measuring code execution time."""
    
    def __init__(self, name: str = None):
        """Initialize the timer.
        
        Args:
            name: Optional name for the timer.
        """
        self.name = name or 'Timer'
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        """Start the timer when entering the context."""
        self.start_time = datetime.now()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop the timer when exiting the context and log the elapsed time."""
        self.end_time = datetime.now()
        elapsed = self.elapsed()
        logger.info(f"{self.name} completed in {elapsed:.4f} seconds")
    
    def start(self) -> None:
        """Start the timer."""
        self.start_time = datetime.now()
    
    def stop(self) -> float:
        """Stop the timer and return the elapsed time in seconds."""
        self.end_time = datetime.now()
        return self.elapsed()
    
    def elapsed(self) -> float:
        """Return the elapsed time in seconds."""
        if self.start_time is None:
            return 0.0
        end_time = self.end_time or datetime.now()
        return (end_time - self.start_time).total_seconds()
    
    def reset(self) -> None:
        """Reset the timer."""
        self.start_time = None
        self.end_time = None

# Example usage
if __name__ == "__main__":
    # Example of using the Timer context manager
    with Timer("Example timer"):
        # Some time-consuming operation
        import time
        time.sleep(1)
    
    # Example of using the Timer class directly
    timer = Timer("Direct timer usage")
    timer.start()
    time.sleep(0.5)
    elapsed = timer.stop()
    print(f"Elapsed time: {elapsed:.4f} seconds")
