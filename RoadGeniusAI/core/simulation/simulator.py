"""
Core Simulation Module for RoadGenius AI.

This module contains the main simulation logic for the traffic simulation,
including vehicle movement, traffic rules, and simulation state management.
"""

import logging
import time
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum, auto
import networkx as nx
from datetime import datetime, timedelta
import random

from ..utils import Timer
from ..config.settings import VehicleType, VEHICLE_CONFIGS, SimulationConfig, CityConfig

logger = logging.getLogger(__name__)


class TrafficLight:
    """Represents a traffic light at an intersection."""
    
    def __init__(self, cycle: Dict[str, float] = None):
        """Initialize traffic light with cycle times.
        
        Args:
            cycle: Dictionary mapping light states to durations (seconds)
        """
        self.cycle = cycle or {
            'red': 30.0,
            'yellow': 5.0,
            'green': 25.0
        }
        self.state = 'red'
        self.last_change = time.time()
        self.cycle_position = 0.0  # Position in the current state (0 to 1)
        
    def update(self, current_time: float) -> None:
        """Update traffic light state based on time.
        
        Args:
            current_time: Current simulation time in seconds
        """
        elapsed = current_time - self.last_change
        current_state_duration = self.cycle[self.state]
        
        if elapsed >= current_state_duration:
            # Move to next state in cycle
            if self.state == 'red':
                self.state = 'green'
            elif self.state == 'green':
                self.state = 'yellow'
            else:  # yellow
                self.state = 'red'
            self.last_change = current_time
            self.cycle_position = 0.0
        else:
            self.cycle_position = elapsed / current_state_duration
    
    def get_state(self) -> str:
        """Get current traffic light state."""
        return self.state
    
    def get_remaining_time(self, current_time: float) -> float:
        """Get remaining time in current state."""
        return max(0, self.cycle[self.state] - (current_time - self.last_change))

@dataclass
class Vehicle:
    """Represents a vehicle in the simulation."""
    
    vehicle_id: str
    vehicle_type: VehicleType
    route: List[Tuple[float, float]]  # List of (x, y) coordinates
    
    # Dynamic properties
    position: Tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))
    speed: float = 0.0  # m/s
    acceleration: float = 0.0  # m/s²
    current_waypoint: int = 0
    
    def __post_init__(self):
        """Initialize vehicle position to the start of the route."""
        if self.route:
            self.position = self.route[0]
    
    def update(self, dt: float, traffic_lights: Dict[Tuple[float, float], str] = None) -> None:
        """Update vehicle state.
        
        Args:
            dt: Time step in seconds
            traffic_lights: Dictionary mapping positions to traffic light states
        """
        if not self.route:
            return
            
        # Get current target waypoint
        target = self.route[self.current_waypoint]
        
        # Calculate direction vector to target
        dx = target[0] - self.position[0]
        dy = target[1] - self.position[1]
        distance = np.hypot(dx, dy)
        
        if distance < 1.0:  # Reached waypoint
            self.current_waypoint = (self.current_waypoint + 1) % len(self.route)
            target = self.route[self.current_waypoint]
            dx = target[0] - self.position[0]
            dy = target[1] - self.position[1]
            distance = np.hypot(dx, dy)
        
        # Normalize direction
        if distance > 0:
            direction = (dx/distance, dy/distance)
        else:
            direction = (0, 0)
        
        # Check for traffic lights
        if traffic_lights:
            next_intersection = self._get_next_intersection()
            if next_intersection in traffic_lights:
                light_state = traffic_lights[next_intersection]
                if light_state != 'green' and distance < 20.0:  # Slow down for red/yellow lights
                    target_speed = 0.0
                    self.acceleration = -5.0  # Decelerate
                else:
                    target_speed = VEHICLE_CONFIGS[self.vehicle_type].max_speed / 3.6  # km/h to m/s
                    self.acceleration = 2.0  # Accelerate
        
        # Update speed and position
        self.speed = max(0, min(self.speed + self.acceleration * dt, 
                              VEHICLE_CONFIGS[self.vehicle_type].max_speed / 3.6))
        
        # Update position
        self.position = (
            self.position[0] + direction[0] * self.speed * dt,
            self.position[1] + direction[1] * self.speed * dt
        )
    
    def _get_next_intersection(self) -> Optional[Tuple[float, float]]:
        """Get the next intersection in the route."""
        for i in range(self.current_waypoint, len(self.route)):
            # In a real implementation, we'd check if this is an intersection
            # For now, we'll assume all waypoints are intersections
            return self.route[i]
        return None

class TrafficSimulator:
    """Main simulation class for RoadGenius AI."""
    
    def __init__(self, config: SimulationConfig = None, city_config: CityConfig = None):
        """Initialize the traffic simulator.
        
        Args:
            config: Simulation configuration
            city_config: City-specific configuration
        """
        self.config = config or SimulationConfig()
        self.city_config = city_config or CityConfig(name='Bangalore')
        
        # Simulation state
        self.vehicles: Dict[str, Vehicle] = {}
        self.traffic_lights: Dict[Tuple[float, float], TrafficLight] = {}
        self.road_network = nx.Graph()
        self.simulation_time = 0.0
        self.running = False
        
        # Initialize road network based on city configuration
        self._initialize_road_network()
        
    def _initialize_road_network(self) -> None:
        """Initialize the road network graph based on city configuration."""
        # In a real implementation, this would load from OpenStreetMap or similar
        # For now, we'll create a simple grid
        grid_size = 5  # 5x5 grid
        for i in range(grid_size):
            for j in range(grid_size):
                # Add node at (i*100, j*100)
                node_id = f"{i}_{j}"
                self.road_network.add_node(node_id, pos=(i*100.0, j*100.0))
                
                # Connect to adjacent nodes
                if i > 0:
                    self.road_network.add_edge(f"{i-1}_{j}", node_id, 
                                              length=100.0, lanes=2)
                if j > 0:
                    self.road_network.add_edge(f"{i}_{j-1}", node_id, 
                                              length=100.0, lanes=2)
        
        # Add traffic lights at intersections
        for node in self.road_network.nodes():
            pos = self.road_network.nodes[node]['pos']
            self.traffic_lights[pos] = TrafficLight()
    
    def add_vehicle(self, vehicle_type: VehicleType = None, 
                   route: List[Tuple[float, float]] = None) -> str:
        """Add a vehicle to the simulation.
        
        Args:
            vehicle_type: Type of vehicle to add
            route: Optional predefined route for the vehicle
            
        Returns:
            ID of the created vehicle
        """
        if vehicle_type is None:
            # Randomly select vehicle type based on city configuration
            vehicle_type = random.choices(
                list(self.city_config.vehicle_composition.keys()),
                weights=self.city_config.vehicle_composition.values()
            )[0]
        
        if route is None:
            # Generate a random route
            nodes = list(self.road_network.nodes())
            start = random.choice(nodes)
            end = random.choice([n for n in nodes if n != start])
            
            try:
                path = nx.shortest_path(self.road_network, start, end, weight='length')
                route = [self.road_network.nodes[n]['pos'] for n in path]
            except nx.NetworkXNoPath:
                # If no path exists, just use the start position
                route = [self.road_network.nodes[start]['pos']]
        
        # Create and add vehicle
        vehicle_id = f"veh_{len(self.vehicles)}_{vehicle_type.value}"
        self.vehicles[vehicle_id] = Vehicle(
            vehicle_id=vehicle_id,
            vehicle_type=vehicle_type,
            route=route
        )
        
        return vehicle_id
    
    def update(self, dt: float) -> None:
        """Update the simulation by one time step.
        
        Args:
            dt: Time step in seconds
        """
        if not self.running:
            return
        
        # Update traffic lights
        current_time = time.time()
        traffic_light_states = {
            pos: light.get_state() 
            for pos, light in self.traffic_lights.items()
        }
        
        # Update vehicles
        for vehicle in self.vehicles.values():
            vehicle.update(dt, traffic_light_states)
        
        # Update traffic lights
        for light in self.traffic_lights.values():
            light.update(current_time)
        
        self.simulation_time += dt
    
    def start(self) -> None:
        """Start the simulation."""
        self.running = True
        logger.info("Simulation started")
    
    def stop(self) -> None:
        """Stop the simulation."""
        self.running = False
        logger.info("Simulation stopped")
    
    def reset(self) -> None:
        """Reset the simulation to its initial state."""
        self.vehicles.clear()
        for light in self.traffic_lights.values():
            light.state = 'red'
            light.last_change = time.time()
        self.simulation_time = 0.0
        self.running = False
        logger.info("Simulation reset")
    
    def get_vehicle_positions(self) -> Dict[str, Tuple[float, float]]:
        """Get current positions of all vehicles.
        
        Returns:
            Dictionary mapping vehicle IDs to (x, y) positions
        """
        return {vid: (v.position[0], v.position[1]) for vid, v in self.vehicles.items()}
    
    def get_traffic_light_states(self) -> Dict[Tuple[float, float], str]:
        """Get current states of all traffic lights.
        
        Returns:
            Dictionary mapping traffic light positions to their current state
        """
        return {pos: light.get_state() for pos, light in self.traffic_lights.items()}


def run_simulation(duration: float = 60.0, time_step: float = 0.1) -> None:
    """Run a simple simulation with visualization.
    
    Args:
        duration: Total simulation duration in seconds
        time_step: Time step for each simulation update in seconds
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from ..utils import Color
    
    # Initialize simulator
    sim = TrafficSimulator()
    
    # Add some vehicles
    for _ in range(20):
        sim.add_vehicle()
    
    # Set up visualization
    fig, ax = plt.subplots(figsize=(10, 10))
    
    def update(frame):
        ax.clear()
        
        # Update simulation
        sim.update(time_step)
        
        # Draw road network
        for (u, v, data) in sim.road_network.edges(data=True):
            u_pos = sim.road_network.nodes[u]['pos']
            v_pos = sim.road_network.nodes[v]['pos']
            ax.plot([u_pos[0], v_pos[0]], [u_pos[1], v_pos[1]], 'k-', alpha=0.5)
        
        # Draw traffic lights
        for pos, light in sim.traffic_lights.items():
            color = 'red' if light.get_state() == 'red' else 'yellow' if light.get_state() == 'yellow' else 'green'
            ax.plot(pos[0], pos[1], 'o', markersize=10, color=color)
        
        # Draw vehicles
        for vid, pos in sim.get_vehicle_positions().items():
            vehicle = sim.vehicles[vid]
            color = Color[vehicle.vehicle_type.name].value
            ax.plot(pos[0], pos[1], 's', color=tuple(c/255 for c in color), markersize=8)
        
        ax.set_title(f'Traffic Simulation (t={sim.simulation_time:.1f}s)')
        ax.set_xlim(-50, 550)
        ax.set_ylim(-50, 550)
        ax.set_aspect('equal')
        ax.grid(True)
    
    # Start simulation
    sim.start()
    
    # Create animation
    ani = FuncAnimation(fig, update, frames=int(duration/time_step), 
                        interval=time_step*1000, repeat=False)
    
    plt.show()
    
    # Stop simulation
    sim.stop()


if __name__ == "__main__":
    # Run a demo simulation
    run_simulation(duration=60.0)
