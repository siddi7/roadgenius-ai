"""
Traffic Simulator Module

This module contains the core simulation logic for the RoadGenius AI system,
including road network generation, vehicle behavior modeling, and traffic simulation.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
from dataclasses import dataclass
from enum import Enum, auto
import time

class VehicleType(Enum):
    """Enumeration of different vehicle types in the simulation."""
    CAR = auto()
    MOTORCYCLE = auto()
    BUS = auto()
    TRUCK = auto()
    AUTO_RICKSHAW = auto()
    BICYCLE = auto()
    PEDESTRIAN = auto()

@dataclass
class Vehicle:
    """Class representing a vehicle in the simulation."""
    vehicle_id: str
    vehicle_type: VehicleType
    position: Tuple[float, float]
    speed: float
    max_speed: float
    acceleration: float
    route: List[Tuple[float, float]]
    current_route_index: int = 0
    
    def update_position(self, time_step: float) -> None:
        """Update the vehicle's position based on its current speed and acceleration."""
        # Update speed (ensure it doesn't exceed max_speed)
        self.speed = min(self.speed + self.acceleration * time_step, self.max_speed)
        
        # Update position if we have a route
        if self.current_route_index < len(self.route) - 1:
            current_node = self.route[self.current_route_index]
            next_node = self.route[self.current_route_index + 1]
            
            # Calculate direction vector
            direction = np.array(next_node) - np.array(current_node)
            distance = np.linalg.norm(direction)
            
            if distance > 0:
                direction = direction / distance  # Normalize
                
                # Move along the direction vector
                movement = direction * self.speed * time_step
                new_position = np.array(self.position) + movement
                
                # If we've passed the next node, move to the next segment
                if np.linalg.norm(new_position - np.array(current_node)) >= distance:
                    self.position = next_node
                    self.current_route_index += 1
                else:
                    self.position = tuple(new_position)

class TrafficLightState(Enum):
    """Enumeration of traffic light states."""
    RED = auto()
    YELLOW = auto()
    GREEN = auto()

class TrafficLight:
    """Class representing a traffic light at an intersection."""
    
    def __init__(self, position: Tuple[float, float], cycle: Dict[TrafficLightState, float]):
        self.position = position
        self.cycle = cycle
        self.current_state = TrafficLightState.RED
        self.time_in_state = 0.0
        self.state_order = [
            TrafficLightState.RED,
            TrafficLightState.GREEN,
            TrafficLightState.YELLOW
        ]
        self.current_state_index = 0
    
    def update(self, time_step: float) -> None:
        """Update the traffic light state based on the cycle time."""
        self.time_in_state += time_step
        current_state_duration = self.cycle.get(self.current_state, 0)
        
        if self.time_in_state >= current_state_duration:
            self.time_in_state = 0.0
            self.current_state_index = (self.current_state_index + 1) % len(self.state_order)
            self.current_state = self.state_order[self.current_state_index]

class RoadNetwork:
    """Class representing the road network graph."""
    
    def __init__(self):
        self.graph = nx.Graph()
        self.traffic_lights = {}
    
    def add_intersection(self, intersection_id: str, position: Tuple[float, float]) -> None:
        """Add an intersection to the road network."""
        self.graph.add_node(intersection_id, pos=position, type='intersection')
    
    def add_road(self, start_id: str, end_id: str, length: float, lanes: int = 2, speed_limit: float = 50.0) -> None:
        """Add a road between two intersections."""
        self.graph.add_edge(
            start_id, end_id, 
            length=length, 
            lanes=lanes, 
            speed_limit=speed_limit,
            vehicles=[]
        )
    
    def add_traffic_light(self, intersection_id: str, cycle: Dict[TrafficLightState, float]) -> None:
        """Add a traffic light to an intersection."""
        if intersection_id in self.graph.nodes:
            self.traffic_lights[intersection_id] = TrafficLight(
                position=self.graph.nodes[intersection_id]['pos'],
                cycle=cycle
            )
    
    def find_route(self, start_id: str, end_id: str) -> List[Tuple[float, float]]:
        """Find the shortest path between two intersections."""
        try:
            path = nx.shortest_path(self.graph, start_id, end_id, weight='length')
            return [self.graph.nodes[node_id]['pos'] for node_id in path]
        except nx.NetworkXNoPath:
            return []

class TrafficSimulator:
    """Main class for traffic simulation."""
    
    def __init__(self, location: str = "Bangalore"):
        self.location = location
        self.road_network = RoadNetwork()
        self.vehicles = {}
        self.time = 0.0
        self.time_step = 0.1  # seconds
        self.vehicle_counter = 0
        
        # Initialize the road network for the specified location
        self._initialize_road_network()
    
    def _initialize_road_network(self) -> None:
        """Initialize the road network based on the location."""
        # This is a placeholder - in a real implementation, this would load
        # actual road network data for the specified location
        if self.location == "Bangalore":
            # Example: Create a simple grid network
            grid_size = 5
            for i in range(grid_size):
                for j in range(grid_size):
                    node_id = f"{i}_{j}"
                    self.road_network.add_intersection(node_id, (i * 100, j * 100))
                    
                    # Connect to left node
                    if i > 0:
                        self.road_network.add_road(
                            f"{i-1}_{j}", node_id, 
                            length=100,  # meters
                            lanes=2,
                            speed_limit=40.0  # km/h
                        )
                    
                    # Connect to top node
                    if j > 0:
                        self.road_network.add_road(
                            f"{i}_{j-1}", node_id,
                            length=100,  # meters
                            lanes=2,
                            speed_limit=40.0  # km/h
                        )
            
            # Add traffic lights to some intersections
            for i in range(1, grid_size, 2):
                for j in range(1, grid_size, 2):
                    self.road_network.add_traffic_light(
                        f"{i}_{j}",
                        cycle={
                            TrafficLightState.RED: 30.0,  # 30 seconds red
                            TrafficLightState.GREEN: 25.0,  # 25 seconds green
                            TrafficLightState.YELLOW: 5.0  # 5 seconds yellow
                        }
                    )
    
    def add_vehicle(self, start_id: str, end_id: str, vehicle_type: VehicleType = VehicleType.CAR) -> str:
        """Add a vehicle to the simulation."""
        route = self.road_network.find_route(start_id, end_id)
        if not route:
            raise ValueError(f"No valid route from {start_id} to {end_id}")
        
        # Generate a unique vehicle ID
        vehicle_id = f"vehicle_{self.vehicle_counter}"
        self.vehicle_counter += 1
        
        # Create the vehicle
        self.vehicles[vehicle_id] = Vehicle(
            vehicle_id=vehicle_id,
            vehicle_type=vehicle_type,
            position=route[0],
            speed=0.0,
            max_speed=60.0,  # km/h
            acceleration=2.0,  # m/s²
            route=route
        )
        
        return vehicle_id
    
    def update(self) -> None:
        """Update the simulation by one time step."""
        # Update traffic lights
        for traffic_light in self.road_network.traffic_lights.values():
            traffic_light.update(self.time_step)
        
        # Update vehicle positions
        for vehicle in self.vehicles.values():
            # Simple behavior: slow down for red lights, speed up for green
            next_node = vehicle.route[vehicle.current_route_index + 1] if vehicle.current_route_index < len(vehicle.route) - 1 else None
            
            if next_node:
                # Check if there's a red light ahead
                for intersection_id, traffic_light in self.road_network.traffic_lights.items():
                    intersection_pos = self.road_network.graph.nodes[intersection_id]['pos']
                    if np.allclose(intersection_pos, next_node) and traffic_light.current_state == TrafficLightState.RED:
                        # Slow down for red light
                        vehicle.acceleration = -2.0
                        break
                else:
                    # No red light ahead, accelerate
                    vehicle.acceleration = 2.0
            
            # Update vehicle position
            vehicle.update_position(self.time_step)
        
        # Update simulation time
        self.time += self.time_step
    
    def run_simulation(self, duration: float = 3600.0) -> Dict:
        """Run the simulation for the specified duration."""
        start_time = time.time()
        num_steps = int(duration / self.time_step)
        
        # Add some vehicles
        self._add_random_vehicles(50)
        
        # Run the simulation
        for step in range(num_steps):
            self.update()
            
            # Print progress
            if step % 100 == 0:
                print(f"Simulation progress: {step/num_steps*100:.1f}%")
        
        # Calculate and return simulation statistics
        return {
            'simulation_time': time.time() - start_time,
            'num_vehicles': len(self.vehicles),
            'average_speed': self._calculate_average_speed(),
            'total_distance': self._calculate_total_distance()
        }
    
    def _add_random_vehicles(self, count: int) -> None:
        """Add random vehicles to the simulation."""
        nodes = list(self.road_network.graph.nodes())
        vehicle_types = list(VehicleType)
        
        for _ in range(count):
            if len(nodes) < 2:
                break
                
            start, end = np.random.choice(nodes, 2, replace=False)
            vehicle_type = np.random.choice(vehicle_types)
            
            try:
                self.add_vehicle(start, end, vehicle_type)
            except ValueError:
                continue  # Skip if no valid route
    
    def _calculate_average_speed(self) -> float:
        """Calculate the average speed of all vehicles."""
        if not self.vehicles:
            return 0.0
        return sum(vehicle.speed for vehicle in self.vehicles.values()) / len(self.vehicles)
    
    def _calculate_total_distance(self) -> float:
        """Calculate the total distance traveled by all vehicles."""
        total_distance = 0.0
        for vehicle in self.vehicles.values():
            for i in range(len(vehicle.route) - 1):
                total_distance += np.linalg.norm(
                    np.array(vehicle.route[i+1]) - np.array(vehicle.route[i])
                )
        return total_distance
    
    def visualize(self) -> None:
        """Visualize the current state of the simulation."""
        plt.figure(figsize=(10, 10))
        
        # Draw roads
        for u, v, data in self.road_network.graph.edges(data=True):
            u_pos = self.road_network.graph.nodes[u]['pos']
            v_pos = self.road_network.graph.nodes[v]['pos']
            plt.plot([u_pos[0], v_pos[0]], [u_pos[1], v_pos[1]], 'k-', alpha=0.5)
        
        # Draw intersections
        for node_id, data in self.road_network.graph.nodes(data=True):
            plt.plot(data['pos'][0], data['pos'][1], 'ko', markersize=10)
            
            # Draw traffic lights
            if node_id in self.road_network.traffic_lights:
                light = self.road_network.traffic_lights[node_id]
                color = 'red' if light.current_state == TrafficLightState.RED else \
                        'yellow' if light.current_state == TrafficLightState.YELLOW else 'green'
                plt.plot(data['pos'][0], data['pos'][1], 'o', markersize=15, 
                         markerfacecolor=color, markeredgecolor='black')
        
        # Draw vehicles
        vehicle_colors = {
            VehicleType.CAR: 'blue',
            VehicleType.MOTORCYCLE: 'green',
            VehicleType.BUS: 'red',
            VehicleType.TRUCK: 'purple',
            VehicleType.AUTO_RICKSHAW: 'orange',
            VehicleType.BICYCLE: 'cyan',
            VehicleType.PEDESTRIAN: 'magenta'
        }
        
        for vehicle in self.vehicles.values():
            plt.plot(
                vehicle.position[0], 
                vehicle.position[1], 
                'o', 
                color=vehicle_colors.get(vehicle.vehicle_type, 'black'),
                markersize=8
            )
        
        plt.title(f"Traffic Simulation - {self.location}")
        plt.xlabel("X Position (m)")
        plt.ylabel("Y Position (m)")
        plt.grid(True)
        plt.axis('equal')
        plt.show()

# Example usage
if __name__ == "__main__":
    # Create and run a simulation
    simulator = TrafficSimulator("Bangalore")
    
    # Run the simulation for 1 hour
    stats = simulator.run_simulation(duration=3600.0)
    
    # Print statistics
    print("\nSimulation complete!")
    print(f"Total simulation time: {stats['simulation_time']:.2f} seconds")
    print(f"Number of vehicles: {stats['num_vehicles']}")
    print(f"Average speed: {stats['average_speed']:.2f} km/h")
    print(f"Total distance traveled: {stats['total_distance']:.2f} meters")
    
    # Visualize the final state
    simulator.visualize()
