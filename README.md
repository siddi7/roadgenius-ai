# RoadGenius AI: Smart Traffic Management System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

RoadGenius AI is an intelligent traffic management system that leverages AI/ML techniques to optimize traffic flow, reduce congestion, and improve urban mobility. The system includes modules for traffic simulation, prediction, route optimization, and adaptive traffic light control.

## Features

- 🚦 **Intelligent Traffic Simulation**
  - Realistic vehicle movement and behavior modeling
  - Configurable traffic scenarios and patterns
  - Support for different vehicle types and behaviors

- 🧠 **AI-Powered Prediction**
  - Traffic flow forecasting using LSTM/GRU neural networks
  - Time-series analysis for congestion prediction
  - Multi-step ahead forecasting

- 🚗 **Dynamic Route Optimization**
  - Real-time route planning based on current traffic conditions
  - Adaptive routing to minimize travel time
  - Support for emergency vehicle prioritization

- 🚥 **Adaptive Traffic Light Control**
  - AI-optimized traffic light timing
  - Coordination between intersections
  - Emergency vehicle preemption

- 📊 **Interactive Visualization**
  - Real-time traffic visualization
  - Performance metrics and analytics
  - Historical data analysis

## Installation

### Prerequisites

- Python 3.8 or higher
- MATLAB R2023b or later (for MATLAB integration)
- Git

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/siddi7/roadgenius-ai.git
   cd roadgenius-ai
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   # On Windows
   python -m venv venv
   .\venv\Scripts\activate
   
   # On macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

4. (Optional) Install MATLAB Engine for Python if using MATLAB integration:
   ```bash
   cd "matlabroot/extern/engines/python"
   python setup.py install
   ```

## Usage

### Running the Simulation

```python
from core.simulation.simulator import TrafficSimulator

# Create a new simulation
simulator = TrafficSimulator(location="Bangalore")

# Add vehicles
simulator.add_vehicle(start_id="A1", end_id="B2", vehicle_type="car")

# Run the simulation
simulator.run_simulation(duration=3600)  # 1 hour simulation

# Visualize the results
simulator.visualize()
```

### Training a Traffic Prediction Model

```python
from ai.traffic_predictor import train_traffic_prediction_model
import numpy as np

# Generate sample data (replace with real traffic data)
X_train = np.random.rand(1000, 10, 5)  # 1000 samples, 10 time steps, 5 features
y_train = np.random.rand(1000, 2)      # 1000 samples, 2 targets

# Train the model
model, history = train_traffic_prediction_model(
    X_train, y_train,
    model_type='lstm',
    epochs=50,
    batch_size=32
)

# Save the model
model.save("models/traffic_predictor.pt")
```

## Project Structure

```
RoadGeniusAI/
├── ai/                     # AI/ML models and algorithms
│   └── traffic_predictor.py
├── config/                 # Configuration files
│   └── settings.py
├── core/                   # Core simulation logic
│   ├── simulation/
│   │   └── simulator.py
│   └── utils.py
├── tests/                  # Unit and integration tests
│   └── test_ai_models.py
├── .gitignore             # Git ignore file
├── README.md              # This file
├── requirements.txt       # Python dependencies
└── setup.py              # Package installation script
```

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a new branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with ❤️ for Smart India Hackathon 2024
- Special thanks to our mentors and the open-source community
