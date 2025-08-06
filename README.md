# KD_classical: Classical Particle Dynamics in Electromagnetic Fields

A Python package for simulating classical particle dynamics in electromagnetic fields, with support for both full Lorentz force and ponderomotive force approximations.

## Overview

This project simulates the motion of charged particles in electromagnetic fields using two different approaches:

1. **Lorentz Force**: Full electromagnetic force including both electric and magnetic field effects
2. **Ponderomotive Force**: Ponderomotive force approximation for particles in oscillating fields

The code is designed for studying particle acceleration, beam dynamics, and plasma physics applications.

## Features

- **Multiple Field Types**: Support for plane wave electromagnetic fields
- **Dual Dynamics**: Choose between Lorentz and ponderomotive force descriptions
- **Parallel Processing**: Efficient ensemble simulations using multiprocessing
- **Visualization**: Built-in plotting and animation tools
- **Reproducible Results**: Configurable random seed for consistent simulations

## Installation

### Prerequisites

- Python 3.8 or higher
- NumPy
- SciPy
- Matplotlib
- tqdm

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd KD_classical
```

2. Install dependencies:
```bash
pip install numpy scipy matplotlib tqdm
```

## Usage

### Basic Example

```python
import sys
import os
sys.path.insert(0, os.path.abspath("src"))

from src.particles import Particle, Particle_parameters, simulate_ensemble_parallel
import src.fields as fields

# Create electromagnetic fields
fields_list = [
    fields.plane_wave_field(xi=0.1, Nc=10, theta_n=0.0, zeta_x=1.0 + 0.0j, zeta_y=0.0 + 0.0j, delay=1.0),
    fields.plane_wave_field(xi=0.1, Nc=10, theta_n=1.0, zeta_x=1.0 + 0.0j, zeta_y=0.0 + 0.0j, delay=0.0),
]

# Create particle ensemble
parameters = Particle_parameters(R0=5.0, t0=0.0, theta0=0.0, phi0=0.0)
particles = [Particle(parameters) for _ in range(1000)]

# Run simulation with Lorentz force
particles = simulate_ensemble_parallel(particles, fields_list, rhs_type="lorentz")

# Run simulation with ponderomotive force
particles = simulate_ensemble_parallel(particles, fields_list, rhs_type="ponderomotive")
```

### Field Parameters

- `xi`: Field strength parameter
- `omega`: Angular frequency
- `tau`: Pulse duration
- `Nc`: Number of cycles
- `theta_n`, `phi_n`: Propagation direction angles
- `zeta_x`, `zeta_y`: Polarization parameters
- `delay`: Time delay between fields

### Particle Parameters

- `R0`: Initial radius of particle distribution
- `t0`: Initial time
- `theta0`, `phi0`: Initial direction angles

## Code Structure

```
KD_classical/
├── src/
│   ├── __init__.py
│   ├── aux.py          # Utility functions and coordinate mappings
│   ├── fields.py       # Electromagnetic field definitions
│   ├── particles.py    # Particle dynamics and simulation
│   └── units.py        # Physical constants and units
├── data/               # Output data and plots
├── run.py             # Main simulation script
└── README.md
```

## Key Components

### Fields (`src/fields.py`)

- `plane_wave_field`: Electromagnetic plane wave implementation
- `F_exact`: Exact Faraday tensor calculation
- `F_num`: Numerical Faraday tensor using finite differences
- `dressed_mass`: Ponderomotive mass calculation
- `gradient_dressed_mass`: Gradient of ponderomotive mass

### Particles (`src/particles.py`)

- `Particle`: Individual particle class
- `lorentz_rhs`: Lorentz force right-hand side
- `ponderomotive_rhs`: Ponderomotive force right-hand side
- `simulate_ensemble_parallel`: Parallel ensemble simulation
- `plot_final_state`: Final state visualization
- `plot_coordinate_evolution`: Time evolution plotting

## Physics

### Lorentz Force
The full electromagnetic force on a charged particle:

### Ponderomotive Force
The averaged force in oscillating fields:

## Output

The simulation generates:
- Final state plots showing particle distributions
- Time evolution plots of particle coordinates
- Momentum evolution plots
- Field strength visualizations

## Performance

- **Parallel Processing**: Uses multiprocessing for ensemble simulations
- **Optimized Field Calculations**: Pre-computed field structures for efficiency
- **Configurable Accuracy**: Adjustable integration tolerances

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License


## Citation

If you use this code in your research, please cite:
