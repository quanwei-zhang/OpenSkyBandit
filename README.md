# OpenSkyBandit

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
<!-- https://opensource.org/licenses/MIT -->

OpenSkyBandit is a simulation framework for optimizing satellite communication strategies using multi-armed bandit algorithms. It models user terminals with field-of-view constraints, obstruction maps, and real-time network performance metrics to evaluate and compare different satellite selection strategies.

## Features

- **Satellite Orbital Modeling**: Uses Skyfield library for accurate satellite position calculations from TLE data
- **Field-of-View Simulation**: Implements elliptical FOV models for user terminals with tilt and boresight parameters (please see [this paper](https://onlineacademiccommunity.uvic.ca/starlink/wp-content/uploads/sites/8876/2024/09/leonet24-ali.pdf) and corresponding [code](https://github.com/aliahan/SatInView) for more details)
- **Obstruction Mapping**: Integrates real-world obstruction data for accurate visibility calculations
- **Multi-Armed Bandit Algorithms**: Implements various strategies including EXP3, SkyBandit, and baseline methods
- **Network Emulation**: Supports both mock RTT providers and Docker-based Mininet network simulation
- **Data Collection**: Comprehensive logging of emulation results for analysis and visualization

## Installation

### Prerequisites

- Python 3.8+
- Docker (required for Mininet-based network emulation)

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/quanwei-zhang/OpenSkyBandit.git
   cd OpenSkyBandit
   ```

2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. (Optional) For Mininet-based simulations:
   - Install Docker (required)
   - The code will automatically pull and use the Mininet container image (`containernet/containernet:latest`)
   - No separate Mininet installation on host OS is supported

## Usage

### Running Simulations

The main entry point is `run.py`, which runs experiments comparing different strategies:

```bash
python run.py
```

This will run simulations for configured user terminals (Victoria and Ottawa) using the specified strategies and duration.

### Configuration

Edit `run.py` to modify:
- **RTT_PROVIDER**: Choose between "mock" (fast synthetic) or "mininet" (real network emulation)
- **UTS**: User terminal configurations including location, tilt, boresight, and data paths
- **STRATEGIES**: List of strategies to compare (e.g., "skybandit_full", "sbexp3", "weighted_random", "highest_elevation")
- **DURATION_HOURS**: Simulation duration
- **RUN_TIMES**: Number of experimental runs for statistical significance

### Data Files

The `data/` directory contains:
- `starlink.tle`: Two-Line Element data for Starlink satellites
- `ottawa/` and `victoria/`: Location-specific data including obstruction maps and status files
- `grpc/`: Historical GRPC status data for analysis

### Visualization

Use the provided Jupyter notebooks:
- `visulization.ipynb`: Visualize simulation results and performance metrics leveraging the extensive functions offered by `utils/extractor.py` and `utils/visualizer.py` for visualizing the results

## Project Structure

```
OpenSkyBandit/
├── src/                    # Core algorithms
│   ├── bandit.py          # Multi-armed bandit implementations
│   └── rtt.py             # Round-trip time providers
├── utils/                 # Utility modules
│   ├── extractor.py       # Data extraction utilities
│   ├── ob_map.py          # Obstruction map handling
│   ├── orbit.py           # Orbital calculations
│   ├── satellite.py       # Satellite modeling
│   ├── user_terminal.py   # User terminal simulation
│   └── visualizer.py      # Visualization helpers
├── data/                  # Data files
│   ├── starlink.tle      # Satellite TLE data
│   ├── ottawa/           # Ottawa terminal data
│   └── victoria/         # Victoria terminal data
├── run.py                 # Main experiment runner
├── sim.py                 # Simulation engine
├── requirements.txt       # Python dependencies
└── README.md             # This file
```


## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and add tests
4. Run simulations to ensure everything works
5. Commit your changes: `git commit -am 'Add feature'`
6. Push to the branch: `git push origin feature-name`
7. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

<!-- ## Citation

If you use this code in your research, please cite:

```bibtex
@software{openskybandit,
  title = {OpenSkyBandit: Satellite Communication Optimization Framework},
  author = {Zhang, Quanwei},
  url = {https://github.com/quanwei-zhang/OpenSkyBandit},
  year = {2024}
}
``` -->

## Acknowledgments

- Built on [Skyfield](https://rhodesmill.org/skyfield/) for astronomical calculations
- Uses [Containernet](https://containernet.github.io/) (Docker-based Mininet) for network emulation
- Inspired by research on satellite constellation optimization and [xeoverse LEO simulation platform](https://netsys.surrey.ac.uk/softwares/xeoverse/)