"""
Simulation Module for Obstruction Map Construction.

Orchestrates the simulation loop:
1. Load configuration and data
2. Run simulation with selected strategy
3. Log results to CSV
4. Track exploration progress
"""
import csv
import time
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from typing import Optional, List
from pathlib import Path

import numpy as np
from skyfield.api import load

from utils.user_terminal import UserTerminal
from src.bandit import create_strategy, SatelliteCandidate, SelectionStrategy
from src.rtt import RTTProvider, MockRTTProvider, MininetRTTProvider, compute_reward, create_rtt_provider


@dataclass
class SimulationConfig:
    """Configuration for simulation run."""
    # Terminal location
    lat: float
    lon: float
    tilt_deg: float
    boresight_az_deg: float
    base_radius_deg: float = 60.0
    
    # Data paths
    tle_path: str = "./data/starlink.tle"
    obstruction_json_path: str = ""
    status_json_path: str = ""
    
    # Simulation parameters
    start_time: Optional[datetime] = None
    duration_hours: float = 6.0
    handover_interval_sec: float = 15.0
    interpolation_step_sec: float = 0.1
    max_range_km: float = 3000.0
    
    # Strategy
    strategy_name: str = "skybandit"
    random_seed: Optional[int] = None
    
    # RTT provider
    rtt_provider_type: str = "mock"  # "mock" or "mininet"
    
    # Output
    output_dir: str = "./output"
    log_prefix: str = "sim"


@dataclass  
class SimulationState:
    """Tracks simulation state."""
    timestep: int = 0
    total_connections: int = 0
    successful_connections: int = 0
    exploration_ratio: float = 0.0
    start_time: Optional[datetime] = None


class Simulation:
    """
    Main simulation class.
    
    Runs obstruction map construction simulation with:
    - Satellite visibility updates
    - Strategy-based satellite selection
    - Connection attempt with ground truth validation
    - Learning map updates with trajectory interpolation
    - CSV logging
    """
    
    def __init__(self, config: SimulationConfig, rtt_provider: Optional[RTTProvider] = None):
        self.config = config
        self.state = SimulationState()
        
        # Initialize timescale
        self.ts = load.timescale()
        
        # Initialize user terminal
        self.ut = UserTerminal(
            lat=config.lat,
            lon=config.lon,
            tilt_deg=config.tilt_deg,
            boresight_az_deg=config.boresight_az_deg,
            base_radius_deg=config.base_radius_deg,
        )
        
        # Load constellation
        self.ut.load_constellation(config.tle_path, self.ts)
        
        # Load obstruction maps
        self.ut.load_obstruction_maps(
            config.obstruction_json_path,
            config.status_json_path
        )
        
        # Initialize strategy (with learning map for exploration-aware)
        self.strategy = create_strategy(
            config.strategy_name,
            learning_map=self.ut.learning_map,
            seed=config.random_seed
        )
        
        # RTT provider
        if rtt_provider is None:
            # Create provider based on config
            if config.rtt_provider_type == "mininet":
                try:
                    self.rtt_provider = MininetRTTProvider(
                        auto_start=False,  # Will start explicitly
                        seed=config.random_seed
                    )
                    self._owns_rtt_provider = True
                except Exception as e:
                    print(f"Warning: Failed to create MininetRTTProvider: {e}")
                    print("Falling back to MockRTTProvider")
                    self.rtt_provider = MockRTTProvider(seed=config.random_seed)
                    self._owns_rtt_provider = True
            else:
                self.rtt_provider = MockRTTProvider(seed=config.random_seed)
                self._owns_rtt_provider = True
        else:
            self.rtt_provider = rtt_provider
            self._owns_rtt_provider = False
        
        # Prepare output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # CSV logger
        self.log_file = None
        self.csv_writer = None
        self.stats_header = None
    
    def _init_logging(self):
        """Initialize CSV logging."""
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = self.output_dir / f"{self.config.log_prefix}_{self.config.strategy_name}_{timestamp_str}.csv"
        
        self.log_file = open(log_path, 'w', newline='')
        self.csv_writer = csv.writer(self.log_file)
        self.stats_header = None
        
        return log_path
    
    def _log_step(
        self, 
        timestamp: datetime,
        satellite: SatelliteCandidate,
        ping_time: float,
        success: bool,
        stats_header: str = "",
        stats_row: str = ""
    ):
        """Log a simulation step to CSV."""
        if self.csv_writer is None:
            return
        
        # Write header on first call
        if self.stats_header is None:
            self.stats_header = stats_header
            base_header = [
                "Timestamp", "Y", "X", "Elevation", "Azimuth", 
                "PingTime", "Connected_Satellite", "Distance", 
                "Success", "ExplorationRatio"
            ]
            if stats_header:
                base_header.extend(stats_header.split(','))
            self.csv_writer.writerow(base_header)
        
        base_row = [
            timestamp.isoformat(),
            satellite.pixel_y,
            satellite.pixel_x,
            f"{satellite.elevation:.2f}",
            f"{satellite.azimuth:.2f}",
            f"{ping_time:.2f}",
            satellite.name,
            f"{satellite.distance:.2f}",
            int(success),
            f"{self.state.exploration_ratio:.4f}"
        ]
        if stats_row:
            base_row.extend(stats_row.split(','))
        
        self.csv_writer.writerow(base_row)
        self.log_file.flush()
    
    def _close_logging(self):
        """Close CSV log file."""
        if self.log_file is not None:
            self.log_file.close()
            self.log_file = None
            self.csv_writer = None
    
    def run(self, verbose: bool = True) -> Path:
        """
        Run the simulation.
        
        Args:
            verbose: Print progress updates
            
        Returns:
            Path to log file
        """
        # Start RTT provider if we own it
        if self._owns_rtt_provider and isinstance(self.rtt_provider, MininetRTTProvider):
            if verbose:
                print("Starting Mininet RTT provider (requires sudo)...")
            if not self.rtt_provider.start():
                print("Failed to start Mininet, falling back to Mock provider")
                self.rtt_provider = MockRTTProvider(seed=self.config.random_seed)
        
        # Initialize
        log_path = self._init_logging()
        
        start_time = self.config.start_time or datetime.now(timezone.utc)
        self.state.start_time = start_time
        
        # Compute simulation parameters
        total_steps = int(self.config.duration_hours * 3600 / self.config.handover_interval_sec)
        
        if verbose:
            print(f"Starting simulation: {self.config.strategy_name}")
            print(f"  RTT Provider: {type(self.rtt_provider).__name__}")
            print(f"  Duration: {self.config.duration_hours} hours ({total_steps} steps)")
            print(f"  Log file: {log_path}")
        
        try:
            # Main simulation loop
            for step in range(total_steps):
                self.state.timestep = step + 1
                
                # Compute current time
                current_time = start_time + timedelta(seconds=step * self.config.handover_interval_sec)
                t = self.ts.utc(
                    current_time.year, current_time.month, current_time.day,
                    current_time.hour, current_time.minute, current_time.second + current_time.microsecond / 1e6
                )
                
                # Update satellite positions and visibility
                self.ut.update_visible(t, self.config.max_range_km)
                
                # Get eligible candidates
                candidates = self.ut.get_eligible_candidates()
                
                if not candidates:
                    continue
                
                # Select satellite using strategy
                selected, stats = self.strategy.select_with_stats(candidates, step + 1)
                header, row = self.strategy.format_stats_csv(stats)
                
                # Measure RTT (for reward computation)
                if isinstance(self.rtt_provider, MockRTTProvider):
                    self.rtt_provider.set_elevation(selected.elevation)
                elif isinstance(self.rtt_provider, MininetRTTProvider):
                    self.rtt_provider.set_satellite_params(selected.distance, selected.elevation)
                
                rtt_result = self.rtt_provider.measure_rtt(selected.name)
                ping_time = rtt_result.rtt_ms if rtt_result.success else -1.0
                
                # Attempt connection with interpolation
                success, trajectory = self.ut.attempt_connection(
                    selected,
                    t,
                    duration_sec=self.config.handover_interval_sec,
                    interpolation_step=self.config.interpolation_step_sec
                )
                
                # Update statistics
                self.state.total_connections += 1
                if success:
                    self.state.successful_connections += 1
                
                # Compute reward and update strategy
                reward = compute_reward(ping_time) if success else 0.0
                self.strategy.update(selected, reward)
                
                # Update exploration ratio
                self.state.exploration_ratio = self.ut.compute_exploration_ratio()
                
                # Log step
                self._log_step(current_time, selected, ping_time, success, header, row)
                
                # Progress update
                if verbose and (step + 1) % 100 == 0:
                    elapsed_hours = (step + 1) * self.config.handover_interval_sec / 3600
                    print(f"  Step {step+1}/{total_steps} ({elapsed_hours:.2f}h): "
                          f"Exp_Ratio={self.state.exploration_ratio:.3f}, "
                          f"Success={self.state.successful_connections}/{self.state.total_connections}")
            
            # Final summary
            if verbose:
                print(f"\nSimulation complete!")
                print(f"  Final exploration ratio: {self.state.exploration_ratio:.4f}")
                print(f"  Success rate: {self.state.successful_connections}/{self.state.total_connections} "
                      f"({100*self.state.successful_connections/max(1,self.state.total_connections):.1f}%)")
        
        finally:
            # Cleanup
            self._close_logging()
            
            # Stop RTT provider if we own it
            if self._owns_rtt_provider and isinstance(self.rtt_provider, MininetRTTProvider):
                if verbose:
                    print("Stopping Mininet...")
                self.rtt_provider.stop()
        
        return log_path
    
    def save_learning_map(self, path: Optional[str] = None):
        """Save learning map visualization."""
        if path is None:
            path = str(self.output_dir / f"{self.config.log_prefix}_{self.config.strategy_name}_learning_map.pdf")
        
        self.ut.learning_map.visualize(save_path=path)


if __name__ == "__main__":
    # Example usage
    algs = ["highest_elevation", "weighted_random", "sbexp3", "skybandit_full"]
    duration_hours = 1
    rtt_provider = "mininet"

    # Victoria UT
    for alg in algs:
        config = SimulationConfig(
            lat=48.45,
            lon=-123.3,
            tilt_deg=23.17476,
            boresight_az_deg=-3.238032,
            obstruction_json_path="./data/victoria/victoria.json",
            status_json_path="./data/victoria/victoria-status.json",
            start_time=datetime(2025, 7, 15, 20, 44, 42, tzinfo=timezone.utc),
            duration_hours=duration_hours,
            strategy_name=alg,
            rtt_provider_type=rtt_provider,
            output_dir="./output/victoria",
            log_prefix=f"test_{rtt_provider}"
        )
        sim = Simulation(config)
        log_path = sim.run(verbose=True)
        sim.save_learning_map(f"./output/maps/{config.rtt_provider_type}_victoria_{alg}_{duration_hours}hrs.pdf")
        print(f"\nLog saved to: {log_path}")
    
    # Ottawa UT
    for alg in algs:
        config = SimulationConfig(
            lat=45.3194,
            lon=-75.9438,
            tilt_deg=24.672468,
            boresight_az_deg=3.6509004,
            obstruction_json_path="./data/ottawa/ottawa.json",
            status_json_path="./data/ottawa/ottawa-status.json",
            start_time=datetime(2025, 7, 15, 23, 0, 38, tzinfo=timezone.utc),
            duration_hours=duration_hours,
            strategy_name=alg,
            rtt_provider_type=rtt_provider,
            output_dir="./output/ottawa",
            log_prefix=f"test_{rtt_provider}"
        )
        sim = Simulation(config)
        log_path = sim.run(verbose=True)
        sim.save_learning_map(f"./output/maps/{config.rtt_provider_type}_ottawa_{alg}_{duration_hours}hrs.pdf")
        print(f"\nLog saved to: {log_path}")