"""
Experiment runner for obstruction map construction comparison.

Runs simulations for multiple UTs and strategies.
"""
from datetime import datetime, timezone
from sim import Simulation, SimulationConfig
import random


# RTT Provider Configuration
# "mock": Fast synthetic RTT (no setup needed)
# "mininet": Real network emulation (requires: sudo + mininet installed)
RTT_PROVIDER = "mock"

UTS = {
    "victoria": {
        "lat": 48.45,
        "lon": -123.3,
        "tilt_deg": 23.17476,
        "boresight_az_deg": -3.238032,
        "obstruction_json_path": "./data/victoria/victoria.json",
        "status_json_path": "./data/victoria/victoria-status.json",
        "start_time": datetime(2025, 7, 15, 20, 44, 42, tzinfo=timezone.utc)
    },
    "ottawa": {
        "lat": 45.3194,
        "lon": -75.9438,
        "tilt_deg": 24.672468,
        "boresight_az_deg": 3.6509004,
        "obstruction_json_path": "./data/ottawa/ottawa.json",
        "status_json_path": "./data/ottawa/ottawa-status.json",
        "start_time": datetime(2025, 7, 15, 23, 0, 38, tzinfo=timezone.utc)
    }
}

STRATEGIES = ["weighted_random", "highest_elevation", "skybandit_full", "sbexp3"]
DURATION_HOURS = 6
RUN_TIMES = 20

def run_experiments(run_idx: int, seed: int) -> dict:
    """Run all experiments and collect results."""
    results = {}
    
    for ut_name, ut_config in UTS.items():
        print(f"\n{'='*60}")
        print(f"({run_idx+1}/{RUN_TIMES}) Running experiments for {ut_name.upper()}")
        print(f"{'='*60}")
        
        results[ut_name] = {}

        for strategy in STRATEGIES:
            print(f"\n[{ut_name}] Testing strategy: {strategy}")
            
            config = SimulationConfig(
                **ut_config,
                duration_hours=DURATION_HOURS,
                strategy_name=strategy,
                rtt_provider_type=RTT_PROVIDER,  # NEW: RTT provider selection
                output_dir=f"./output/{ut_name}_earth",
                log_prefix=str(run_idx+1).zfill(2) + f"{RTT_PROVIDER}",
                random_seed=seed
            )
            
            sim = Simulation(config)
            log_path = sim.run(verbose=True)
            sim.save_learning_map()
            
            results[ut_name][strategy] = {
                "exploration_ratio": sim.state.exploration_ratio,
                "success_rate": sim.state.successful_connections / max(1, sim.state.total_connections),
                "log_path": str(log_path)
            }
    
    # Print summary
    print(f"\n{'+'*60}")
    print("SUMMARY")
    
    for ut_name, ut_results in results.items():
        print(f"\n{ut_name.upper()}:")
        for strategy, metrics in ut_results.items():
            print(f"  {strategy:20s}: Exp={metrics['exploration_ratio']:.4f}, "
                  f"Success={metrics['success_rate']:.2%}")
    
    print(f"{'='*60}")

    return results


if __name__ == "__main__":
    # Generate and save seeds for reproducibility
    seeds = [random.randint(0, 2**32 - 1) for _ in range(RUN_TIMES)]
    with open("./output/seeds_earth.txt", "w") as seed_file:
        seed_file.writelines(f"{s}\n" for s in seeds)
    
    print(f"\nStarting {RUN_TIMES} runs with RTT provider: {RTT_PROVIDER}")
    if RTT_PROVIDER == "mininet":
        print("WARNING: Mininet provider requires sudo. Run with: sudo python3 run.py")
    print(f"Seeds saved to ./output/seeds.txt\n")
    
    for run_idx in range(RUN_TIMES):
        results = run_experiments(run_idx=run_idx, seed=seeds[run_idx])