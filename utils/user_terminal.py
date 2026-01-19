"""
User Terminal with optimized FOV visibility checking.

Optimizations:
1. Vectorized FOV check (numpy)
2. Pre-filtering by elevation (skip satellites below horizon)
3. Store indices instead of copying objects

NEW:
- Learning map tracking (separate from ground truth)
- Ground truth validation for connection success
- Candidate filtering based on learning map (avoid red pixels)
- Trajectory interpolation for successful connections
"""
import math
import numpy as np
from skyfield.api import wgs84, load
from typing import List, Optional, Tuple

from utils.satellite import SatelliteConstellation
from utils.ob_map import ObstructionMap, Frame, load_from_json
from src.bandit import SatelliteCandidate


class UserTerminal:
    """
    User Terminal with elliptical Field of View.
    
    FOV model (Ali et al.):
    - Ellipse offset from zenith by tilt angle
    - x_radius = base_radius
    - y_radius = sqrt(base_radius² - tilt²)
    
    NEW:
    - ground_truth_map: Loaded from JSON, used to determine connection success
    - learning_map: Starts as all -1, updated based on connection attempts
    """
    
    def __init__(
        self,
        lat: float,
        lon: float,
        tilt_deg: float,
        boresight_az_deg: float,
        base_radius_deg: float,
    ):
        self.location = wgs84.latlon(lat, lon)
        self.tilt_deg = tilt_deg
        self.boresight_az_deg = boresight_az_deg
        self.base_radius_deg = base_radius_deg
        
        # Precompute ellipse parameters
        self._center_shift = tilt_deg
        self._x_radius = base_radius_deg
        self._y_radius = math.sqrt(base_radius_deg ** 2 - tilt_deg ** 2)
        
        self.constellation: SatelliteConstellation | None = None
        self.visible_indices: np.ndarray = np.array([], dtype=int)
        
        # NEW: Obstruction maps
        self.ground_truth_map: ObstructionMap | None = None
        self.learning_map: ObstructionMap | None = None
    
    def load_constellation(self, tle_path: str, ts):
        """Load satellite constellation from TLE."""
        self.constellation = SatelliteConstellation(ts)
        self.constellation.load_tle(tle_path)
    
    # NEW: Load ground truth and initialize learning map
    def load_obstruction_maps(self, json_path: str, status_json_path: str):
        """
        Load ground truth map from JSON and initialize learning map.
        
        Args:
            json_path: Path to obstruction map JSON
            status_json_path: Path to status JSON (for tilt/boresight)
        """
        import json
        
        with open(status_json_path, 'r') as f:
            status = json.load(f)
        
        tilt = status["dishGetStatus"]["alignmentStats"]["tiltAngleDeg"]
        boresight = status["dishGetStatus"]["alignmentStats"]["boresightAzimuthDeg"]
        
        # Load ground truth
        self.ground_truth_map = load_from_json(
            json_path, tilt_deg=tilt, boresight_az_deg=boresight,
            target_frame=Frame.FRAME_EARTH
        )
        
        # Initialize learning map (all -1 = unexplored)
        self.learning_map = ObstructionMap(tilt, boresight, self.ground_truth_map.frame)
        # pixels already initialized to -1 in ObstructionMap.__init__
    
    def _vectorized_fov_check(self, az_deg: np.ndarray, el_deg: np.ndarray) -> np.ndarray:
        """
        Vectorized FOV check for multiple satellites.
        
        Returns boolean mask of satellites inside FOV.
        """
        # Pre-filter: below horizon -> False
        above_horizon = el_deg >= 0
        
        # Convert to local Cartesian (relative to boresight)
        r = 90.0 - el_deg
        theta_rel = np.radians(az_deg - self.boresight_az_deg)
        x = r * np.cos(theta_rel)
        y = r * np.sin(theta_rel)
        
        # Ellipse equation: ((x-cx)/a)² + (y/b)² <= 1
        normalized = (
            ((x - self._center_shift) / self._x_radius) ** 2 +
            (y / self._y_radius) ** 2
        )
        
        return above_horizon & (normalized <= 1.0)
    
    def update_visible(self, t, max_range_km: float = 3000.0):
        """
        Update satellite positions and compute visible set.
        
        Args:
            t: Skyfield time object
            max_range_km: Pre-filter distance threshold (default 3000km for LEO)
        """
        if self.constellation is None:
            return
        
        # Update positions (with pre-filtering)
        self.constellation.update_positions(self.location, t, max_range_km)
        
        # Vectorized FOV check on candidates only
        in_fov = self._vectorized_fov_check(
            self.constellation.azimuths,
            self.constellation.elevations
        )
        
        # Map back to global indices
        local_visible = np.where(in_fov)[0]
        self.visible_indices = self.constellation.candidate_indices[local_visible]
    
    # NEW: Build candidate list with ground truth and learning map filtering
    def get_eligible_candidates(self) -> List[SatelliteCandidate]:
        """
        Get list of eligible satellite candidates.
        
        Filtering steps:
        1. In FOV (from visible_indices)
        2. Not mapping to black pixel (-1) in ground truth (not in FoV)
        3. Not mapping to red pixel (0) in learning map (known obstruction)
        
        Returns:
            List of SatelliteCandidate objects
        """
        if self.constellation is None:
            return []
        
        if self.ground_truth_map is None or self.learning_map is None:
            raise RuntimeError("Obstruction maps not loaded. Call load_obstruction_maps first.")
        
        candidates = []
        cand_idx = self.constellation.candidate_indices
        
        for global_idx in self.visible_indices:
            # Find local index in candidate arrays
            local_idx = np.searchsorted(cand_idx, global_idx)
            if local_idx >= len(cand_idx) or cand_idx[local_idx] != global_idx:
                continue
            
            az = self.constellation.azimuths[local_idx]
            el = self.constellation.elevations[local_idx]
            dist = self.constellation.distances[local_idx]
            
            # Map to pixel
            pixel = self.ground_truth_map.az_el_to_pixel(az, el)
            if pixel is None:
                continue
            
            px, py = pixel
            
            # Filter 1: Ground truth must not be black (-1)
            if self.ground_truth_map.pixels[py, px] == -1:
                continue
            
            # Filter 2: Learning map must not be red (0)
            if self.learning_map.pixels[py, px] == 0:
                continue
            
            # Create candidate
            orbit_id = self.constellation.orbit_ids[global_idx]
            candidates.append(SatelliteCandidate(
                index=global_idx,
                name=self.constellation.names[global_idx],
                azimuth=az,
                elevation=el,
                distance=dist,
                orbit_id=orbit_id,
                pixel_x=px,
                pixel_y=py
            ))
        
        return candidates
    

    def attempt_connection(
        self, 
        satellite: SatelliteCandidate, 
        t_start, 
        duration_sec: float = 15.0,
        interpolation_step: float = 0.1
    ) -> Tuple[bool, List[Tuple[int, int]]]:
        """
        Attempt connection to satellite and update learning map.
        
        Args:
            satellite: Selected satellite candidate
            t_start: Skyfield time at connection start
            duration_sec: Connection duration (default 15s handover interval)
            interpolation_step: Interpolation step in seconds (default 0.1s)
            
        Returns:
            (success, trajectory_pixels): Success flag and list of (x, y) pixels traversed
        """
        if self.ground_truth_map is None or self.learning_map is None:
            raise RuntimeError("Obstruction maps not loaded.")
        
        # Check ground truth at initial position
        gt_value = self.ground_truth_map.pixels[satellite.pixel_y, satellite.pixel_x]
        success = (gt_value == 1)  # White = unobstructed = success
        
        trajectory_pixels = []
        
        if success:
            # Interpolate trajectory and update learning map
            sat_obj = self.constellation.sats[satellite.index]
            ts = self.constellation.ts
            
            num_steps = int(duration_sec / interpolation_step)
            
            for i in range(num_steps + 1):
                # Compute time offset
                offset_sec = i * interpolation_step
                t_current = ts.tt_jd(t_start.tt + offset_sec / 86400.0)
                
                # Compute position
                topo = (sat_obj - self.location).at(t_current)
                alt, az, _ = topo.altaz()
                
                # Map to pixel
                pixel = self.learning_map.az_el_to_pixel(az.degrees, alt.degrees)
                if pixel is not None:
                    px, py = pixel
                    gt_pixel_value = self.ground_truth_map.pixels[py, px]
                    # Only update if ground truth has data for this pixel (not -1 = outside FoV)
                    if gt_pixel_value != -1:
                        # Update learning map according to ground truth value (0=obstructed, 1=clear)
                        if self.learning_map.pixels[py, px] != gt_pixel_value:
                            self.learning_map.pixels[py, px] = gt_pixel_value
                            trajectory_pixels.append((px, py))
        else:
            # Failed connection - mark as obstructed (red = 0)
            self.learning_map.pixels[satellite.pixel_y, satellite.pixel_x] = 0
            trajectory_pixels.append((satellite.pixel_x, satellite.pixel_y))
        
        return success, trajectory_pixels
    

    def compute_exploration_ratio(self) -> float:
        """
        Compute exploration ratio as defined in paper.
        
        R_exp = |{pixels explored as clear in learning map ∩ clear in ground truth}| 
                / |{clear pixels in ground truth within FoV}|
        """
        if self.ground_truth_map is None or self.learning_map is None:
            return 0.0
        
        # Ground truth clear pixels (value = 1)
        gt_clear = (self.ground_truth_map.pixels == 1)
        
        # Learning map explored as clear (value = 1)  
        learning_clear = (self.learning_map.pixels == 1)
        
        # Intersection: explored clear AND ground truth clear
        explored_correct = np.sum(gt_clear & learning_clear)
        
        # Total ground truth clear pixels
        total_gt_clear = np.sum(gt_clear)
        
        if total_gt_clear == 0:
            return 1.0  # No clear pixels to explore
        
        return explored_correct / total_gt_clear
    
    @property
    def num_visible(self) -> int:
        return len(self.visible_indices)
    
    def get_visible_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (azimuths, elevations) of visible satellites."""
        if self.constellation is None or len(self.visible_indices) == 0:
            return np.array([]), np.array([])
        
        # Map global visible_indices back to local candidate array indices
        cand_idx = self.constellation.candidate_indices
        local_idx = np.searchsorted(cand_idx, self.visible_indices)
        
        return (
            self.constellation.azimuths[local_idx],
            self.constellation.elevations[local_idx]
        )
    
    def get_visible_names(self) -> list[str]:
        """Return names of visible satellites."""
        if self.constellation is None:
            return []
        return [self.constellation.names[i] for i in self.visible_indices]


def plot_fov(ut: UserTerminal, show_all: bool = False, save_path: str | None = None):
    """Plot FOV ellipse and satellite positions."""
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(8, 8))
    
    # FOV ellipse
    theta = np.linspace(0, 2 * np.pi, 300)
    x = ut._x_radius * np.cos(theta) + ut._center_shift
    y = ut._y_radius * np.sin(theta)
    r_fov = np.sqrt(x ** 2 + y ** 2)
    theta_fov = np.arctan2(y, x) + np.radians(ut.boresight_az_deg)
    ax.plot(theta_fov, r_fov, "r-", lw=2, label="FOV")
    
    if ut.constellation is not None:
        # All satellites (optional)
        if show_all:
            mask = ut.constellation.elevations >= 0  # above horizon only
            az_all = ut.constellation.azimuths[mask]
            el_all = ut.constellation.elevations[mask]
            r_all = 90.0 - el_all
            ax.scatter(np.radians(az_all), r_all, c="gray", s=8, alpha=0.4, label="Above horizon")
        
        # Visible satellites
        az_vis, el_vis = ut.get_visible_positions()
        if len(az_vis) > 0:
            r_vis = 90.0 - el_vis
            ax.scatter(np.radians(az_vis), r_vis, c="blue", s=25, label=f"In FOV ({ut.num_visible})")
    
    ax.set_ylim(0, 90)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_title(f"UT FOV | tilt={ut.tilt_deg}°, az={ut.boresight_az_deg}°, BE={ut.base_radius_deg}°")
    ax.legend(loc="upper right")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


if __name__ == "__main__":
    import time
    
    ts = load.timescale()
    t = ts.now()
    
    ut = UserTerminal(
        lat=50.0, lon=10.0,
        tilt_deg=25.0,
        boresight_az_deg=180.0,
        base_radius_deg=55.0,
    )
    
    # Benchmark
    ut.load_constellation("./data/starlink.tle", ts)
    
    # Run 100 updates (NOTE: the simulation clock is not advanced here)
    start = time.perf_counter()
    for _ in range(100):
        ut.update_visible(t)
    elapsed = time.perf_counter() - start
    print(f"100 updates: {elapsed:.3f}s ({elapsed*10:.1f}ms per update)")
    print(f"Visible: {ut.num_visible}")