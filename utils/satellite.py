"""
Satellite constellation module with optimized position calculation.

Key optimization: Pre-filter by distance to skip satellites far from observer.

NEW: Added orbit classification for each satellite.
"""
import numpy as np
from skyfield.api import EarthSatellite
from utils.orbit import OrbitID, get_orbit_id, parse_tle_elements  # NEW: import orbit module


class SatelliteConstellation:
    """
    Manages all satellites with array storage for efficient batch operations.
    
    NEW: Each satellite has an associated OrbitID for bandit-based selection.
    """
    
    def __init__(self, ts):
        self.ts = ts
        self.names: list[str] = []
        self.sats: list[EarthSatellite] = []
        self.orbit_ids: list[OrbitID] = []  # NEW: orbit classification
        
        # Position arrays (updated per timestep, only for candidates)
        self.azimuths: np.ndarray = np.array([])
        self.elevations: np.ndarray = np.array([])
        self.distances: np.ndarray = np.array([])  # NEW: store distances
        self.candidate_indices: np.ndarray = np.array([], dtype=int)
    
    def load_tle(self, tle_path: str):
        """
        Load satellites from TLE file.
        
        NEW: Also parses orbital elements to classify each satellite's orbit.
        """
        with open(tle_path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
        
        self.names = []
        self.sats = []
        self.orbit_ids = []  # NEW
        
        for i in range(0, len(lines), 3):
            name = lines[i]
            line1 = lines[i + 1]
            line2 = lines[i + 2]

            if 'DTC' in name.upper():
                continue
            
            self.names.append(name)
            self.sats.append(EarthSatellite(line1, line2, name, self.ts))
            
            # NEW: Parse and classify orbit
            inc_deg, raan_deg = parse_tle_elements(line2)
            orbit_id = get_orbit_id(inc_deg, raan_deg)
            self.orbit_ids.append(orbit_id)
    
    def update_positions(self, observer, t, max_range_km: float = 3000.0):
        """
        Update positions with distance pre-filtering.
        
        Only computes az/el for satellites within max_range_km of observer.
        For Starlink at 550km altitude, max slant range at 0° elevation is ~2800km.
        
        NEW: Also stores distances for weighted random selection.
        """
        obs_pos = observer.at(t).position.km
        n = len(self.sats)
        
        # Pre-filter by 3D distance (much cheaper than az/el)
        distances = np.zeros(n)
        for i, sat in enumerate(self.sats):
            sat_pos = sat.at(t).position.km
            distances[i] = np.linalg.norm(sat_pos - obs_pos)
        
        self.candidate_indices = np.where(distances < max_range_km)[0]
        n_cand = len(self.candidate_indices)
        
        # Compute az/el only for candidates
        self.azimuths = np.zeros(n_cand)
        self.elevations = np.zeros(n_cand)
        self.distances = np.zeros(n_cand)  # NEW
        
        for i, idx in enumerate(self.candidate_indices):
            topo = (self.sats[idx] - observer).at(t)
            alt, az, dist = topo.altaz()
            self.elevations[i] = alt.degrees
            self.azimuths[i] = az.degrees
            self.distances[i] = dist.km  # NEW: store actual topocentric distance
    
    def __len__(self):
        return len(self.sats)
    
    @property
    def num_candidates(self) -> int:
        return len(self.candidate_indices)
    
    # NEW: Helper to get orbit ID for a candidate
    def get_candidate_orbit(self, local_idx: int) -> OrbitID:
        """Get orbit ID for a candidate by local index."""
        global_idx = self.candidate_indices[local_idx]
        return self.orbit_ids[global_idx]