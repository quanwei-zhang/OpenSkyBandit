"""
Bandit Algorithms Module.

Implements satellite/orbit selection strategies:
- SkyBandit: Perturbed UCB with orbit-level learning (INFOCOM26 Algorithm 1)
- SBEXP3: Sleeping Bandits EXP3 (Nguyen & Mehta, AISTATS 2024)
- HighestElevation: Baseline - select highest elevation satellite
- WeightedRandom: Baseline - distance-weighted random selection
"""
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Set
from utils.orbit import OrbitID


@dataclass
class SatelliteCandidate:
    """Candidate satellite for selection."""
    index: int              # Global index in constellation
    name: str
    azimuth: float          # degrees
    elevation: float        # degrees
    distance: float         # km
    orbit_id: OrbitID       # Orbit identifier (int inclination, raan_bin)
    pixel_x: int            # Mapped pixel x
    pixel_y: int            # Mapped pixel y


@dataclass
class OrbitStats:
    """Statistics for an orbit (arm in bandit)."""
    pull_count: int = 0
    total_reward: float = 0.0
    
    @property
    def mean_reward(self) -> float:
        if self.pull_count == 0:
            return 1.0  # Optimistic initialization
        return self.total_reward / self.pull_count


class SelectionStrategy(ABC):
    """Abstract base class for satellite selection strategies."""
    
    def compute_visibility_stats(self, candidates: List[SatelliteCandidate]) -> Dict:
        """
        Compute visibility statistics for CSV logging.
        
        Returns:
            Dict with keys: num_satellites, num_orbits, inclination_counts
        """
        orbits = set()
        inclination_counts: Dict[int, int] = {}
        
        for sat in candidates:
            orbits.add(sat.orbit_id)
            inc = sat.orbit_id.inclination
            inclination_counts[inc] = inclination_counts.get(inc, 0) + 1
        
        return {
            'num_satellites': len(candidates),
            'num_orbits': len(orbits),
            'inclination_counts': inclination_counts
        }
    
    def format_stats_csv(self, stats: Dict) -> Tuple[str, str]:
        """
        Format stats for CSV output.
        
        Returns:
            Tuple of (header_suffix, value_suffix) to append to CSV
        """
        inc_sorted = sorted(stats['inclination_counts'].keys())
        
        headers = ['num_satellites', 'num_orbits']
        values = [str(stats['num_satellites']), str(stats['num_orbits'])]
        
        for inc in inc_sorted:
            headers.append(f'inc_{inc}_count')
            values.append(str(stats['inclination_counts'][inc]))
        
        return ','.join(headers), ','.join(values)
    
    def select_with_stats(self, candidates: List[SatelliteCandidate], t: int) -> Tuple[SatelliteCandidate, Dict]:
        """
        Select satellite and return visibility stats for logging.
        
        Returns:
            Tuple of (selected_satellite, visibility_stats)
        """
        stats = self.compute_visibility_stats(candidates)
        selected = self.select(candidates, t)
        return selected, stats
    
    @abstractmethod
    def select(self, candidates: List[SatelliteCandidate], t: int) -> SatelliteCandidate:
        """
        Select a satellite from candidates.
        
        Args:
            candidates: List of eligible satellites
            t: Current timestep
            
        Returns:
            Selected satellite
        """
        pass
    
    @abstractmethod
    def update(self, satellite: SatelliteCandidate, reward: float):
        """
        Update statistics after connection attempt.
        
        Args:
            satellite: Selected satellite
            reward: Observed reward (e.g., 1 - RTT/RTT_max)
        """
        pass


# =============================================================================
# Baseline Strategies
# =============================================================================

class HighestElevation(SelectionStrategy):
    """Baseline: Always select satellite with highest elevation."""
    
    def select(self, candidates: List[SatelliteCandidate], t: int) -> SatelliteCandidate:
        return max(candidates, key=lambda s: s.elevation)
    
    def update(self, satellite: SatelliteCandidate, reward: float):
        pass  # No learning needed


class WeightedRandom(SelectionStrategy):
    """
    Baseline: Distance-weighted random selection.
    
    Weight formula: w_i = (l_max - l_i + 1)
    where l_max is max distance and l_i is satellite distance.
    """
    
    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
    
    def select(self, candidates: List[SatelliteCandidate], t: int) -> SatelliteCandidate:
        distances = np.array([s.distance for s in candidates])
        l_max = distances.max()
        
        # Compute weights (closer = higher weight)
        weights = l_max - distances + 1
        probs = weights / weights.sum()
        
        idx = self.rng.choice(len(candidates), p=probs)
        return candidates[idx]
    
    def update(self, satellite: SatelliteCandidate, reward: float):
        pass  # No learning needed


# =============================================================================
# SB-EXP3: Sleeping Bandits EXP3 (Nguyen & Mehta, AISTATS 2024)
# =============================================================================

class SBEXP3(SelectionStrategy):
    """
    SB-EXP3: Sleeping Bandits using EXP3 algorithm.
    
    From Nguyen & Mehta (AISTATS 2024): "Near-optimal Per-Action Regret Bounds 
    for Sleeping Bandits"
    
    Algorithm 1 from the paper:
    - Maintains exponential weights q_i for each arm (orbit)
    - Samples arms proportional to weights among available arms
    - Updates weights using importance-weighted loss estimates
    
    Key equations:
    - (4) Loss estimate: l_tilde_{i,t} = l_{i,t} * 1{i_t=i} / (p_{i,t} + gamma)
    - (5) Weight update: q_{i,t+1} = q_{i,t} * exp(eta * (l_hat_t - l_tilde_{i,t} - gamma * sum_j l_tilde_{j,t}))
    - (6) Probability: p_{i,t} = q_{i,t} / W_t  for i in A_t
    
    Regret bound (Theorem 2, gamma=0):
    - O(sqrt(ln(G_T) * sum_t A_t)) pseudo-regret
    
    Where:
    - G_T = number of distinct orbits observed over T rounds
    - A_t = number of available orbits at time t
    """
    
    def __init__(
        self, 
        eta: Optional[float] = None, 
        gamma: float = 0.0, 
        seed: Optional[int] = None,
        adaptive_lr: bool = True
    ):
        """
        Initialize SB-EXP3.
        
        Args:
            eta: Learning rate (eta > 0). If None and adaptive_lr=True, 
                 uses adaptive tuning based on Theorem 2.
            gamma: Implicit exploration factor (gamma >= 0).
                   gamma = 0: unbiased loss estimator (Theorem 2)
            seed: Random seed for reproducibility
            adaptive_lr: If True and eta is None, adaptively tune eta
        """
        self.eta_fixed = eta
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.adaptive_lr = adaptive_lr
        
        # Exponential weights for each orbit, initialized to 1
        # Paper: "Initialize q_tilde_{i,1} = 1 for i = 1, 2, ..., K"
        self.weights: Dict[OrbitID, float] = {}
        
        # Tracking for adaptive learning rate
        self.orbits_seen: Set[OrbitID] = set()  # G_t
        self.sum_available: float = 0.0  # sum_{s=1}^{t} A_s
        self.t = 0
        
        # State from last selection (needed for update)
        self._last_orbit_probs: Dict[OrbitID, float] = {}
        self._last_available_orbits: Set[OrbitID] = set()
        self._last_selected_orbit: Optional[OrbitID] = None
    
    def _get_weight(self, orbit_id: OrbitID) -> float:
        """Get weight for orbit, initializing to 1 if new."""
        if orbit_id not in self.weights:
            self.weights[orbit_id] = 1.0
        return self.weights[orbit_id]
    
    def _compute_eta(self) -> float:
        """
        Compute learning rate.
        
        From Theorem 2, optimal eta = sqrt(2 * ln(G_T) / sum_t A_t).
        """
        if self.eta_fixed is not None:
            return self.eta_fixed
        
        if not self.adaptive_lr:
            return 0.1
        
        g_t = max(len(self.orbits_seen), 2)
        sum_a = max(self.sum_available, 1.0)
        
        return np.sqrt(2.0 * np.log(g_t) / sum_a)
    
    def select(self, candidates: List[SatelliteCandidate], t: int) -> SatelliteCandidate:
        """
        Select satellite using SB-EXP3 algorithm.
        
        1. Group candidates by orbit (A_t = available arms)
        2. Compute W_t = sum_{i in A_t} q_{i,t}
        3. Compute p_{i,t} = q_{i,t} / W_t for i in A_t
        4. Sample orbit i_t ~ p_t
        5. Select satellite within orbit (by elevation)
        """
        self.t = t
        
        # Group candidates by orbit
        orbit_candidates: Dict[OrbitID, List[SatelliteCandidate]] = {}
        for sat in candidates:
            if sat.orbit_id not in orbit_candidates:
                orbit_candidates[sat.orbit_id] = []
            orbit_candidates[sat.orbit_id].append(sat)
        
        available_orbits = list(orbit_candidates.keys())
        
        # Update tracking
        for oid in available_orbits:
            self.orbits_seen.add(oid)
        self.sum_available += len(available_orbits)
        
        # Compute W_t and probabilities
        orbit_weights: Dict[OrbitID, float] = {}
        for orbit_id in available_orbits:
            orbit_weights[orbit_id] = self._get_weight(orbit_id)
        
        W_t = sum(orbit_weights.values())
        
        orbit_probs: Dict[OrbitID, float] = {}
        for orbit_id, weight in orbit_weights.items():
            orbit_probs[orbit_id] = weight / W_t
        
        # Sample orbit
        orbit_list = list(orbit_probs.keys())
        probs = np.array([orbit_probs[oid] for oid in orbit_list])
        probs = probs / probs.sum()  # Numerical stability
        
        selected_idx = self.rng.choice(len(orbit_list), p=probs)
        selected_orbit = orbit_list[selected_idx]
        
        # Store state for update
        self._last_orbit_probs = orbit_probs
        self._last_available_orbits = set(available_orbits)
        self._last_selected_orbit = selected_orbit
        
        # Select satellite within orbit by highest elevation
        orbit_sats = orbit_candidates[selected_orbit]
        return max(orbit_sats, key=lambda s: s.elevation)
    
    def update(self, satellite: SatelliteCandidate, reward: float):
        """
        Update weights after observing reward.
        
        Converts reward to loss (loss = 1 - reward) since paper uses 
        loss minimization.
        
        Eq (4): l_tilde_{i,t} = l / (p_{i,t} + gamma) for selected arm
                             = 0 for other arms in A_t
        
        Eq (5): q_{i,t+1} = q_{i,t} * exp(eta * (l_hat_t - l_tilde_{i,t} - gamma * sum_j l_tilde_{j,t}))
        """
        loss = 1.0 - np.clip(reward, 0.0, 1.0)
        selected_orbit = satellite.orbit_id
        p_selected = self._last_orbit_probs.get(selected_orbit, 1.0)
        
        eta = self._compute_eta()
        gamma = self.gamma
        
        # Loss estimate for selected orbit
        loss_estimate_selected = loss / (p_selected + gamma)
        sum_loss_estimates = loss_estimate_selected
        
        # Update weights for available orbits
        for orbit_id in self._last_available_orbits:
            old_weight = self._get_weight(orbit_id)
            
            if orbit_id == selected_orbit:
                loss_estimate_i = loss_estimate_selected
            else:
                loss_estimate_i = 0.0
            
            exponent = eta * (loss - loss_estimate_i - gamma * sum_loss_estimates)
            new_weight = old_weight * np.exp(exponent)
            new_weight = np.clip(new_weight, 1e-300, 1e300)
            
            self.weights[orbit_id] = new_weight
    
    def get_statistics(self) -> Dict:
        """Get algorithm statistics for logging."""
        return {
            'num_orbits_seen': len(self.orbits_seen),
            'sum_available': self.sum_available,
            'current_eta': self._compute_eta(),
            'gamma': self.gamma,
            't': self.t
        }


# =============================================================================
# SkyBandit: INFOCOM26 Algorithm 1
# =============================================================================

class SkyBandit(SelectionStrategy):
    """
    SkyBandit base class: Perturbed UCB for orbit selection.
    
    Implements Section IV-B of INFOCOM26 paper:
    - Compute perturbed score: r_hat + w * sqrt(alpha * ln(t) / (n + 1))
    - Select orbit with highest score
    - Within orbit, select by elevation (no spatial awareness)
    
    This base class does NOT implement:
    - Section IV-A: Filtering to orbits with unexplored pixels
    - Section IV-C: Spatial-correlation-aware satellite selection
    
    Use SkyBanditFull for the complete algorithm.
    """
     
    """
    8-connected neighbor offsets for spatial correlation, centered by the pixel (x, y):
        (-1,-1)  (-1, 0)  (-1,+1)
            ↖      ↑       ↗
            +-----+-----+
            |     |     |
        (0,-1) ←  (x,y)  → (0,+1)
            |     |     |
            +-----+-----+
            ↙      ↓       ↘
        (+1,-1)  (+1, 0)  (+1,+1)
    """
    NEIGHBOR_OFFSETS = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]
    
    def __init__(self, alpha: float = 0.8, seed: Optional[int] = None):
        """
        Initialize SkyBandit.
        
        Args:
            alpha: Exploration parameter for UCB (default 0.8 per paper)
            seed: Random seed
        """
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.orbit_stats: Dict[OrbitID, OrbitStats] = {}
        self.t = 1
    
    def _get_stats(self, orbit_id: OrbitID) -> OrbitStats:
        """Get or create stats for an orbit."""
        if orbit_id not in self.orbit_stats:
            self.orbit_stats[orbit_id] = OrbitStats()
        return self.orbit_stats[orbit_id]
    
    def _compute_perturbed_score(self, orbit_id: OrbitID, w: float, t: int) -> float:
        """
        Compute perturbed UCB score for an orbit.
        
        Section IV-B, Equation (2):
        r_bar_t(o) = r_hat_t(o) + w * sqrt(alpha * ln(t) / (n_o(t) + 1))
        
        Args:
            orbit_id: Orbit identifier
            w: Shared Gaussian perturbation ~ N(0,1)
            t: Current timestep
            
        Returns:
            Perturbed score
        """
        stats = self._get_stats(orbit_id)
        n = stats.pull_count
        
        exploration_bonus = w * np.sqrt(self.alpha * np.log(max(t, 2)) / (n + 1))
        return stats.mean_reward + exploration_bonus
    
    def _compute_spatial_score(
        self, 
        sat: SatelliteCandidate, 
        pixels: np.ndarray,
        clear_weight: float = 1.0,
        obstruction_penalty: float = 2.0,
        elevation_weight: float = 0.01
    ) -> float:
        """
        Compute spatial-correlation-aware score for satellite selection.
        
        Section IV-C:
        (i) Prioritize satellites adjacent to known unobstructed pixels
        (ii) Avoid satellites near identified obstructions
        
        Args:
            sat: Satellite candidate
            pixels: Obstruction map pixels (-1=unexplored, 0=obstructed, 1=clear)
            clear_weight: Bonus per adjacent clear pixel
            obstruction_penalty: Penalty per adjacent obstructed pixel
            elevation_weight: Weight for elevation component
            
        Returns:
            Combined spatial score (higher = better)
        """
        x, y = sat.pixel_x, sat.pixel_y
        h, w = pixels.shape
        
        adjacent_clear = 0
        adjacent_obstructed = 0
        
        for dy, dx in self.NEIGHBOR_OFFSETS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                pixel_val = pixels[ny, nx]
                if pixel_val == 1:  # Clear
                    adjacent_clear += 1
                elif pixel_val == 0:  # Obstructed
                    adjacent_obstructed += 1
        
        spatial_score = (adjacent_clear * clear_weight) - (adjacent_obstructed * obstruction_penalty)
        elevation_score = elevation_weight * sat.elevation
        
        return spatial_score + elevation_score
    
    def _select_satellite_in_orbit(
        self, 
        orbit_sats: List[SatelliteCandidate],
        learning_map=None
    ) -> SatelliteCandidate:
        """
        Select best satellite within an orbit.
        
        Section IV-C: Use spatial correlation if learning_map available,
        otherwise fall back to highest elevation.
        """
        if learning_map is None:
            return max(orbit_sats, key=lambda s: s.elevation)
        
        best_sat = None
        best_score = float('-inf')
        
        for sat in orbit_sats:
            score = self._compute_spatial_score(sat, learning_map.pixels)
            if score > best_score:
                best_score = score
                best_sat = sat
        
        return best_sat
    
    def select(self, candidates: List[SatelliteCandidate], t: int) -> SatelliteCandidate:
        """
        Select satellite using base SkyBandit (Section IV-B only).
        
        1. Group candidates by orbit
        2. Score each orbit with perturbed UCB
        3. Select best orbit
        4. Within orbit, select by elevation
        """
        self.t = t
        
        # Group by orbit
        orbit_candidates: Dict[OrbitID, List[SatelliteCandidate]] = {}
        for sat in candidates:
            if sat.orbit_id not in orbit_candidates:
                orbit_candidates[sat.orbit_id] = []
            orbit_candidates[sat.orbit_id].append(sat)
        
        # Sample shared Gaussian perturbation
        w = self.rng.standard_normal()
        
        # Score each orbit
        best_orbit = None
        best_score = float('-inf')
        
        for orbit_id in orbit_candidates:
            score = self._compute_perturbed_score(orbit_id, w, t)
            if score > best_score:
                best_score = score
                best_orbit = orbit_id
        
        # Select satellite within orbit (no spatial awareness in base class)
        orbit_sats = orbit_candidates[best_orbit]
        return self._select_satellite_in_orbit(orbit_sats, learning_map=None)
    
    def update(self, satellite: SatelliteCandidate, reward: float):
        """Update orbit statistics with observed reward."""
        stats = self._get_stats(satellite.orbit_id)
        stats.pull_count += 1
        stats.total_reward += reward


class SkyBanditFull(SkyBandit):
    """
    SkyBandit: Full algorithm from INFOCOM26 paper (Algorithm 1).
    
    Implements all three components:
    - Section IV-A: Filter to orbits with unexplored pixels (if any exist)
    - Section IV-B: Perturbed UCB for orbit selection  
    - Section IV-C: Spatial-correlation-aware satellite selection
    
    Algorithm flow:
    1. O_t = {o in O_raw : at least one satellite on unexplored pixel}
    2. If O_t is empty, fallback to O_t = O_raw
    3. Sample w ~ N(0,1)
    4. For each o in O_t: r_bar(o) = r_hat(o) + w * sqrt(alpha * ln(t) / (n+1))
    5. Select o_t = argmax r_bar(o)
    6. Within o_t, select satellite using spatial correlation (IV-C)
    """
    
    def __init__(self, learning_map, alpha: float = 0.8, seed: Optional[int] = None):
        """
        Initialize SkyBanditFull.
        
        Args:
            learning_map: ObstructionMap for exploration filtering and spatial selection
            alpha: Exploration parameter (default 0.8 per paper)
            seed: Random seed
        """
        super().__init__(alpha, seed)
        self.learning_map = learning_map
    
    def _has_unexplored_pixels(self, candidates: List[SatelliteCandidate]) -> bool:
        """
        Check if any candidate maps to unexplored pixel.
        
        Section IV-A: Include orbit if "at least one satellite on orbit o
        is expected to traverse a partially unexplored region"
        """
        for sat in candidates:
            if self.learning_map.pixels[sat.pixel_y, sat.pixel_x] == -1:
                return True
        return False
    
    def _get_unexplored_sats(self, candidates: List[SatelliteCandidate]) -> List[SatelliteCandidate]:
        """Filter to satellites on unexplored pixels."""
        return [sat for sat in candidates 
                if self.learning_map.pixels[sat.pixel_y, sat.pixel_x] == -1]
    
    def select(self, candidates: List[SatelliteCandidate], t: int) -> SatelliteCandidate:
        """
        Select satellite using full SkyBandit algorithm.
        
        Section IV-A: Filter to orbits with unexplored pixels
        Section IV-B: Perturbed UCB for orbit selection (no additional bonus!)
        Section IV-C: Spatial correlation for satellite selection
        """
        self.t = t
        
        # Group by orbit
        orbit_candidates: Dict[OrbitID, List[SatelliteCandidate]] = {}
        for sat in candidates:
            if sat.orbit_id not in orbit_candidates:
                orbit_candidates[sat.orbit_id] = []
            orbit_candidates[sat.orbit_id].append(sat)
        
        # Section IV-A: Filter to orbits with unexplored pixels
        unexplored_orbits = {
            oid: sats for oid, sats in orbit_candidates.items()
            if self._has_unexplored_pixels(sats)
        }
        
        # Fallback if no unexplored orbits: O_t := O_raw
        active_orbits = unexplored_orbits if unexplored_orbits else orbit_candidates
        
        # Section IV-B: Sample shared Gaussian perturbation
        w = self.rng.standard_normal()
        
        # Score each orbit with perturbed UCB ONLY (no additional exploration bonus!)
        best_orbit = None
        best_score = float('-inf')
        
        for orbit_id in active_orbits:
            # Paper Eq (2): r_bar = r_hat + w * sqrt(alpha * ln(t) / (n+1))
            score = self._compute_perturbed_score(orbit_id, w, t)
            
            if score > best_score:
                best_score = score
                best_orbit = orbit_id
        
        # Section IV-C: Within selected orbit, use spatial correlation
        orbit_sats = active_orbits[best_orbit]
        
        # Prefer unexplored satellites within the orbit
        unexplored_sats = self._get_unexplored_sats(orbit_sats)
        
        if unexplored_sats:
            # Among unexplored, use spatial correlation
            return self._select_satellite_in_orbit(unexplored_sats, self.learning_map)
        else:
            # All explored in this orbit: use spatial correlation on all
            return self._select_satellite_in_orbit(orbit_sats, self.learning_map)


ExplorationAwareSkyBandit = SkyBanditFull


# =============================================================================
# Factory Function
# =============================================================================

def create_strategy(name: str, learning_map=None, seed: Optional[int] = None, **kwargs) -> SelectionStrategy:
    """
    Factory function to create selection strategy.
    
    Args:
        name: Strategy name:
            - 'skybandit': Full SkyBandit if learning_map provided, base otherwise
            - 'skybandit_base': Base SkyBandit (Section IV-B only)
            - 'sbexp3': SB-EXP3 sleeping bandits algorithm
            - 'highest_elevation': Always select highest elevation
            - 'weighted_random': Distance-weighted random
        learning_map: ObstructionMap for SkyBandit
        seed: Random seed
        **kwargs: Additional arguments (e.g., alpha for SkyBandit)
        
    Returns:
        SelectionStrategy instance
    """
    name = name.lower()
    
    if name == 'skybandit':
        return SkyBandit(seed=seed, **kwargs)
    elif name == 'skybandit_full':
        if learning_map is None:
            raise ValueError("skybandit_full requires learning_map")
        return SkyBanditFull(learning_map, seed=seed, **kwargs)
    elif name == 'sbexp3':
        return SBEXP3(seed=seed, **kwargs)
    elif name == 'highest_elevation':
        return HighestElevation()
    elif name == 'weighted_random':
        return WeightedRandom(seed=seed)
    else:
        raise ValueError(f"Unknown strategy: {name}")