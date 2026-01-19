"""
Orbit Classification Module.

Classifies Starlink satellites into orbital planes using:
- Inclination bin (integer, with special handling for 53.2° → 54)
- RAAN (Right Ascension of Ascending Node) bin

Shell configurations (approximate):
- 53° inclination: 72 orbital planes → 5° RAAN bins
- 54° (53.2°): 72 orbital planes → 5° RAAN bins  
- 43° inclination: 72 orbital planes → 5° RAAN bins
- 70° inclination: 36 orbital planes → 10° RAAN bins
- 97°/98° (polar): 6-10 orbital planes → 36-60° RAAN bins
"""
from dataclasses import dataclass


# Starlink shell configurations by integer inclination
# Format: {inclination: {"num_planes": N, "raan_bin_size": 360/N}}
SHELL_CONFIG = {
    43: {"num_planes": 72, "raan_bin_size": 5.0},
    53: {"num_planes": 72, "raan_bin_size": 5.0},
    54: {"num_planes": 72, "raan_bin_size": 5.0},  # For 53.2° shells
    70: {"num_planes": 36, "raan_bin_size": 10.0},
    97: {"num_planes": 6, "raan_bin_size": 60.0},
    98: {"num_planes": 6, "raan_bin_size": 60.0},
}

# Default config for unknown inclinations
DEFAULT_CONFIG = {"num_planes": 72, "raan_bin_size": 5.0}


@dataclass
class OrbitID:
    """Unique identifier for an orbital plane."""
    inclination: int    # Integer inclination (53.2° → 54)
    raan_bin: int       # 0 to num_planes-1
    
    def __hash__(self):
        return hash((self.inclination, self.raan_bin))
    
    def __eq__(self, other):
        if not isinstance(other, OrbitID):
            return False
        return self.inclination == other.inclination and self.raan_bin == other.raan_bin
    
    def __repr__(self):
        return f"Orbit(inc={self.inclination}°, raan_bin={self.raan_bin})"


def classify_inclination(inc_deg: float) -> int:
    """
    Classify inclination to integer bin.
    
    Special case: 53.2° → 54 (to distinguish from 53° shell)
    All others: round to nearest integer
    
    Args:
        inc_deg: Inclination from TLE in degrees
        
    Returns:
        Integer inclination
    """
    # Special handling for 53° vs 53.2° shell distinction
    # Only apply when inclination is in the ~53 range (52.5 to 54)
    if 52.5 <= inc_deg <= 54.0:
        if abs(inc_deg - 53.2) < abs(inc_deg - 53.0):
            return 54  # 53.2° shell
        else:
            return 53  # 53° shell
    
    # All other cases: round to nearest integer
    return int(round(inc_deg))


def classify_raan(raan_deg: float, inclination: int) -> int:
    """
    Classify RAAN into bin index.
    
    Args:
        raan_deg: RAAN from TLE in degrees (0-360)
        inclination: Classified integer inclination
        
    Returns:
        RAAN bin index (0 to num_planes-1)
    """
    config = SHELL_CONFIG.get(inclination, DEFAULT_CONFIG)
    bin_size = config["raan_bin_size"]
    num_planes = config["num_planes"]
    
    # Normalize RAAN to [0, 360)
    raan_normalized = raan_deg % 360.0
    
    # Compute bin index
    bin_idx = int(raan_normalized / bin_size) % num_planes
    return bin_idx


def get_orbit_id(inc_deg: float, raan_deg: float) -> OrbitID:
    """
    Get orbit ID from TLE orbital elements.
    
    Args:
        inc_deg: Inclination from TLE
        raan_deg: RAAN from TLE
        
    Returns:
        OrbitID instance
    """
    inclination = classify_inclination(inc_deg)
    raan_bin = classify_raan(raan_deg, inclination)
    return OrbitID(inclination=inclination, raan_bin=raan_bin)


def parse_tle_elements(line2: str) -> tuple[float, float]:
    """
    Parse inclination and RAAN from TLE line 2.
    
    TLE Line 2 format (columns are 1-indexed):
    - Cols 9-16: Inclination (degrees)
    - Cols 18-25: RAAN (degrees)
    
    Args:
        line2: Second line of TLE
        
    Returns:
        (inclination_deg, raan_deg)
    """
    inc_deg = float(line2[8:16].strip())
    raan_deg = float(line2[17:25].strip())
    return inc_deg, raan_deg