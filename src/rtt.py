"""
RTT (Round-Trip Time) Interface Module.

Provides interface for RTT measurement:
- MockRTTProvider: Synthetic RTT for testing
- MininetRTTProvider: Containernet-based network emulation with tc delay control

Mininet Provider:
- Creates topology: UT (h1) <---> Switch (s1) <---> Satellite (h2)
- Uses tc netem for delay emulation
- Measures actual ping RTT
"""
from abc import ABC, abstractmethod
from typing import Optional, List, Tuple
from dataclasses import dataclass
from enum import Enum
import time
import subprocess
import re
import logging
import threading
import queue

logger = logging.getLogger(__name__)


# =============================================================================
# Constants
# =============================================================================

SPEED_OF_LIGHT_KM_S = 299792.458  # km/s


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class RTTResult:
    """Result of RTT measurement."""
    rtt_ms: float
    success: bool
    satellite_name: str
    timestamp: float


# =============================================================================
# Abstract Base Class
# =============================================================================

class RTTProvider(ABC):
    """Abstract base class for RTT measurement providers."""
    
    @abstractmethod
    def measure_rtt(self, satellite_name: str) -> RTTResult:
        pass
    
    @abstractmethod
    def is_connected(self) -> bool:
        pass


# =============================================================================
# Mock Provider
# =============================================================================

class MockRTTProvider(RTTProvider):
    """Mock RTT provider for testing."""
    
    def __init__(self, base_rtt_ms: float = 30.0, variance_ms: float = 5.0, seed: Optional[int] = None):
        import numpy as np
        self.base_rtt = base_rtt_ms
        self.variance = variance_ms
        self.rng = np.random.default_rng(seed)
        self._connected = True
        self._current_elevation = 45.0
        self._current_distance = 600.0
    
    def set_elevation(self, elevation_deg: float):
        self._current_elevation = elevation_deg
    
    def set_distance(self, distance_km: float):
        self._current_distance = distance_km
    
    def measure_rtt(self, satellite_name: str) -> RTTResult:
        import numpy as np
        
        if not self._connected:
            return RTTResult(
                rtt_ms=float('inf'),
                success=False,
                satellite_name=satellite_name,
                timestamp=time.time()
            )
        
        elevation_factor = 1.0 + np.cos(np.radians(self._current_elevation)) * 0.5
        base = self.base_rtt * elevation_factor
        noise = self.rng.uniform(-self.variance, self.variance)
        rtt = max(10.0, base + noise)
        
        return RTTResult(
            rtt_ms=rtt,
            success=True,
            satellite_name=satellite_name,
            timestamp=time.time()
        )
    
    def is_connected(self) -> bool:
        return self._connected


# =============================================================================
# Mininet RTT Provider (Corrected)
# =============================================================================

class MininetRTTProvider(RTTProvider):
    """
    Docker-based Mininet RTT measurement provider.
    
    Uses Mininet inside a Docker container (containernet/containernet) for network emulation.
    Topology: UT (h1) <---> Switch (s1) <---> Satellite (h2)
    """
    
    # Docker configuration
    DOCKER_IMAGE = "mininet-rtt:latest"  # Custom lightweight image
    DOCKER_IMAGE_FALLBACK = "containernet/containernet:latest"  # Fallback to public image
    CONTAINER_NAME_PREFIX = "mininet-rtt"
    
    # Network configuration
    UT_IP = "10.0.0.1"
    SAT_IP = "10.0.0.2"
    UT_IFACE = "h1-eth0"
    
    # RTT model parameters
    BASE_PROCESSING_DELAY_MS = 15.0
    
    def __init__(
        self,
        base_processing_delay_ms: float = 15.0,
        jitter_ms: float = 2.0,
        ping_count: int = 3,
        ping_timeout_sec: float = 2.0,
        auto_start: bool = True,
        seed: Optional[int] = None,
        container_name: Optional[str] = None
    ):
        import numpy as np
        
        self.base_processing_delay_ms = base_processing_delay_ms
        self.jitter_ms = jitter_ms
        self.ping_count = ping_count
        self.ping_timeout_sec = ping_timeout_sec
        self.rng = np.random.default_rng(seed)
        
        self._connected = False
        self._container_id: Optional[str] = None
        self._container_name = container_name or f"{self.CONTAINER_NAME_PREFIX}-{int(time.time())}"
        self._current_delay_ms: float = 0.0
        
        # Current satellite state
        self._current_distance_km: float = 600.0
        self._current_elevation_deg: float = 45.0
        
        if auto_start:
            self.start()
    
    @staticmethod
    def calculate_propagation_delay_ms(distance_km: float) -> float:
        """Calculate round-trip propagation delay."""
        return 2.0 * distance_km / SPEED_OF_LIGHT_KM_S * 1000.0
    
    @staticmethod
    def estimate_distance_from_elevation(
        elevation_deg: float,
        altitude_km: float = 550.0,
        earth_radius_km: float = 6371.0
    ) -> float:
        """Estimate slant range from elevation angle."""
        import numpy as np
        
        el_rad = np.radians(elevation_deg)
        R = earth_radius_km
        h = altitude_km
        
        term1 = np.sqrt((R + h)**2 - (R * np.cos(el_rad))**2)
        term2 = R * np.sin(el_rad)
        
        return term1 - term2
    
    def calculate_total_delay_ms(
        self, 
        distance_km: Optional[float] = None,
        elevation_deg: Optional[float] = None,
        add_jitter: bool = True
    ) -> float:
        """
        Calculate total emulated delay matching LENS inside-out measurement:
        UT → Satellite → Ground Station → Gateway at PoP (round-trip)
        """
        if distance_km is None:
            if elevation_deg is None:
                elevation_deg = self._current_elevation_deg
            distance_km = self.estimate_distance_from_elevation(elevation_deg)
        
        # UT ↔ Satellite ↔ GS propagation (round-trip)
        prop_delay_ms = self.calculate_propagation_delay_ms(distance_km)
        
        # GS ↔ Gateway terrestrial delay (round-trip)
        # Empirical: 5-20ms one-way based on LENS Figure 2 PoP variations
        # Lower elevation → potentially farther GS → higher delay
        gs_to_pop_oneway = 5.0 + (90 - elevation_deg) / 90 * 15.0
        terrestrial_rtt = 2 * gs_to_pop_oneway
        
        # Total RTT: propagation + satellite processing + terrestrial
        total_rtt_ms = prop_delay_ms + self.base_processing_delay_ms + terrestrial_rtt
        
        if add_jitter and self.jitter_ms > 0:
            jitter = self.rng.uniform(-self.jitter_ms, self.jitter_ms)
            total_rtt_ms += jitter
        
        # tc applies delay in one direction
        return max(1.0, total_rtt_ms / 2.0)
    
    def _docker_exec(self, command: str) -> Tuple[bool, str]:
        """Execute command inside Docker container."""
        if self._container_id is None:
            return False, "Container not running"
        
        try:
            result = subprocess.run(
                ['docker', 'exec', self._container_id, 'bash', '-c', command],
                capture_output=True,
                text=True,
                timeout=10
            )
            return result.returncode == 0, result.stdout + result.stderr
        except subprocess.TimeoutExpired:
            return False, "Command timeout"
        except Exception as e:
            return False, str(e)
    
    def _create_topology(self):
        """Create Mininet topology inside Docker container."""
        logger.info("Creating Mininet topology in Docker container...")
        
        # Python script to create Mininet topology
        mn_script = f'''
from mininet.net import Mininet
from mininet.node import Controller, OVSSwitch
from mininet.link import TCLink
from mininet.log import setLogLevel
import time
import sys

setLogLevel('warning')

try:
    # Create network
    net = Mininet(
        controller=Controller,
        switch=OVSSwitch,
        link=TCLink,
        autoSetMacs=True
    )

    # Add controller
    net.addController('c0')

    # Add hosts
    h1 = net.addHost('h1', ip='{self.UT_IP}/24')
    h2 = net.addHost('h2', ip='{self.SAT_IP}/24')

    # Add switch
    s1 = net.addSwitch('s1')

    # Add links
    net.addLink(h1, s1)
    net.addLink(h2, s1)

    # Start network
    net.start()

    # Wait for network to stabilize
    time.sleep(2)

    # Test connectivity
    result = h1.cmd('ping -c 1 -W 1 {self.SAT_IP}')
    if '1 received' in result:
        print('TOPOLOGY_READY', flush=True)
        sys.stdout.flush()
        # Keep network running
        while True:
            time.sleep(1)
    else:
        print('TOPOLOGY_FAILED', flush=True)
        sys.stdout.flush()
        net.stop()
except Exception as e:
    print(f'TOPOLOGY_ERROR: {{e}}', flush=True)
    sys.stdout.flush()
'''
        
        # Save script to container and run it in background
        success, output = self._docker_exec(f"cat > /tmp/mininet_topology.py << 'EOF'\n{mn_script}\nEOF")
        if not success:
            logger.error(f"Failed to create topology script: {output}")
            return False
        
        # Run topology script in background
        logger.info("Starting Mininet topology script...")
        success, output = self._docker_exec("nohup python3 /tmp/mininet_topology.py > /tmp/mininet.log 2>&1 &")
        if not success:
            logger.error(f"Failed to start topology: {output}")
            return False
        
        # Wait for topology to be ready with better feedback
        max_wait = 30
        logger.info(f"Waiting for topology (max {max_wait}s)...")
        for i in range(max_wait):
            time.sleep(1)
            
            # Check for success
            success, output = self._docker_exec("grep -q 'TOPOLOGY_READY' /tmp/mininet.log && echo 'READY'")
            if success and 'READY' in output:
                logger.info("✓ Mininet topology ready")
                return True
            
            # Check for failure
            success, output = self._docker_exec("grep 'TOPOLOGY_FAILED\\|TOPOLOGY_ERROR' /tmp/mininet.log")
            if success and ('FAILED' in output or 'ERROR' in output):
                logger.error(f"Topology creation failed: {output}")
                # Show full log for debugging
                success, log_output = self._docker_exec("cat /tmp/mininet.log")
                if success:
                    logger.error(f"Mininet log:\n{log_output}")
                return False
            
            # Progress indicator every 5 seconds
            if (i + 1) % 5 == 0:
                logger.info(f"  Still waiting... ({i+1}s)")
        
        # Timeout - show log for debugging
        logger.error("Topology creation timeout")
        success, log_output = self._docker_exec("cat /tmp/mininet.log")
        if success:
            logger.error(f"Mininet log:\n{log_output}")
        return False
    
    def start(self) -> bool:
        """Start Docker container with Mininet."""
        try:
            # Check if container already exists
            result = subprocess.run(
                ['docker', 'ps', '-a', '-q', '-f', f'name={self._container_name}'],
                capture_output=True,
                text=True
            )
            
            if result.stdout.strip():
                # Container exists, remove it
                logger.info(f"Removing existing container {self._container_name}")
                subprocess.run(['docker', 'rm', '-f', self._container_name], capture_output=True)
            
            # Check if custom image exists, otherwise use fallback
            result = subprocess.run(
                ['docker', 'images', '-q', self.DOCKER_IMAGE],
                capture_output=True,
                text=True
            )
            
            if result.stdout.strip():
                image = self.DOCKER_IMAGE
                logger.info(f"Using custom image: {image}")
            else:
                image = self.DOCKER_IMAGE_FALLBACK
                logger.warning(f"Custom image not found, using fallback: {image}")
                logger.warning(f"To build custom image: docker build -t {self.DOCKER_IMAGE} .")
            
            # Start new container with necessary privileges
            logger.info(f"Starting Docker container: {self._container_name}")
            logger.info(f"Using image: {image}")
            
            # First time may need to pull image - increase timeout
            result = subprocess.run(
                [
                    'docker', 'run', '-d',
                    '--name', self._container_name,
                    '--privileged',  # Required for Mininet
                    '--cap-add=NET_ADMIN',  # Required for tc
                    '--cap-add=SYS_ADMIN',
                    '--entrypoint', '/bin/bash',  # Override entrypoint
                    image,
                    '-c', 'service openvswitch-switch start 2>/dev/null || true; tail -f /dev/null'  # Keep container running
                ],
                capture_output=True,
                text=True,
                timeout=180  # 3 minutes for image pull on first run
            )
            
            if result.returncode != 0:
                logger.error(f"Failed to start container: {result.stderr}")
                return False
            
            self._container_id = result.stdout.strip()
            logger.info(f"Container started: {self._container_id[:12]}")
            
            # Wait for container to be ready and verify it's running
            time.sleep(3)
            
            # Verify container is actually running
            result = subprocess.run(
                ['docker', 'ps', '-q', '-f', f'id={self._container_id}'],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if not result.stdout.strip():
                # Container exited, get logs
                logger.error("Container exited immediately after start")
                result = subprocess.run(
                    ['docker', 'logs', self._container_id],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                logger.error(f"Container logs:\n{result.stdout}\n{result.stderr}")
                subprocess.run(['docker', 'rm', '-f', self._container_id], capture_output=True)
                return False
            
            logger.info("Container is running")
            
            # Create topology
            if not self._create_topology():
                self.stop()
                return False
            
            self._connected = True
            return True
            
        except subprocess.TimeoutExpired:
            logger.error("Docker container start timeout")
            return False
        except Exception as e:
            logger.error(f"Failed to start Docker container: {e}")
            return False
    
    def stop(self):
        """Stop and remove Docker container."""
        if self._container_id is not None:
            logger.info(f"Stopping Docker container: {self._container_name}")
            try:
                # Stop and remove container
                subprocess.run(
                    ['docker', 'rm', '-f', self._container_name],
                    capture_output=True,
                    timeout=10
                )
            except Exception as e:
                logger.error(f"Error stopping container: {e}")
            finally:
                self._container_id = None
                self._connected = False
    
    def _set_delay(self, delay_ms: float, jitter_ms: float = 0.0):
        """Set network delay using tc netem."""
        if not self._connected:
            raise RuntimeError("Not connected to Docker container")
        
        # Find h1's PID
        success, result = self._docker_exec(
            f"ps aux | grep 'mininet:h1' | grep -v grep | awk '{{print $2}}' | head -1"
        )
        
        if not success or not result.strip():
            logger.warning("Could not find h1 process for tc configuration")
            return
        
        h1_pid = result.strip()
        
        # Remove existing qdisc using nsenter
        self._docker_exec(f'nsenter -t {h1_pid} -n tc qdisc del dev h1-eth0 root 2>/dev/null || true')
        
        # Add netem delay
        if jitter_ms > 0:
            cmd = (
                f'nsenter -t {h1_pid} -n tc qdisc add dev h1-eth0 root netem '
                f'delay {delay_ms:.1f}ms {jitter_ms:.1f}ms distribution normal'
            )
        else:
            cmd = f'nsenter -t {h1_pid} -n tc qdisc add dev h1-eth0 root netem delay {delay_ms:.1f}ms'
        
        # Execute tc command
        success, output = self._docker_exec(cmd)
        if success:
            self._current_delay_ms = delay_ms
            logger.debug(f"Set delay: {delay_ms:.1f}ms (jitter: {jitter_ms:.1f}ms)")
        else:
            logger.warning(f"Failed to set delay: {output}")
    
    def _run_ping(self, count: int = 3, timeout_sec: float = 2.0) -> Tuple[bool, float, float, float, float]:
        """Run ping inside Docker container and parse results."""
        if not self._connected:
            return False, 0.0, 0.0, 0.0, 0.0
        
        try:
            # Use mnexec to run command in h1's context
            # First, find h1's PID
            success, result = self._docker_exec(
                f"ps aux | grep 'mininet:h1' | grep -v grep | awk '{{print $2}}' | head -1"
            )
            
            if not success or not result.strip():
                logger.error("Could not find h1 process")
                return False, 0.0, 0.0, 0.0, 0.0
            
            h1_pid = result.strip()
            
            # Run ping from h1's network namespace using nsenter
            success, result = self._docker_exec(
                f"nsenter -t {h1_pid} -n ping -c {count} -W {int(timeout_sec)} {self.SAT_IP}"
            )
            
            if not success:
                return False, 0.0, 0.0, 0.0, 0.0
            
            # Parse ping statistics
            match = re.search(
                r'rtt min/avg/max/mdev = ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)',
                result
            )
            
            if match:
                min_ms = float(match.group(1))
                avg_ms = float(match.group(2))
                max_ms = float(match.group(3))
                stddev_ms = float(match.group(4))
                return True, avg_ms, min_ms, max_ms, stddev_ms
            
            if "0 received" in result or "100% packet loss" in result:
                return False, 0.0, 0.0, 0.0, 0.0
            
            # Try to extract single RTT
            time_match = re.search(r'time=([\d.]+)', result)
            if time_match:
                rtt = float(time_match.group(1))
                return True, rtt, rtt, rtt, 0.0
            
            return False, 0.0, 0.0, 0.0, 0.0
            
        except Exception as e:
            logger.error(f"Ping failed: {e}")
            return False, 0.0, 0.0, 0.0, 0.0
    
    def set_satellite_params(self, distance_km: float, elevation_deg: float):
        """Set current satellite parameters."""
        self._current_distance_km = distance_km
        self._current_elevation_deg = elevation_deg
    
    def set_elevation(self, elevation_deg: float):
        """Set current elevation."""
        self._current_elevation_deg = elevation_deg
        self._current_distance_km = self.estimate_distance_from_elevation(elevation_deg)
    
    def set_distance(self, distance_km: float):
        """Set current distance."""
        self._current_distance_km = distance_km
    
    def measure_rtt(self, satellite_name: str) -> RTTResult:
        """Measure RTT using Docker-based Mininet emulation."""
        if not self._connected:
            return RTTResult(
                rtt_ms=float('inf'),
                success=False,
                satellite_name=satellite_name,
                timestamp=time.time()
            )
        
        try:
            # Calculate and set delay
            delay_ms = self.calculate_total_delay_ms(
                distance_km=self._current_distance_km,
                elevation_deg=self._current_elevation_deg,
                add_jitter=True
            )
            self._set_delay(delay_ms, jitter_ms=self.jitter_ms if self.jitter_ms > 0 else 0)
            
            # Small delay for tc to take effect
            time.sleep(0.01)
            
            # Run ping
            success, avg_ms, _, _, _ = self._run_ping(
                count=self.ping_count,
                timeout_sec=self.ping_timeout_sec
            )
            
            return RTTResult(
                rtt_ms=avg_ms if success else float('inf'),
                success=success,
                satellite_name=satellite_name,
                timestamp=time.time()
            )
            
        except Exception as e:
            logger.error(f"RTT measurement failed: {e}")
            return RTTResult(
                rtt_ms=float('inf'),
                success=False,
                satellite_name=satellite_name,
                timestamp=time.time()
            )
    
    def is_connected(self) -> bool:
        """Check if Docker container is running and ready."""
        return self._connected and self._container_id is not None
    
    def __enter__(self):
        """Context manager entry."""
        if not self._connected:
            self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
        return False


# =============================================================================
# Utility Functions
# =============================================================================

def compute_reward(rtt_ms: float, rtt_max_ms: float = 100.0) -> float:
    """Compute reward from RTT for bandit update."""
    if rtt_ms == float('inf') or rtt_ms < 0:
        return 0.0
    
    reward = 1.0 - (rtt_ms / rtt_max_ms)
    return max(0.0, min(1.0, reward))


def create_rtt_provider(
    provider_type: str = "mock",
    **kwargs
) -> RTTProvider:
    """Factory function to create RTT provider."""
    if provider_type == "mock":
        return MockRTTProvider(**kwargs)
    elif provider_type == "mininet":
        return MininetRTTProvider(**kwargs)
    else:
        raise ValueError(f"Unknown provider type: {provider_type}")


# =============================================================================
# Main (Testing)
# =============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("=" * 60)
    print("RTT Provider Test")
    print("=" * 60)
    
    # Test Mock provider
    print("\nMock Provider Test:")
    mock = MockRTTProvider(base_rtt_ms=30.0, seed=42)
    for elev in [90, 45, 25]:
        mock.set_elevation(elev)
        dist = MininetRTTProvider.estimate_distance_from_elevation(elev)
        prop_delay = MininetRTTProvider.calculate_propagation_delay_ms(dist)
        result = mock.measure_rtt("TEST-SAT")
        print(f"  Elevation {elev}°:  Distance={dist:.1f}km, Propagation RTT={prop_delay:.2f}ms, RTT={result.rtt_ms:.2f}ms")
    
    # Test Mininet provider
    print("\nMininet Provider Test:")
    try:
        print("  Testing Mininet provider (requires sudo/root)...")
        with MininetRTTProvider(auto_start=True, ping_count=3) as mininet:
            if mininet.is_connected():
                for elev in [90, 45, 25]:
                    mininet.set_elevation(elev)
                    result = mininet.measure_rtt("TEST-SAT")
                    print(f"  Elevation {elev}°: RTT={result.rtt_ms:.2f}ms (success={result.success})")
            else:
                print("  Failed to connect to Mininet")
    except Exception as e:
        print(f"  Mininet test failed: {e}")
        print("  (This is expected if Mininet is not installed or requires sudo)")