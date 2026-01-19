"""
Obstruction Map module for Starlink UT.

Pixel values:
- -1: No data (black)
-  0: Obstructed (red)
-  1: Unobstructed (white)

Reference frames:
- FRAME_EARTH: Top center = True North
- FRAME_UT: Bottom center = Boresight direction
"""
import json
import numpy as np
from enum import Enum
import json
from typing import List


class Frame(str, Enum):
    FRAME_EARTH = "FRAME_EARTH"
    FRAME_UT = "FRAME_UT"


class ObstructionMap:
    """
    123x123 pixel obstruction map.
    
    CF = 80/62 °/pixel (from Ahangarpour et al. 2024)
    """
    
    SIZE = 123
    CENTER = 62
    CF = 80.0 / 62.0
    
    def __init__(self, tilt_deg: float, boresight_az_deg: float, frame: Frame = Frame.FRAME_EARTH):
        self.tilt_deg = tilt_deg
        self.boresight_az_deg = boresight_az_deg
        self.frame = frame
        self._rp_offset = tilt_deg / self.CF
        
        # Initialize all pixels to -1 (no data)
        self.pixels = np.full((self.SIZE, self.SIZE), -1, dtype=np.int8)
    
    def az_el_to_pixel(self, az_deg: float, el_deg: float) -> tuple[int, int] | None:
        """Convert (azimuth, elevation) to pixel (x, y). Returns None if out of bounds."""
        r_deg = 90.0 - el_deg
        r_pixel = r_deg / self.CF
        
        if self.frame == Frame.FRAME_EARTH:
            theta = np.radians(az_deg)
            x = self.CENTER + r_pixel * np.sin(theta)
            y = self.CENTER - r_pixel * np.cos(theta)
        else:  # FRAME_UT
            rp_y = self.CENTER - self._rp_offset
            theta_rel = np.radians(az_deg - self.boresight_az_deg)
            x = self.CENTER + r_pixel * np.sin(theta_rel)
            y = rp_y + r_pixel * np.cos(theta_rel)
        
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < self.SIZE and 0 <= yi < self.SIZE:
            return (xi, yi)
        return None
    
    def pixel_to_az_el(self, x: int, y: int) -> tuple[float, float] | None:
        """Convert pixel (x, y) to (azimuth, elevation). Returns None if invalid."""
        if self.frame == Frame.FRAME_EARTH:
            dx = x - self.CENTER
            dy = self.CENTER - y
        else:  # FRAME_UT
            rp_y = self.CENTER - self._rp_offset
            dx = x - self.CENTER
            dy = y - rp_y
        
        r_pixel = np.sqrt(dx**2 + dy**2)
        if r_pixel > self.CENTER:
            return None
        
        r_deg = r_pixel * self.CF
        el_deg = 90.0 - r_deg
        
        if self.frame == Frame.FRAME_EARTH:
            az_deg = np.degrees(np.arctan2(dx, dy)) % 360
        else:
            az_rel = np.degrees(np.arctan2(dx, dy))
            az_deg = (az_rel + self.boresight_az_deg) % 360
        
        return (az_deg, el_deg)
    
    def update_pixel(self, az_deg: float, el_deg: float, value: int = 1):
        """
        Update pixel at (az, el) with given value.
        
        Args:
            az_deg: Azimuth in degrees
            el_deg: Elevation in degrees
            value: -1 (no data), 0 (obstructed), or 1 (unobstructed)
        """
        pos = self.az_el_to_pixel(az_deg, el_deg)
        if pos is not None:
            self.pixels[pos[1], pos[0]] = value
    
    def convert_frame(self, target_frame: Frame) -> 'ObstructionMap':
        """Convert to different reference frame. Returns new ObstructionMap."""
        if target_frame == self.frame:
            return self
        
        new_map = ObstructionMap(self.tilt_deg, self.boresight_az_deg, target_frame)
        
        # Use inverse mapping: for each target pixel, find corresponding source pixel
        for y in range(self.SIZE):
            for x in range(self.SIZE):
                az_el = new_map.pixel_to_az_el(x, y)
                if az_el is not None:
                    src_pos = self.az_el_to_pixel(*az_el)
                    if src_pos is not None:
                        new_map.pixels[y, x] = self.pixels[src_pos[1], src_pos[0]]
        
        return new_map
    
    def to_snr_list(self) -> list[float]:
        """Convert pixels to SNR list format (row-major)."""
        return self.pixels.flatten().astype(float).tolist()
    
    def from_snr_list(self, snr_list: list[float]):
        """Load pixels from SNR list format."""
        arr = np.array(snr_list, dtype=np.float32).reshape(self.SIZE, self.SIZE)
        # Map: negative -> -1, 0 -> 0, positive -> 1
        self.pixels = np.where(arr < 0, -1, np.where(arr == 0, 0, 1)).astype(np.int8)
    
    def visualize(self, save_path: str | None = None):
        """
        Visualize the obstruction map.
        
        Colors: -1=black, 0=red, 1=white
        """
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        import matplotlib
        matplotlib.rcParams['pdf.fonttype'] = 42
        matplotlib.rcParams['ps.fonttype'] = 42
        
        cmap = ListedColormap(['black', 'red', 'white'])
        
        fig, ax = plt.subplots(figsize=(6, 6))
        
        # Shift values from [-1,0,1] to [0,1,2] for colormap
        display = self.pixels + 1
        ax.imshow(display, cmap=cmap, vmin=0, vmax=2, origin='upper')
        
        # ax.set_title(f"Obstruction Map ({self.frame.value})")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_axis_off()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
        else:
            plt.show()


def load_from_json(
    json_path: str,
    tilt_deg: float,
    boresight_az_deg: float,
    target_frame: Frame | None = None,
    output_json_path: str | None = None,
) -> ObstructionMap:
    """
    Load ObstructionMap from JSON file.
    
    Args:
        json_path: Path to input JSON file
        tilt_deg: UT tilt angle
        boresight_az_deg: UT boresight azimuth
        target_frame: Desired output frame (None = keep original)
        output_json_path: If frame conversion needed, save converted JSON here
    
    Returns:
        ObstructionMap instance
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    snr_list = data["dishGetObstructionMap"]["snr"]
    source_frame = Frame(data["dishGetObstructionMap"]["mapReferenceFrame"])
    
    # Create map with source frame
    ob_map = ObstructionMap(tilt_deg, boresight_az_deg, source_frame)
    ob_map.from_snr_list(snr_list)
    
    # Convert frame if needed
    if target_frame is not None and target_frame != source_frame:
        ob_map = ob_map.convert_frame(target_frame)
        ob_map.frame = target_frame
        
        # Save converted JSON if path provided
        if output_json_path:
            data["dishGetObstructionMap"]["snr"] = ob_map.to_snr_list()
            data["dishGetObstructionMap"]["mapReferenceFrame"] = target_frame.value
            with open(output_json_path, 'w') as f:
                json.dump(data, f, indent=2)
    
    return ob_map

def count_pixels(json_path: str, colors: str | List[str]) -> int:
    """
    Count pixels of specified colors in obstruction map.
    
    Args:
        json_path: Path to JSON file
        colors: "r" (red/0), "w" (white/1), "b" (black/-1), or list of these
    
    Returns:
        Total count of matching pixels
    """
    import json
    import numpy as np
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    snr_list = data["dishGetObstructionMap"]["snr"]
    pixels = np.array(snr_list, dtype=np.float32).reshape(123, 123)
    pixels = np.where(pixels < 0, -1, np.where(pixels == 0, 0, 1))
    
    # Map colors to values
    color_map = {"r": 0, "w": 1, "b": -1}
    
    if isinstance(colors, str):
        colors = [colors]
    
    values = [color_map[c] for c in colors]
    return int(np.isin(pixels, values).sum())


if __name__ == "__main__":
    # Victoria
    with open("./data/victoria/victoria-status.json", 'r') as fvic:
        vic_status = json.load(fvic)
    vic_ob_map = load_from_json(
        "./data/victoria/victoria.json",
        tilt_deg=vic_status["dishGetStatus"]["alignmentStats"]["tiltAngleDeg"],
        boresight_az_deg=vic_status["dishGetStatus"]["alignmentStats"]["boresightAzimuthDeg"],
    )
    vic_ob_map.visualize(
        save_path="./data/victoria/victoria_obmap_truth.pdf"
    )

    # Ottawa
    with open("./data/ottawa/ottawa-status.json", 'r') as fott:
        ott_status = json.load(fott)
    ott_ob_map = load_from_json(
        "./data/ottawa/ottawa.json",
        tilt_deg=ott_status["dishGetStatus"]["alignmentStats"]["tiltAngleDeg"],
        boresight_az_deg=ott_status["dishGetStatus"]["alignmentStats"]["boresightAzimuthDeg"],
        target_frame=Frame.FRAME_EARTH,
    )
    ott_ob_map.visualize(
        save_path="./data/ottawa/ottawa_obmap_truth.pdf"
    )