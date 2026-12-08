
from dataclasses import dataclass


@dataclass
class AirfoilConfig:

    name: str
    chord_length: float
    n_points: int


@dataclass
class NACA65Config(AirfoilConfig):

    cl_design: float


@dataclass
class DCAConfig(AirfoilConfig):

    camber_angle_deg: float
    max_thickness: float
    nose_radius: float
    n_points_large: int = 300
    n_points_small: int = 100


@dataclass
class CDAConfig(AirfoilConfig):

    pitch: float
    thickness_ratio: float
    inlet_metal_angle: float
    camber_angle: float
