
import numpy as np

from airfoil_generator import generate_airfoil

from airfoil_analysis import (
    calculate_airfoil_properties,
    check_airfoil_geometry
)

from plot_airfoil import plot_airfoil

from airfoil_config import NACA65Config, DCAConfig, CDAConfig


# ==========================================
# 1. PROFILPARAMETER
# ==========================================

# ==========================================
# 1. PROFILPARAMETER
# ==========================================

# NACA 65
'''
config = NACA65Config(
    name="NACA 65-(12)10",
    chord_length=100.0,
    cl_design=1.2,
    n_points=3000
)
'''

# DCA
'''
config = DCAConfig(
    name="DCA",
    chord_length=500.0,
    camber_angle_deg=50.0,
    max_thickness=6.0,
    nose_radius=0.5,
    n_points=1000,
    n_points_large=3000,
    n_points_small=1000
)
'''

# CDA
config = CDAConfig(
    name="CDA",
    chord_length=300.0,
    pitch=80.0,
    thickness_ratio=0.10,
    inlet_metal_angle=30.0,
    camber_angle=40.0,
    n_points=3000
)


# ==========================================
# 2. BERECHNUNGSPUNKTE
# ==========================================
x = np.linspace(0.0, 1.0, config.n_points)


# ==========================================
# 3. PROFILGEOMETRIE BERECHNEN
# ==========================================
x_upper, y_upper, x_lower, y_lower, yc = generate_airfoil(
    x,
    config
)


# ==========================================
# 4. KOORDINATEN IN MM UMRECHNEN
# ==========================================
x_upper_mm = x_upper * config.chord_length
y_upper_mm = y_upper * config.chord_length

x_lower_mm = x_lower * config.chord_length
y_lower_mm = y_lower * config.chord_length

x_mm = x * config.chord_length
yc_mm = yc * config.chord_length


# ==========================================
# 5. GEOMETRISCHE PRÜFUNG
# ==========================================
geometry = check_airfoil_geometry(
    x_upper_mm,
    y_upper_mm,
    x_lower_mm,
    y_lower_mm
)

print("\nGeometrische Überprüfung")
print("-------------------------")

print(
    f"Abstand Vorderkante: "
    f"{geometry['leading_edge_distance']:.4f} mm"
)

print(
    f"Abstand Hinterkante: "
    f"{geometry['trailing_edge_distance']:.4f} mm"
)

print(
    f"Oberseite monoton steigend: "
    f"{geometry['upper_monotonic']}"
)

print(
    f"Unterseite monoton steigend: "
    f"{geometry['lower_monotonic']}"
)


# ==========================================
# 6. PROFILKENNWERTE BERECHNEN
# ==========================================
properties = calculate_airfoil_properties(
    x_upper,
    y_upper,
    x_lower,
    y_lower
)


# ==========================================
# 7. ERGEBNISSE AUSGEBEN
# ==========================================
print("\nGeometrische Profilkennwerte")
print("-----------------------------")

print(
    f"Maximale Profildicke: "
    f"{properties['max_thickness'] * 100:.2f} % // "
    f"{properties['max_thickness'] * config.chord_length:.2f} mm"
)

print(
    f"Position maximale Dicke: "
    f"{properties['x_max_thickness'] * 100:.2f} % // "
    f"{properties['x_max_thickness'] * config.chord_length:.2f} mm"
)

print(
    f"Maximale Wölbung: "
    f"{properties['max_camber'] * 100:.2f} % // "
    f"{properties['max_camber'] * config.chord_length:.2f} mm"
)

print(
    f"Position maximale Wölbung: "
    f"{properties['x_max_camber'] * 100:.2f} % // "
    f"{properties['x_max_camber'] * config.chord_length:.2f} mm"
)


# ==========================================
# 8. PROFIL VISUALISIEREN
# ==========================================
plot_airfoil(
    x_upper_mm,
    y_upper_mm,
    x_lower_mm,
    y_lower_mm,
    x_mm,
    yc_mm,
    config.name
)
