from naca65 import calculate_airfoil_coordinates
from dca_variant_b_reworked import generate_dca_profile
from cda import generate_cda
import numpy as np

from airfoil_config import (
    NACA65Config,
    DCAConfig,
    CDAConfig
)

def generate_airfoil(x_over_c, config):

    # --------------------------------------------------
    # NACA 65
    # --------------------------------------------------

    if isinstance(config, NACA65Config):

        return calculate_airfoil_coordinates(
            x_over_c,
            config
        )

    # --------------------------------------------------
    # DCA
    # --------------------------------------------------

    elif isinstance(config, DCAConfig):

        # DCA-Profil erzeugen
        profile = generate_dca_profile(
            chord=config.chord_length,
            camber_angle_deg=config.camber_angle_deg,
            max_thickness=config.max_thickness,
            nose_radius=config.nose_radius,
            n_points_large=config.n_points_large,
            n_points_small=config.n_points_small
        )

        # Profilkoordinaten normieren
        x_upper = (
            profile["x_profile_upper"] / config.chord_length + 0.5
        )

        y_upper = (
            profile["y_profile_upper"] / config.chord_length
        )

        # Unterseite umdrehen:
        # Vorderkante -> Hinterkante
        x_lower = (
            profile["x_profile_lower"][::-1]
            / config.chord_length + 0.5
        )

        y_lower = (
            profile["y_profile_lower"][::-1]
            / config.chord_length
        )

        # Mittellinie berechnen
        theta = np.radians(config.camber_angle_deg)

        radius_c = (
            config.chord_length
            / (2 * np.sin(theta / 2))
        )

        x_physical = (
            x_over_c - 0.5
        ) * config.chord_length

        yc = (
            np.sqrt(radius_c**2 - x_physical**2)
            - radius_c * np.cos(theta / 2)
        ) / config.chord_length

        return (
            x_upper,
            y_upper,
            x_lower,
            y_lower,
            yc
        )

    # --------------------------------------------------
    # Nicht unterstützte Profilfamilie
    # --------------------------------------------------

    # --------------------------------------------------
    # CDA
    # --------------------------------------------------

    elif isinstance(config, CDAConfig):

        return generate_cda(
            x_over_c,
            config
        )

    else:

        raise TypeError(
            f"Die Profilfamilie {type(config).__name__} "
            "wird noch nicht unterstützt."
        )
