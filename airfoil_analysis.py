import numpy as np

from naca65 import (
    calculate_thickness,
    calculate_camberline
)


def calculate_airfoil_properties(
    x_upper,
    y_upper,
    x_lower,
    y_lower
):

    # Skelettlinie aus den Mittelpunkten berechnen
    x_camber = (x_upper + x_lower) / 2.0
    y_camber = (y_upper + y_lower) / 2.0

    # Lokale Profildicke berechnen
    thickness = np.sqrt(
        (x_upper - x_lower)**2
        + (y_upper - y_lower)**2
    )

    # Maximale Profildicke bestimmen
    max_thickness_index = np.argmax(thickness)

    max_thickness = thickness[max_thickness_index]
    x_max_thickness = x_camber[max_thickness_index]

    # Maximale Wölbung bestimmen
    max_camber_index = np.argmax(y_camber)

    max_camber = y_camber[max_camber_index]
    x_max_camber = x_camber[max_camber_index]

    return {
        "max_thickness": max_thickness,
        "x_max_thickness": x_max_thickness,
        "max_camber": max_camber,
        "x_max_camber": x_max_camber
    }


def check_airfoil_geometry(
    x_upper,
    y_upper,
    x_lower,
    y_lower
):


    # 1. Eingabedaten überprüfen
    arrays = [x_upper, y_upper, x_lower, y_lower]

    if any(len(array) == 0 for array in arrays):
        raise ValueError("Die Koordinatenarrays dürfen nicht leer sein.")

    if not all(len(array) == len(x_upper) for array in arrays):
        raise ValueError("Alle Koordinatenarrays müssen gleich lang sein.")

    # 2. Prüfung auf ungültige Zahlenwerte
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("Die Koordinaten enthalten ungültige Zahlenwerte.")


    # 3. Abstand an der Vorderkante
    leading_edge_distance = np.hypot(
        x_upper[0] - x_lower[0],
        y_upper[0] - y_lower[0]
    )

    # 4. Abstand an der Hinterkante
    trailing_edge_distance = np.hypot(
        x_upper[-1] - x_lower[-1],
        y_upper[-1] - y_lower[-1]
    )

    # 5. Monotonie der x-Koordinaten prüfen
    upper_monotonic = np.all(np.diff(x_upper) > 0)
    lower_monotonic = np.all(np.diff(x_lower) > 0)

    return {
        "leading_edge_distance": leading_edge_distance,
        "trailing_edge_distance": trailing_edge_distance,
        "upper_monotonic": upper_monotonic,
        "lower_monotonic": lower_monotonic
    }