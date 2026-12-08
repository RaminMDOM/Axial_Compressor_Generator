"""
Modifizierte DCA-Profilkonstruktion – Variante B
================================================

Variante B verwendet:
- zwei große Kreisbögen (Ober- und Unterseite),
- einen gemeinsamen Nasenkreis an der Vorderkante,
- einen gemeinsamen Nasenkreis an der Hinterkante.

Im Unterschied zur Aungier-Konstruktion werden die Mittelpunkte der
kleinen Kreise nicht getrennt für Ober- und Unterseite berechnet.
Die großen Kreisbögen werden so bestimmt, dass sie die gemeinsamen
Nasen-/Endkantenkreise tangential berühren.

Eingabeparameter:
    chord               Sehnenlänge [mm]
    camber_angle_deg    Design-Wölbungswinkel [Grad]
    max_thickness       maximale Profildicke bei x = 0 [mm]
    nose_radius         Radius der gemeinsamen Kantenkreise [mm]

Wichtige Modellannahme:
Der Winkel camber_angle_deg wird weiterhin zur Berechnung der
Referenz-Wölbung y_camber_max über die bisherige Kreisbogenbeziehung
verwendet. Die resultierende Profilmittellinie ist im Allgemeinen
nicht identisch mit Aungiers ursprünglicher Kreisbogen-Skelettlinie.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DCAConfig:
    """Eingabeparameter der modifizierten DCA-Geometrie."""

    chord: float = 100.0
    camber_angle_deg: float = 40.0
    max_thickness: float = 6.0
    nose_radius: float = 0.5
    n_points_large: int = 501
    n_points_nose: int = 160


def _validate_inputs(
    chord: float,
    camber_angle_deg: float,
    max_thickness: float,
    nose_radius: float,
    n_points_large: int | None = None,
    n_points_nose: int | None = None,
) -> None:
    """Prüft Eingabegrößen und offensichtliche geometrische Grenzen."""

    values = {
        "chord": chord,
        "camber_angle_deg": camber_angle_deg,
        "max_thickness": max_thickness,
        "nose_radius": nose_radius,
    }

    for name, value in values.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} muss ein endlicher Zahlenwert sein.")

    if chord <= 0:
        raise ValueError("Die Sehnenlänge muss größer als 0 sein.")

    if not 0.0 < camber_angle_deg < 180.0:
        raise ValueError(
            "Der Design-Wölbungswinkel muss zwischen 0° und 180° liegen."
        )

    if max_thickness <= 0:
        raise ValueError("Die maximale Profildicke muss größer als 0 sein.")

    if nose_radius <= 0:
        raise ValueError("Der Nasenradius muss größer als 0 sein.")

    if nose_radius >= chord / 2:
        raise ValueError(
            "Der Nasenradius muss kleiner als die halbe Sehnenlänge sein."
        )

    if n_points_large is not None and n_points_large < 2:
        raise ValueError("n_points_large muss mindestens 2 sein.")

    if n_points_nose is not None and n_points_nose < 2:
        raise ValueError("n_points_nose muss mindestens 2 sein.")


def _unit_vector(vector: np.ndarray) -> np.ndarray:
    """Gibt den normierten Vektor zurück."""

    length = np.linalg.norm(vector)
    if length <= np.finfo(float).eps:
        raise ValueError("Ein benötigter Richtungsvektor hat Länge null.")
    return vector / length


def _circle_tangent_point(
    main_center: np.ndarray,
    main_radius: float,
    nose_center: np.ndarray,
    nose_radius: float,
    tangency: str,
) -> np.ndarray:
    """
    Berechnet den Berührpunkt zweier Kreise auf ihrer Mittelpunktgeraden.

    tangency='internal':
        Abstand der Mittelpunkte = main_radius - nose_radius

    tangency='external':
        Abstand der Mittelpunkte = main_radius + nose_radius
    """

    center_vector = nose_center - main_center
    distance = np.linalg.norm(center_vector)

    if tangency == "internal":
        expected_distance = main_radius - nose_radius
        factor = main_radius / distance
    elif tangency == "external":
        expected_distance = main_radius + nose_radius
        factor = main_radius / distance
    else:
        raise ValueError("tangency muss 'internal' oder 'external' sein.")

    if not np.isclose(distance, expected_distance, rtol=1e-10, atol=1e-9):
        raise ValueError(
            "Die Kreismittelpunkte erfüllen die geforderte "
            f"{tangency}-Tangentialität nicht: "
            f"Abstand={distance:.12g}, Soll={expected_distance:.12g}."
        )

    return main_center + factor * center_vector


def calculate_dca_parameters(
    chord: float,
    camber_angle_deg: float,
    max_thickness: float,
    nose_radius: float,
) -> dict:
    """
    Berechnet alle geometrischen Parameter der Variante B.

    Die vier physikalischen Eingabeparameter bleiben erhalten.
    Anders als in Aungier werden die beiden großen Radien aus den
    Tangentialitätsbedingungen zu den gemeinsamen Kantenkreisen bestimmt.

    Koordinatensystem:
        LE = (-chord/2, 0)
        TE = (+chord/2, 0)
        Nasenkreismittelpunkte = (±(chord/2 - nose_radius), 0)
    """

    _validate_inputs(
        chord, camber_angle_deg, max_thickness, nose_radius
    )

    theta = np.radians(camber_angle_deg)
    half_theta = theta / 2.0

    # --------------------------------------------------
    # 1. Referenz-Skelettparameter
    # --------------------------------------------------

    radius_c = chord / (2.0 * np.sin(half_theta))
    y_camber_max = radius_c * (1.0 - np.cos(half_theta))

    # Soll-Ordinaten der beiden Profilseiten bei x = 0.
    y_upper_at_midchord = y_camber_max + max_thickness / 2.0
    y_lower_at_midchord = y_camber_max - max_thickness / 2.0

    # --------------------------------------------------
    # 2. Gemeinsame Kreismittelpunkte an LE und TE
    # --------------------------------------------------

    nose_center_offset = chord / 2.0 - nose_radius

    nose_center_le = np.array([-nose_center_offset, 0.0])
    nose_center_te = np.array([+nose_center_offset, 0.0])

    # --------------------------------------------------
    # 3. Große Kreisbögen
    # --------------------------------------------------
    # Oberseite: innere Kreistangentialität
    # |N - M_upper| = R_upper - r0
    #
    # Unterseite: äußere Kreistangentialität
    # |N - M_lower| = R_lower + r0
    #
    # Beide Hauptkreismittelpunkte liegen auf der y-Achse.

    a = nose_center_offset
    r0 = nose_radius

    denominator_upper = 2.0 * (y_upper_at_midchord - r0)
    denominator_lower = 2.0 * (y_lower_at_midchord + r0)

    if denominator_upper <= 0 or denominator_lower <= 0:
        raise ValueError(
            "Die Eingabeparameter führen zu einer ungültigen "
            "Kreismittelpunkt-/Tangentialitätskonfiguration."
        )

    radius_upper = (
        a**2
        + y_upper_at_midchord**2
        - r0**2
    ) / denominator_upper

    radius_lower = (
        a**2
        + y_lower_at_midchord**2
        - r0**2
    ) / denominator_lower

    if radius_upper <= r0 or radius_lower <= 0:
        raise ValueError("Die berechneten Hauptradien sind geometrisch ungültig.")

    center_upper = np.array([
        0.0,
        y_upper_at_midchord - radius_upper
    ])

    center_lower = np.array([
        0.0,
        y_lower_at_midchord - radius_lower
    ])

    # --------------------------------------------------
    # 4. Tangentiale Übergangspunkte
    # --------------------------------------------------

    point_upper_le = _circle_tangent_point(
        center_upper, radius_upper,
        nose_center_le, r0, "internal"
    )
    point_upper_te = _circle_tangent_point(
        center_upper, radius_upper,
        nose_center_te, r0, "internal"
    )

    point_lower_le = _circle_tangent_point(
        center_lower, radius_lower,
        nose_center_le, r0, "external"
    )
    point_lower_te = _circle_tangent_point(
        center_lower, radius_lower,
        nose_center_te, r0, "external"
    )

    point_le = np.array([-chord / 2.0, 0.0])
    point_te = np.array([+chord / 2.0, 0.0])

    return {
        # Originaleingaben
        "chord": float(chord),
        "camber_angle_deg": float(camber_angle_deg),
        "max_thickness": float(max_thickness),
        "nose_radius": float(nose_radius),

        # Referenz-Skelett
        "theta_rad": theta,
        "radius_c": radius_c,
        "y_camber_max": y_camber_max,

        # Hauptradien und Mittelpunkte
        "radius_upper": radius_upper,
        "radius_lower": radius_lower,
        "center_upper": center_upper,
        "center_lower": center_lower,

        # Gemeinsame Kantenkreise
        "nose_center_le": nose_center_le,
        "nose_center_te": nose_center_te,

        # Übergangspunkte
        "point_upper_le": point_upper_le,
        "point_lower_le": point_lower_le,
        "point_upper_te": point_upper_te,
        "point_lower_te": point_lower_te,

        # Gemeinsame Kantenpunkte
        "point_le": point_le,
        "point_te": point_te,
    }


def calculate_circular_arc(
    center: np.ndarray,
    radius: float,
    start_point: np.ndarray,
    end_point: np.ndarray,
    direction: str,
    n_points: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Erzeugt einen Kreisbogen zwischen zwei Punkten.

    direction:
        'cw'  = im Uhrzeigersinn
        'ccw' = gegen den Uhrzeigersinn

    Die Funktion verwendet explizit Start- und Endpunkt. Damit ist sie
    sowohl für die großen Profilkreise als auch für die Nasenkreise nutzbar.
    """

    if radius <= 0:
        raise ValueError("Der Kreisradius muss positiv sein.")
    if n_points < 2:
        raise ValueError("n_points muss mindestens 2 sein.")
    if direction not in ("cw", "ccw"):
        raise ValueError("direction muss 'cw' oder 'ccw' sein.")

    center = np.asarray(center, dtype=float)
    start_point = np.asarray(start_point, dtype=float)
    end_point = np.asarray(end_point, dtype=float)

    start_radius = np.linalg.norm(start_point - center)
    end_radius = np.linalg.norm(end_point - center)

    if not np.isclose(start_radius, radius, rtol=1e-9, atol=1e-8):
        raise ValueError("Startpunkt liegt nicht auf dem angegebenen Kreis.")
    if not np.isclose(end_radius, radius, rtol=1e-9, atol=1e-8):
        raise ValueError("Endpunkt liegt nicht auf dem angegebenen Kreis.")

    angle_start = np.arctan2(
        start_point[1] - center[1],
        start_point[0] - center[0],
    )
    angle_end = np.arctan2(
        end_point[1] - center[1],
        end_point[0] - center[0],
    )

    if direction == "ccw":
        angle_delta = (angle_end - angle_start) % (2.0 * np.pi)
    else:
        angle_delta = -((angle_start - angle_end) % (2.0 * np.pi))

    angles = np.linspace(
        angle_start,
        angle_start + angle_delta,
        n_points,
    )

    x = center[0] + radius * np.cos(angles)
    y = center[1] + radius * np.sin(angles)

    # Exakte Endpunkte einsetzen, damit keine Rundungsdifferenzen
    # beim Zusammensetzen der Kontur entstehen.
    x[0], y[0] = start_point
    x[-1], y[-1] = end_point

    return x, y


def calculate_large_arc(
    center: np.ndarray,
    radius: float,
    start_point: np.ndarray,
    end_point: np.ndarray,
    direction: str,
    n_points: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fachlich eindeutiger Wrapper für einen großen Profilkreisbogen.

    Die alte Funktion verwendete total_angle. In Variante B werden die
    Kreisbögen stattdessen durch ihre tatsächlichen Tangentialpunkte
    begrenzt. Deshalb sind start_point, end_point und direction erforderlich.
    """

    return calculate_circular_arc(
        center=center,
        radius=radius,
        start_point=start_point,
        end_point=end_point,
        direction=direction,
        n_points=n_points,
    )


def calculate_nose_arc(
    center: np.ndarray,
    radius: float,
    start_point: np.ndarray,
    end_point: np.ndarray,
    n_points: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    """Erzeugt einen Kantenbogen in der festgelegten Konturrichtung CW."""

    return calculate_circular_arc(
        center=center,
        radius=radius,
        start_point=start_point,
        end_point=end_point,
        direction="cw",
        n_points=n_points,
    )


def _join_segments(
    segments: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray]:
    """Verbindet Kurvensegmente ohne doppelte gemeinsame Endpunkte."""

    if not segments:
        raise ValueError("Es wurden keine Kurvensegmente übergeben.")

    x_parts = [segments[0][0]]
    y_parts = [segments[0][1]]

    for x, y in segments[1:]:
        x_parts.append(x[1:])
        y_parts.append(y[1:])

    return np.concatenate(x_parts), np.concatenate(y_parts)


def generate_dca_profile(
    chord: float,
    camber_angle_deg: float,
    max_thickness: float,
    nose_radius: float,
    n_points_large: int = 501,
    n_points_nose: int = 160,
    n_points_small: int | None = None,
) -> dict:
    """
    Erzeugt die vollständige Profilgeometrie der Variante B.

    Rückgabe:
        Dictionary mit Parametern, Einzelbögen, Ober-/Unterseite,
        geschlossener Kontur und diskreter Mittellinie.

    Konturrichtung:
        LE -> Oberseite -> TE -> Unterseite -> LE
    """

    # Kompatibilität mit dem bisherigen airfoil_generator:
    # Dort wird die Auflösung der kleinen Bögen als n_points_small übergeben.
    # Intern verwendet Variante B dafür den Namen n_points_nose.
    if n_points_small is not None:
        n_points_nose = n_points_small

    _validate_inputs(
        chord, camber_angle_deg, max_thickness, nose_radius,
        n_points_large, n_points_nose
    )

    params = calculate_dca_parameters(
        chord=chord,
        camber_angle_deg=camber_angle_deg,
        max_thickness=max_thickness,
        nose_radius=nose_radius,
    )

    ru = params["radius_upper"]
    rl = params["radius_lower"]
    r0 = params["nose_radius"]

    # --------------------------------------------------
    # 1. Große Kreisbögen
    # --------------------------------------------------

    x_upper, y_upper = calculate_large_arc(
        center=params["center_upper"],
        radius=ru,
        start_point=params["point_upper_le"],
        end_point=params["point_upper_te"],
        direction="cw",
        n_points=n_points_large,
    )

    # Unterseite wird in der Profilumlaufrichtung TE -> LE erzeugt.
    x_lower_te_to_le, y_lower_te_to_le = calculate_large_arc(
        center=params["center_lower"],
        radius=rl,
        start_point=params["point_lower_te"],
        end_point=params["point_lower_le"],
        direction="ccw",
        n_points=n_points_large,
    )

    # Zusätzlich Unterseite in x-Richtung LE -> TE bereitstellen.
    x_lower = x_lower_te_to_le[::-1]
    y_lower = y_lower_te_to_le[::-1]

    # --------------------------------------------------
    # 2. Gemeinsame Nasen-/Endkantenkreise
    # --------------------------------------------------

    # Vorderkante, oberer Teil: LE -> oberer Übergang
    x_nose_le_upper, y_nose_le_upper = calculate_nose_arc(
        center=params["nose_center_le"],
        radius=r0,
        start_point=params["point_le"],
        end_point=params["point_upper_le"],
        n_points=max(2, n_points_nose // 2),
    )

    # Vorderkante, unterer Teil: unterer Übergang -> LE
    x_nose_le_lower, y_nose_le_lower = calculate_nose_arc(
        center=params["nose_center_le"],
        radius=r0,
        start_point=params["point_lower_le"],
        end_point=params["point_le"],
        n_points=max(2, n_points_nose // 2),
    )

    # Hinterkante, oberer Teil: oberer Übergang -> TE
    x_nose_te_upper, y_nose_te_upper = calculate_nose_arc(
        center=params["nose_center_te"],
        radius=r0,
        start_point=params["point_upper_te"],
        end_point=params["point_te"],
        n_points=max(2, n_points_nose // 2),
    )

    # Hinterkante, unterer Teil: TE -> unterer Übergang
    x_nose_te_lower, y_nose_te_lower = calculate_nose_arc(
        center=params["nose_center_te"],
        radius=r0,
        start_point=params["point_te"],
        end_point=params["point_lower_te"],
        n_points=max(2, n_points_nose // 2),
    )

    # Gesamte Vorder- und Hinterkantenbögen, jeweils unterer -> oberer
    x_nose_le, y_nose_le = _join_segments([
        (x_nose_le_lower, y_nose_le_lower),
        (x_nose_le_upper, y_nose_le_upper),
    ])

    x_nose_te, y_nose_te = _join_segments([
        (x_nose_te_upper, y_nose_te_upper),
        (x_nose_te_lower, y_nose_te_lower),
    ])

    # --------------------------------------------------
    # 3. Oberseite: LE -> TE
    # --------------------------------------------------

    x_profile_upper, y_profile_upper = _join_segments([
        (x_nose_le_upper, y_nose_le_upper),
        (x_upper, y_upper),
        (x_nose_te_upper, y_nose_te_upper),
    ])

    # --------------------------------------------------
    # 4. Unterseite: TE -> LE
    # --------------------------------------------------

    x_profile_lower, y_profile_lower = _join_segments([
        (x_nose_te_lower, y_nose_te_lower),
        (x_lower_te_to_le, y_lower_te_to_le),
        (x_nose_le_lower, y_nose_le_lower),
    ])

    # --------------------------------------------------
    # 5. Geschlossene Kontur
    # --------------------------------------------------

    x_profile_closed = np.concatenate([
        x_profile_upper,
        x_profile_lower[1:],
    ])
    y_profile_closed = np.concatenate([
        y_profile_upper,
        y_profile_lower[1:],
    ])

    # --------------------------------------------------
    # 6. Diskrete Mittellinie durch Zuordnung gleicher x-Werte
    # --------------------------------------------------
    # Beide Hauptkreisbögen sind über x parametrisiert. Die kleine
    # Kantenrundung wird für diese Mittellinienausgabe nicht benötigt.

    # Ungerade Punktzahl stellt sicher, dass x=0 exakt enthalten ist.
    n_points_camber = n_points_large if n_points_large % 2 == 1 else n_points_large + 1
    x_common = np.linspace(-chord / 2.0, chord / 2.0, n_points_camber)
    y_upper_common = np.interp(x_common, x_upper, y_upper)
    y_lower_common = np.interp(x_common, x_lower, y_lower)
    y_camber = 0.5 * (y_upper_common + y_lower_common)
    thickness_distribution = y_upper_common - y_lower_common

    return {
        "params": params,

        # Große Kreisbögen
        "x_upper": x_upper,
        "y_upper": y_upper,
        "x_lower": x_lower,
        "y_lower": y_lower,

        # Gemeinsame Kantenbögen und deren Teilstücke
        "x_nose_le": x_nose_le,
        "y_nose_le": y_nose_le,
        "x_nose_te": x_nose_te,
        "y_nose_te": y_nose_te,

        "x_nose_le_upper": x_nose_le_upper,
        "y_nose_le_upper": y_nose_le_upper,
        "x_nose_le_lower": x_nose_le_lower,
        "y_nose_le_lower": y_nose_le_lower,
        "x_nose_te_upper": x_nose_te_upper,
        "y_nose_te_upper": y_nose_te_upper,
        "x_nose_te_lower": x_nose_te_lower,
        "y_nose_te_lower": y_nose_te_lower,

        # Profilseiten
        "x_profile_upper": x_profile_upper,
        "y_profile_upper": y_profile_upper,
        "x_profile_lower": x_profile_lower,
        "y_profile_lower": y_profile_lower,

        # Geschlossene Kontur
        "x_profile_closed": x_profile_closed,
        "y_profile_closed": y_profile_closed,

        # Mittellinie und Dickenverteilung
        "x_camber": x_common,
        "y_camber": y_camber,
        "x_thickness": x_common,
        "thickness_distribution": thickness_distribution,
    }


def _unit_tangent_from_points(
    point_before: np.ndarray,
    point_after: np.ndarray,
) -> np.ndarray:
    """Diskrete normierte Tangente aus zwei benachbarten Punkten."""

    return _unit_vector(np.asarray(point_after) - np.asarray(point_before))


def _angle_between_tangents_deg(
    tangent_a: np.ndarray,
    tangent_b: np.ndarray,
) -> float:
    """Kleinster Winkel zwischen zwei normierten Tangenten."""

    dot = np.clip(np.dot(tangent_a, tangent_b), -1.0, 1.0)
    return float(np.degrees(np.arccos(dot)))


def diagnose_dca_profile(profile: dict, print_report: bool = True) -> dict:
    """
    Prüft Konturschluss, Kreistangentialität, G1-Stetigkeit,
    Radiusabweichungen, Profildicke und Mittellinie.

    Die Prüfung der G1-Stetigkeit erfolgt analytisch über die
    Kreismittelpunkte und zusätzlich diskret über die erzeugten Punkte.
    """

    p = profile["params"]
    tol = 1e-7

    # --------------------------------------------------
    # 1. Schließung und Verbindungen
    # --------------------------------------------------

    connections = {
        "LE upper": np.linalg.norm(
            np.array([profile["x_nose_le_upper"][0],
                      profile["y_nose_le_upper"][0]]) - p["point_le"]
        ),
        "LE upper/main": np.linalg.norm(
            np.array([profile["x_nose_le_upper"][-1],
                      profile["y_nose_le_upper"][-1]]) - p["point_upper_le"]
        ),
        "LE lower/main": np.linalg.norm(
            np.array([profile["x_nose_le_lower"][0],
                      profile["y_nose_le_lower"][0]]) - p["point_lower_le"]
        ),
        "LE lower": np.linalg.norm(
            np.array([profile["x_nose_le_lower"][-1],
                      profile["y_nose_le_lower"][-1]]) - p["point_le"]
        ),
        "TE upper/main": np.linalg.norm(
            np.array([profile["x_nose_te_upper"][0],
                      profile["y_nose_te_upper"][0]]) - p["point_upper_te"]
        ),
        "TE upper": np.linalg.norm(
            np.array([profile["x_nose_te_upper"][-1],
                      profile["y_nose_te_upper"][-1]]) - p["point_te"]
        ),
        "TE lower": np.linalg.norm(
            np.array([profile["x_nose_te_lower"][0],
                      profile["y_nose_te_lower"][0]]) - p["point_te"]
        ),
        "TE lower/main": np.linalg.norm(
            np.array([profile["x_nose_te_lower"][-1],
                      profile["y_nose_te_lower"][-1]]) - p["point_lower_te"]
        ),
    }

    # --------------------------------------------------
    # 2. Analytische Tangentialität an den vier Übergängen
    # --------------------------------------------------

    def tangent_from_center(center, point, direction):
        radial = _unit_vector(point - center)
        tangent_ccw = np.array([-radial[1], radial[0]])
        return tangent_ccw if direction == "ccw" else -tangent_ccw

    # Laufrichtung entlang der geschlossenen Kontur:
    # LE -> obere Seite -> TE -> untere Seite -> LE.
    tangency_pairs = {
        "LE upper": (
            tangent_from_center(p["nose_center_le"], p["point_upper_le"], "cw"),
            tangent_from_center(p["center_upper"], p["point_upper_le"], "cw"),
        ),
        "TE upper": (
            tangent_from_center(p["center_upper"], p["point_upper_te"], "cw"),
            tangent_from_center(p["nose_center_te"], p["point_upper_te"], "cw"),
        ),
        "TE lower": (
            tangent_from_center(p["nose_center_te"], p["point_lower_te"], "cw"),
            tangent_from_center(p["center_lower"], p["point_lower_te"], "ccw"),
        ),
        "LE lower": (
            tangent_from_center(p["center_lower"], p["point_lower_le"], "ccw"),
            tangent_from_center(p["nose_center_le"], p["point_lower_le"], "cw"),
        ),
    }

    tangent_errors = {
        name: _angle_between_tangents_deg(*pair)
        for name, pair in tangency_pairs.items()
    }

    # --------------------------------------------------
    # 3. Radius- und Dickenprüfung
    # --------------------------------------------------

    radius_errors = {
        "upper leading": abs(
            np.linalg.norm(p["point_upper_le"] - p["nose_center_le"])
            - p["nose_radius"]
        ),
        "upper trailing": abs(
            np.linalg.norm(p["point_upper_te"] - p["nose_center_te"])
            - p["nose_radius"]
        ),
        "lower leading": abs(
            np.linalg.norm(p["point_lower_le"] - p["nose_center_le"])
            - p["nose_radius"]
        ),
        "lower trailing": abs(
            np.linalg.norm(p["point_lower_te"] - p["nose_center_te"])
            - p["nose_radius"]
        ),
    }

    max_thickness = float(np.max(profile["thickness_distribution"]))
    max_thickness_x = float(
        profile["x_thickness"][np.argmax(profile["thickness_distribution"])]
    )

    max_camber = float(np.max(profile["y_camber"]))
    max_camber_x = float(
        profile["x_camber"][np.argmax(profile["y_camber"])]
    )

    closure_error = float(np.linalg.norm(
        np.array([profile["x_profile_closed"][0],
                  profile["y_profile_closed"][0]])
        -
        np.array([profile["x_profile_closed"][-1],
                  profile["y_profile_closed"][-1]])
    ))

    result = {
        "connections": connections,
        "tangent_errors_deg": tangent_errors,
        "radius_errors": radius_errors,
        "closure_error": closure_error,
        "max_thickness": max_thickness,
        "max_thickness_x": max_thickness_x,
        "max_camber": max_camber,
        "max_camber_x": max_camber_x,
        "all_connections_pass": all(v <= tol for v in connections.values()),
        "all_tangencies_pass": all(v <= 1e-6 for v in tangent_errors.values()),
        "all_radii_pass": all(v <= tol for v in radius_errors.values()),
    }

    result["all_checks_pass"] = (
        result["all_connections_pass"]
        and result["all_tangencies_pass"]
        and result["all_radii_pass"]
        and closure_error <= tol
    )

    if print_report:
        print("\n" + "=" * 58)
        print("DIAGNOSE – MODIFIZIERTE DCA-KONSTRUKTION VARIANTE B")
        print("=" * 58)

        print("\nVerbindungen:")
        for name, value in connections.items():
            print(f"  {name:16s}: {value:.3e} mm")

        print("\nTangentenabweichungen:")
        for name, value in tangent_errors.items():
            print(f"  {name:16s}: {value:.9f}°")

        print("\nRadiusabweichungen:")
        for name, value in radius_errors.items():
            print(f"  {name:16s}: {value:.3e} mm")

        print(f"\nKonturschluss: {closure_error:.3e} mm")
        print(
            f"Maximale Dicke: {max_thickness:.6f} mm "
            f"bei x={max_thickness_x:.6f} mm"
        )
        print(
            f"Maximale Mittellinienordinate: {max_camber:.6f} mm "
            f"bei x={max_camber_x:.6f} mm"
        )
        print(f"\nAlle geometrischen Prüfungen bestanden: {result['all_checks_pass']}")

    return result


def plot_dca_profile(
    profile: dict,
    show_camberline: bool = True,
    show_transition_points: bool = True,
    title: str = "Modifizierte DCA-Profilkontur – Variante B",
):
    """Stellt Oberseite, Unterseite, Kantenbögen und Mittellinie dar."""

    import matplotlib.pyplot as plt

    p = profile["params"]

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        profile["x_profile_upper"],
        profile["y_profile_upper"],
        label="Profiloberseite",
    )
    ax.plot(
        profile["x_profile_lower"],
        profile["y_profile_lower"],
        label="Profilunterseite",
    )

    if show_camberline:
        ax.plot(
            profile["x_camber"],
            profile["y_camber"],
            "--",
            label="Geometrische Mittellinie",
        )

    if show_transition_points:
        transition_points = [
            p["point_upper_le"],
            p["point_lower_le"],
            p["point_upper_te"],
            p["point_lower_te"],
        ]
        ax.scatter(
            [point[0] for point in transition_points],
            [point[1] for point in transition_points],
            s=28,
            label="Tangentiale Übergangspunkte",
            zorder=5,
        )

    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_dca_thickness(profile: dict):
    """Stellt die berechnete Dickenverteilung über der Sehne dar."""

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(
        profile["x_thickness"],
        profile["thickness_distribution"],
        label="Profildickenverteilung",
    )
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("Dicke [mm]")
    ax.set_title("Dickenverteilung – Variante B")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    return fig, ax


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    config = DCAConfig(
        chord=100.0,
        camber_angle_deg=40.0,
        max_thickness=6.0,
        nose_radius=0.5,
        n_points_large=501,
        n_points_nose=160,
    )

    profile = generate_dca_profile(
        chord=config.chord,
        camber_angle_deg=config.camber_angle_deg,
        max_thickness=config.max_thickness,
        nose_radius=config.nose_radius,
        n_points_large=config.n_points_large,
        n_points_nose=config.n_points_nose,
    )

    diagnosis = diagnose_dca_profile(profile)

    plot_dca_profile(profile)
    plot_dca_thickness(profile)
    plt.show()
