

import numpy as np


def calculate_dca_parameters(chord, camber_angle_deg,
                             max_thickness, nose_radius):

    # Winkel in Radiant
    theta = np.radians(camber_angle_deg)


    # --------------------------------------------------
    # Eingabeparameter überprüfen
    # --------------------------------------------------

    if chord <= 0:
        raise ValueError("Die Sehnenlänge muss größer als 0 sein.")

    if not 0 < camber_angle_deg < 180:
        raise ValueError(
            "Der Umlenk- bzw. Wölbungswinkel muss zwischen 0 und 180 Grad liegen."
        )

    if max_thickness <= 0:
        raise ValueError("Die maximale Profildicke muss größer als 0 sein.")

    if nose_radius <= 0:
        raise ValueError("Der Nasenradius muss größer als 0 sein.")


    # --------------------------------------------------
    # Mittellinie
    # --------------------------------------------------

    radius_c = chord / (2 * np.sin(theta / 2))

    y_camber_max = radius_c * (1 - np.cos(theta / 2))

    # --------------------------------------------------
    # Oberseite
    # --------------------------------------------------

    tb_u = max_thickness
    r_u_nose = nose_radius

    d_u = (
        y_camber_max
        + tb_u / 2
        - r_u_nose * np.sin(theta / 2)
    )

    dx_u = chord / 2 - r_u_nose * np.cos(theta / 2)


    '''if np.isclose(d_u - r_u_nose, 0.0):
        raise ValueError(
            "Die Geometrie der Oberseite ist nicht zulässig: "
            "Der Nenner der Radiusberechnung ist null."
        )'''
    
    radius_u = (
        d_u**2
        - r_u_nose**2
        + dx_u**2
    ) / (2 * (d_u - r_u_nose))

    '''if not np.isfinite(radius_u) or radius_u <= 0:
        raise ValueError(
            "Die berechnete Oberseitenkrümmung ist ungültig."
        )'''



    # --------------------------------------------------
    # Geometrische Plausibilitätsprüfung
    # --------------------------------------------------

    theta_u = 2 * np.arcsin(
        dx_u / (radius_u - r_u_nose)
    )

    center_u = np.array([
        0.0,
        y_camber_max + tb_u / 2 - radius_u
    ])

    # --------------------------------------------------
    # Unterseite
    # --------------------------------------------------

    tb_l = -max_thickness
    r_l_nose = -nose_radius

    d_l = (
        y_camber_max
        + tb_l / 2
        - r_l_nose * np.sin(theta / 2)
    )

  

    '''if np.isclose(d_l - r_l_nose, 0.0):
        raise ValueError(
            "Die Geometrie der Unterseite ist nicht zulässig: "
            "Der Nenner der Radiusberechnung ist null."
        )'''

    dx_l = chord / 2 + r_l_nose * np.cos(theta / 2)

    radius_l = (
        d_l**2
        - r_l_nose**2
        + dx_l**2
    ) / (2 * (d_l - r_l_nose))

    

    '''if not np.isfinite(radius_l) or radius_l <= 0:
        raise ValueError(
            "Die berechnete Unterseitenkrümmung ist ungültig."
        )'''




    theta_l = 2 * np.arcsin(
        dx_l / (radius_l - r_l_nose)
    )

    center_l = np.array([
        0.0,
        y_camber_max + tb_l / 2 - radius_l
    ])

    # --------------------------------------------------
    # Nasenkreismittelpunkte Hinterkante (TE)
    # --------------------------------------------------

    nose_center_u_te = np.array([
        dx_u,
        nose_radius * np.sin(theta / 2)
    ])

    nose_center_l_te = np.array([
        dx_l,
        -nose_radius * np.sin(theta / 2)
    ])


    # --------------------------------------------------
    # Nasenkreismittelpunkte Vorderkante (LE)
    # --------------------------------------------------

    nose_center_u_le = np.array([
        -dx_u,
        nose_radius * np.sin(theta / 2)
    ])

    nose_center_l_le = np.array([
        -dx_l,
        -nose_radius * np.sin(theta / 2)
    ])


    # --------------------------------------------------
    # Tangentiale Übergangspunkte
    # --------------------------------------------------

    # Tangentiale Übergangspunkte Hinterkante (TE)

    direction_u = nose_center_u_te - center_u
    distance_u = np.linalg.norm(direction_u)

    point_u_te = (
        center_u
        + radius_u / distance_u * direction_u
    )

    direction_l = nose_center_l_te - center_l
    distance_l = np.linalg.norm(direction_l)

    point_l_te = (
        center_l
        + radius_l / distance_l * direction_l
    )

    # Tangentiale Übergangspunkte Vorderkante (LE)

    direction_u_le = nose_center_u_le - center_u
    distance_u_le = np.linalg.norm(direction_u_le)

    point_u_le = (
        center_u
        + radius_u / distance_u_le * direction_u_le
    )

    direction_l_le = nose_center_l_le - center_l
    distance_l_le = np.linalg.norm(direction_l_le)

    point_l_le = (
        center_l
        + radius_l / distance_l_le * direction_l_le
    )

    
    # --------------------------------------------------
    # Diagnose: Untere Nasenkreise und Übergangspunkte
    # --------------------------------------------------

    print("\nUntere Nasenkreismittelpunkte:")
    print("Vorderkante:", nose_center_l_le)
    print("Hinterkante:", nose_center_l_te)

    print("\nUntere Übergangspunkte:")
    print("Vorderkante:", point_l_le)
    print("Hinterkante:", point_l_te)

    # --------------------------------------------------
    # Diagnose: Abstände der Kreismittelpunkte
    # --------------------------------------------------

    print("\n========================================")
    print("DIAGNOSE: KREISMITTELPUNKTE")
    print("========================================")

    def diagnose_circle_pair(name, center_large, center_small,
                            radius_large, radius_small, point):

        distance = np.linalg.norm(center_small - center_large)

        radius_large_actual = np.linalg.norm(
            point - center_large
        )

        radius_small_actual = np.linalg.norm(
            point - center_small
        )

        print(f"\n{name}")

        print("Abstand der Mittelpunkte:", distance)
        print("Radius großer Kreis:", radius_large)
        print("Radius kleiner Kreis:", radius_small)

        print("Summe der Radien:",
            radius_large + radius_small)

        print("Differenz der Radien:",
            abs(radius_large - radius_small))

        print("Abstand großer Kreis zum Übergangspunkt:",
            radius_large_actual)

        print("Abstand kleiner Kreis zum Übergangspunkt:",
            radius_small_actual)


    diagnose_circle_pair(
        "Vorderkante oben",
        center_u,
        nose_center_u_le,
        radius_u,
        nose_radius,
        point_u_le
    )

    diagnose_circle_pair(
        "Vorderkante unten",
        center_l,
        nose_center_l_le,
        radius_l,
        nose_radius,
        point_l_le
    )

    diagnose_circle_pair(
        "Hinterkante oben",
        center_u,
        nose_center_u_te,
        radius_u,
        nose_radius,
        point_u_te
    )

    diagnose_circle_pair(
        "Hinterkante unten",
        center_l,
        nose_center_l_te,
        radius_l,
        nose_radius,
        point_l_te
    )


    return {
        "radius_c": radius_c,
        "y_camber_max": y_camber_max,

        "radius_u": radius_u,
        "radius_l": radius_l,

        "theta_u": theta_u,
        "theta_l": theta_l,

        "center_u": center_u,
        "center_l": center_l,

        "nose_center_u_te": nose_center_u_te,
        "nose_center_l_te": nose_center_l_te,

        "nose_center_u_le": nose_center_u_le,
        "nose_center_l_le": nose_center_l_le,

        "point_u_te": point_u_te,
        "point_l_te": point_l_te,

        "point_u_le": point_u_le,
        "point_l_le": point_l_le,

        "nose_radius": nose_radius,
        "chord": chord
    }

def calculate_large_arc(center, radius, total_angle, n_points=300):

    # Winkelbereich des Kreisbogens
    alpha = np.linspace(
        -total_angle / 2,
        total_angle / 2,
        n_points
    )

    # Kreis-Koordinaten berechnen
    x = center[0] + radius * np.sin(alpha)
    y = center[1] + radius * np.cos(alpha)

    return x, y


def calculate_small_arc(center, radius, start_point,
                        end_point, direction, n_points=100):

    # Winkel des Start- und Endpunktes bestimmen
    angle_start = np.arctan2(
        start_point[1] - center[1],
        start_point[0] - center[0]
    )

    angle_end = np.arctan2(
        end_point[1] - center[1],
        end_point[0] - center[0]
    )

    # Winkeländerung abhängig von der gewünschten Richtung
    if direction == "ccw":
        angle_difference = (
            (angle_end - angle_start) % (2 * np.pi)
        )

    elif direction == "cw":
        angle_difference = -(
            (angle_start - angle_end) % (2 * np.pi)
        )

    else:
        raise ValueError(
            "direction muss 'cw' oder 'ccw' sein."
        )

    # Winkelwerte erzeugen
    alpha = np.linspace(
        angle_start,
        angle_start + angle_difference,
        n_points
    )

    # Kreiskoordinaten berechnen
    x = center[0] + radius * np.cos(alpha)
    y = center[1] + radius * np.sin(alpha)

    return x, y

def diagnose_arc_angle(name, center, start_point, end_point):

    angle_start = np.arctan2(
        start_point[1] - center[1],
        start_point[0] - center[0]
    )

    angle_end = np.arctan2(
        end_point[1] - center[1],
        end_point[0] - center[0]
    )

    delta = angle_end - angle_start

    # Winkel auf den Bereich -180 bis +180 Grad abbilden
    delta_short = (delta + np.pi) % (2 * np.pi) - np.pi

    angle_short_deg = np.degrees(delta_short)
    angle_long_deg = (
        360.0 - abs(angle_short_deg)
    )

    print(f"\n{name}")
    print(f"  Startwinkel:       {np.degrees(angle_start):.6f}°")
    print(f"  Endwinkel:         {np.degrees(angle_end):.6f}°")
    print(f"  Kleiner Kreisbogen: {abs(angle_short_deg):.6f}°")
    print(f"  Großer Kreisbogen:  {angle_long_deg:.6f}°")


def calculate_circle_tangent(center, point, direction):

    # Radiusvektor
    radius_vector = point - center

    # Tangentenvektor gegen den Uhrzeigersinn
    tangent = np.array([
        -radius_vector[1],
        radius_vector[0]
    ])

    # Orientierung festlegen
    if direction == "ccw":
        pass

    elif direction == "cw":
        tangent = -tangent

    else:
        raise ValueError("direction muss 'cw' oder 'ccw' sein.")

    # Normieren
    tangent = tangent / np.linalg.norm(tangent)

    return tangent


def check_analytical_tangency(
    name,
    center_large,
    center_small,
    point,
    direction_large,
    direction_small
):

    # Tangenten beider Kreise berechnen
    tangent_large = calculate_circle_tangent(
        center_large,
        point,
        direction_large
    )

    tangent_small = calculate_circle_tangent(
        center_small,
        point,
        direction_small
    )

    # Winkel zwischen den Tangenten
    q = np.clip(
        np.dot(tangent_large, tangent_small),
        -1.0,
        1.0
    )

    angle = np.degrees(np.arccos(q))

    print(f"\n{name}")
    print(f"  Tangente großer Kreis: {tangent_large}")
    print(f"  Tangente kleiner Kreis: {tangent_small}")
    print(f"  Skalarprodukt: {q:.12f}")
    print(f"  Richtungsabweichung: {angle:.12e} Grad")


def generate_dca_profile(chord, camber_angle_deg,
                          max_thickness, nose_radius,
                          n_points_large=300,
                          n_points_small=100):

    # --------------------------------------------------
    # 1. Geometrische Parameter berechnen
    # --------------------------------------------------

    params = calculate_dca_parameters(
        chord=chord,
        camber_angle_deg=camber_angle_deg,
        max_thickness=max_thickness,
        nose_radius=nose_radius
    )

    # --------------------------------------------------
    # 2. Große Kreisbögen erzeugen
    # --------------------------------------------------

    x_upper, y_upper = calculate_large_arc(
        center=params["center_u"],
        radius=params["radius_u"],
        total_angle=params["theta_u"],
        n_points=n_points_large
    )

    x_lower, y_lower = calculate_large_arc(
        center=params["center_l"],
        radius=params["radius_l"],
        total_angle=params["theta_l"],
        n_points=n_points_large
    )

    # --------------------------------------------------
    # 3. Kleine Nasenbögen erzeugen
    # --------------------------------------------------

    # Gemeinsamer Hinterkantenpunkt
    point_te = np.array([chord / 2, 0.0])

    # Oberer Nasenbogen Hinterkante
    x_nose_u_te, y_nose_u_te = calculate_small_arc(
        center=params["nose_center_u_te"],
        radius=nose_radius,
        start_point=point_te,
        end_point=params["point_u_te"],
        direction="ccw",
        n_points=n_points_small
    )

    # Unterer Nasenbogen Hinterkante
    x_nose_l_te, y_nose_l_te = calculate_small_arc(
        center=params["nose_center_l_te"],
        radius=nose_radius,
        start_point=params["point_l_te"],
        end_point=point_te,
        direction="ccw",
        n_points=n_points_small
    )

    # Gemeinsamer Vorderkantenpunkt
    point_le = np.array([-chord / 2, 0.0])

    # Oberer Nasenbogen Vorderkante
    x_nose_u_le, y_nose_u_le = calculate_small_arc(
        center=params["nose_center_u_le"],
        radius=nose_radius,
        start_point=params["point_u_le"],
        end_point=point_le,
        direction="ccw",
        n_points=n_points_small
    )

    # Unterer Nasenbogen Vorderkante
    x_nose_l_le, y_nose_l_le = calculate_small_arc(
        center=params["nose_center_l_le"],
        radius=nose_radius,
        start_point=point_le,
        end_point=params["point_l_le"],
        direction="ccw",
        n_points=n_points_small
    )

    # --------------------------------------------------
    # Diagnose: Winkelbereiche der Nasenkreisbögen
    # --------------------------------------------------

    diagnose_arc_angle(
        "Vorderkante oben",
        params["nose_center_u_le"],
        params["point_u_le"],
        point_le
    )

    diagnose_arc_angle(
        "Vorderkante unten",
        params["nose_center_l_le"],
        point_le,
        params["point_l_le"]
    )

    diagnose_arc_angle(
        "Hinterkante oben",
        params["nose_center_u_te"],
        point_te,
        params["point_u_te"]
    )

    diagnose_arc_angle(
        "Hinterkante unten",
        params["nose_center_l_te"],
        params["point_l_te"],
        point_te
    )

    # --------------------------------------------------
    # Diagnose: Vorderkanten-Nasenbögen
    # --------------------------------------------------

    print("\n--- Vorderkante: obere Nasenrundung ---")

    for i in [0, 1, 2, 3, 4, 5, -6, -5, -4, -3, -2, -1]:
        print(
            f"Punkt {i}: "
            f"x = {x_nose_u_le[i]:.6f}, "
            f"y = {y_nose_u_le[i]:.6f}"
        )


    print("\n--- Vorderkante: untere Nasenrundung ---")

    for i in [0, 1, 2, 3, 4, 5, -6, -5, -4, -3, -2, -1]:
        print(
            f"Punkt {i}: "
            f"x = {x_nose_l_le[i]:.6f}, "
            f"y = {y_nose_l_le[i]:.6f}"
        )

    # --------------------------------------------------
    # Diagnose: Übergänge zwischen großen und kleinen Bögen
    # --------------------------------------------------

    def print_connection(name, point_a, point_b):

        error = np.linalg.norm(point_a - point_b)

        print(f"\n{name}")
        print(f"  Punkt A: {point_a}")
        print(f"  Punkt B: {point_b}")
        print(f"  Abstand: {error:.12e} mm")


    # Vorderkante Oberseite
    print_connection(
        "Vorderkante Oberseite",
        np.array([x_nose_u_le[0], y_nose_u_le[0]]),
        np.array([x_upper[0], y_upper[0]])
    )

    # Vorderkante Unterseite
    print_connection(
        "Vorderkante Unterseite",
        np.array([x_nose_l_le[-1], y_nose_l_le[-1]]),
        np.array([x_lower[0], y_lower[0]])
    )

    # Hinterkante Oberseite
    print_connection(
        "Hinterkante Oberseite",
        np.array([x_nose_u_te[-1], y_nose_u_te[-1]]),
        np.array([x_upper[-1], y_upper[-1]])
    )

    # Hinterkante Unterseite
    print_connection(
        "Hinterkante Unterseite",
        np.array([x_nose_l_te[0], y_nose_l_te[0]]),
        np.array([x_lower[-1], y_lower[-1]])
    )

    # --------------------------------------------------
    # Diagnose: Tangentialität der Kreisbögen
    # --------------------------------------------------

    def check_tangency(name, center_large, center_small, point):

        # Radialvektoren vom jeweiligen Kreismittelpunkt
        r_large = point - center_large
        r_small = point - center_small

        # Normiertes Skalarprodukt
        q = np.dot(r_large, r_small) / (
            np.linalg.norm(r_large) *
            np.linalg.norm(r_small)
        )

        # Winkelabweichung von paralleler/antiparalleler Richtung
        angle_error = np.degrees(np.arccos(np.clip(abs(q), -1.0, 1.0)))

        print(f"\n{name}")
        print(f"  Skalarprodukt: {q:.12f}")
        print(f"  Winkelabweichung: {angle_error:.12e} Grad")


    # Vorderkante Oberseite
    check_tangency(
        "Vorderkante Oberseite",
        params["center_u"],
        params["nose_center_u_le"],
        params["point_u_le"]
    )

    # Vorderkante Unterseite
    check_tangency(
        "Vorderkante Unterseite",
        params["center_l"],
        params["nose_center_l_le"],
        params["point_l_le"]
    )

    # Hinterkante Oberseite
    check_tangency(
        "Hinterkante Oberseite",
        params["center_u"],
        params["nose_center_u_te"],
        params["point_u_te"]
    )

    # Hinterkante Unterseite
    check_tangency(
        "Hinterkante Unterseite",
        params["center_l"],
        params["nose_center_l_te"],
        params["point_l_te"]
    )

    # --------------------------------------------------
    # Diagnose: Orientierte Tangentenstetigkeit
    # --------------------------------------------------

    def check_oriented_tangency(name, x_before, y_before,
                                x_after, y_after):

        # Tangentenvektor vor dem Übergang
        t_before = np.array([
            x_before[-1] - x_before[-2],
            y_before[-1] - y_before[-2]
        ])

        # Tangentenvektor nach dem Übergang
        t_after = np.array([
            x_after[1] - x_after[0],
            y_after[1] - y_after[0]
        ])

        # Normieren
        t_before = t_before / np.linalg.norm(t_before)
        t_after = t_after / np.linalg.norm(t_after)

        # Skalarprodukt
        q = np.dot(t_before, t_after)

        angle = np.degrees(
            np.arccos(np.clip(q, -1.0, 1.0))
        )

        print(f"\n{name}")
        print(f"  Tangente vorher: {t_before}")
        print(f"  Tangente nachher: {t_after}")
        print(f"  Skalarprodukt: {q:.12f}")
        print(f"  Richtungsabweichung: {angle:.12e} Grad")


    # Vorderkante Oberseite
    check_oriented_tangency(
        "Vorderkante Oberseite",
        x_nose_u_le[::-1],
        y_nose_u_le[::-1],
        x_upper,
        y_upper
    )

    # Vorderkante Unterseite
    check_oriented_tangency(
        "Vorderkante Unterseite",
        x_lower[::-1],
        y_lower[::-1],
        x_nose_l_le[::-1],
        y_nose_l_le[::-1]
    )

    # Hinterkante Oberseite
    check_oriented_tangency(
        "Hinterkante Oberseite",
        x_upper,
        y_upper,
        x_nose_u_te[::-1],
        y_nose_u_te[::-1]
    )

    # Hinterkante Unterseite
    check_oriented_tangency(
        "Hinterkante Unterseite",
        x_nose_l_te[::-1],
        y_nose_l_te[::-1],
        x_lower[::-1],
        y_lower[::-1]
    )

    # --------------------------------------------------
    # Diagnose: Analytische Tangentenstetigkeit
    # --------------------------------------------------

    # Vorderkante Oberseite
    check_analytical_tangency(
        "Vorderkante Oberseite",
        params["center_u"],
        params["nose_center_u_le"],
        params["point_u_le"],
        "ccw",
        "ccw"
    )

    # Vorderkante Unterseite
    check_analytical_tangency(
        "Vorderkante Unterseite",
        params["center_l"],
        params["nose_center_l_le"],
        params["point_l_le"],
        "ccw",
        "cw"
    )

    # Hinterkante Oberseite
    check_analytical_tangency(
        "Hinterkante Oberseite",
        params["center_u"],
        params["nose_center_u_te"],
        params["point_u_te"],
        "cw",
        "cw"
    )

    # Hinterkante Unterseite
    check_analytical_tangency(
        "Hinterkante Unterseite",
        params["center_l"],
        params["nose_center_l_te"],
        params["point_l_te"],
        "ccw",
        "cw"
    )



    # --------------------------------------------------
    # 4. Profilkontur zusammensetzen
    # --------------------------------------------------

    # Oberseite: Vorderkante -> Hinterkante
    x_profile_upper = np.concatenate([
        x_nose_u_le[::-1],
        x_upper[1:],
        x_nose_u_te[::-1][1:]
    ])

    y_profile_upper = np.concatenate([
        y_nose_u_le[::-1],
        y_upper[1:],
        y_nose_u_te[::-1][1:]
    ])

    # Unterseite: Hinterkante -> Vorderkante
    '''x_profile_lower = np.concatenate([
        x_nose_l_te[::-1],
        x_lower[::-1][1:],
        x_nose_l_le[::-1][1:]
    ])

    y_profile_lower = np.concatenate([
        y_nose_l_te[::-1],
        y_lower[::-1][1:],
        y_nose_l_le[::-1][1:]
    ])'''

    x_profile_lower = np.concatenate([
        x_nose_l_te[::-1],
        x_lower[::-1][1:],
        x_nose_l_le[::-1][1:]
    ])

    y_profile_lower = np.concatenate([
        y_nose_l_te[::-1],
        y_lower[::-1][1:],
        y_nose_l_le[::-1][1:]
    ])

    # --------------------------------------------------
    # 5. Geschlossene Profilkontur erzeugen
    # --------------------------------------------------

    x_profile_closed = np.concatenate([
        x_profile_upper,
        x_profile_lower[1:]
    ])

    y_profile_closed = np.concatenate([
        y_profile_upper,
        y_profile_lower[1:]
    ])

    # --------------------------------------------------
    # 6. Ergebnisse zurückgeben
    # --------------------------------------------------

    return {
        "params": params,

        "x_upper": x_upper,
        "y_upper": y_upper,

        "x_lower": x_lower,
        "y_lower": y_lower,


        "x_nose_u_le": x_nose_u_le,
        "y_nose_u_le": y_nose_u_le,

        "x_nose_l_le": x_nose_l_le,
        "y_nose_l_le": y_nose_l_le,

        "x_nose_u_te": x_nose_u_te,
        "y_nose_u_te": y_nose_u_te,

        "x_nose_l_te": x_nose_l_te,
        "y_nose_l_te": y_nose_l_te,


        "x_profile_upper": x_profile_upper,
        "y_profile_upper": y_profile_upper,

        "x_profile_lower": x_profile_lower,
        "y_profile_lower": y_profile_lower,

        "x_profile_closed": x_profile_closed,
        "y_profile_closed": y_profile_closed
    }


def diagnose_dca_profile(profile):

    params = profile["params"]

    # --------------------------------------------------
    # Hilfsfunktionen
    # --------------------------------------------------

    def get_point(x, y, index):
        return np.array([x[index], y[index]])

    def normalized_tangent(point_a, point_b):
        vector = point_b - point_a
        length = np.linalg.norm(vector)

        if length == 0:
            raise ValueError("Tangentenvektor hat die Länge null.")

        return vector / length

    def check_connection(name, point_a, point_b):

        error = np.linalg.norm(point_a - point_b)

        print(f"\n{name}")
        print(f"  Punkt A: {point_a}")
        print(f"  Punkt B: {point_b}")
        print(f"  Abstand: {error:.12e} mm")

    def check_tangent(name, before_a, before_b, after_a, after_b):

        tangent_before = normalized_tangent(before_a, before_b)
        tangent_after = normalized_tangent(after_a, after_b)

        dot = np.clip(
            np.dot(tangent_before, tangent_after),
            -1.0,
            1.0
        )

        angle = np.degrees(np.arccos(dot))

        print(f"\n{name}")
        print(f"  Tangente vorher:  {tangent_before}")
        print(f"  Tangente nachher: {tangent_after}")
        print(f"  Skalarprodukt:    {dot:.9f}")
        print(f"  Winkelabweichung: {angle:.6f} Grad")

    # --------------------------------------------------
    # 1. Übergangspunkte
    # --------------------------------------------------

    print("\n========================================")
    print("1. PRÜFUNG DER ÜBERGANGSPUNKTE")
    print("========================================")

    # Vorderkante Oberseite
    check_connection(
        "Vorderkante Oberseite",
        get_point(
            profile["x_nose_u_le"][0:1],
            profile["y_nose_u_le"][0:1],
            0
        ),
        get_point(
            profile["x_upper"],
            profile["y_upper"],
            0
        )
    )

    # Vorderkante Unterseite
    check_connection(
        "Vorderkante Unterseite",
        get_point(
            profile["x_nose_l_le"],
            profile["y_nose_l_le"],
            -1
        ),
        get_point(
            profile["x_lower"],
            profile["y_lower"],
            0
        )
    )

    # Hinterkante Oberseite
    check_connection(
        "Hinterkante Oberseite",
        get_point(
            profile["x_nose_u_te"],
            profile["y_nose_u_te"],
            -1
        ),
        get_point(
            profile["x_upper"],
            profile["y_upper"],
            -1
        )
    )

    # Hinterkante Unterseite
    check_connection(
        "Hinterkante Unterseite",
        get_point(
            profile["x_nose_l_te"],
            profile["y_nose_l_te"],
            0
        ),
        get_point(
            profile["x_lower"],
            profile["y_lower"],
            -1
        )
    )

    # --------------------------------------------------
    # 2. Tangentenstetigkeit in tatsächlicher
    #    Profil-Laufrichtung
    # --------------------------------------------------

    print("\n========================================")
    print("2. PRÜFUNG DER TANGENTENSTETIGKEIT")
    print("========================================")

    # Arrays der einzelnen Kreisbögen
    xu_le = profile["x_nose_u_le"][::-1]
    yu_le = profile["y_nose_u_le"][::-1]

    xl_le = profile["x_nose_l_le"][::-1]
    yl_le = profile["y_nose_l_le"][::-1]

    xu_te = profile["x_nose_u_te"][::-1]
    yu_te = profile["y_nose_u_te"][::-1]

    xl_te = profile["x_nose_l_te"][::-1]
    yl_te = profile["y_nose_l_te"][::-1]

    x_upper = profile["x_upper"]
    y_upper = profile["y_upper"]

    x_lower = profile["x_lower"][::-1]
    y_lower = profile["y_lower"][::-1]

    # Vorderkante Oberseite:
    # obere Nasenrundung -> großer oberer Kreisbogen
    check_tangent(
        "Vorderkante Oberseite",
        get_point(xu_le, yu_le, -2),
        get_point(xu_le, yu_le, -1),
        get_point(x_upper, y_upper, 0),
        get_point(x_upper, y_upper, 1)
    )

    # Vorderkante Unterseite:
    # großer unterer Kreisbogen -> untere Nasenrundung
    check_tangent(
        "Vorderkante Unterseite",
        get_point(x_lower, y_lower, -2),
        get_point(x_lower, y_lower, -1),
        get_point(xl_le, yl_le, 0),
        get_point(xl_le, yl_le, 1)
    )

    # Hinterkante Oberseite:
    # großer oberer Kreisbogen -> obere Nasenrundung
    check_tangent(
        "Hinterkante Oberseite",
        get_point(x_upper, y_upper, -2),
        get_point(x_upper, y_upper, -1),
        get_point(xu_te, yu_te, 0),
        get_point(xu_te, yu_te, 1)
    )

    # Hinterkante Unterseite:
    # untere Nasenrundung -> großer unterer Kreisbogen
    check_tangent(
        "Hinterkante Unterseite",
        get_point(xl_te, yl_te, -2),
        get_point(xl_te, yl_te, -1),
        get_point(x_lower, y_lower, 0),
        get_point(x_lower, y_lower, 1)
    )

    # --------------------------------------------------
    # 3. Abweichung der Kreispunkte von ihren Radien
    # --------------------------------------------------

    print("\n========================================")
    print("3. PRÜFUNG DER KREISRADIEN")
    print("========================================")

    checks = [
        (
            "Vorderkante oben",
            params["nose_center_u_le"],
            params["point_u_le"],
            params["nose_radius"]
        ),
        (
            "Vorderkante unten",
            params["nose_center_l_le"],
            params["point_l_le"],
            params["nose_radius"]
        ),
        (
            "Hinterkante oben",
            params["nose_center_u_te"],
            params["point_u_te"],
            params["nose_radius"]
        ),
        (
            "Hinterkante unten",
            params["nose_center_l_te"],
            params["point_l_te"],
            params["nose_radius"]
        )
    ]

    for name, center, point, expected_radius in checks:

        actual_radius = np.linalg.norm(point - center)

        print(f"\n{name}")
        print(f"  Sollradius:  {expected_radius:.9f} mm")
        print(f"  Ist-Radius:  {actual_radius:.9f} mm")
        print(
            f"  Abweichung:  "
            f"{abs(actual_radius - expected_radius):.12e} mm"
        )

    print("\n========================================")
    print("DIAGNOSE ABGESCHLOSSEN")
    print("========================================")


def plot_dca_nose_arcs(profile):

    params = profile["params"]
    chord = params["chord"]

    plt.figure(figsize=(10, 6))

    # Vier kleine Nasenbögen
    plt.plot(
        profile["x_nose_u_le"],
        profile["y_nose_u_le"],
        label="Vorderkante oben"
    )

    plt.plot(
        profile["x_nose_l_le"],
        profile["y_nose_l_le"],
        label="Vorderkante unten"
    )

    plt.plot(
        profile["x_nose_u_te"],
        profile["y_nose_u_te"],
        label="Hinterkante oben"
    )

    plt.plot(
        profile["x_nose_l_te"],
        profile["y_nose_l_te"],
        label="Hinterkante unten"
    )

    # Übergangspunkte markieren
    for key in [
        "point_u_le",
        "point_l_le",
        "point_u_te",
        "point_l_te"
    ]:

        point = params[key]

        plt.scatter(
            point[0],
            point[1],
            s=40
        )

    # Gemeinsame Vorder- und Hinterkantenpunkte
    plt.scatter(
        [-chord / 2, chord / 2],
        [0, 0],
        color="red",
        label="Gemeinsame Endpunkte"
    )

    plt.axis("equal")
    plt.grid()
    plt.legend()
    plt.xlabel("x [mm]")
    plt.ylabel("y [mm]")
    plt.title("Einzelne DCA-Nasenkreisbögen")

    plt.show()


# --------------------------------------------------
# Direkter Test und Darstellung
# --------------------------------------------------

if __name__ == "__main__":

    import matplotlib.pyplot as plt

    # Eingabeparameter
    profile = generate_dca_profile(
        chord=100.0,
        camber_angle_deg=40.0,
        max_thickness=6.0,
        nose_radius=0.5
    )

    diagnose_dca_profile(profile)
    plot_dca_nose_arcs(profile)

    # Geschlossene Profilkontur
    x_profile = profile["x_profile_closed"]
    y_profile = profile["y_profile_closed"]

    # Darstellung
    plt.figure(figsize=(12, 6))

    plt.plot(
        x_profile,
        y_profile,
        label="DCA-Profil"
    )

    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.xlabel("x [mm]")
    plt.ylabel("y [mm]")
    plt.title("DCA-Profil – geschlossene Profilkontur")

    plt.show()
