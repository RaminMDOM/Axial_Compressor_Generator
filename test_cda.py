
import numpy as np


def calculate_empirical_parameters(L_fcs):

    # Gültigkeitsbereich überprüfen
    if not 0.0 < L_fcs < 1.0:
        raise ValueError(
            f"L_fcs = {L_fcs:.6f} liegt außerhalb "
            "des zulässigen Bereichs (0, 1)."
        )

    # Empirische Gleichungen nach
    # Lubenstein et al. (1984), US4431376A

    if L_fcs <= 0.77:

        camber_fraction = 0.87 - 0.77 * L_fcs

        front_chord_ratio = 0.61 - 0.26 * L_fcs

        max_thickness_position = 0.367 - 0.087 * L_fcs

        TERG = 0.129 + 0.384 * L_fcs

    else:

        camber_fraction = 0.27

        front_chord_ratio = 0.40

        max_thickness_position = 0.30

        TERG = 0.425

    return {
        "camber_fraction": camber_fraction,
        "front_chord_ratio": front_chord_ratio,
        "max_thickness_position": max_thickness_position,
        "TERG": TERG
    }



def calculate_cda_parameters(
    config,
    tolerance=1e-8,
    max_iterations=100
):

    # ==========================================
    # 1. EINGANGSPARAMETER
    # ==========================================

    if not np.all(np.isfinite([
        config.chord_length,
        config.pitch,
        config.thickness_ratio,
        config.inlet_metal_angle,
        config.camber_angle
    ])):
        raise ValueError("Ungültige Eingangsparameter.")

    if config.chord_length <= 0:
        raise ValueError("Die Sehnenlänge muss positiv sein.")

    if config.pitch <= 0:
        raise ValueError("Die Schaufelteilung muss positiv sein.")

    if not 0 < config.thickness_ratio < 1:
        raise ValueError("Ungültiges Dickenverhältnis.")

    if not 0 < config.camber_angle < 180:
        raise ValueError("Ungültiger Wölbungswinkel.")

    # Normierte Sehnenlänge
    c = 1.0

    # Normierte Schaufelteilung
    pitch = config.pitch / config.chord_length

    # Winkel in Bogenmaß
    beta_1 = np.radians(config.inlet_metal_angle)
    theta_t = np.radians(config.camber_angle)

    # ==========================================
    # 2. INITIALISIERUNG
    # ==========================================

    alpha_ch = beta_1 + theta_t / 2.0

    # ==========================================
    # 3. ITERATIVE BERECHNUNG
    # ==========================================

    for iteration in range(1, max_iterations + 1):

        # First Covered Section
        L_fcs = pitch * np.cos(alpha_ch)

        empirical = calculate_empirical_parameters(L_fcs)

        # Teilwölbungswinkel
        theta_f = empirical["camber_fraction"] * theta_t

        theta_r = theta_t - theta_f

        # Vordere Teilsehne
        b_f = empirical["front_chord_ratio"] * c

        # Hintere Teilsehne
        b_r = (
            np.sqrt(
                c**2
                - b_f**2 * np.sin(theta_t / 2.0)**2
            )
            - b_f * np.cos(theta_t / 2.0)
        )

        # Kreisbogenradien
        R_FA = b_f / (2.0 * np.sin(theta_f / 2.0))

        R_RA = b_r / (2.0 * np.sin(theta_r / 2.0))

        # Tangentenwinkel im axialen Koordinatensystem
        phi_1 = np.pi / 2.0 - beta_1

        phi_TP = phi_1 - theta_f

        phi_2 = phi_TP - theta_r

        # Richtungswinkel der Teilsehnen
        psi_f = phi_1 - theta_f / 2.0

        psi_r = phi_TP - theta_r / 2.0

        # Vorderkante
        A = np.array([0.0, 0.0])

        # Übergangspunkt
        TP = np.array([
            b_f * np.cos(psi_f),
            b_f * np.sin(psi_f)
        ])

        # Hinterkante
        C = TP + np.array([
            b_r * np.cos(psi_r),
            b_r * np.sin(psi_r)
        ])

        # Tatsächlicher Sehnenwinkel
        alpha_actual = (
            np.pi / 2.0
            - np.arctan2(C[1], C[0])
        )

        # Konvergenzprüfung
        error = alpha_actual - alpha_ch

        if abs(error) < tolerance:
            break

        alpha_ch = alpha_actual

    else:

        raise RuntimeError(
            "Die iterative Bestimmung des "
            "CDA-Sehnenwinkels ist nicht konvergiert."
        )

    # ==========================================
    # 4. GEOMETRISCHE PARAMETER ZURÜCKGEBEN
    # ==========================================

    return {
        "c": c,
        "L_fcs": L_fcs,
        "alpha_ch": alpha_actual,
        "iterations": iteration,
        "convergence_error": error,

        "beta_1": beta_1,
        "theta_t": theta_t,
        "theta_f": theta_f,
        "theta_r": theta_r,

        "b_f": b_f,
        "b_r": b_r,

        "R_FA": R_FA,
        "R_RA": R_RA,

        "phi_1": phi_1,
        "phi_TP": phi_TP,
        "phi_2": phi_2,

        "A": A,
        "TP": TP,
        "C": C,

        "camber_fraction": empirical["camber_fraction"],
        "front_chord_ratio": empirical["front_chord_ratio"],
        "x_tmax": empirical["max_thickness_position"],
        "TERG": empirical["TERG"],

        "thickness_ratio": config.thickness_ratio
    }



def calculate_camberline(x_over_c, params):

    x = np.asarray(x_over_c, dtype=float)

    if np.any(~np.isfinite(x)):
        raise ValueError("Ungültige x-Koordinaten.")

    if np.any((x < 0.0) | (x > 1.0)):
        raise ValueError("x/c muss zwischen 0 und 1 liegen.")

    # ==========================================
    # 1. GEOMETRISCHE PARAMETER
    # ==========================================

    R_FA = params["R_FA"]
    R_RA = params["R_RA"]

    phi_1 = params["phi_1"]
    phi_TP = params["phi_TP"]

    A = params["A"]
    TP = params["TP"]
    C = params["C"]

    # ==========================================
    # 2. KREISMITTELPUNKTE
    # ==========================================

    # Vorderer Kreisbogen
    M_FA = A + R_FA * np.array([
        np.sin(phi_1),
        -np.cos(phi_1)
    ])

    # Hinterer Kreisbogen
    M_RA = TP + R_RA * np.array([
        np.sin(phi_TP),
        -np.cos(phi_TP)
    ])

    # ==========================================
    # 3. DREHUNG INS SEHNENKOORDINATENSYSTEM
    # ==========================================

    chord_angle = np.arctan2(C[1], C[0])

    rotation = np.array([
        [np.cos(chord_angle), np.sin(chord_angle)],
        [-np.sin(chord_angle), np.cos(chord_angle)]
    ])

    M_FA = rotation @ M_FA
    M_RA = rotation @ M_RA
    TP_rotated = rotation @ TP

    # Übergangsposition entlang der Profilsehne
    x_TP = TP_rotated[0]

    # Prüfen, ob die Skelettlinie eindeutig als y(x)
    # beschrieben werden kann
    phi_start = phi_1 - chord_angle
    phi_end = params["phi_2"] - chord_angle

    if not (
        -np.pi / 2 < phi_end
        <= phi_start < np.pi / 2
    ):
        raise ValueError(
            "Die Skelettlinie ist nicht eindeutig "
            "als Funktion y(x) darstellbar."
        )

    # ==========================================
    # 4. BERECHNUNGSBEREICHE
    # ==========================================

    front_mask = x <= x_TP
    rear_mask = x > x_TP

    yc = np.empty_like(x)
    phi = np.empty_like(x)

    # ==========================================
    # 5. KREISBÖGEN AUSWERTEN
    # ==========================================

    for mask, center, radius in [
        (front_mask, M_FA, R_FA),
        (rear_mask, M_RA, R_RA)
    ]:

        dx = x[mask] - center[0]

        radicand = radius**2 - dx**2

        if np.any(radicand < -1e-12):
            raise ValueError(
                "Ungültige Kreisgeometrie der Skelettlinie."
            )

        root = np.sqrt(np.maximum(radicand, 0.0))

        yc[mask] = center[1] + root

        # Analytischer Tangentenwinkel
        phi[mask] = np.arctan2(-dx, root)

    # Rundungsfehler an den Sehnenendpunkten entfernen
    yc[x == 0.0] = 0.0
    yc[x == 1.0] = 0.0

    return yc, phi



def calculate_thickness_parameters(params):

    # ==========================================
    # 1. EINGANGSPARAMETER
    # ==========================================

    t = params["thickness_ratio"]

    h = t / 2.0

    m = params["x_tmax"]

    q = params["b_f"]

    TERG = params["TERG"]

    # ==========================================
    # 2. VORDER- UND HINTERKANTENKREIS
    # ==========================================

    R_ler = 0.1852 * t

    R_ter = 0.463 * TERG * t

    M_ler = np.array([R_ler, 0.0])

    M_ter = np.array([1.0 - R_ter, 0.0])

    # Geometrische Voraussetzungen
    if not (
        0.0 < R_ler < m < q < 1.0 - R_ter
        and 0.0 < R_ter < h
        and R_ler < h
    ):
        raise ValueError(
            "Unzulässige Dickenparameter."
        )

    # ==========================================
    # 3. VORDERER KREISBOGEN F
    # ==========================================

    R_f = (
        (m - R_ler)**2
        + h**2
        - R_ler**2
    ) / (2.0 * (h - R_ler))

    M_f = np.array([
        m,
        h - R_f
    ])

    # Tangentialpunkt fl
    vector_fl = M_ler - M_f

    P_fl = (
        M_f
        + R_f * vector_fl
        / np.linalg.norm(vector_fl)
    )

    # ==========================================
    # 4. ÜBERGANGSPUNKT fq
    # ==========================================

    x_fq = q

    radicand = R_f**2 - (x_fq - m)**2

    if radicand <= 0.0:
        raise ValueError(
            "fq liegt außerhalb des Kreisbogens F."
        )

    y_fq = M_f[1] + np.sqrt(radicand)

    P_fq = np.array([
        x_fq,
        y_fq
    ])

    # Einheitsnormalenvektor in fq
    normal_fq = (P_fq - M_f) / R_f

    # ==========================================
    # 5. HINTERER KREISBOGEN G
    # ==========================================

    D = M_ter - P_fq

    denominator = 2.0 * (
        R_ter + np.dot(D, normal_fq)
    )

    if abs(denominator) < 1e-12:
        raise ValueError(
            "Gerader hinterer Abschnitt: "
            "Sonderfall noch nicht implementiert."
        )

    # Vorzeichenbehafteter Radius
    R_g = (
        R_ter**2 - np.dot(D, D)
    ) / denominator

    # Kreismittelpunkt
    M_g = P_fq - R_g * normal_fq

    # ==========================================
    # 6. TANGENTIALPUNKT gt
    # ==========================================

    vector_gt = M_ter - M_g

    P_gt = (
        M_g
        + abs(R_g) * vector_gt
        / np.linalg.norm(vector_gt)
    )

    # ==========================================
    # 7. GEOMETRISCHE ÜBERPRÜFUNG
    # ==========================================

    if not (
        0.0 < P_fl[0]
        < m
        < P_fq[0]
        < P_gt[0]
        < 1.0
    ):
        raise ValueError(
            "Ungültige Reihenfolge "
            "der Übergangspunkte."
        )

    if min(P_fl[1], P_fq[1], P_gt[1]) <= 0.0:
        raise ValueError(
            "Ungültige Übergangsordinaten."
        )

    if R_g > 0.0 and R_g <= R_ter:
        raise ValueError(
            "Ungültige innere Kreistangenz."
        )

    # ==========================================
    # 8. PARAMETER ZURÜCKGEBEN
    # ==========================================

    return {
        "R_ler": R_ler,
        "R_ter": R_ter,
        "R_f": R_f,
        "R_g": R_g,

        "M_ler": M_ler,
        "M_ter": M_ter,
        "M_f": M_f,
        "M_g": M_g,

        "P_fl": P_fl,
        "P_fq": P_fq,
        "P_gt": P_gt
    }


def calculate_thickness(x_over_c, params):

    x = np.asarray(x_over_c, dtype=float)

    if np.any(~np.isfinite(x)):
        raise ValueError(
            "Ungültige x-Koordinaten."
        )

    if np.any((x < 0.0) | (x > 1.0)):
        raise ValueError(
            "x/c muss zwischen 0 und 1 liegen."
        )

    # ==========================================
    # 1. GEOMETRISCHE PARAMETER
    # ==========================================

    geometry = calculate_thickness_parameters(
        params
    )

    R_ler = geometry["R_ler"]
    R_ter = geometry["R_ter"]
    R_f = geometry["R_f"]
    R_g = geometry["R_g"]

    M_ler = geometry["M_ler"]
    M_ter = geometry["M_ter"]
    M_f = geometry["M_f"]
    M_g = geometry["M_g"]

    x_fl = geometry["P_fl"][0]
    x_fq = geometry["P_fq"][0]
    x_gt = geometry["P_gt"][0]

    # ==========================================
    # 2. BERECHNUNGSBEREICHE
    # ==========================================

    leading_mask = x <= x_fl

    front_mask = (
        (x > x_fl) & (x <= x_fq)
    )

    rear_mask = (
        (x > x_fq) & (x <= x_gt)
    )

    trailing_mask = x > x_gt

    # Array für die halbe Profildicke
    yt = np.empty_like(x)

    # ==========================================
    # 3. KREISBÖGEN AUSWERTEN
    # ==========================================

    for mask, center, radius in [

        (leading_mask, M_ler, R_ler),

        (front_mask, M_f, R_f),

        (rear_mask, M_g, R_g),

        (trailing_mask, M_ter, R_ter)

    ]:

        dx = x[mask] - center[0]

        radicand = radius**2 - dx**2

        if np.any(radicand < -1e-12):
            raise ValueError(
                "Ungültige Kreisgeometrie "
                "der Dickenverteilung."
            )

        root = np.sqrt(
            np.maximum(radicand, 0.0)
        )

        yt[mask] = (
            center[1]
            + np.sign(radius) * root
        )

    # ==========================================
    # 4. RANDPUNKTE
    # ==========================================

    yt[x == 0.0] = 0.0

    yt[x == 1.0] = 0.0

    # ==========================================
    # 5. GEOMETRISCHE ÜBERPRÜFUNG
    # ==========================================

    if np.any(yt < -1e-10):
        raise ValueError(
            "Negative Profildicke."
        )

    if np.any(
        yt > params["thickness_ratio"] / 2.0
        + 1e-10
    ):
        raise ValueError(
            "Maximale Profildicke überschritten."
        )

    return yt




def generate_cda(x_over_c, config):

    x = np.asarray(x_over_c, dtype=float)

    # ==========================================
    # 1. GEOMETRISCHE PARAMETER
    # ==========================================

    params = calculate_cda_parameters(config)

    # ==========================================
    # 2. SKELETTLINIE
    # ==========================================

    yc, phi = calculate_camberline(x, params)

    # ==========================================
    # 3. HALBE DICKENVERTEILUNG
    # ==========================================

    yt = calculate_thickness(x, params)

    # ==========================================
    # 4. NORMALENVERSATZ
    # ==========================================

    # Profiloberseite
    x_upper = x - yt * np.sin(phi)

    y_upper = yc + yt * np.cos(phi)

    # Profilunterseite
    x_lower = x + yt * np.sin(phi)

    y_lower = yc - yt * np.cos(phi)

    # ==========================================
    # 5. PROFILKOORDINATEN ZURÜCKGEBEN
    # ==========================================

    return x_upper, y_upper, x_lower, y_lower, yc





####################################################################################
# VORÜBERGEHENDER TESTFALL
###################################################################################

if __name__ == "__main__":

    import matplotlib.pyplot as plt

    from airfoil_config import CDAConfig

    config = CDAConfig(
        name="CDA Testprofil",
        chord_length=100.0,
        n_points=3000,
        thickness_ratio=0.10,
        inlet_metal_angle=30.0,
        camber_angle=40.0,
        pitch=80.0
    )

    # Berechnungspunkte
    x = np.linspace(0.0, 1.0, config.n_points)

    # Geometrische Parameter
    params = calculate_cda_parameters(config)

    # Skelettlinie
    yc, phi = calculate_camberline(x, params)

    # Ergebnisse ausgeben
    print("\nCDA – Geometrische Parameter")
    print("--------------------------------")

    print(f"L_fcs: {params['L_fcs']:.8f}")

    print(
        f"Sehnenwinkel: "
        f"{np.degrees(params['alpha_ch']):.6f}°"
    )

    print(f"Iterationen: {params['iterations']}")

    print(
        f"Vorderer Wölbungswinkel: "
        f"{np.degrees(params['theta_f']):.6f}°"
    )

    print(
        f"Hinterer Wölbungswinkel: "
        f"{np.degrees(params['theta_r']):.6f}°"
    )

    print(
        f"Vordere Teilsehne: "
        f"{params['b_f'] * config.chord_length:.6f} mm"
    )

    print(
        f"Hintere Teilsehne: "
        f"{params['b_r'] * config.chord_length:.6f} mm"
    )

    print(
        f"Radius FA: "
        f"{params['R_FA'] * config.chord_length:.6f} mm"
    )

    print(
        f"Radius RA: "
        f"{params['R_RA'] * config.chord_length:.6f} mm"
    )

    print(
        f"Position Dickenmaximum: "
        f"{params['x_tmax'] * 100:.6f} %"
    )

    print(f"TERG: {params['TERG']:.6f}")

    print(
        f"Sehnenlänge: "
        f"{np.linalg.norm(params['C'] - params['A']) * config.chord_length:.8f} mm"
    )

    print(
        f"Gesamtwölbungswinkel der Skelettlinie: "
        f"{np.degrees(phi[0] - phi[-1]):.8f}°"
    )

    # Umrechnung in Millimeter
    x_mm = x * config.chord_length
    yc_mm = yc * config.chord_length

    # Skelettlinie visualisieren
    plt.figure(figsize=(10, 5))

    plt.plot(x_mm, yc_mm, label="CDA-Skelettlinie")

    plt.axhline(
        y=0,
        linestyle="--",
        label="Profilsehne"
    )

    plt.xlabel("x [mm]")
    plt.ylabel("y [mm]")

    plt.title("CDA – Skelettlinie")

    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    plt.show()



    # ==========================================
    # TEST DER DICKENVERTEILUNG
    # ==========================================

    thickness_params = (
        calculate_thickness_parameters(params)
    )

    yt = calculate_thickness(x, params)

    yt_mm = yt * config.chord_length

    print("\nCDA – Dickenparameter")
    print("--------------------------------")

    for key in ["R_ler", "R_f", "R_g", "R_ter"]:

        print(
            f"{key}: "
            f"{thickness_params[key] * config.chord_length:.6f} mm"
        )

    print("\nÜbergangspunkte")
    print("--------------------------------")

    for key in ["P_fl", "P_fq", "P_gt"]:

        point = (
            thickness_params[key]
            * config.chord_length
        )

        print(
            f"{key}: "
            f"x = {point[0]:.6f} mm, "
            f"y = {point[1]:.6f} mm"
        )

    print(
        f"\nMaximale Profildicke: "
        f"{2.0 * np.max(yt_mm):.8f} mm"
    )

    print(
        f"Position maximale Dicke: "
        f"{x[np.argmax(yt)] * 100:.6f} %"
    )

    print(
        f"Dicke an der Vorderkante: "
        f"{2.0 * yt_mm[0]:.8f} mm"
    )

    print(
        f"Dicke an der Hinterkante: "
        f"{2.0 * yt_mm[-1]:.8f} mm"
    )

    # ==========================================
    # DICKENVERTEILUNG VISUALISIEREN
    # ==========================================

    plt.figure(figsize=(10, 5))

    plt.plot(
        x_mm,
        yt_mm,
        label="Obere Dickenverteilung"
    )

    plt.plot(
        x_mm,
        -yt_mm,
        label="Untere Dickenverteilung"
    )

    plt.axhline(
        y=0,
        linestyle="--",
        label="Profilsehne"
    )

    for key in ["P_fl", "P_fq", "P_gt"]:

        point = (
            thickness_params[key]
            * config.chord_length
        )

        plt.scatter(
            point[0],
            point[1],
            color="black"
        )

        plt.annotate(
            key,
            (point[0], point[1]),
            xytext=(5, 10),
            textcoords="offset points"
        )

    plt.xlabel("x [mm]")
    plt.ylabel("y [mm]")

    plt.title("CDA – Dickenverteilung")

    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    plt.show()



    # ==========================================
    # VOLLSTÄNDIGES CDA-PROFIL GENERIEREN
    # ==========================================

    x_upper, y_upper, x_lower, y_lower, yc = (
        generate_cda(x, config)
    )

    # Umrechnung in Millimeter
    x_upper_mm = x_upper * config.chord_length
    y_upper_mm = y_upper * config.chord_length

    x_lower_mm = x_lower * config.chord_length
    y_lower_mm = y_lower * config.chord_length

    yc_mm = yc * config.chord_length

    # ==========================================
    # GEOMETRISCHE ÜBERPRÜFUNG
    # ==========================================

    thickness_mm = np.sqrt(
        (x_upper_mm - x_lower_mm)**2
        + (y_upper_mm - y_lower_mm)**2
    )

    leading_edge_error = np.hypot(
        x_upper_mm[0] - x_lower_mm[0],
        y_upper_mm[0] - y_lower_mm[0]
    )

    trailing_edge_error = np.hypot(
        x_upper_mm[-1] - x_lower_mm[-1],
        y_upper_mm[-1] - y_lower_mm[-1]
    )

    # Rekonstruktion der Skelettlinie
    xc_reconstructed = (
        x_upper_mm + x_lower_mm
    ) / 2.0

    yc_reconstructed = (
        y_upper_mm + y_lower_mm
    ) / 2.0

    camberline_error = np.max(
        np.hypot(
            xc_reconstructed - x_mm,
            yc_reconstructed - yc_mm
        )
    )

    print("\nCDA – Vollständiges Profil")
    print("--------------------------------")

    print(
        f"Maximale Profildicke: "
        f"{np.max(thickness_mm):.8f} mm"
    )

    print(
        f"Position maximale Dicke: "
        f"{x[np.argmax(thickness_mm)] * 100:.6f} %"
    )

    print(
        f"Maximale Wölbung: "
        f"{np.max(yc_mm):.8f} mm"
    )

    print(
        f"Position maximale Wölbung: "
        f"{x[np.argmax(yc_mm)] * 100:.6f} %"
    )

    print(
        f"Schließungsfehler Vorderkante: "
        f"{leading_edge_error:.4e} mm"
    )

    print(
        f"Schließungsfehler Hinterkante: "
        f"{trailing_edge_error:.4e} mm"
    )

    print(
        f"Rekonstruktionsfehler Skelettlinie: "
        f"{camberline_error:.4e} mm"
    )

    print(
        f"Abweichung Dickenverteilung: "
        f"{np.max(np.abs(thickness_mm - 2 * yt_mm)):.4e} mm"
    )

    # ==========================================
    # VOLLSTÄNDIGES PROFIL VISUALISIEREN
    # ==========================================

    plt.figure(figsize=(10, 5))

    plt.plot(
        x_upper_mm,
        y_upper_mm,
        label="Profiloberseite"
    )

    plt.plot(
        x_lower_mm,
        y_lower_mm,
        label="Profilunterseite"
    )

    plt.plot(
        x_mm,
        yc_mm,
        linestyle="--",
        label="Skelettlinie"
    )

    plt.axhline(
        y=0,
        linestyle=":",
        label="Profilsehne"
    )

    plt.xlabel("x [mm]")
    plt.ylabel("y [mm]")

    plt.title("CDA – Vollständiges Schaufelprofil")

    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    plt.show()


    # ==========================================
    # UNTERSUCHUNG DER PROFILENDEN
    # ==========================================

    print("\nCDA – Untersuchung der Profilgeometrie")
    print("--------------------------------")

    print(
        f"Minimale x-Koordinate Oberseite: "
        f"{np.min(x_upper_mm):.8f} mm"
    )

    print(
        f"Maximale x-Koordinate Oberseite: "
        f"{np.max(x_upper_mm):.8f} mm"
    )

    print(
        f"Minimale x-Koordinate Unterseite: "
        f"{np.min(x_lower_mm):.8f} mm"
    )

    print(
        f"Maximale x-Koordinate Unterseite: "
        f"{np.max(x_lower_mm):.8f} mm"
    )

    print(
        f"Nichtmonotone Abschnitte Oberseite: "
        f"{np.sum(np.diff(x_upper_mm) < 0)}"
    )

    print(
        f"Nichtmonotone Abschnitte Unterseite: "
        f"{np.sum(np.diff(x_lower_mm) < 0)}"
    )

    # ==========================================
    # DETAILANSICHT VORDERKANTE
    # ==========================================

    plt.figure(figsize=(8, 6))

    plt.plot(
        x_upper_mm,
        y_upper_mm,
        marker=".",
        markersize=3,
        label="Profiloberseite"
    )

    plt.plot(
        x_lower_mm,
        y_lower_mm,
        marker=".",
        markersize=3,
        label="Profilunterseite"
    )

    plt.plot(
        x_mm,
        yc_mm,
        linestyle="--",
        label="Skelettlinie"
    )

    plt.axis("equal")
    plt.xlim(-2, 6)
    plt.ylim(-4, 4)

    plt.xlabel("x [mm]")
    plt.ylabel("y [mm]")
    plt.title("CDA – Detailansicht Vorderkante")

    plt.grid(True)
    plt.legend()
    plt.show()

    # ==========================================
    # DETAILANSICHT HINTERKANTE
    # ==========================================

    plt.figure(figsize=(8, 6))

    plt.plot(
        x_upper_mm,
        y_upper_mm,
        marker=".",
        markersize=3,
        label="Profiloberseite"
    )

    plt.plot(
        x_lower_mm,
        y_lower_mm,
        marker=".",
        markersize=3,
        label="Profilunterseite"
    )

    plt.plot(
        x_mm,
        yc_mm,
        linestyle="--",
        label="Skelettlinie"
    )

    plt.axis("equal")
    plt.xlim(94, 102)
    plt.ylim(-4, 4)

    plt.xlabel("x [mm]")
    plt.ylabel("y [mm]")
    plt.title("CDA – Detailansicht Hinterkante")

    plt.grid(True)
    plt.legend()
    plt.show()