
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicHermiteSpline


# Originaldaten aus NACA RM L51G31, Tabelle I
# NACA 65(216)-010 kombiniert mit y = 0.0015*x

x_data = np.array([
    0.0, 0.5, 0.75, 1.25, 2.5,
    5.0, 7.5, 10.0, 15.0, 20.0,
    25.0, 30.0, 35.0, 40.0, 45.0,
    50.0, 55.0, 60.0, 65.0, 70.0,
    75.0, 80.0, 85.0, 90.0, 95.0,
    100.0
]) / 100.0

yt_data = np.array([
    0.0, 0.752, 0.890, 1.124, 1.571,
    2.222, 2.709, 3.111, 3.746, 4.218,
    4.570, 4.824, 4.982, 5.057, 5.029,
    4.870, 4.570, 4.151, 3.627, 3.038,
    2.451, 1.847, 1.251, 0.749, 0.354,
    0.150
]) / 100.0


# Originaldaten der NACA a = 1.0 Skelettlinie
# Quelle: NACA RM L51G31, Tabelle II

x_camber_data = np.array([
    0.0, 0.5, 0.75, 1.25, 2.5,
    5.0, 7.5, 10.0, 15.0, 20.0,
    25.0, 30.0, 35.0, 40.0, 45.0,
    50.0, 55.0, 60.0, 65.0, 70.0,
    75.0, 80.0, 85.0, 90.0, 95.0,
    100.0
]) / 100.0

yc_data = np.array([
    0.0, 0.250, 0.350, 0.535, 0.930,
    1.580, 2.120, 2.585, 3.365, 3.980,
    4.475, 4.860, 5.150, 5.355, 5.475,
    5.515, 5.475, 5.355, 5.150, 4.860,
    4.475, 3.980, 3.365, 2.585, 1.580,
    0.0
]) / 100.0


slope_data = np.array([
    0.50000, 0.42120, 0.38875, 0.34770, 0.29155,
    0.24300, 0.19995, 0.17485, 0.13805, 0.11030,
    0.08745, 0.06745, 0.04925, 0.03225, 0.01595,
    0.00000, -0.01595, -0.03225, -0.04925, -0.06745,
    -0.08745, -0.11030, -0.13805, -0.17485, -0.23430,
    -0.31600
])

# zum slope-Array:
# Die Originaltabelle gibt für x/c=0 und x/c=1 keine Steigungen an. 
# Unsere Werte 0.50000 und -0.31600 sind deshalb keine Originalwerte, 
# sondern Näherungen aus den jeweiligen Randintervallen. Das sollten wir im Code dokumentieren.


def calculate_thickness(x_over_c):

    x_over_c = np.asarray(x_over_c)

    if np.any((x_over_c < 0.0) | (x_over_c > 1.0)):
        raise ValueError("x/c muss zwischen 0 und 1 liegen.")

    interpolator = PchipInterpolator(
        x_data,
        yt_data
    )

    yt_over_c = interpolator(x_over_c)

    return yt_over_c


def calculate_camberline(x_over_c, cl_design):

    x_over_c = np.asarray(x_over_c)

    if np.any((x_over_c < 0.0) | (x_over_c > 1.0)):
        raise ValueError("x/c muss zwischen 0 und 1 liegen.")

    interpolator = CubicHermiteSpline(
        x_camber_data,
        yc_data,
        slope_data
    )

    yc_over_c = cl_design * interpolator(x_over_c)

    return yc_over_c


def calculate_camberline_slope(x_over_c, cl_design):

    x_over_c = np.asarray(x_over_c)

    if np.any((x_over_c < 0.0) | (x_over_c > 1.0)):
        raise ValueError("x/c muss zwischen 0 und 1 liegen.")

    interpolator = CubicHermiteSpline(
        x_camber_data,
        yc_data,
        slope_data
    )

    slope = cl_design * interpolator.derivative()(x_over_c)

    return slope


def calculate_airfoil_coordinates(x_over_c, config):

    # Profildicke berechnen
    yt = calculate_thickness(x_over_c)

    # Skelettlinie berechnen
    yc = calculate_camberline(x_over_c, config.cl_design)

    # Steigung der Skelettlinie berechnen
    slope = calculate_camberline_slope(x_over_c, config.cl_design)

    # Winkel der Skelettlinie berechnen
    theta = np.arctan(slope)

    # Obere Profilkontur
    x_upper = x_over_c - yt * np.sin(theta)
    y_upper = yc + yt * np.cos(theta)

    # Untere Profilkontur
    x_lower = x_over_c + yt * np.sin(theta)
    y_lower = yc - yt * np.cos(theta)

    return x_upper, y_upper, x_lower, y_lower, yc