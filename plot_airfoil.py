import matplotlib.pyplot as plt


def plot_airfoil(x_upper, y_upper, x_lower, y_lower, x, yc, profile_name):
    """
    Stellt die Ober- und Unterseite eines Schaufelprofils dar.
    """

    plt.figure(figsize=(10, 5))

    plt.title(f"{profile_name} – Profilkontur")
    plt.plot(x_upper, y_upper, label="Profiloberseite")
    plt.plot(x_lower, y_lower, label="Profilunterseite")
    plt.plot(x, yc, label="Skelettlinie")

    plt.xlabel("x [mm]")
    plt.ylabel("y [mm]")

    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    plt.show()



def plot_leading_edge(x_upper, y_upper, x_lower, y_lower):

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(x_upper, y_upper, label="Profiloberseite")
    ax.plot(x_lower, y_lower, label="Profilunterseite")

    # Vergrößerungsbereich festlegen
    ax.set_xlim(-0.02, 0.35)
    ax.set_ylim(-0.20, 0.40)

    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")

    ax.set_title("Vergrößerung der Profilvorderkante")

    ax.set_aspect("equal")
    ax.grid(True)
    ax.legend()

    plt.show()