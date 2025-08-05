# run.py
import sys
import os
import matplotlib.pyplot as plt
import timeit

sys.path.insert(0, os.path.abspath("src"))

from src.particles import Particle, Particle_parameters, simulate_ensemble, plot_final_state
import src.fields as fields
from src.units import au


def main():
    fields_list = [
        fields.plane_wave_field(xi=0.1, Nc=10, theta_n=0.0, zeta_x=1.0 + 0.0j, zeta_y=0.0 + 0.0j, delay=1.0),
        fields.plane_wave_field(xi=0.1, Nc=10, theta_n=1.0, zeta_x=1.0 + 0.0j, zeta_y=0.0 + 0.0j, delay=0.0),
    ]
    field = fields_list[0]
    fields.plot_field_1D(fields_list, function_name="A", index=(1,))

    fields.animate_field_1D(fields_list, function_name="A", index=(1,))

    parameters = Particle_parameters(R0=5.0 * field.wave_length, t0=-field.Nt * field.T, theta0=0.0, phi0=0.0)

    print("Creating particles...")
    particles = []
    for i in range(10000):
        particles.append(Particle(parameters))

    print("Simulating ensemble...")

    t = timeit.timeit(lambda: simulate_ensemble(particles, fields_list=fields_list, NT=0), number=1)
    print(f"Time taken: {t} seconds")

    # plot final state

    plot_final_state(particles, coordinate="px", scale=fields_list[0].wave_length)
    plot_final_state(particles, coordinate="py", scale=fields_list[0].wave_length)
    plot_final_state(particles, coordinate="pz", scale=fields_list[0].wave_length)

    return

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    for particle in particles:
        ax.plot(particle.y[1, :], particle.y[2, :], particle.y[3, :])  # line plot
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    plt.show()


if __name__ == "__main__":
    main()
