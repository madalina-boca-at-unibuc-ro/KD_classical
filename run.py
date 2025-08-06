# run.py
import sys
import os
import matplotlib.pyplot as plt
import timeit

sys.path.insert(0, os.path.abspath("src"))

from src.particles import (
    Particle,
    Particle_parameters,
    simulate_ensemble_parallel,
    simulate_ensemble_serial,
    plot_final_state,
    compute_t_eval,
    plot_coordinate_evolution,
)
import src.fields as fields
from src.units import au


def main():
    # Set random seed for reproducibility
    import numpy as np

    np.random.seed(42)  # You can change this number to get different but reproducible results

    fields_list = [
        fields.plane_wave_field(
            xi=0.1, Nc=10, theta_n=0.15, phi_n=0.5, zeta_x=1.0 + 0.0j, zeta_y=0.0 + 0.0j, delay=1.0
        ),
        fields.plane_wave_field(
            xi=0.1, Nc=10, theta_n=0.85, phi_n=0.5, zeta_x=1.0 + 0.0j, zeta_y=0.0 + 0.0j, delay=0.0
        ),
    ]
    field = fields_list[0]
    fields.plot_field_1D(fields_list, function_name="A", index=(1,))

    fields.animate_field_1D(fields_list, function_name="A", index=(1,))

    fields.plot_averaged_A2_heatmap(
        fields_list, plane="yz", t=0.0, z=0.0, x=0.0, y=0.0, x_range=(-10, 10), y_range=(-10, 10), N=100
    )

    parameters = Particle_parameters(R0=5.0 * field.wave_length, t0=-field.Nt * field.T, theta0=0.5, phi0=0.5)

    t_max, t_eval = compute_t_eval(parameters, fields_list)

    print("Creating particles...")
    particles = []
    for i in range(1000):
        particles.append(Particle(parameters))

    print("Simulating ensemble...")

    # simulate ensemble
    particles = simulate_ensemble_parallel(particles, fields_list=fields_list, t_max=t_max, t_eval=t_eval)

    # plot final state
    plot_final_state(particles, coordinate="p_x", scale=fields_list[0].wave_length)
    plot_final_state(particles, coordinate="p_y", scale=fields_list[0].wave_length)
    plot_final_state(particles, coordinate="p_z", scale=fields_list[0].wave_length)

    plot_coordinate_evolution(particles, coordinate="p_x", t_eval=t_eval / field.T)
    plot_coordinate_evolution(particles, coordinate="p_y", t_eval=t_eval / field.T)
    plot_coordinate_evolution(particles, coordinate="p_z", t_eval=t_eval / field.T)

    return


if __name__ == "__main__":
    main()
