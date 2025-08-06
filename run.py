"""
Launcher script for the particle simulator.
This script ensures the src directory is in the Python path and launches the application.
"""

import sys
import os
import shutil

# Get the directory where run.py is located (project root)
script_dir = os.path.dirname(os.path.abspath(__file__))

# Define the path to the src directory
src_path = os.path.join(script_dir, "src")

# Define the path to the data directory (relative to the script_dir)
data_folder_path = os.path.join(script_dir, "data")

# Add the src directory to the Python path
sys.path.insert(0, src_path)

# Change to the src directory so relative paths work correctly for imports within src
os.chdir(src_path)


from particles import (
    Particle,
    Particle_parameters,
    simulate_ensemble_parallel,
    simulate_ensemble_serial,
    plot_final_state,
    compute_t_eval,
    plot_coordinate_evolution,
)
import fields as fields
from units import au


def main():
    # Set random seed for reproducibility
    import numpy as np

    np.random.seed(42)  # You can change this number to get different but reproducible results

    data_folder_name = data_folder_path
    # --- Clear the folder and all its contents --- !!! BE CAREFUL !!!
    if os.path.exists(data_folder_name):  # Check if the folder exists
        print(f"Folder '{data_folder_name}' already exists. Clearing its contents...")
        # Remove the folder and its contents
        shutil.rmtree(data_folder_name)
        # Recreate the empty folder
        os.makedirs(data_folder_name)
        print(f"Folder '{data_folder_name}' cleared and recreated.")
    else:
        # Create the folder if it does not exist
        os.makedirs(data_folder_name)  #
        print(f"Folder '{data_folder_name}' created successfully.")
    # --- End folder clearing ---

    fields_list = [
        fields.plane_wave_field(
            xi=0.1, Nc=10, theta_n=0.15, phi_n=0.5, zeta_x=1.0 + 0.0j, zeta_y=0.0 + 0.0j, delay=1.0
        ),
        fields.plane_wave_field(
            xi=0.1, Nc=10, theta_n=0.85, phi_n=0.5, zeta_x=1.0 + 0.0j, zeta_y=0.0 + 0.0j, delay=1.0
        ),
    ]
    field = fields_list[0]
    fields.plot_field_1D(fields_list, function_name="A", index=(1,))

    fields.animate_field_1D(fields_list, function_name="A", index=(1,))

    fields.plot_averaged_A2_heatmap(
        fields_list, plane="yz", t=2.0, z=0.0, x=0.0, y=0.0, x_range=(-10, 10), y_range=(-10, 10), N=100
    )

    parameters = Particle_parameters(R0=5.0 * field.wave_length, t0=-field.Nt * field.T, theta0=0.5, phi0=0.5)

    t_max, t_eval = compute_t_eval(parameters, fields_list)

    print("Creating particles...")
    particles = []
    for i in range(50000):
        particles.append(Particle(parameters))

    print("Simulating ensemble...")

    # simulate ensemble
    particles = simulate_ensemble_parallel(
        particles, fields_list=fields_list, t_max=t_max, t_eval=t_eval, rhs_type="lorentz"
    )

    # plot final state
    plot_final_state(
        particles,
        coordinate="p_x",
        scale=fields_list[0].wave_length,
        data_folder_name=data_folder_name,
        marker_size=1.0,
        marker_type=".",
    )
    plot_final_state(
        particles,
        coordinate="p_y",
        scale=fields_list[0].wave_length,
        data_folder_name=data_folder_name,
        marker_size=1.0,
        marker_type=".",
    )
    plot_final_state(
        particles,
        coordinate="p_z",
        scale=fields_list[0].wave_length,
        data_folder_name=data_folder_name,
        marker_size=1.0,
        marker_type=",",
    )

    plot_coordinate_evolution(particles, coordinate="p_x", t_eval=t_eval / field.T, data_folder_name=data_folder_name)
    plot_coordinate_evolution(particles, coordinate="p_y", t_eval=t_eval / field.T, data_folder_name=data_folder_name)
    plot_coordinate_evolution(particles, coordinate="p_z", t_eval=t_eval / field.T, data_folder_name=data_folder_name)
    plot_coordinate_evolution(particles, coordinate="p^2", t_eval=t_eval / field.T, data_folder_name=data_folder_name)

    return


if __name__ == "__main__":
    main()
