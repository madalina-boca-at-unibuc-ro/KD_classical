# run.py
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

import timeit
sys.path.insert(0, os.path.abspath("src"))

from src.particles import Particle, Particle_parameters, simulate_ensemble
import src.fields as fields
from src.units import au
import numpy as np

field = fields.plane_wave_field(xi=0.1, Nc=0)
parameters = Particle_parameters(R0=1.0, t0=-field.Nt * field.T, theta0=0.0, phi0=0.0)

particles =[]
for i in range(10):
    particles.append(Particle(parameters))

t = timeit.timeit(lambda: simulate_ensemble(particles, field=field), number=1)
print(f"Time taken: {t} seconds")

# Print final state


for particle in particles:
    plt.plot(particle.history[:, 0], particle.history[:, 6])
plt.show()

