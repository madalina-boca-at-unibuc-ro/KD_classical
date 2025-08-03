# run.py
import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath("src"))

from src.units import au
import src.fields as fields
import src.aux as aux
from src.aux import metric


def main():
    pw = fields.plane_wave_field(
        theta_n=0.2, phi_n=0.3, zeta_x=1.0 + 1.0j, zeta_y=0.0 + 0.0j, xi=0.1, Nc=0
    )
    print(pw)




    pw.plot_1D(function_name="F_exact", index=(1,2))



if __name__ == "__main__":
    main()


