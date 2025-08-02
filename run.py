# run.py
import sys
import os

sys.path.insert(0, os.path.abspath("src"))

from src.units import au
import src.fields as fields


def main():
    fp = fields.plane_wave_parameters()
    print(fp)
    print(au)


if __name__ == "__main__":
    main()
