"""Spustí Fitting2Voigt_H2O_4293.ipynb pro více teplot.

Použití:  python run_temps.py 1500 1800 2100
Výstupy:  Fitting2Voigt_H2O_4293_{T}K.ipynb, voigt_plot_H2O_4293_{T}K_*.pdf,
          results_H2O_4293.csv (souhrn), ratios_vs_T_H2O_4293.pdf
"""
import os
import sys

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

NB = 'Fitting2Voigt_H2O_4293.ipynb'
temps = [int(t) for t in sys.argv[1:]] or [1500, 1800, 2100]
here = os.path.dirname(os.path.abspath(__file__))

for T in temps:
    print(f'=== T = {T} K ===')
    os.environ['WAMOS_T'] = str(T)
    nb = nbformat.read(os.path.join(here, NB), as_version=4)
    ExecutePreprocessor(timeout=1800, kernel_name='python3').preprocess(nb, {'metadata': {'path': here}})
    out = os.path.join(here, NB.replace('.ipynb', f'_{T}K.ipynb'))
    nbformat.write(nb, out)
    print(f'-> {out}')
