# Astrophysical priors for compound lensing by dark matter subhalos

Code for Cheng & Cheung, 2026 (url tbd).

Usage steps for code reproducibility:

1. Install: `uv sync`
2. Download the GWTC-5 O4a+O4b injections (Zenodo 19500064) and population posteriors (Zenodo 20292639), and set
   `inj_file`, `pop_file` and `md_pop_file` in `configs/mu_25.toml`.
3. Run: `.venv/bin/python main.py all --config configs/mu_25.toml`.
4. Figures: run `paper_figures.ipynb`.
