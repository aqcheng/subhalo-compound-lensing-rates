# Astrophysical priors for compound lensing by dark matter subhalos

Code for Cheng & Cheung, 2026 (url tbd).

## Reproducing the results

1. Install: `uv sync` (Python 3.12; creates `.venv`).
2. Download the GWTC-5 O4a+O4b sensitivity injections (Zenodo 19500064) and the GWTC-5 population posteriors
   (Zenodo 20292639, `populations/o4b-astro/popsummary_files/`), and set `inj_file`, `pop_file` and `md_pop_file`
   in **both** `configs/mu_25.toml` and `configs/v26_like.toml`.
3. Fiducial run (`|mu_h| < 25`, output directory `mu_25/`). Run the stages in this order: the first call builds the
   cross-section tables in `cache/` on the range of the fiducial population, which also covers `v26_like`.

   ```bash
   .venv/bin/python main.py all     --config configs/mu_25.toml   # tables, tau, selection, deliver, tdelay, macros
   .venv/bin/python main.py wheresel --config configs/mu_25.toml  # mu_25/where_sel.npz
   .venv/bin/python main.py rclm    --config configs/mu_25.toml   # mu_25/R_CL_Msh.npz
   .venv/bin/python main.py wofig   --config configs/mu_25.toml   # cache/wo_figdata.npz (wave-optics appendix figures)
   ```

4. Vujeva-like subhalo population (SHMF 1e7–1e9 Msun, Sigma_sub = 0.075 kpc^-2; output directory `v26_like/`):

   ```bash
   .venv/bin/python main.py deliver --config configs/v26_like.toml
   ```

5. Figures: run `paper_figures.ipynb` (reads `mu_25/`, `v26_like/` and `cache/`; writes `mu_25/figures/` and
   `other_figures/`), and `.venv/bin/python scripts/compound_caustics.py` for `other_figures/compound_caustics*.pdf`.

The stages use up to 90 worker processes (`nproc` in `cl/tables.py`, `cl/tau.py`); on a smaller machine they
still run, only more slowly. Every stage caches its result in `cache/` and is skipped when a valid cache exists
(`--force` recomputes).
