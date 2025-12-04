# Flight Simulation

## 1. Project Summary

This repository implements an extensible six-degree-of-freedom (6DOF) aircraft flight simulation framework. The main components include:

- Classical rigid-body dynamics (Newton–Euler) with numerical integration (RK4);
- A linear empirical aerodynamic prototype model (for realtime use and as a fallback);
- A high-fidelity CFD-data-driven aerodynamic model (interpolation/fitting, confidence estimation, and hybrid blending);
- CFD data management, fitting utilities, and SU2 automation tools (for expanding the dataset when SU2 is available);
- Realtime input, GUI, and networking interfaces to integrate with 3D engines or remote visualizers.

This repository is suitable as an educational example, a rapid-prototyping platform, or a foundation for small-to-medium research projects: validate control strategies on modest datasets, test hybrid aerodynamic models, and perform integration with external renderers.

## 2. Key Components

- `src/rk4_solver.py`: RK4 time integrator and state derivative routines (translational and rotational rigid-body dynamics).
- `src/aero_model_prototype.py`: Linear empirical aerodynamic model (e.g., lift slope `C_L_alpha`, pitch-rate damping `C_m_q`).
- `src/aero_model_cfd.py`: CFD-interpolated aerodynamic model with hybrid blending logic (smoothly mixes CFD and prototype predictions based on confidence).
- `src/cfd/`: Data management, interpolator, fitters, flight-envelope generators, and SU2 automation utilities.
- `flight_simulation.py`: Example entry script for quick simulations and image export.
- `realtime_gui.py`: Realtime GUI example using Tkinter and Matplotlib.
- `cfd_data/`: Included example CFD dataset (CSV/JSON).
- `tests/`: Pytest unit tests covering core modules (aero models, interpolator, data manager, etc.).

---

## 3. Quick Start

The commands below assume a Unix-like environment (macOS, Linux, or WSL) using `zsh` or `bash`.

1) Create and activate a virtual environment (recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Install common dependencies (if there is no `requirements.txt`, install the main libraries):

```bash
pip install numpy scipy matplotlib pandas pytest
```

3) Run a quick simulation example (this will generate example images):

```bash
python flight_simulation.py
```

4) Launch the realtime GUI (requires a display environment):

```bash
python realtime_gui.py
```

5) Run the unit tests:

```bash
pytest -q
```

---

## 4. CFD Data and SU2 Notes

- The repository includes `cfd_data/aero_database.csv` and `aero_database.json`: a sample dataset (~182 points) used to construct interpolants.
- `src/cfd/su2_runner.py` provides an automation interface for SU2. When SU2 is installed and callable, the runner can configure and submit batches of CFD cases to expand the dataset. The code also contains a fallback simulator (used when SU2 is not available) intended for development and testing; it does not replace the fidelity of actual CFD runs.
- Recommendation: For real data expansion, run SU2 on a dedicated machine or HPC cluster. Inspect convergence histories and residuals, and filter or smooth any anomalous points before importing them.

---

## 5. Repository Structure

Major files and folders:

- `flight_simulation.py`: Top-level example/entry script (run demo, save images).
- `realtime_gui.py`: Realtime GUI demo (Tkinter + Matplotlib).
- `cfd_data/`: Example CFD data (CSV/JSON).
- `src/`: Core modules:
  - `parameters.py`: Data structures and default aircraft/environment parameters.
  - `rk4_solver.py`: State derivatives, RK4 integrator, stop conditions.
  - `simulation.py`: `FlightSimulation` wrapper and plotting helpers.
  - `aero_model_prototype.py`: Simple empirical aerodynamic model.
  - `aero_model_cfd.py`: CFD-interpolated / hybrid aerodynamic model.
  - `cfd/`: `data_manager.py`, `interpolator.py`, `fitting.py`, `flight_envelope.py`, `su2_runner.py`.
  - `realtime/`: `input_handler.py`, `network.py`, `realtime_sim.py`.
- `tests/`: Pytest test cases.

---

## 6. Development and Extension Guidance

- Expand CFD data: Use `src/cfd/flight_envelope.py` to generate envelope samples and `src/cfd/su2_runner.py` to submit SU2 jobs (or run SU2 manually and convert outputs to `AeroDataPoint`).
- Improve interpolation/fitting: Add advanced fitters (e.g., Gaussian Process) in `src/cfd/fitting.py` and serialize the fitted models for runtime loading.
- More robust attitude representation: Replace Euler-angle states with quaternions and implement unit-length projection in `rk4_solver.py` to avoid gimbal lock and improve numerical stability.

---

## 7. FAQ and Operational Notes

- SU2 availability: If SU2 is not installed on your system, `src/cfd/su2_runner.py` will use an internal fallback simulator for examples and tests. True high-fidelity CFD data requires a real solver (SU2 or similar).
- Data confidence: Pay attention to interpolation domains and extrapolation. When `AeroInterpolator` reports `extrapolated=True` or low confidence, fallback to the empirical model or reduce the CFD weight in the hybrid blend (the repository already includes such hybrid logic).

