# CANVAS

![CANVAS logo](logo/logo.svg)

CANVAS is a Python framework for atomistic simulations and materials property
calculations with classical and machine-learning interatomic potentials. A
common interface supplies energies, forces and, where available, stresses.
Tasks specify the structure, constraints and reference states. Workflows can
pass relaxed structures, force constants and trajectories to downstream tasks
and reuse compatible results.

The base installation includes native simulation engines and classical
potential evaluators. It runs without ASE, LAMMPS or GPUMD. Some examples use
these packages for comparison or analyze externally generated data. Neural
backends require compatible model files and additional Python dependencies.

## Installation

From the repository root, create a Python environment and install the package.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
canvas --version
canvas --help
```

Install a backend extra when needed, for example `python -m pip install '.[mace]'`
or `python -m pip install '.[nep]'`. See [setup.py](setup.py) for the extras and
their version constraints. Provide potential parameter files or neural model
weights separately where the selected example requires them.

## Quick start

Run the two-atom argon example with the built-in Lennard–Jones potential.

```sh
cd examples/single_point_Ar
canvas --run task.in --validate-only
canvas --run task.in --result-file result.json
```

The expected total energy is approximately `-0.0079759893 eV`.
The same example includes a JSON request and a Python driver.
See the [argon example](examples/single_point_Ar/README.md) for the analytical
reference and execution details.

## Calculations and examples

| Area | Representative capabilities | Example |
| --- | --- | --- |
| Structure and mechanics | Relaxation, structure search, equations of state, elastic constants, tensile response and fracture | [Al equation of state](examples/eos_Al/README.md) |
| Lattice dynamics and heat transport | Harmonic phonons, vibrational DOS, unfolding, anharmonic scattering and phonon BTE | [Phonon response](examples/phonon_response/README.md) |
| Thermodynamics | Quasi-harmonic properties, phase stability and free-energy analysis | [Si quasi-harmonic approximation](examples/qha_Si/README.md) |
| Sampling and dynamics | MD, Monte Carlo, radial distribution functions, diffusion and velocity spectra | [Ar molecular dynamics](examples/md_Ar/README.md) |
| Defects and interfaces | Formation and migration energies, interfacial adhesion, segregation and stacking faults | [Point defects](examples/defect/README.md) |
| Potential development and automation | Model training, active learning and dependent calculations | [NEP training](examples/train_nep/README.md) and [Ar relaxation to MD](examples/workflow_serial_md_Ar/README.md) |

Browse the [example index](examples/README.md) for inputs, model requirements
and reference checks.

## Interfaces

CANVAS accepts direct command-line flags, INI inputs, JSON requests, Python
calls and Model Context Protocol (MCP) requests. Use `canvas --list-tasks` to
discover operations and `canvas --task single_point --help` for task-specific
options. The [CLI and Python guide](src/cli/README.md) shows the five routes for
the same calculation.

## License

CANVAS-authored code is licensed under the GNU General Public License,
version 3 only (`GPL-3.0-only`). See [LICENSE](LICENSE).

Bundled third-party components retain their original license terms and
notices. See the bundled notices for [MACE](src/potentials/mace_core/LICENSE.md),
[CHGNet](src/potentials/networks/chgnet/LICENSE.txt),
[MatterSim](src/potentials/networks/mattersim/LICENSE.txt),
[ORB](src/potentials/networks/orb_models/LICENSE.txt), and
[SevenNet](src/potentials/networks/sevenn/LICENSE.txt). Separately obtained
model weights and potential parameter files are subject to their own terms.
