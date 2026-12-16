# Li insertion and temperature series

Run `canvas --run task.in` from this directory with CANVAS installed.
Alternatively use `canvas --run task.json`. No model or POSCAR is needed.
These are constructed data for checking units, not experimental inputs.

Open `sample_battery.json` and `sample_voltage.pdf`. The half-loaded
state lies above the envelope. Expect plateaus at 3 and 1 V, mean 2 V,
470.696894 mAh/g on the fully loaded mass basis and 20% final expansion.
The tracer activation energy is 0.238106 eV. If the metal energy is
missing, supply the per-atom value computed with the same Hamiltonian.

See the [definitions and limitations](../../src/battery/README.md).
