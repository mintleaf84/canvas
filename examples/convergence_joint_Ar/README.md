# Argon joint stiffness scan

From this directory run `canvas --run task.in` twice. The equivalent JSON
input is `task.json`. The first run fits C11 (GPa) at two strain amplitudes
and two strain counts. The second reuses four completed observations.

Read `sample_convergence.json` and `sample_recommended.in`. The latter is
a SOEC section to combine with the original structure and LJ potential.
For this small demonstration the recommended strain is 0.003 with four
points. Increase the grid and stable window for a production study.
