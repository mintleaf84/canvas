# Umbrella reweighting

From this folder run `canvas --run task.in` or `canvas --run task.json`.
The installed package needs no external calculator. Inspect
`sample_free_energy.json` and `sample_pmf.pdf`. Two symmetric harmonic
biases have equal free energies and the four bin probabilities sum to
one. This deliberately tiny input checks data handling only. The
asymmetry of the histogram reflects coarse bins and samples on their edges.

For a sampled harmonic example run `canvas --run harmonic.in`.
See the [estimator guide](../../src/free_energy/README.md).
