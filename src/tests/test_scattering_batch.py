"""Compare batched IFC3 vertices to explicit joint-image sums."""
import unittest

import numpy as np

from canvas.anharmonic.scattering import ThreePhononScatteringEngine
from canvas.core.builder import StructureBuilder
from canvas.core.structure import Structure
from canvas.phonon.force_constants import StrictForceConstants


class ScatteringBatchTests(unittest.TestCase):
    def test_joint_phases_multiple_sites_and_repeated_partners(self):
        p = Structure(np.diag([2., 7., 8.]), ["Al", "Cu"], [[0,0,0], [.3,.1,.1]])
        sc, idx, shifts = StructureBuilder.make_supercell(p, [2,1,1])
        fc = StrictForceConstants(p, sc, np.diag([2,1,1]), idx, shifts, np.zeros((2,3,4,3)))
        rng = np.random.default_rng(17)
        tensor = rng.normal(size=(2,3,4,3,4,3))
        engine = ThreePhononScatteringEngine(fc, tensor, idx, shifts, sc)
        engine._precompute_ws_phase_table(rng.normal(size=(5,3)))
        first = np.array([3, 0, 2, 4, 3])
        second = np.array([2, 1, 2, 0, 2])
        actual = engine._fourier_batch(first, second)
        expected = np.zeros_like(actual)
        for m, (q1, q2) in enumerate(zip(first, second)):
            for image, block in enumerate(engine._joint_blocks):
                phase = (engine._joint_phase_k[q1, image] * engine._joint_phase_i[q2, image]
                         * engine._joint_weights[image])
                j = engine.active_j[block]
                k = engine.active_kp[block]
                i = engine.active_ip[block]
                expected[m,j,:,k,:,i,:] += phase * engine.active_phi_mw[block]
        np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-13)
