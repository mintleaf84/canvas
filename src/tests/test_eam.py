"""Analytic and integration tests for the native EAM backend."""

from itertools import product
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from canvas import EAMPotential
from canvas.core.structure import Structure
from canvas.potentials import get_potential


def write_fs(path, alloy=False):
    # F_A=rho, F_B=2rho, density tables in file order (source, receiver).
    grid = np.arange(8.)
    rows = ["synthetic", "synthetic", "synthetic", "2 Al Ni", "8 1 8 1 3"]
    rows += ["13 26.98 4 FCC", " ".join(map(str, grid)), "1 " * 8]
    if not alloy:
        rows += ["2 " * 8]
    rows += ["28 58.69 3.5 FCC", " ".join(map(str, 2*grid)), "3 " * 8]
    if not alloy:
        rows += ["4 " * 8]
    rows += ["0 " * 8, " ".join(map(str, grid * grid)), "0 " * 8]
    path.write_text("\n".join(rows) + "\n")


class EAMTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("CANVAS_EAM_TEST_DIR"))
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"synthetic.eam.fs"
        write_fs(self.path)
        self.pot = EAMPotential(self.path)

    def structure(self, distance=1.5, scale=1, order=("Al", "Ni")):
        return Structure(lattice=10*scale*np.eye(3),
                         coords=[[0,0,0],[distance/10,0,0]], species=list(order))

    def test_fs_density_direction_and_force_and_stress(self):
        structure = self.structure()
        energy, force, stress = self.pot.compute(structure)
        self.assertAlmostEqual(energy, 3+2*2+1.5)
        np.testing.assert_allclose(force, [[1,0,0],[-1,0,0]], atol=1e-14)
        np.testing.assert_allclose(stress, np.diag([.0015,0,0]), atol=1e-14)
        h = 1e-5
        fd = (self.pot.get_energy(self.structure(scale=1+h))
              -self.pot.get_energy(self.structure(scale=1-h)))/(2*h*1000)
        self.assertAlmostEqual(fd, stress[0,0], places=10)

    def test_alloy_and_switches(self):
        path = self.path.with_suffix(".alloy")
        write_fs(path, alloy=True)
        pot = get_potential("eam", model_path=path)
        energy, force, stress = pot.compute(self.structure(order=("Ni", "Al")), False, True)
        self.assertAlmostEqual(energy, 3+2*1+1.5)
        self.assertIsNone(force)
        self.assertIsNotNone(stress)
        self.assertEqual(pot.compute(self.structure(), False, False), (energy, None, None))

    def test_self_images(self):
        s = Structure(lattice=np.diag([2.,10.,10.]), coords=[[0,0,0]], species=["Al"])
        energy, forces, stress = self.pot.compute(s)
        self.assertAlmostEqual(energy, 2.)
        np.testing.assert_array_equal(forces, np.zeros((1,3)))
        np.testing.assert_array_equal(stress, np.zeros((3,3)))

    def test_orthorhombic_neighbors_match_image_enumeration(self):
        for lengths, flags in (([8.,9.,10.], (True,True,True)),
                               ([3.,2.,7.], (True,True,True)),
                               ([2.,7.,8.], (True,False,True)),
                               ([2.,7.,8.], (False,False,False))):
            with self.subTest(lengths=lengths, pbc=flags):
                s = Structure(np.diag(lengths), ["Al"]*4,
                              [[.02,.03,.1],[.97,.98,.12],
                               [1.21,-.12,.24], [.68,.39,.42]])
                s.pbc = flags
                i, j, vectors, radii = self.pot._neighbors(s)
                expected = []
                ranges = [range(-3,4) if flag else (0,) for flag in flags]
                for a,b in product(range(4), repeat=2):
                    for shift in product(*ranges):
                        if a == b and shift == (0,0,0):
                            continue
                        dr = (s.frac_coords[b]-s.frac_coords[a]+shift)*lengths
                        if np.dot(dr, dr) < self.pot.cutoff**2:
                            expected.append((a,b,*dr))
                def ordered(rows):
                    return sorted(tuple(np.round(row, 12)) for row in rows)
                self.assertEqual(ordered(zip(i,j,*vectors.T)), ordered(expected))
                np.testing.assert_allclose(radii, np.linalg.norm(vectors,axis=1))

    def test_neighbors_at_cutoff_and_coincident(self):
        for length in (5., 10.):
            with self.subTest(length=length):
                s = Structure(np.diag([10.,10.,length]), ["Al","Ni"],
                              [[0.,0.,0.],[.3,0.,0.]])
                self.assertEqual(len(self.pot._neighbors(s)[0]), 0)
                s.frac_coords = np.array([[0.,0.,0.],[1.,0.,0.]])
                with self.assertRaisesRegex(ValueError, "Coincident"):
                    self.pot.compute(s)

    def test_open_axis_with_zero_cell_vector(self):
        s = Structure(np.diag([10.,10.,0.]), ["Al","Ni"], [[.1,0,1],[9.2,0,2.2]],
                      coords_are_cartesian=True, pbc=[True,True,False])
        e, force, _ = self.pot.compute(s, compute_stress=False)
        self.assertAlmostEqual(e, 8.5)
        np.testing.assert_allclose(force, [[-.6,0,.8],[.6,0,-.8]], atol=1e-13)
        with self.assertRaisesRegex(ValueError, "volume"):
            self.pot.compute(s)

    def test_cached_pairs_enter_and_leave_cutoff(self):
        s = self.structure(3.1)
        self.assertEqual(self.pot.get_energy(s), 0.)
        cache = self.pot._neighbor_cache
        for delta in (.12, .05, 0.):
            s.cartesian_coords = np.array([[delta,0,0],[3.1-delta,0,0]])
            actual = self.pot.compute(s)
            self.assertIs(cache, self.pot._neighbor_cache)
            for a, b in zip(actual, EAMPotential(self.path).compute(s)):
                np.testing.assert_allclose(a, b, atol=1e-13)
        for change in ("motion", "pbc", "cell", "count"):
            if change == "motion":
                s = self.structure(2.)
            elif change == "pbc":
                s.pbc = [True,True,False]
            elif change == "cell":
                s.lattice[0,0] += .1
            else:
                s = Structure(s.lattice, ["Al"], [[0.,0.,0.]], pbc=s.pbc)
            self.pot.compute(s)
            self.assertIsNot(cache, self.pot._neighbor_cache)
            cache = self.pot._neighbor_cache

    def test_spline_combined_matches_separate(self):
        x = np.array([0.,.3,1.,2.5,6.,7.,8.])
        index = np.zeros(len(x), dtype=int)
        table = self.pot._pair
        lookup = (index, index+1)
        values, slopes = table._value_derivative(lookup, x)
        np.testing.assert_equal(values, table.evaluate(lookup, x))
        np.testing.assert_equal(slopes, table.evaluate(lookup, x, derivative=True))

    def test_checkpoint_and_uncovered_element(self):
        old = self.pot.checkpoint_fingerprint
        self.path.write_text(self.path.read_text().replace("synthetic","updated",1))
        self.assertNotEqual(old, EAMPotential(self.path).checkpoint_fingerprint)
        self.assertEqual(old, self.pot.checkpoint_fingerprint)
        with self.assertRaisesRegex(ValueError, "Cu"):
            self.pot.compute(self.structure(order=("Al", "Cu")))

    def test_funcfl_single_and_mixed(self):
        al = self.path.with_name("Al.eam")
        ni = self.path.with_name("Ni.eam")
        for path, number, charge in ((al,13,1), (ni,28,2)):
            path.write_text(f"synthetic\n{number} 27 4 FCC\n8 1 8 1 3\n"
                            + "0 "*8 + "\n" + f"{charge} "*8 + "\n" + "1 "*8 + "\n")
        conversion = 27.2*.529
        self.assertAlmostEqual(EAMPotential(al).get_energy(self.structure(order=("Al","Al"))),
                               conversion/1.5)
        mixed = EAMPotential({"Al":al,"Ni":ni}, pair_style="eam")
        self.assertAlmostEqual(mixed.get_energy(self.structure()), 2*conversion/1.5)

    def test_ini_json_and_workflow(self):
        from canvas.io.config import from_config
        from canvas.workflow.adapters import calculate

        root = self.path.parent
        potential = {"potential_type": "eam", "potential_file": self.path.name,
                     "pair_style": "eam/fs"}
        ini = root / "task.in"
        ini.write_text("[SYSTEM]\ntask_type = single_point\n[POTENTIAL]\n" +
                       "".join(f"{key} = {value}\n" for key,value in potential.items()))
        manifest = root / "task.json"
        manifest.write_text(json.dumps({"schema_version": "1.0",
                                        "system": {"task_type": "single_point"},
                                        "potential": potential}))
        for path in (ini, manifest):
            configured = from_config(str(path), struct=self.structure())
            self.assertEqual(configured.calculate.potential.model_path, str(self.path))
            self.assertAlmostEqual(configured.calculate.potential.get_energy(configured), 8.5)
        node = {"id": "single", "task_type": "single_point", "potential": potential,
                "resources": {"cpu_cores": 1}}
        result = calculate(node, {"structure": self.structure()}, root, root)
        self.assertAlmostEqual(result["single_point_result"]["energy"], 8.5)

        for missing in (ini, manifest):
            if missing == ini:
                missing.write_text("[SYSTEM]\ntask_type = single_point\n[POTENTIAL]\npotential_type = eam\n")
            else:
                payload = json.loads(missing.read_text())
                del payload["potential"]["potential_file"]
                missing.write_text(json.dumps(payload))
            with self.assertRaises(FileNotFoundError):
                from_config(str(missing), struct=self.structure())

    def test_fd_force_with_periodic_skew_cell(self):
        s = Structure([[4,0,0],[1,6,0],[.2,.5,8]], ["Al","Ni"],
                      [[.02,.23,.33],[.88,.25,.31]])
        _, force, stress = self.pot.compute(s)
        h = 1e-5
        for atom in range(2):
            for axis in range(3):
                energies = []
                for sign in (-1,1):
                    positions = s.cartesian_coords.copy()
                    positions[atom,axis] += sign*h
                    moved = Structure(s.lattice, s.elements, positions,
                                      coords_are_cartesian=True)
                    energies.append(self.pot.get_energy(moved))
                self.assertAlmostEqual(force[atom,axis], (energies[0]-energies[1])/(2*h), places=7)
        self.assertGreater(abs(stress[0,1]), 1e-8)

    def test_cpu_workers(self):
        from canvas.core.execution import force_evaluator

        structures = [self.structure(1.5), self.structure(2.0)]
        expected = [self.pot.get_forces(s) for s in structures]
        with force_evaluator(self.pot, {"cpu_threads": 1, "num_workers": 2}) as evaluate:
            np.testing.assert_allclose(list(evaluate(structures)), expected)

    def test_nonperiodic_and_above_density_limit(self):
        # At r=1.5 this file now has density 20 at each Al site.
        self.path.write_text(self.path.read_text().replace("1 " * 8, "20 " * 8, 1))
        s = Structure(np.eye(3)*10, ["Al","Al"], [[0,0,0],[.15,0,0]], pbc_dimension=0)
        with self.assertWarnsRegex(RuntimeWarning, "Density exceeds"):
            energy, forces, stress = EAMPotential(self.path).compute(s)
        self.assertAlmostEqual(energy, 40)
        np.testing.assert_array_equal(forces, np.zeros((2,3)))
        self.assertIsNone(stress)

    def test_bad_tables(self):
        self.path.write_text("bad\n")
        with self.assertRaisesRegex(ValueError, "synthetic.eam.fs"):
            EAMPotential(self.path)


if __name__ == "__main__":
    unittest.main()
