"""Image completeness, MD ordering and skin reuse across neighbor search paths."""
from itertools import product
import unittest

import numpy as np

from canvas.core.neighborlist import half_neighbors
from canvas.core.structure import Structure
from canvas.md.neighborlist import NeighborList, neighbor_list


class NeighborSearchTests(unittest.TestCase):
    def test_directed_arrays_against_explicit_images(self):
        xyz = np.array([[.2,.1,.4], [1.4,.3,.1], [-.3,.1,.4], [4.9,.2,.4]])
        radii = np.array([.8, .6, .55, .5])
        for cell in (np.diag([5.,6.,7.]), np.diag([1.5,2.,3.]),
                     np.array([[2.,0,0],[1.4,1.5,0],[0,1.,3.]])):
            for flags in product((False, True), repeat=3):
                with self.subTest(cell=cell, pbc=flags):
                    s = Structure(cell, ["Al"]*len(xyz), xyz, True, pbc=flags)
                    i, j, shifts, vectors, distances = neighbor_list("ijSDd", s, radii, True)
                    ranges = [range(-6,7) if f else (0,) for f in flags]
                    images = np.array(list(product(*ranges)))
                    delta = xyz[None, :, None] - xyz[:, None, None] + images @ cell
                    r = np.linalg.norm(delta, axis=-1)
                    a, b, m = np.nonzero(r < (radii[:, None]+radii)[..., None])
                    expected = np.column_stack((a, b, images[m]))
                    actual = np.column_stack((i, j, shifts))
                    order = np.lexsort(actual.T[::-1])
                    np.testing.assert_array_equal(actual[order], expected)
                    np.testing.assert_allclose(vectors[order], delta[a,b,m], atol=1e-13)
                    np.testing.assert_allclose(distances[order], r[a,b,m], atol=1e-13)

    def test_half_order_and_skin(self):
        s = Structure(10*np.eye(3), ["Al"]*3, [[.1,0,0],[9.9,0,0],[.3,0,0]], True)
        nl = NeighborList(.5, bothways=False, skin=.2)
        self.assertTrue(nl.update(s))
        np.testing.assert_equal(nl.get_neighbors(0)[0], [2])
        np.testing.assert_equal(nl.get_neighbors(1)[0], [0,2])
        np.testing.assert_equal(nl.get_neighbors(1)[1], [[1,0,0],[1,0,0]])
        s.cartesian_coords = s.cartesian_coords + [.1,0,0]
        self.assertFalse(nl.update(s))
        s.cartesian_coords = s.cartesian_coords + [.2,0,0]
        self.assertTrue(nl.update(s))
        s.pbc = [False,True,True]
        self.assertTrue(nl.update(s))
        self.assertEqual(len(nl.get_neighbors(1)[0]), 0)

    def test_cutoff_and_self_images(self):
        xyz = [[0.,0.,0.], [2.,0.,0.]]
        cell = np.diag([4.,5.,6.])
        for rc, count in ((2.-1e-9,0), (2.,0), (2.+1e-9,2), (4.01,4)):
            i, j, shifts, dr, r = half_neighbors(xyz, cell, [True]*3, rc)
            self.assertEqual(len(i), count)
            np.testing.assert_allclose(dr, np.asarray(xyz)[j]-np.asarray(xyz)[i]+shifts@cell)
            self.assertTrue(np.all(r < rc))

    def test_empty_structure(self):
        s = Structure(np.eye(3), [], np.empty((0,3)))
        result = neighbor_list("ijSDd", s, 1.)
        self.assertEqual([a.shape for a in result], [(0,), (0,), (0,3), (0,3), (0,)])

    def test_cache_resize_empty_and_changed_radii(self):
        def structure(n):
            return Structure(10*np.eye(3), ["Al"]*n,
                             np.arange(n*3).reshape(n,3)*.02, True)

        nl = NeighborList(1.)
        for n in (1,2,1,0,2):
            self.assertTrue(nl.update(structure(n)))
            self.assertEqual(len(nl.nl.neighbors), n)
            self.assertFalse(nl.update(structure(n)))
            if n:
                np.testing.assert_equal(nl.get_neighbors(0)[0], list(range(1,n)))
        radii = np.array([.01,.01])
        nl = NeighborList(radii, skin=0.)
        nl.update(structure(2))
        self.assertEqual(len(nl.get_neighbors(0)[0]), 0)
        radii[:] = .5
        self.assertTrue(nl.update(structure(2)))
        np.testing.assert_equal(nl.get_neighbors(0)[0], [1])
        with self.assertRaises(ValueError):
            nl.update(structure(1))
        self.assertEqual(nl.nl.nupdates, 2)

    def test_failed_rebuild_preserves_previous_snapshot(self):
        s = Structure(10*np.eye(3), ["Al"]*2, [[0,0,0],[.05,0,0]])
        nl = NeighborList(1.)
        nl.update(s)
        s.lattice[2] = s.lattice[1]
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "independent"):
                nl.update(s)
            self.assertEqual(nl.nl.nupdates, 1)
            np.testing.assert_equal(nl.nl.lattice, 10*np.eye(3))
        s.lattice = 10*np.eye(3)
        self.assertFalse(nl.update(s))
