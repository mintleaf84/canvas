"""Independent analytic regressions for phonon unfolding (no MACE required).

Run: python -B src/tests/test_unfolding.py -v
Set CANVAS_TEST_INSTALLED=1 to use an installed wheel instead of the checkout.
Periodic defect input: keep the IFC container intact and pass the ideal host as
PhononUnfoldingEngine(fc_data=periodic_fc, reference_primitive=host, params=...).
The IFC primitive is the actual defect motif; its displacement supercell must
be large enough to resolve the retained interaction range.
"""
from __future__ import annotations
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import unittest
import warnings

import numpy as np

SRC = Path(__file__).resolve().parents[1]
if os.environ.get("CANVAS_TEST_INSTALLED") != "1":
    spec = importlib.util.spec_from_file_location('canvas', SRC/'__init__.py', submodule_search_locations=[str(SRC)])
    module = importlib.util.module_from_spec(spec)
    sys.modules['canvas'] = module
    spec.loader.exec_module(module)

from canvas.core.structure import Structure
from canvas.core.builder import StructureBuilder
from canvas.core.selector import AtomGroup
from canvas.constants import EV_AMU_ANG2_TO_THZ
from canvas.phonon.force_constants import StrictForceConstants
from canvas.unfolding.mapper import UnfoldingMapper, get_commensurate_points
from canvas.unfolding.projector import UnfoldingProjector
from canvas.unfolding.dynmat import SupercellDynamicalMatrixSolver
from canvas.unfolding.engine import PhononUnfoldingEngine
from canvas.unfolding.schema import phonon_extraction_params
from canvas.unfolding.verification import UnfoldingVerificationSuite


def host():
    return Structure(lattice=np.diag([2., 8., 8.]), coords=[[0, 0, 0]], species=['Si'])


def blank_fc(primitive, matrix):
    matrix = np.asarray(matrix)
    if matrix.shape == (3,):
        matrix = np.diag(matrix)
    sc, indices, shifts = StructureBuilder.make_supercell(primitive, matrix)
    return StrictForceConstants(primitive, sc, matrix, indices, shifts,
                               np.zeros((primitive.num_atoms, 3, sc.num_atoms, 3)))


def host_chain(cells=3):
    fc = blank_fc(host(), [cells, 1, 1])
    for j, shift in enumerate(fc.r_lattice_shifts):
        length = np.linalg.norm(shift)
        value = 2 if length < 1e-10 else (-1 if abs(length-2) < 1e-10 else 0)
        fc.ifc[0, :, j, :] = value*np.eye(3)
    return fc


def periodic_pair(host_cells=2, elements=('Si', 'Ge')):
    """Two sites connected by intra-cell and boundary springs, each stiffness I.

    IFC blocks are assembled from explicitly specified Bravais translations,
    independently of the unfolding implementation or shortest-image heuristics.
    host_cells=3 leaves one vacant host site in each period.
    """
    motif = Structure(lattice=np.diag([2.*host_cells, 8., 8.]),
                      coords=[[0,0,0], [1/host_cells,0,0]], species=list(elements))
    fc = blank_fc(motif, [3, 1, 1])
    length = motif.lattice[0,0]
    for a in range(2):
        for j, (b, R) in enumerate(zip(fc.prim_indices, fc.r_lattice_shifts)):
            if a == b and np.linalg.norm(R) < 1e-10:
                fc.ifc[a,:,j,:] = 2*np.eye(3)
            elif a != b and (abs(R[0]) < 1e-10 or
                             abs(R[0] - (-length if a == 0 else length)) < 1e-10):
                fc.ifc[a,:,j,:] = -np.eye(3)
    return fc


def pair_oracle(motif, k):
    m0,m1 = motif.masses
    off = -(1+np.exp(-1j*k[0]*motif.lattice[0,0])) / np.sqrt(m0*m1)
    return np.kron(np.array([[2/m0, off], [off.conjugate(), 2/m1]]), np.eye(3))


def squared_frequencies(freqs):
    return np.sign(freqs)*(freqs/EV_AMU_ANG2_TO_THZ)**2


class MapperTests(unittest.TestCase):
    def test_nondiagonal_folding_cartesian_reconstruction(self):
        for matrix in ([[2,1,0],[0,2,0],[0,0,1]],
                       [[1,2,0],[0,-3,1],[0,0,1]], [[1,9,0],[0,1,0],[0,0,1]]):
            mapper = UnfoldingMapper(blank_fc(host(), matrix))
            for q in np.random.default_rng(19).uniform(-2,2,(15,3)):
                k,g = mapper.fold_qpoint(q)
                residual = (k@mapper.supercell.reciprocal_lattice +
                            g@mapper.primitive.reciprocal_lattice -
                            q@mapper.primitive.reciprocal_lattice) @ np.linalg.inv(mapper.primitive.reciprocal_lattice)
                np.testing.assert_allclose(residual-np.rint(residual), 0, atol=1e-12)

    def test_exact_quotient_and_characters(self):
        for matrix in (np.diag([7,1,1]), np.array([[3,2,0],[0,5,1],[0,0,-1]])):
            mapper = UnfoldingMapper(blank_fc(host(), matrix))
            g = get_commensurate_points(matrix)
            np.testing.assert_allclose(g@matrix.T, np.rint(g@matrix.T), atol=1e-12)
            fourier = np.exp(2j*np.pi*(mapper.trans_p@g.T))/np.sqrt(len(g))
            np.testing.assert_allclose(fourier.conj().T@fourier, np.eye(len(g)), atol=1e-12)

    def test_reject_invalid_expansion(self):
        fc = blank_fc(host(), [2,1,1])
        for matrix in (np.diag([2.2,1,1]), np.diag([3,1,1]), np.zeros((3,3))):
            with self.assertRaises(ValueError):
                UnfoldingMapper(fc, matrix)

    def test_global_assignment_avoids_false_vacancy(self):
        primitive=Structure(lattice=np.diag([1.,8.,8.]),coords=[[0,0,0]],species=['Si'])
        fc=blank_fc(primitive,[3,1,1])
        fc.supercell.frac_coords[:,0]=np.array([.4,-.5,2])/3
        mapper=UnfoldingMapper(fc,defect_tol=.65)
        self.assertEqual(mapper.vacancy_sites,[])
        self.assertEqual(mapper.interstitial_indices,[])
        self.assertEqual(sorted(mapper.ideal_site_map[:,0]),[0,1,2])

    def test_skew_cell_matching_uses_cartesian_minimum_image(self):
        primitive=Structure(lattice=[[2,0,0],[1.9,.2,0],[0,0,8]],
                            coords=[[0,0,0]],species=['Si'])
        fc=blank_fc(primitive,[1,1,1])
        fc.supercell.frac_coords[0]=[.49,.49,0]
        mapper=UnfoldingMapper(fc,defect_tol=.2)
        self.assertEqual(mapper.vacancy_sites,[])
        self.assertEqual(mapper.interstitial_indices,[])
        self.assertTrue(mapper.relaxed_indices)

    def test_site_matching_does_not_wrap_open_axis(self):
        p = Structure(lattice=np.diag([4., 4., 2.]), coords=[[0, 0, .05]],
                      species=['Si'], pbc=(True, True, False))
        fc = blank_fc(p, [2, 1, 1])
        positions = fc.supercell.frac_coords.copy()
        positions[1, 2] = .95
        fc.supercell.frac_coords = positions
        mapper = UnfoldingMapper(fc, defect_tol=.5)
        self.assertEqual(len(mapper.vacancy_sites), 1)
        self.assertEqual(mapper.interstitial_indices, [1])

    def test_substitution_detected(self):
        fc = host_chain(); fc.supercell.elements[0]='Ge'
        mapper = UnfoldingMapper(fc)
        self.assertTrue(mapper.is_defective)
        self.assertEqual(mapper.substitution_indices, [0])


class ProjectionTests(unittest.TestCase):
    def test_one_vacancy_two_sites(self):
        fc = blank_fc(host(), [2,1,1])
        fc.supercell = Structure(lattice=fc.supercell.lattice, coords=[[0,0,0]], species=['Si'])
        mapper=UnfoldingMapper(fc); projector=UnfoldingProjector(mapper)
        weights=np.array([projector.compute_weights(g,np.eye(3))[0] for g in mapper.commensurate_points])
        np.testing.assert_allclose(weights, .5)
        np.testing.assert_allclose(weights.sum(axis=0), 1)

    def test_random_vacancy_modes_and_channels(self):
        fc=blank_fc(host(), [5,1,1])
        fc.supercell=Structure(lattice=fc.supercell.lattice,
                              coords=[[0,0,0],[.4,0,0],[.8,0,0]], species=['Si']*3)
        mapper=UnfoldingMapper(fc); projector=UnfoldingProjector(mapper)
        rng=np.random.default_rng(23); v=np.linalg.qr(rng.normal(size=(9,9))+1j*rng.normal(size=(9,9)))[0]
        groups=[AtomGroup(label='first', indices=np.array([0]), mask=np.array([True,False,False])),
                AtomGroup(label='rest', indices=np.array([1,2]), mask=np.array([False,True,True]))]
        all_w=[]
        for g in mapper.commensurate_points:
            w,part=projector.compute_weights(g,v,groups,weight_tol=.99)
            # Independent direct plane-wave projection using occupied positions.
            phase=np.exp(-2j*np.pi*(fc.supercell.cartesian_coords@np.linalg.inv(host().lattice)@g))
            amplitude=np.einsum('i,iam->am',phase,v.reshape(3,3,9))/np.sqrt(5)
            np.testing.assert_allclose(w,np.sum(abs(amplitude)**2,axis=0),atol=1e-12)
            np.testing.assert_allclose(part.sum(axis=0),w,atol=1e-12)
            self.assertTrue(np.all(part>=0))
            self.assertAlmostEqual(w.sum(),9/5)
            all_w.append(w)
        np.testing.assert_allclose(np.sum(all_w,axis=0),1,atol=1e-12)

    def test_interstitial_auxiliary_orbit_completeness(self):
        fc=blank_fc(host(),[2,1,1])
        fc.supercell=Structure(lattice=fc.supercell.lattice,
                              coords=[[0,0,0],[.5,0,0],[.25,.3,0]],species=['Si']*3)
        mapper=UnfoldingMapper(fc); p=UnfoldingProjector(mapper)
        self.assertEqual(mapper.interstitial_indices,[2])
        w=np.array([p.compute_weights(g,np.eye(9))[0] for g in mapper.commensurate_points])
        np.testing.assert_allclose(w.sum(axis=0),1)
        np.testing.assert_allclose(w[:,6:],.5)

    def test_relaxation_keeps_topological_orbits(self):
        fc=blank_fc(host(),[3,1,1])
        fc.supercell.frac_coords[:,0]+=[.01,-.015,.02]
        mapper=UnfoldingMapper(fc)
        self.assertTrue(mapper.relaxed_indices)
        for row in mapper.index_map:
            self.assertEqual(sorted(row),[0,1,2])


class DynamicalMatrixTests(unittest.TestCase):
    def test_pristine_chain_frequencies_and_weights(self):
        fc=host_chain(); m=UnfoldingMapper(fc); s=SupercellDynamicalMatrixSolver(m); p=UnfoldingProjector(m)
        for qx in [.07,.21,.43]:
            q=np.array([qx,0,0]); k,g=m.fold_qpoint(q)
            f,v=s.solve(k@m.supercell.reciprocal_lattice);w,_=p.compute_weights(g,v)
            expected=(2-2*np.cos(2*np.pi*qx))/host().masses[0]
            np.testing.assert_allclose(squared_frequencies(f[w>.9]),expected,atol=1e-12)
            self.assertAlmostEqual(w.sum(),3)

    def test_nondiagonal_pristine_chain_reconstruction(self):
        fc=blank_fc(host(),[[3,1,0],[0,2,0],[0,0,1]])
        inv_sc=np.linalg.inv(fc.supercell.lattice)
        for shift,value in [(np.zeros(3),2), (np.array([2,0,0]),-1), (np.array([-2,0,0]),-1)]:
            delta=(fc.r_lattice_shifts-shift)@inv_sc
            candidates=np.flatnonzero(np.max(abs(delta-np.rint(delta)),axis=1)<1e-10)
            self.assertEqual(len(candidates),1)
            fc.ifc[0,:,candidates[0],:]+=value*np.eye(3)
        mapper=UnfoldingMapper(fc); solver=SupercellDynamicalMatrixSolver(mapper)
        projector=UnfoldingProjector(mapper)
        for q in [np.array([.17,.21,.08]),np.array([.41,-.13,0])]:
            k,g=mapper.fold_qpoint(q);f,v=solver.solve(k@mapper.supercell.reciprocal_lattice)
            w,_=projector.compute_weights(g,v)
            np.testing.assert_allclose(squared_frequencies(f[w>.9]),
                                       (2-2*np.cos(2*np.pi*q[0]))/host().masses[0],atol=1e-12)
            self.assertAlmostEqual(w.sum(),3)

    def test_mass_substitution_matches_periodic_chain(self):
        fc=host_chain();fc.supercell.elements[0]='Ge'
        mapper=UnfoldingMapper(fc)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always');solver=SupercellDynamicalMatrixSolver(mapper)
        self.assertTrue(any('mass-only' in str(w.message) for w in captured))
        k=np.array([.23,0,0])@fc.supercell.reciprocal_lattice
        # Build a 3-site periodic chain directly using directed nearest bonds.
        coords=fc.supercell.cartesian_coords[:,0]; length=fc.supercell.lattice[0,0]
        h=np.zeros((3,3),complex)
        for i in range(3):
            for step in [-2,2]:
                target=coords[i]+step
                for j in range(3):
                    image=(target-coords[j])/length
                    if abs(image-round(image))<1e-10:
                        h[i,i]+=1;h[i,j]-=np.exp(1j*k[0]*round(image)*length)
        h/=np.sqrt(np.outer(fc.supercell.masses,fc.supercell.masses))
        expected=np.repeat(np.linalg.eigvalsh(h),3)
        f,_=solver.solve(k)
        np.testing.assert_allclose(squared_frequencies(f),expected,atol=1e-12)
        pristine=SupercellDynamicalMatrixSolver(UnfoldingMapper(host_chain()))
        self.assertGreater(np.max(abs(f-pristine.solve(k)[0])),.01)

    def test_periodic_defect_matrix_weights_and_frequencies(self):
        for cells in [2,3]:
            fc=periodic_pair(cells)
            mapper=UnfoldingMapper(fc,reference_primitive=host())
            solver=SupercellDynamicalMatrixSolver(mapper)
            projector=UnfoldingProjector(mapper)
            self.assertEqual(mapper.num_sc,2)
            for kf in [.0,.17,.39,.5]:
                k=np.array([kf,0,0])@mapper.supercell.reciprocal_lattice
                conventional=pair_oracle(fc.primitive,k)
                gauge=np.repeat(np.exp(-1j*(mapper.lattice_shifts_cart@k)),3)
                expected=gauge[:,None]*conventional*gauge.conj()[None,:]
                np.testing.assert_allclose(solver.build_matrix(k),expected,atol=1e-12)
                f,v=solver.solve(k)
                np.testing.assert_allclose(squared_frequencies(f),np.linalg.eigvalsh(conventional),atol=1e-12)
                e_cell=gauge.conj()[:,None]*v
                summed=np.zeros(6)
                for g in mapper.commensurate_points:
                    # q=K+G, independently project actual cell-gauge eigenvectors.
                    q=k+g@host().reciprocal_lattice
                    phase=np.exp(-1j*(fc.primitive.cartesian_coords@q))
                    amp=np.einsum('i,iam->am',phase,e_cell.reshape(2,3,6))/np.sqrt(cells)
                    w,_=projector.compute_weights(g,v)
                    np.testing.assert_allclose(w,np.sum(abs(amp)**2,axis=0),atol=1e-12)
                    summed+=w
                np.testing.assert_allclose(summed,1,atol=1e-12)

    def test_gamma_hessian_fails_at_nonzero_k(self):
        fc=blank_fc(host(),[2,1,1]);fc.ifc=np.zeros((2,3,2,3))
        for i in range(2):
            fc.ifc[i,:,i,:]=2*np.eye(3);fc.ifc[i,:,1-i,:]=-2*np.eye(3)
        solver=SupercellDynamicalMatrixSolver(UnfoldingMapper(fc))
        f,_=solver.solve(np.zeros(3))
        np.testing.assert_allclose(squared_frequencies(f)*host().masses[0],[0,0,0,4,4,4],atol=1e-12)
        with self.assertRaisesRegex(ValueError,'Gamma-only'):
            solver.solve(np.array([.25,0,0])@fc.supercell.reciprocal_lattice)

    def test_reference_host_ifc_rejects_invented_vacancy_couplings(self):
        fc=host_chain();fc.supercell=Structure(lattice=fc.supercell.lattice,
                                              coords=fc.supercell.frac_coords[:2],species=['Si']*2)
        with self.assertRaisesRegex(ValueError,'Host compact IFCs'):
            SupercellDynamicalMatrixSolver(UnfoldingMapper(fc))

    def test_engine_periodic_contract_and_certification(self):
        fc=periodic_pair(3)
        original_ifc=fc.ifc.copy(); original_primitive=fc.primitive
        engine=PhononUnfoldingEngine(fc,params={'calculate_dos':False},reference_primitive=host())
        self.assertEqual(engine.solver.dim_sc,6)
        with contextlib.redirect_stdout(io.StringIO()):
            engine._run_diagnostic_audit()
        np.testing.assert_array_equal(fc.ifc,original_ifc)
        self.assertIs(fc.primitive,original_primitive)

    def test_solver_retains_selected_ifc2_constraints(self):
        fc = host_chain()
        fc.ifc[0, 0, 0, 0] += .2
        raw = fc.ifc.copy()
        for params in ({"asr_type": "none"}, {"enforce_asr": False}):
            with self.subTest(params=params):
                engine = PhononUnfoldingEngine(fc, params)
                self.assertEqual(phonon_extraction_params(params)["asr_type"], "none")
                np.testing.assert_array_equal(engine.solver.prim_solver.fc.ifc, raw)
        engine = PhononUnfoldingEngine(fc, {"asr": "stress_free"})
        self.assertEqual(phonon_extraction_params({"asr": "stress_free"})["asr_type"], "stress_free")
        fc.apply_asr("stress_free")
        np.testing.assert_allclose(engine.solver.prim_solver.fc.ifc, fc.ifc, atol=1e-13)

    def test_slab_dos_covers_mesh_extrema_and_conserves_states(self):
        p = Structure(lattice=np.diag([2., 4., 8.]), coords=[[0, 0, 0]],
                      species=['Si'], pbc=(True, True, False))
        fc = blank_fc(p, [2, 2, 1])
        for method in ("gaussian", "tetrahedron"):
            with self.subTest(method=method), contextlib.redirect_stdout(io.StringIO()):
                engine = PhononUnfoldingEngine(fc, {"dos_method": method, "qpoint_mesh": [8, 8, 1]})
                dimension = engine.solver.dim_sc

                def solve(k):
                    self.assertAlmostEqual(k[2], 0.0, places=12)
                    return np.linspace(5, 12, dimension) + np.cos(4*k[0]), np.eye(dimension)

                engine.solver.solve = solve
                omega, dos, pdos, _, _ = engine._compute_unfolded_dos(np.linspace(0, 3, 100))
                self.assertGreater(omega[-1], 13.)
                self.assertAlmostEqual(np.sum(.5*(dos[1:]+dos[:-1])*np.diff(omega)), 3, delta=.015)
                np.testing.assert_allclose(pdos.sum(axis=1), dos, atol=1e-10)

    def test_periodic_workflow_dos_and_report(self):
        fc=periodic_pair(3)
        with tempfile.TemporaryDirectory(prefix='canvas-unfolding-') as directory:
            prefix=str(Path(directory)/'vacancy')
            engine=PhononUnfoldingEngine(fc, params={
                'output_prefix':prefix,'calculate_dos':True,'dos_method':'gaussian',
                'qpoint_mesh':[4,4,4], 'omega_points':700,
                'dos_smearing':.04, 'select_species':'Ge ; Si'}, reference_primitive=host())
            with contextlib.redirect_stdout(io.StringIO()), patch(
                    'canvas.unfolding.result.UnfoldingResult.plot_both'):
                result=engine.run([('G',np.zeros(3),'X',np.array([.5,0,0]),9)])
            self.assertEqual(result.freqs.shape,(9,6))
            self.assertEqual(len(result.q_path_dist),9)
            np.testing.assert_allclose(result.partial_weights.sum(axis=0),result.weights,atol=1e-12)
            np.testing.assert_allclose(result.weights.sum(axis=1),2,atol=1e-12)
            self.assertAlmostEqual(np.sum(.5*(result.total_dos[1:]+result.total_dos[:-1])*np.diff(result.dos_omega)),2,places=5)
            np.testing.assert_allclose(result.pdos_channels.sum(axis=1),result.total_dos,atol=1e-12)
            report=Path(prefix+'_phonon_unfolding_report.txt').read_text()
            self.assertIn('Primitive Atoms (N_pc)   : 1',report)
            self.assertIn('Supercell Atoms (N_sc)   : 2',report)
            self.assertIn('actual-atom participation',report)

    def test_default_tetrahedron_dos_normalization(self):
        engine=PhononUnfoldingEngine(periodic_pair(3), params={
            'calculate_dos':True,'qpoint_mesh':[4,4,4]}, reference_primitive=host())
        with contextlib.redirect_stdout(io.StringIO()):
            omega,dos,pdos,labels,zpe=engine._compute_unfolded_dos(np.linspace(-1.5,7,4800))
        integral=np.sum(.5*(dos[1:]+dos[:-1])*np.diff(omega))
        self.assertAlmostEqual(integral,2,places=3)
        np.testing.assert_allclose(pdos.sum(axis=1),dos,atol=1e-10)

    def test_sampling_identity_cannot_bypass_gamma_guard(self):
        motif=periodic_pair().primitive
        fc=blank_fc(motif,[1,1,1])
        mapper=UnfoldingMapper(fc,reference_primitive=host())
        solver=SupercellDynamicalMatrixSolver(mapper)
        with self.assertRaisesRegex(ValueError,'Gamma-only'):
            solver.solve(np.array([.2,0,0]))

    def test_audit_rejects_corrupted_weights(self):
        engine=PhononUnfoldingEngine(host_chain(),params={'calculate_dos':False})
        real=engine.projector.compute_weights
        engine.projector.compute_weights=lambda *args,**kwargs:(real(*args,**kwargs)[0]*.5,None)
        with self.assertRaisesRegex(ValueError,'trace'):
            engine._run_diagnostic_audit()


class CachedSiliconUnfoldingTests(unittest.TestCase):
    def test_user_silicon_checkpoint(self):
        checkpoint = SRC.parent / "examples/phonon_Si/checkpoint.json"
        if not checkpoint.exists():
            checkpoint = (
                SRC.parent / "benchmark/tutorial_runs/phonon_Si/run01/phonon"
                / "checkpoint.json"
            )
        if not checkpoint.exists():
            self.skipTest('User Si checkpoint is not present')
        data=json.loads(checkpoint.read_text())
        ifc_data=data.get('engine_state',{}).get('ifc')
        if ifc_data is None:
            self.skipTest('Si checkpoint has no complete IFC')
        geometry = dict(data["primitive"])
        if "species" not in geometry:
            geometry["species"] = geometry.pop("elements")
        if "coords" not in geometry:
            geometry["coords"] = geometry.pop("frac_coords")
        primitive = Structure(**geometry)
        matrix=np.array(data['supercell_matrix'])
        sc,indices,shifts=StructureBuilder.make_supercell(primitive,matrix)
        fc=StrictForceConstants(primitive,sc,matrix,indices,shifts,np.asarray(ifc_data))
        mapper=UnfoldingMapper(fc)
        solver=SupercellDynamicalMatrixSolver(mapper)
        projector=UnfoldingProjector(mapper)
        for q in [np.array([.00893,0,.00893]),np.array([.26531]*3),np.zeros(3)]:
            k,g=mapper.fold_qpoint(q);f,v=solver.solve(k@sc.reciprocal_lattice)
            w,_=projector.compute_weights(g,v)
            target,_=solver.prim_solver.solve_eigenvalues(q@primitive.reciprocal_lattice)
            np.testing.assert_allclose(np.sort(f[w>.9]),target,atol=1e-5)
            self.assertAlmostEqual(w.sum(),6,places=8)


if __name__=='__main__':
    unittest.main()
