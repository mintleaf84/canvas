"""Minimum-size representatives of generated models, with verified site decoration.

The older input-order deduplicate_structures API retains its original contract.
This policy is for finite generator candidate lists, not an exhaustive prototype
search. Inputs and their arrays/history are never modified.
"""
import numpy as np
from canvas.geometry.geometry.structure_matching import match_structures
from canvas.geometry.geometry.lowdim_structure_matching import periodic_mask
from canvas.geometry.geometry.cell_geometry import CellGeometry

_VECTOR_FIELDS = {'forces','force','velocities','velocity','mag_moments','magmom','magmoms'}
_TENSOR_FIELDS = {'stress','stresses','virial','virials'}


def _roles(model, extra):
    """Refine assignment by static decorations; physical fields are checked after rotation."""
    if extra is not None and (len(extra)!=model.num_atoms or any(not isinstance(v,str) for v in extra)):
        raise ValueError('Component roles require one string per site.')
    roles=[repr('' if extra is None else extra[i]) for i in range(model.num_atoms)]
    for name,value in sorted(model.site_properties.items()):
        if (name in _VECTOR_FIELDS and value.shape==(model.num_atoms,3)) or (name in _TENSOR_FIELDS and value.shape==(model.num_atoms,3,3)):
            continue
        for i in range(model.num_atoms):roles[i]+=repr((name,np.asarray(value[i]).tolist()))
    return roles


def _decorated(first,second,result):
    """Check actual mapped source rows after the candidate proper rotation.

    For common cells, mapping indexes expanded rows; source indices recover the
    original property rows. No expanded property arrays or coordinate copies are
    needed. A failed decoration check retains the candidate as unresolved.
    """
    if first.site_properties.keys()!=second.site_properties.keys():return False
    rotated=second.copy()
    CellGeometry._rotate_properties(rotated,np.asarray(result['rotation']))
    mapping=np.asarray(result['mapping'],dtype=int)
    common=result.get('common_cell')
    a=np.arange(first.num_atoms) if common is None else np.asarray(common['first_source_indices'],dtype=int)
    b=mapping if common is None else np.asarray(common['second_source_indices'],dtype=int)[mapping]
    for name,left in first.site_properties.items():
        right=rotated.site_properties[name]
        if left.shape[1:]!=right.shape[1:]:return False
        if left.dtype.kind in 'biufc' and right.dtype.kind in 'biufc':
            if not np.allclose(left[a],right[b],atol=1e-10,rtol=1e-10,equal_nan=False):return False
        elif not np.array_equal(left[a],right[b]):return False
    return True


def deduplicate_generated_structures(structures, *, periodic='xyz', preserve_orientation=True,
                                     site_roles=None, lattice_tolerance=1e-5, site_tolerance=1e-3,
                                     common_cell_trial_limit=256):
    """Filter candidates by minimum generated atom count and stable input-order ties.

    Args:
        structures: Finite ordered sequence of full-rank core Structures, unchanged.
        periodic: Explicit lattice rows xyz/xy/xz/yz/x/y/z/none or three flags.
        preserve_orientation: Protect a 2D signed normal; default True.
        site_roles: Optional aligned sequences of per-site strings, e.g. A/B.
        lattice_tolerance: Relative row discrepancy; default 1e-5.
        site_tolerance: Maximum actual atomic displacement, Angstrom; default .001.
        common_cell_trial_limit: Expansion pair limit for each partial-PBC comparison.
    Returns:
        dict with unique_indices (minimum-size order), groups (original indices),
        representative_indices (one original representative ID per input), and
        unresolved_indices (retained candidates with an unresolved comparison).
        All IDs are zero-based. No new primitive cell is generated. Only verified
        correspondences including decoration authorize removing a candidate.
    Notes:
        At most 4096 representatives, 200000 cached sites and 50000 pair calls are
        compared. Bounds retain candidates with an unresolved mark. Generic model
        metadata and selection masks do not participate; indexed properties do.
        Alternative decoration-preserving maps may exist after the first geometry
        map fails; such cases are retained, not asserted inequivalent.
    Example:
        report=deduplicate_generated_structures(candidates,periodic='xy')
        retained=[candidates[i] for i in report['unique_indices']]
    """
    values=list(structures);mask=periodic_mask(periodic)
    if not isinstance(preserve_orientation,(bool,np.bool_)):raise ValueError('preserve_orientation must be boolean.')
    if site_roles is not None and len(site_roles)!=len(values):raise ValueError('Role lists must align with candidates.')
    # Validate tolerances even for an empty or single-model list.
    from canvas.geometry.geometry.structure_matching import _validate_tolerances,_validated
    _validate_tolerances(lattice_tolerance,site_tolerance)
    for model in values:_validated(model)
    roles=[_roles(model,None if site_roles is None else site_roles[i]) for i,model in enumerate(values)]
    unique=[];cached=[];groups=[];group_for={};representatives=[-1]*len(values);unresolved=[]
    comparisons=0;sites=0;incomplete=False
    for i in sorted(range(len(values)),key=lambda j:values[j].num_atoms):
        unknown=incomplete;representative=None
        # The pair matcher cannot verify a mapping above its site limit.
        for j in (cached if values[i].num_atoms <= 4096 else ()):
            if comparisons>=50000:unknown=True;incomplete=True;break
            comparisons+=1
            result=match_structures(values[j],values[i],lattice_tolerance,site_tolerance,
                                    periodic=mask,preserve_orientation=preserve_orientation,
                                    first_roles=roles[j],second_roles=roles[i],
                                    _common_cell_trial_limit=common_cell_trial_limit)
            if result['matched']:
                if _decorated(values[j],values[i],result):representative=j;break
                unknown=True
            elif result.get('status')=='inconclusive':unknown=True
        if representative is None:
            representative=i;group_for[i]=len(groups);groups.append([]);unique.append(i)
            if len(cached)<4096 and sites+values[i].num_atoms<=200000 and values[i].num_atoms<=4096:
                cached.append(i);sites+=values[i].num_atoms
            else:incomplete=True;unknown=True
            if unknown:unresolved.append(i)
        representatives[i]=representative;groups[group_for[representative]].append(i)
    return dict(unique_indices=unique,groups=[sorted(group) for group in groups],
                representative_indices=representatives,unresolved_indices=unresolved)
