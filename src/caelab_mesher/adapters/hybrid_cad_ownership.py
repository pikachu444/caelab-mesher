"""Prove redundant lower-dimensional STEP/BREP representations against solid topology."""
import math

from .gmsh_worker import _entity_closure
from ..errors import PrepError


def _require_owned(condition, message):
    if not condition:
        raise PrepError("invalid_cad_ownership", message)


def _remove(occ, entities):
    for dimension in (3, 2, 1, 0):
        selected = [entity for entity in entities if entity[0] == dimension]
        if selected:
            occ.remove(selected, recursive=False)


def _same_trim(occ, left, right, before):
    # A common point/distance cannot prove equal curves or surfaces. OCCT
    # intersects copies of the trimmed entities; the common length or area
    # must cover the complete measure of *both* originals.
    try:
        a, b = occ.copy([left, right])
        common, _ = occ.intersect([a], [b])
        measure = math.fsum(occ.getMass(*part) for part in common if part[0] == left[0])
        return measure > 0 and all(math.isclose(measure, occ.getMass(*part), rel_tol=1e-9)
                                   for part in (left, right))
    finally:
        _remove(occ, set(occ.getEntities()) - before)


def certify_boundary_aliases(gmsh, solids, adaptive):
    model = gmsh.model
    occ = model.occ
    owned = set().union(*(_entity_closure(gmsh, solid) for solid in solids))
    original = set(occ.getEntities())
    free = sorted(e for e in original if e[0] < 3 and e not in owned)
    if not free:
        return []
    message = 'The CAD input contains unowned faces, curves or points.'
    _require_owned(adaptive, message)
    _require_owned(owned, message)
    bounds = {e: model.getBoundingBox(*e) for e in owned if e[0] < 3}
    extent = max(abs(v) for box in bounds.values() for v in box)
    tolerance = max(1e-7, 64 * math.ulp(extent))
    def boundary(entity):
        return set((d, abs(i)) for d, i in model.getBoundary([entity], combined=False, oriented=False))
    aliases = {}
    record = []
    for entity in free:  # ascending dimensions: verify endpoints before curves, curves before faces
        dimension, source_tag = entity
        box = model.getBoundingBox(*entity)
        candidates = [e for e, other_box in bounds.items() if e[0] == dimension and
                      max(abs(a-b) for a, b in zip(box, other_box)) <= tolerance]
        if dimension == 0:
            matches = [e for e in candidates if math.dist(model.getValue(*entity, []),
                                                           model.getValue(*e, [])) <= tolerance]
        else:
            lower = {aliases.get(e, e) for e in boundary(entity)}
            matches = [e for e in candidates if boundary(e) == lower and _same_trim(occ, entity, e, original)]
        _require_owned(len(matches) == 1, f'{message} Entity {dimension}:{source_tag} has {len(matches)} '
                'verified equivalents in the solid boundary.')
        owner = aliases[entity] = matches[0]
        record.append(dict(dimension=dimension, source_tag=source_tag, boundary_tag=owner[1],
                           source_name=model.getEntityName(*entity)))
    # Keep the captured input untouched. Only verified extra representations
    # are removed from the in-memory meshing model, with their mapping saved.
    _remove(occ, free)
    occ.synchronize()
    _require_owned(set(occ.getEntities()) == original - set(free), 'CAD alias cleanup changed owned topology.')
    return record
