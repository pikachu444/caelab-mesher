"""CAD tags refer to the conformalized import. All length ratios use its diameter."""
from dataclasses import dataclass
import math

from ._schema import Record, array, finite


def _positive(name, value):
    if not finite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _integer(name, value, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _unique(name, items):
    seen = set()
    for item in items:
        if item in seen:
            raise ValueError(f"Duplicate {name}: {item}")
        seen.add(item)


def _tags(tags):
    if type(tags) is not tuple or not tags:
        raise ValueError("Expected a nonempty tuple of CAD tags")
    for tag in tags:
        _integer("CAD tag", tag, 1)
    _unique("CAD tag", tags)


@dataclass(frozen=True, slots=True)
class EdgeDivisionControl(Record):
    edge_tags: tuple[int, ...]
    divisions: int | None = None
    h_rel: float | None = None
    distribution: str = "uniform"
    bias: float = 1.
    _arrays = {"edge_tags": None}

    def __post_init__(self):
        _tags(self.edge_tags)
        if (self.divisions is None) == (self.h_rel is None):
            raise ValueError("Specify exactly one of divisions and h_rel")
        if self.divisions is not None:
            _integer("divisions", self.divisions, 1)
        else:
            _positive("h_rel", self.h_rel)
        if type(self.distribution) is not str or self.distribution not in ("uniform", "progression", "bump"):
            raise ValueError("Unknown edge distribution")
        _positive("bias", self.bias)
        if self.distribution == "uniform" and self.bias != 1:
            raise ValueError("Uniform spacing requires unit bias")


@dataclass(frozen=True, slots=True)
class EntitySizingControl(Record):
    dimension: int
    entity_tags: tuple[int, ...]
    h_max_rel: float
    h_min_rel: float | None = None
    gradation: float | None = None
    _arrays = {"entity_tags": None}

    def __post_init__(self):
        if type(self.dimension) is not int or self.dimension not in (2, 3):
            raise ValueError("Entity sizing requires dimension 2 or 3")
        _tags(self.entity_tags)
        _positive("h_max_rel", self.h_max_rel)
        if self.h_min_rel is not None:
            _positive("h_min_rel", self.h_min_rel)
            if self.h_min_rel > self.h_max_rel:
                raise ValueError("Minimum size exceeds maximum")
        if self.gradation is not None:
            _positive("gradation", self.gradation)


@dataclass(frozen=True, slots=True)
class CurvatureControl(Record):
    entity_tags: tuple[int, ...] | None = None
    dimension: int | None = None
    max_angle_deg: float | None = None
    min_elements_per_circle: int | None = None
    chord_over_h: float | None = None
    _arrays = {"entity_tags": None}

    def __post_init__(self):
        if self.entity_tags is None:
            if self.dimension is not None:
                raise ValueError("Global curvature requires both selectors omitted")
        else:
            _tags(self.entity_tags)
            if type(self.dimension) is not int or self.dimension not in (1, 2):
                raise ValueError("Select curvature by edge or face dimension")
        if self.max_angle_deg is self.min_elements_per_circle is self.chord_over_h is None:
            raise ValueError("Specify a curvature limit")
        if self.max_angle_deg is not None:
            _positive("max_angle_deg", self.max_angle_deg)
            if self.max_angle_deg > 90:
                raise ValueError("Maximum angle exceeds 90 degrees")
        if self.min_elements_per_circle is not None:
            _integer("min_elements_per_circle", self.min_elements_per_circle, 3)
        if self.chord_over_h is not None:
            _positive("chord_over_h", self.chord_over_h)


@dataclass(frozen=True, slots=True)
class WasherControl(Record):
    edge_tags: tuple[int, ...] | None = None
    min_radius_rel: float | None = None
    max_radius_rel: float | None = None
    circumferential_divisions: int | None = None
    layers: int = 1
    width_over_radius: float = .5
    _arrays = {"edge_tags": None}

    def __post_init__(self):
        if self.edge_tags is not None:
            _tags(self.edge_tags)
        elif self.min_radius_rel is None and self.max_radius_rel is None:
            raise ValueError("Select washer edges or a radius range")
        for name in ("min_radius_rel", "max_radius_rel"):
            if getattr(self, name) is not None:
                _positive(name, getattr(self, name))
        if (self.min_radius_rel is not None and self.max_radius_rel is not None
                and self.min_radius_rel > self.max_radius_rel):
            raise ValueError("Reversed radius range")
        if self.circumferential_divisions is not None:
            _integer("circumferential_divisions", self.circumferential_divisions, 6)
        _integer("layers", self.layers, 1)
        _positive("width_over_radius", self.width_over_radius)

    def resolved_divisions(self, radius_rel, cap_rel, turn_rad, chord_over_h):
        """Keep explicit counts. Otherwise bound both turn and circular chord sag."""
        if self.circumferential_divisions is not None:
            return self.circumferential_divisions
        # sag/R = 2 sin²(turn/4). Invert without subtracting nearly equal numbers.
        ratio = chord_over_h*cap_rel/(2*radius_rel)
        chord_turn = 4*math.asin(math.sqrt(min(1., ratio)))
        bound = min(turn_rad, chord_turn)
        if bound <= 0 or math.pi/bound > (2**31-2)//2:
            raise ValueError("Automatic washer division count outside SDK range")
        return 2*max(3, math.ceil(math.pi/bound))


@dataclass(frozen=True, slots=True)
class FeatureProtectionControl(Record):
    feature_angle_deg: float = 30.
    locked_entities: tuple[tuple[int, int], ...] = ()
    _arrays = {"locked_entities": array}

    def __post_init__(self):
        _positive("feature_angle_deg", self.feature_angle_deg)
        if self.feature_angle_deg >= 180 or type(self.locked_entities) is not tuple:
            raise ValueError("Expected feature angle below 180 degrees and tuple of locks")
        for key in self.locked_entities:
            if (type(key) is not tuple or len(key) != 2 or type(key[0]) is not int
                    or key[0] not in (0, 1, 2)):
                raise ValueError("Expected a locked vertex, edge or face (dimension, tag)")
            _integer("locked tag", key[1], 1)
        _unique("locked entity", self.locked_entities)


@dataclass(frozen=True, slots=True)
class MeshControls(Record):
    edge_divisions: tuple[EdgeDivisionControl, ...] = ()
    entity_sizing: tuple[EntitySizingControl, ...] = ()
    curvature: tuple[CurvatureControl, ...] = ()
    washers: tuple[WasherControl, ...] = ()
    protection: FeatureProtectionControl | None = None
    _arrays = {"edge_divisions": EdgeDivisionControl.from_dict, "entity_sizing": EntitySizingControl.from_dict,
               "curvature": CurvatureControl.from_dict, "washers": WasherControl.from_dict}
    _objects = {"protection": FeatureProtectionControl}

    def __post_init__(self):
        for name, kind in (("edge_divisions", EdgeDivisionControl), ("entity_sizing", EntitySizingControl),
                           ("curvature", CurvatureControl), ("washers", WasherControl)):
            group = getattr(self, name)
            if type(group) is not tuple or any(type(v) is not kind for v in group):
                raise ValueError(f"Expected {name} to be a tuple of {kind.__name__}")
        if self.protection is not None and type(self.protection) is not FeatureProtectionControl:
            raise ValueError("Expected FeatureProtectionControl")
        _unique("edge constraint", (t for c in self.edge_divisions + self.washers for t in c.edge_tags or ()))
        _unique("entity size", ((c.dimension, t) for c in self.entity_sizing for t in c.entity_tags))
        _unique("curvature selector", ((c.dimension, t) for c in self.curvature for t in c.entity_tags or (None,)))
        _unique("washer selector", self.washers)

    def curvature_limits(self, deviation_over_h, entity=None):
        """Intersect global rules and any matching local rules for (dimension, tag)."""
        requested = math.inf
        chord = deviation_over_h
        for spec in self.curvature:
            if spec.entity_tags is not None and (
                    entity is None or entity[0] != spec.dimension or entity[1] not in spec.entity_tags):
                continue
            if spec.max_angle_deg is not None:
                requested = min(requested, math.radians(spec.max_angle_deg))
            if spec.min_elements_per_circle is not None:
                requested = min(requested, math.tau/spec.min_elements_per_circle)
            if spec.chord_over_h is not None:
                chord = min(chord, spec.chord_over_h)
        return min(.10, 5*chord, requested), chord, requested if math.isfinite(requested) else None
