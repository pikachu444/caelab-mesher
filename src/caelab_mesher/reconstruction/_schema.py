"""Strict JSON object and scalar checks shared by the two request schemas."""
from collections.abc import Mapping
from dataclasses import fields
import sys


def finite(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def array(value):
    if type(value) not in (tuple, list):
        raise ValueError("Expected an array")
    return tuple(value)


def _encode(value):
    if isinstance(value, Record):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_encode(v) for v in value]
    return value


class Record:
    """Decode arrays at the JSON boundary only. Constructors require immutable tuples."""

    __slots__ = ()
    _arrays = {}
    _objects = {}

    def to_dict(self):
        return {f.name: _encode(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, Mapping) or set(data) - {f.name for f in fields(cls)}:
            raise ValueError(f"Expected a {cls.__name__} object with known fields")
        values = dict(data)
        for key, item in cls._arrays.items():
            if key in values:
                if item is None and values[key] is None:
                    continue
                items = array(values[key])
                values[key] = items if item is None else tuple(item(v) for v in items)
        for key, item in cls._objects.items():
            if values.get(key) is not None:
                values[key] = item.from_dict(values[key])
        try:
            return cls(**values)
        except TypeError as exc:
            raise ValueError(f"Invalid {cls.__name__} fields: {exc}") from exc
