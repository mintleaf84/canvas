"""Numeric ULM trajectory records and JSON database decoding without pickle."""

import json
import math
import struct
from pathlib import Path

import numpy as np

from .frames import FixCartesian, FixScaled, Frame
from .physical import chemical_symbols


def _encode(value):
    if isinstance(value, np.ndarray):
        return {"__ndarray__": [value.shape, value.dtype.name, value.ravel().tolist()]}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("Unsupported trajectory metadata.")


def encode(value):
    return json.dumps(value, default=_encode, allow_nan=False)


def _decode(item):
    if "__ndarray__" in item:
        shape, name, values = item["__ndarray__"]
        dtype = np.dtype(name)
        if dtype.kind not in "biufUS":
            raise ValueError("Unsupported trajectory array.")
        return np.array(values, dtype).reshape(shape)
    if "__ase_objtype__" in item and item["__ase_objtype__"] == "cell":
        return item["array"]
    return item


def _frame(record):
    numbers = record["numbers"]
    if any(z <= 0 or z >= len(chemical_symbols) for z in numbers):
        raise ValueError("Invalid atomic number.")
    frame = Frame(
        [chemical_symbols[z] for z in numbers],
        record["positions"],
        record.get("cell"),
        record.get("pbc", False),
        record.get("info"),
    )
    for key in ("masses", "initial_charges", "initial_magmoms", "momenta", "tags"):
        if key in record:
            frame.set_array(key, record[key])
    constraints = record.get("constraints", [])
    if isinstance(constraints, str):
        constraints = json.loads(constraints, object_hook=_decode)
    for spec in constraints:
        params = spec["kwargs"]
        kind = spec["name"]
        if kind not in ("FixCartesian", "FixScaled", "FixAtoms"):
            raise ValueError(f"Unsupported trajectory constraint {kind}.")
        cls = FixScaled if kind == "FixScaled" else FixCartesian
        idx = params.get("a", params.get("indices", params.get("index")))
        frame.constraints.append(cls(idx, params.get("mask", [True] * 3)))
    calc = record.get("calculator", record)
    if not isinstance(calc, dict):
        calc = record
    frame.set_results(
        **{
            k: calc[k]
            for k in ("energy", "free_energy", "forces", "stress", "magmoms", "charges")
            if k in calc
        }
    )
    return frame


def read_database(text):
    data = json.loads(text, object_hook=_decode)
    return [_frame(data[str(i)]) for i in data["ids"]]


def read_traj(filename):
    """Decode the ULM offset table and inherited frame headers."""
    data = Path(filename).read_bytes()
    if (
        data[:8] not in (b"- of Ulm", b"AFFormat")
        or data[8:24].strip() != b"ASE-Trajectory"
    ):
        raise ValueError("Expected a numeric ULM trajectory.")
    version, count, table = struct.unpack_from("<qqq", data, 24)
    if version not in (2, 3) or table < 48 or not 0 < count <= (len(data) - table) // 8:
        raise ValueError("Invalid ULM index.")

    def unpack(mapping):
        result = {}
        for key, value in mapping.items():
            if key.endswith("."):
                key = key[:-1]
                if "ndarray" in value:
                    shape, name, start = value["ndarray"]
                    dtype = np.dtype(name)
                    if (
                        dtype.kind not in "biuf"
                        or start < 0
                        or any(v < 0 for v in shape)
                    ):
                        raise ValueError("Invalid ULM array.")
                    dtype = dtype.newbyteorder("<" if little else ">")
                    value = (
                        np.frombuffer(data, dtype, math.prod(shape), start)
                        .reshape(shape)
                        .copy()
                    )
                else:
                    value = unpack(value)
            result[key] = value
        return result

    frames = []
    for i in range(count):
        offset = struct.unpack_from("<q", data, table + 8 * i)[0]
        size = struct.unpack_from("<q", data, offset)[0]
        if offset < 48 or size <= 0 or offset + 8 + size > len(data):
            raise ValueError("Truncated ULM record.")
        raw = json.loads(data[offset + 8 : offset + 8 + size], object_hook=_decode)
        little = raw.get("_little_endian", True)
        item = unpack(raw)
        if i == 0:
            header = {
                k: item[k]
                for k in ("pbc", "numbers", "masses", "constraints")
                if k in item
            }
        frames.append(_frame(item if "numbers" in item else {**header, **item}))
    return frames


def write_traj(buffer, images):
    """Write ULM v3 with a complete header for each frame."""
    buffer.write(b"- of UlmASE-Trajectory  " + struct.pack("<qqq", 3, len(images), 48))
    buffer.write(bytes(8 * len(images)))
    offsets = []

    def array(values):
        values = np.asarray(values)
        buffer.write(bytes(-buffer.tell() % 8))
        entry = {"ndarray": [values.shape, values.dtype.name, buffer.tell()]}
        buffer.write(
            values.astype(values.dtype.newbyteorder("<"), copy=False).tobytes()
        )
        return entry

    for frame in images:
        record = dict(
            version=1, pbc=frame.pbc.tolist(), cell=frame.cell.tolist(), info=frame.info
        )
        for name in (
            "numbers",
            "positions",
            "momenta",
            "masses",
            "tags",
            "initial_charges",
            "initial_magmoms",
        ):
            if frame.has(name):
                record[name + "."] = array(frame.arrays[name])
        if frame.constraints:
            record["constraints"] = encode([c.todict() for c in frame.constraints])
        if frame.calc:
            calc = {"name": "canvas"}
            for key, value in frame.calc.results.items():
                if np.ndim(value):
                    calc[key + "."] = array(value)
                else:
                    calc[key] = value
            record["calculator."] = calc
        offsets.append(buffer.tell())
        payload = encode(record).encode()
        buffer.write(struct.pack("<q", len(payload)) + payload)
    buffer.seek(48)
    buffer.write(struct.pack(f"<{len(images)}q", *offsets))
    buffer.seek(0, 2)
