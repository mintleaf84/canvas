"""Versioned lossless field containers, shared by disk and project transport."""

import base64
import json
from pathlib import Path
import numpy as np
from canvas.geometry.fields.volumetric_types import (
    GridGeometry,
    FieldChannel,
    FieldDataset,
)
from canvas.geometry.structures import Structure


def encode(value):
    """Function: Encode numeric arrays without pickle. Args: value: Scientific data.
    Returns: JSON-compatible value. Usage: encode(array).
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufcUS":
            raise ValueError("Unsupported scientific array dtype.")
        return {
            "__array__": base64.b64encode(value.tobytes()).decode(),
            "dtype": value.dtype.str,
            "shape": list(value.shape),
        }
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise ValueError("Scientific metadata keys must be strings.")
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError("Metadata must contain serializable scientific values.")


def decode(value):
    """Function: Decode typed arrays with exact shape checks. Args: value: JSON value.
    Returns: Detached scientific value. Usage: decode(encoded).
    """
    if isinstance(value, dict) and "__array__" in value:
        dtype = np.dtype(value["dtype"])
        shape = tuple(value["shape"])
        if dtype.kind not in "biufcUS" or any(
            type(n) is not int or n < 0 for n in shape
        ):
            raise ValueError("Invalid array encoding.")
        raw = base64.b64decode(value["__array__"], validate=True)
        if len(raw) != int(np.prod(shape)) * dtype.itemsize:
            raise ValueError("Encoded array size mismatch.")
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    if isinstance(value, dict):
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


def to_payload(dataset):
    """Function: Serialize every channel and its independent grid.
    Args: dataset: FieldDataset. Returns: Versioned payload. Usage: to_payload(dataset).
    """
    d = dataset
    g = d.geometry
    record = {
        "schema": "atomkit.volumetric",
        "version": 1,
        "structure": None if d.structure is None else d.structure.to_dict(),
        "geometry": {
            "shape_zyx": g.shape_zyx,
            "origin_angstrom": g.origin_angstrom,
            "step_vectors_angstrom": g.step_vectors_angstrom,
            "pbc": g.pbc,
            "endpoint_inclusive": g.endpoint_inclusive,
        },
        "channels": {
            k: {
                "values": c.values,
                "quantity": c.quantity,
                "unit": c.unit,
                "metadata": c.metadata,
            }
            for k, c in d.channels.items()
        },
        "primary_channel": d.primary_channel,
        "provenance": d.provenance,
        "source_format_data": d.source_format_data,
    }
    result = encode(record)
    from_payload(result)  # Mutable source objects must still satisfy the contract.
    json.dumps(result, allow_nan=False)
    return result


def from_payload(payload):
    """Function: Restore a detached versioned field payload.
    Args: payload: Mapping. Returns: FieldDataset. Usage: from_payload(payload).
    """
    if payload.get("schema") != "atomkit.volumetric" or payload.get("version") != 1:
        raise ValueError("Unsupported volumetric schema/version.")
    record = decode(payload)
    return FieldDataset(
        (
            None
            if record["structure"] is None
            else Structure.from_dict(record["structure"])
        ),
        GridGeometry(**record["geometry"]),
        {k: FieldChannel(**v) for k, v in record["channels"].items()},
        record["primary_channel"],
        record["provenance"],
        record["source_format_data"],
    )


def read(path, **options):
    """Function: Read Atomkit JSON/NPZ/HDF5 or a recognized pymatgen HDF5.
    Args: path: File; options: format. Returns: FieldDataset. Usage: read('field.npz').
    """
    fmt = options.get("format") or Path(path).suffix.lstrip(".")
    if fmt == "json":
        return from_payload(json.loads(Path(path).read_text()))
    if fmt == "npz":
        with np.load(path, allow_pickle=False) as archive:
            record = json.loads(archive["metadata"].tobytes().decode())
            expected = {"metadata"} | {
                f"values_{i}" for i in range(len(record.get("channels", {})))
            }
            if set(archive.files) != expected:
                raise ValueError("Unsupported NPZ field schema.")
            for i, key in enumerate(record["channels"]):
                record["channels"][key]["values"] = encode(archive[f"values_{i}"])
            return from_payload(record)
    import h5py

    with h5py.File(path, "r") as f:
        if f.attrs.get("schema") == "atomkit.volumetric":
            if f.attrs.get("version") != 1:
                raise ValueError("Unsupported HDF5 version.")
            record = json.loads(f["metadata"][()].decode())
            for i, key in enumerate(record["channels"]):
                record["channels"][key]["values"] = encode(np.array(f[f"values/{i}"]))
            return from_payload(record)
        if not all(k in f for k in ("vdata", "lattice", "Z", "fcoords")):
            raise ValueError("Unrecognized HDF5 field schema.")
        import periodictable

        lattice = np.array(f["lattice"])
        coords = np.array(f["fcoords"])
        s = Structure(
            lattice, [periodictable.elements[int(z)].symbol for z in f["Z"]], coords
        )
        channels = {
            k: FieldChannel(
                np.array(v).transpose(2, 1, 0), "scalar_unknown", "unknown", {}
            )
            for k, v in f["vdata"].items()
        }
        shape = next(iter(channels.values())).values.shape
        g = GridGeometry(
            shape,
            np.zeros(3),
            lattice / np.array(shape[::-1])[:, None],
            (True,) * 3,
            (False,) * 3,
        )
        return FieldDataset(
            s,
            g,
            channels,
            next(iter(channels)),
            {"format": "pymatgen-hdf5", "unit_source": "not stored"},
            {},
        )


def write(path, dataset, **options):
    """Function: Validate fully before writing a lossless container.
    Args: path, dataset; options: format. Returns: Export report. Usage: write(path,d).
    """
    record = to_payload(dataset)
    fmt = options.get("format") or Path(path).suffix.lstrip(".")
    if fmt == "json":
        Path(path).write_text(json.dumps(record, allow_nan=False, separators=(",", ":")))
    elif fmt == "npz":
        arrays = {
            f"values_{i}": decode(c.pop("values"))
            for i, c in enumerate(record["channels"].values())
        }
        raw = json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
        with open(path, "wb") as f:
            np.savez_compressed(
                f, metadata=np.frombuffer(raw, dtype=np.uint8), **arrays
            )
    elif fmt in ("hdf5", "h5"):
        import h5py

        arrays = [decode(c.pop("values")) for c in record["channels"].values()]
        metadata = json.dumps(record, allow_nan=False, separators=(",", ":"))
        with h5py.File(path, "w") as f:
            f.attrs["schema"] = "atomkit.volumetric"
            f.attrs["version"] = 1
            f["metadata"] = metadata
            for i, array in enumerate(arrays):
                f.create_dataset(f"values/{i}", data=array, compression="gzip")
    else:
        raise ValueError("Unsupported field container.")
    return {"format": fmt, "channels": list(dataset.channels), "losses": [], "omitted_channels": []}
