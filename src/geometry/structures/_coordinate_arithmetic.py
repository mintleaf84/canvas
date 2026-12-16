"""Independent binary64 row maps with a fixed multiply/FMA order for all row counts."""

import ctypes
from fractions import Fraction
import math

import numpy as np


def _fraction_fma(first, second, addend):
    """Return round_binary64(first * second + addend) without intermediate rounding.

    Finite binary64 operands use exact rationals. Nonfinite results follow IEEE arithmetic;
    exact zero retains the product/addend zero signs. This portable last resort is slower
    than OS libm. No native project module or optional dependency is used.
    Example: _fraction_fma(0.1, -0.3, 0.03) is -1.6653345369377347e-18.
    """
    if not all(map(math.isfinite, (first, second, addend))):
        # A finite exact product cannot oppose an infinite addend, even when its
        # separately rounded binary64 product overflows to the opposite infinity.
        if math.isfinite(first) and math.isfinite(second) and math.isinf(addend):
            return addend
        return first * second + addend
    exact = Fraction(first) * Fraction(second) + Fraction(addend)
    if not exact:
        return first * second + addend
    try:
        return float(exact)
    except OverflowError:
        return -math.inf if exact < 0 else math.inf


def _select_fma():
    """Select stdlib FMA, OS libm FMA, or the exact portable fallback.

    Python 3.11 remains supported: math.fma is optional. The process math library is
    independent of StructureKit. Missing libm symbols preserve basic Source availability
    through exact rational evaluation. Example: operation = _select_fma().
    """
    if hasattr(math, 'fma'):
        return math.fma
    try:
        operation = ctypes.CDLL(None).fma
        operation.argtypes = (ctypes.c_double, ctypes.c_double, ctypes.c_double)
        operation.restype = ctypes.c_double
        return operation
    except (AttributeError, OSError):
        return _fraction_fma


_fma = _select_fma()


def row_map(coordinates, matrix):
    """Return an owned float64 row map r*M with shape and input order preserved.

    The final coordinate axis and both matrix axes have length three. Each output is
    r0*M0j followed by fma(r1,M1j,y) and fma(r2,M2j,y), independently of row count.
    No wrapping, sorting or input mutation occurs. Overflow/invalid results retain the
    previous NumPy IEEE inf/NaN behavior; the full three-term sum is not universally
    correctly rounded. Scalar FMA calls cost more than a BLAS batch.
    Example: row_map([[0.1, 0.2, 0.3]], np.eye(3)) has shape (1, 3).
    """
    rows = np.asarray(coordinates, dtype=float)
    transform = np.asarray(matrix, dtype=float)
    if rows.shape[-1:] != (3,) or transform.shape != (3, 3):
        raise ValueError('Coordinate maps require (..., 3) rows and a 3x3 matrix.')
    output = np.empty(rows.shape, dtype=float)
    for index in np.ndindex(rows.shape[:-1]):
        row = rows[index]
        for column in range(3):
            value = float(row[0]) * float(transform[0, column])
            for k in (1, 2):
                first, second = float(row[k]), float(transform[k, column])
                try:
                    value = _fma(first, second, value)
                except OverflowError:
                    value = math.copysign(math.inf, first * second)
                except ValueError:
                    value = math.nan
            output[index + (column,)] = value
    return output
