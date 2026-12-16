"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Exception hierarchies for physical, geometric, and convergence criteria.
"""


class CANVASException(Exception):
    """
    Function:
        Serves as the root exception class for all CANVAS runtime errors.
    Args:
        message (str): Descriptive error diagnostic message.
    Returns:
        None
    Usage:
        raise CANVASException("General computational physics error.")
    """
    pass


class GeometryError(CANVASException):
    """
    Function:
        Identifies violations of the Minimum Image Convention (MIC) or singular
        cell geometries where the real-space lattice volume collapses.
    Args:
        message (str): Geometric failure context and numeric values.
    Returns:
        None
    Usage:
        raise GeometryError("Cutoff radius violates Minimum Image Convention.")
    """
    pass


class ConvergenceReached(CANVASException):
    """
    Function:
        Serves as an operational interrupt signal indicating that residual
        Cartesian forces have met the specified convergence threshold during
        quasi-Newton structural relaxation.
    Args:
        message (str, optional): Convergence status summary string.
    Returns:
        None
    Usage:
        raise ConvergenceReached("Target maximum force threshold satisfied.")
    """
    pass
