import time

def format_elapsed_time(seconds: float) -> str:
    """
    Formats elapsed wall-clock seconds into a clean, human-readable string.

    Examples:
        - 45.23 -> "45.23 s"
        - 125.40 -> "02m 05.40s (125.40 s)"
        - 3665.00 -> "01h 01m 05.00s (3665.00 s)"
    """
    if seconds < 60.0:
        return f"{seconds:.2f} s"

    mins, secs = divmod(seconds, 60.0)
    hours, mins = divmod(mins, 60.0)

    if hours > 0:
        return f"{int(hours):02d}h {int(mins):02d}m {secs:05.2f}s ({seconds:.2f} s)"
    return f"{int(mins):02d}m {secs:05.2f}s ({seconds:.2f} s)"