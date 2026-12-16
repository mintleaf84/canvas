"""Scientific defaults independent of the Web application's configuration."""

from dataclasses import dataclass, field
import os
from typing import Optional


@dataclass(frozen=True)
class CoreSettings:
    """Defaults for SDK calls; caller-supplied operation parameters take priority.

    The vacuum length is in angstroms. API keys are deliberately omitted from
    repr; credentials belong to the calling application, never to package files.
    Settings are process defaults, not per-user/request authorization state.
    """

    mp_api_key: Optional[str] = field(default=None, repr=False)
    default_vacuum_size: float = 15.0


_settings = CoreSettings(
    mp_api_key=os.getenv('MP_API_KEY', ''),
    default_vacuum_size=float(os.getenv('DEFAULT_VACUUM_SIZE', '15.0')),
)


def configure(settings: CoreSettings) -> None:
    """Function: Replace process defaults explicitly, without importing Web code.

    Args: settings: Complete scientific default settings for the calling process.
    Returns: None. Subsequent SDK calls observe the new defaults.
    Usage: configure(CoreSettings(mp_api_key=key, default_vacuum_size=15.0)).
    """
    global _settings
    _settings = settings


def get_settings() -> CoreSettings:
    """Function: Return the current immutable scientific defaults.

    Args: None.
    Returns: CoreSettings; operation-specific arguments still take priority.
    Usage: default_vacuum = get_settings().default_vacuum_size.
    """
    return _settings
