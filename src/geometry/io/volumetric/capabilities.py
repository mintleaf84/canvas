"""Real-space format capabilities; registration is distinct from validation."""

FORMATS = {
    **{
        key: {"read": True, "write": False, "module": key, "status": "partial"}
        for key in ("qe", "castep", "siesta", "abinit")
    },
    "vasp": {"read": True, "write": True, "module": "vasp", "status": "partial"},
    "cube": {"read": True, "write": True, "module": "cube", "status": "partial"},
    "xsf": {"read": True, "write": True, "module": "xsf", "status": "partial"},
    **{
        key: {
            "read": True,
            "write": True,
            "module": "containers",
            "status": "implemented",
        }
        for key in ("json", "npz", "hdf5")
    },
}
ALIASES = {
    "h5": "hdf5",
    "cub": "cube",
    "chgcar": "vasp",
    "chg": "vasp",
    "locpot": "vasp",
    "elfcar": "vasp",
    "parchg": "vasp",
    "aeccar": "vasp",
}

ALIASES.update(
    {
        "pp": "qe",
        "filplot": "qe",
        "den_fmt": "castep",
        "chdiff_fmt": "castep",
        "rho": "siesta",
        "drho": "siesta",
        "siesta-drho": "siesta",
        "den.nc": "abinit",
    }
)

ALIASES.update(
    {
        "qe-filplot": "qe",
        "castep-density": "castep",
        "siesta-rho": "siesta",
        "abinit-den": "abinit",
        "field-json": "json",
    }
)

# Acceptance is per variant. VERIFIED never implies native restart compatibility.
VARIANTS = {
    "qe-filplot-density": {
        "format": "qe",
        "status": "PARTIAL",
        "limits": "QE 6.1 Si ibrav=2 plot_num=0 verified against official XSF and 8-electron log; other layouts remain source-layout probes",
        "restart_write": False,
    },
    "castep-den-fmt": {
        "format": "castep",
        "status": "VERIFIED",
        "limits": "Complete real PyMuonSuite Si2 scalar and YbCuAs2 charge/spin samples; wrapped unit headers; no blanket version coverage",
        "restart_write": False,
    },
    "castep-chdiff-fmt": {
        "format": "castep",
        "status": "PARTIAL",
        "limits": "truncated upstream sample rejected; complete real fixture absent",
        "restart_write": False,
    },
    "siesta-rho-binary": {
        "format": "siesta",
        "status": "VERIFIED",
        "limits": "float64 cell + float32 rows; 1/2 components; paired spin-2 Grid.nc; generated endian/marker variants",
        "restart_write": False,
    },
    "siesta-rho-four-components": {
        "format": "siesta",
        "status": "PARTIAL",
        "limits": "real sample retained; component physical labels unknown; no charge integral",
        "restart_write": False,
    },
    "siesta-grid-nc": {
        "format": "siesta",
        "status": "VERIFIED",
        "limits": "classic NetCDF polarized Rho sample; explicit density unit and dimensions",
        "restart_write": False,
    },
    "abinit-den-nc": {
        "format": "abinit",
        "status": "VERIFIED",
        "limits": "real ground-state 1/2 components; total/up retained; complex/noncollinear rejected",
        "restart_write": False,
    },
    "atomkit-containers-v1": {
        "format": "json/npz/hdf5",
        "status": "VERIFIED",
        "limits": "Atomkit schema 1; all channels, geometry, precision and scientific metadata",
        "restart_write": False,
    },
    "pymatgen-hdf5": {
        "format": "hdf5",
        "status": "PARTIAL",
        "limits": "recognized lattice/Z/fcoords/vdata schema; quantity/unit unknown",
        "restart_write": False,
    },
}

VARIANTS["qe-6.1-si-filplot"] = {
    "format": "qe",
    "status": "VERIFIED",
    "limits": "Real postqe Si filplot plus official XSF/log; no claim for all QE versions or Bravais variants",
    "restart_write": False,
}

VARIANTS.update(
    {
        "siesta-rho-ascii": {
            "format": "siesta",
            "status": "VERIFIED",
            "limits": "Native m_iorho ASCII layout checked by independently converting real polarized RHO with Fortran e15.6 output; not direct SCF ASCII evidence",
            "restart_write": False,
        },
        "siesta-drho": {
            "format": "siesta",
            "status": "PARTIAL",
            "limits": "Binary/ASCII and classic DeltaRho NetCDF import; independent signed/skew zero-mean probes verified; real material DRHO sample absent",
            "restart_write": False,
        },
    }
)
