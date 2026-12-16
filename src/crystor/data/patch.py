"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Script: patch_symmetry_databases.py
Author: CANVAS Core Development Team

Description:
============
Strict and authoritative injection of symmetry metadata into JSON databases:
- 0D: Molecules/Clusters -> (H-M, Schoenflies, Symmetry Type: Cyclic/Dihedral/Polyhedral/Non-axial)
- 1D: 75 Rod Groups      -> (H-M, Crystal System; ITA Vol. E 2010 standard)
- 2D: 80 Layer Groups    -> (H-M, Crystal System, Mesh System; ITA Vol. E 2010 standard)
- 3D: 230 Space Groups   -> (H-M, Crystal System; ITA Vol. A standard)

In-place, non-breaking, 100% backward compatible.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple


# =============================================================================
# 1. 0D Molecular/Cluster Point Groups (1-32):
#    (H-M, Schoenflies, Symmetry Type / Geometry Class)
#    彻底摒弃晶格概念，还原为分子点群分类：Non-axial, Cyclic, Dihedral, Polyhedral
# =============================================================================
PG_META_0D: Dict[int, Tuple[str, str, str]] = {
    # Non-axial groups (非轴群)
    1: ("1", "C1", "Non-axial"),
    2: ("-1", "Ci", "Non-axial"),
    4: ("m", "Cs", "Non-axial"),
    # Cyclic groups (单轴/环状单旋转群: Cn, Cnh, Cnv, S4)
    3: ("2", "C2", "Cyclic"),
    5: ("2/m", "C2h", "Cyclic"),
    9: ("4", "C4", "Cyclic"),
    10: ("-4", "S4", "Cyclic"),
    11: ("4/m", "C4h", "Cyclic"),
    13: ("4mm", "C4v", "Cyclic"),
    16: ("3", "C3", "Cyclic"),
    17: ("-3", "C3i", "Cyclic"),
    19: ("3m", "C3v", "Cyclic"),
    21: ("6", "C6", "Cyclic"),
    22: ("-6", "C3h", "Cyclic"),
    23: ("6/m", "C6h", "Cyclic"),
    25: ("6mm", "C6v", "Cyclic"),
    # Dihedral groups (二面体群: Dn, Dnd, Dnh)
    6: ("222", "D2", "Dihedral"),
    7: ("mm2", "C2v", "Dihedral"),
    8: ("mmm", "D2h", "Dihedral"),
    12: ("422", "D4", "Dihedral"),
    14: ("-42m", "D2d", "Dihedral"),
    15: ("4/mmm", "D4h", "Dihedral"),
    18: ("32", "D3", "Dihedral"),
    20: ("-3m", "D3d", "Dihedral"),
    24: ("622", "D6", "Dihedral"),
    26: ("-6m2", "D3h", "Dihedral"),
    27: ("6/mmm", "D6h", "Dihedral"),
    # Polyhedral / Cage groups (多面体/笼状多轴群: T, Th, Td, O, Oh)
    28: ("23", "T", "Polyhedral"),
    29: ("m-3", "Th", "Polyhedral"),
    30: ("432", "O", "Polyhedral"),
    31: ("-43m", "Td", "Polyhedral"),
    32: ("m-3m", "Oh", "Polyhedral"),
}

# =============================================================================
# 2. 1D Rod Groups (1-75): (H-M, Crystal System) - ITA Vol. E (2010)
# =============================================================================
RG_META_1D: Dict[int, Tuple[str, str]] = {
    # Triclinic (1-2)
    1: ("p1", "Triclinic"),
    2: ("p-1", "Triclinic"),
    # Monoclinic (3-12)
    3: ("p211", "Monoclinic"),
    4: ("pm11", "Monoclinic"),
    5: ("pc11", "Monoclinic"),
    6: ("p2/m11", "Monoclinic"),
    7: ("p2/c11", "Monoclinic"),
    8: ("p112", "Monoclinic"),
    9: ("p112_1", "Monoclinic"),
    10: ("p11m", "Monoclinic"),
    11: ("p112/m", "Monoclinic"),
    12: ("p112_1/m", "Monoclinic"),
    # Orthorhombic (13-22)
    13: ("p222", "Orthorhombic"),
    14: ("p222_1", "Orthorhombic"),
    15: ("pmm2", "Orthorhombic"),
    16: ("pcc2", "Orthorhombic"),
    17: ("pmc2_1", "Orthorhombic"),
    18: ("p2mm", "Orthorhombic"),
    19: ("p2cm", "Orthorhombic"),
    20: ("pmmm", "Orthorhombic"),
    21: ("pccm", "Orthorhombic"),
    22: ("pmcm", "Orthorhombic"),
    # Tetragonal (23-41)
    23: ("p4", "Tetragonal"),
    24: ("p4_1", "Tetragonal"),
    25: ("p4_2", "Tetragonal"),
    26: ("p4_3", "Tetragonal"),
    27: ("p-4", "Tetragonal"),
    28: ("p4/m", "Tetragonal"),
    29: ("p4_2/m", "Tetragonal"),
    30: ("p422", "Tetragonal"),
    31: ("p4_122", "Tetragonal"),
    32: ("p4_222", "Tetragonal"),
    33: ("p4_322", "Tetragonal"),
    34: ("p4mm", "Tetragonal"),
    35: ("p4_2cm", "Tetragonal"),
    36: ("p4cc", "Tetragonal"),
    37: ("p-42m", "Tetragonal"),
    38: ("p-42c", "Tetragonal"),
    39: ("p4/mmm", "Tetragonal"),
    40: ("p4/mcc", "Tetragonal"),
    41: ("p4_2/mmc", "Tetragonal"),
    # Trigonal (42-52)
    42: ("p3", "Trigonal"),
    43: ("p3_1", "Trigonal"),
    44: ("p3_2", "Trigonal"),
    45: ("p-3", "Trigonal"),
    46: ("p312", "Trigonal"),
    47: ("p3_112", "Trigonal"),
    48: ("p3_212", "Trigonal"),
    49: ("p3m1", "Trigonal"),
    50: ("p3c1", "Trigonal"),
    51: ("p-31m", "Trigonal"),
    52: ("p-31c", "Trigonal"),
    # Hexagonal (53-75)
    53: ("p6", "Hexagonal"),
    54: ("p6_1", "Hexagonal"),
    55: ("p6_2", "Hexagonal"),
    56: ("p6_3", "Hexagonal"),
    57: ("p6_4", "Hexagonal"),
    58: ("p6_5", "Hexagonal"),
    59: ("p-6", "Hexagonal"),
    60: ("p6/m", "Hexagonal"),
    61: ("p6_3/m", "Hexagonal"),
    62: ("p622", "Hexagonal"),
    63: ("p6_122", "Hexagonal"),
    64: ("p6_222", "Hexagonal"),
    65: ("p6_322", "Hexagonal"),
    66: ("p6_422", "Hexagonal"),
    67: ("p6_522", "Hexagonal"),
    68: ("p6mm", "Hexagonal"),
    69: ("p6cc", "Hexagonal"),
    70: ("p6_3mc", "Hexagonal"),
    71: ("p-6m2", "Hexagonal"),
    72: ("p-6c2", "Hexagonal"),
    73: ("p6/mmm", "Hexagonal"),
    74: ("p6/mcc", "Hexagonal"),
    75: ("p6_3/mmc", "Hexagonal"),
}

# =============================================================================
# 3. 2D Layer Groups (1-80): (H-M, Crystal System, Mesh System) - ITA Vol. E
# =============================================================================
LG_META_2D: Dict[int, Tuple[str, str, str]] = {
    # Triclinic (1-2) -> Oblique
    1: ("p1", "Triclinic", "Oblique"),
    2: ("p-1", "Triclinic", "Oblique"),
    # Monoclinic (3-18): 3-7 Oblique, 8-18 Rectangular
    3: ("p112", "Monoclinic", "Oblique"),
    4: ("p11m", "Monoclinic", "Oblique"),
    5: ("p11a", "Monoclinic", "Oblique"),
    6: ("p112/m", "Monoclinic", "Oblique"),
    7: ("p112/a", "Monoclinic", "Oblique"),
    8: ("p211", "Monoclinic", "Rectangular"),
    9: ("p2_111", "Monoclinic", "Rectangular"),
    10: ("c211", "Monoclinic", "Rectangular"),
    11: ("pm11", "Monoclinic", "Rectangular"),
    12: ("pb11", "Monoclinic", "Rectangular"),
    13: ("cm11", "Monoclinic", "Rectangular"),
    14: ("p2/m11", "Monoclinic", "Rectangular"),
    15: ("p2_1/m11", "Monoclinic", "Rectangular"),
    16: ("p2/b11", "Monoclinic", "Rectangular"),
    17: ("p2_1/b11", "Monoclinic", "Rectangular"),
    18: ("c2/m11", "Monoclinic", "Rectangular"),
    # Orthorhombic (19-48) -> Rectangular
    19: ("p222", "Orthorhombic", "Rectangular"),
    20: ("p2_122", "Orthorhombic", "Rectangular"),
    21: ("p2_12_12", "Orthorhombic", "Rectangular"),
    22: ("c222", "Orthorhombic", "Rectangular"),
    23: ("pmm2", "Orthorhombic", "Rectangular"),
    24: ("pma2", "Orthorhombic", "Rectangular"),
    25: ("pba2", "Orthorhombic", "Rectangular"),
    26: ("cmm2", "Orthorhombic", "Rectangular"),
    27: ("pm2m", "Orthorhombic", "Rectangular"),
    28: ("pm2_1b", "Orthorhombic", "Rectangular"),
    29: ("pb2_1m", "Orthorhombic", "Rectangular"),
    30: ("pb2b", "Orthorhombic", "Rectangular"),
    31: ("pm2a", "Orthorhombic", "Rectangular"),
    32: ("pm2_1n", "Orthorhombic", "Rectangular"),
    33: ("pb2_1a", "Orthorhombic", "Rectangular"),
    34: ("pb2n", "Orthorhombic", "Rectangular"),
    35: ("cm2m", "Orthorhombic", "Rectangular"),
    36: ("cm2e", "Orthorhombic", "Rectangular"),
    37: ("pmmm", "Orthorhombic", "Rectangular"),
    38: ("pmaa", "Orthorhombic", "Rectangular"),
    39: ("pban", "Orthorhombic", "Rectangular"),
    40: ("pmam", "Orthorhombic", "Rectangular"),
    41: ("pmma", "Orthorhombic", "Rectangular"),
    42: ("pman", "Orthorhombic", "Rectangular"),
    43: ("pbaa", "Orthorhombic", "Rectangular"),
    44: ("pbam", "Orthorhombic", "Rectangular"),
    45: ("pbma", "Orthorhombic", "Rectangular"),
    46: ("pmmn", "Orthorhombic", "Rectangular"),
    47: ("cmmm", "Orthorhombic", "Rectangular"),
    48: ("cmme", "Orthorhombic", "Rectangular"),
    # Tetragonal (49-64) -> Square
    49: ("p4", "Tetragonal", "Square"),
    50: ("p-4", "Tetragonal", "Square"),
    51: ("p4/m", "Tetragonal", "Square"),
    52: ("p4/n", "Tetragonal", "Square"),
    53: ("p422", "Tetragonal", "Square"),
    54: ("p42_12", "Tetragonal", "Square"),
    55: ("p4mm", "Tetragonal", "Square"),
    56: ("p4bm", "Tetragonal", "Square"),
    57: ("p-42m", "Tetragonal", "Square"),
    58: ("p-42_1m", "Tetragonal", "Square"),
    59: ("p-4m2", "Tetragonal", "Square"),
    60: ("p-4b2", "Tetragonal", "Square"),
    61: ("p4/mmm", "Tetragonal", "Square"),
    62: ("p4/nbm", "Tetragonal", "Square"),
    63: ("p4/mbm", "Tetragonal", "Square"),
    64: ("p4/nmm", "Tetragonal", "Square"),
    # Trigonal (65-72) -> Hexagonal
    65: ("p3", "Trigonal", "Hexagonal"),
    66: ("p-3", "Trigonal", "Hexagonal"),
    67: ("p312", "Trigonal", "Hexagonal"),
    68: ("p321", "Trigonal", "Hexagonal"),
    69: ("p3m1", "Trigonal", "Hexagonal"),
    70: ("p31m", "Trigonal", "Hexagonal"),
    71: ("p-31m", "Trigonal", "Hexagonal"),
    72: ("p-3m1", "Trigonal", "Hexagonal"),
    # Hexagonal (73-80) -> Hexagonal
    73: ("p6", "Hexagonal", "Hexagonal"),
    74: ("p-6", "Hexagonal", "Hexagonal"),
    75: ("p6/m", "Hexagonal", "Hexagonal"),
    76: ("p622", "Hexagonal", "Hexagonal"),
    77: ("p6mm", "Hexagonal", "Hexagonal"),
    78: ("p-6m2", "Hexagonal", "Hexagonal"),
    79: ("p-62m", "Hexagonal", "Hexagonal"),
    80: ("p6/mmm", "Hexagonal", "Hexagonal"),
}

# =============================================================================
# 4. 3D Space Groups (1-230): (H-M, Crystal System) - ITA Vol. A
# =============================================================================
def _get_3d_crystal_system(num: int) -> str:
    if 1 <= num <= 2:
        return "Triclinic"
    if 3 <= num <= 15:
        return "Monoclinic"
    if 16 <= num <= 74:
        return "Orthorhombic"
    if 75 <= num <= 142:
        return "Tetragonal"
    if 143 <= num <= 167:
        return "Trigonal"
    if 168 <= num <= 194:
        return "Hexagonal"
    if 195 <= num <= 230:
        return "Cubic"
    return "Unknown"

SG_SYMBOLS_3D: Dict[int, str] = {
    1: "P1", 2: "P-1", 3: "P2", 4: "P2_1", 5: "C2", 6: "Pm", 7: "Pc", 8: "Cm", 9: "Cc",
    10: "P2/m", 11: "P2_1/m", 12: "C2/m", 13: "P2/c", 14: "P2_1/c", 15: "C2/c",
    16: "P222", 17: "P222_1", 18: "P2_12_12", 19: "P2_12_12_1", 20: "C222_1",
    21: "C222", 22: "F222", 23: "I222", 24: "I2_12_12_1", 25: "Pmm2",
    26: "Pmc2_1", 27: "Pcc2", 28: "Pma2", 29: "Pca2_1", 30: "Pnc2",
    31: "Pmn2_1", 32: "Pba2", 33: "Pna2_1", 34: "Pnn2", 35: "Cmm2",
    36: "Cmc2_1", 37: "Ccc2", 38: "Amm2", 39: "Aem2", 40: "Ama2",
    41: "Aea2", 42: "Fmm2", 43: "Fdd2", 44: "Imm2", 45: "Iba2",
    46: "Ima2", 47: "Pmmm", 48: "Pnnn", 49: "Pccm", 50: "Pban",
    51: "Pmma", 52: "Pnna", 53: "Pmna", 54: "Pcca", 55: "Pbam",
    56: "Pccn", 57: "Pbcm", 58: "Pnnm", 59: "Pmmn", 60: "Pbcn",
    61: "Pbca", 62: "Pnma", 63: "Cmcm", 64: "Cmce", 65: "Cmmm",
    66: "Cccm", 67: "Cmme", 68: "Ccce", 69: "Fmmm", 70: "Fddd",
    71: "Immm", 72: "Ibam", 73: "Ibca", 74: "Imma",
    75: "P4", 76: "P4_1", 77: "P4_2", 78: "P4_3", 79: "I4",
    80: "I4_1", 81: "P-4", 82: "I-4", 83: "P4/m", 84: "P4_2/m",
    85: "P4/n", 86: "P4_2/n", 87: "I4/m", 88: "I4_1/a", 89: "P422",
    90: "P42_12", 91: "P4_122", 92: "P4_12_12", 93: "P4_222", 94: "P4_22_12",
    95: "P4_322", 96: "P4_32_12", 97: "I422", 98: "I4_122", 99: "P4mm",
    100: "P4bm", 101: "P4_2cm", 102: "P4_2nm", 103: "P4cc", 104: "P4nc",
    105: "P4_2mc", 106: "P4_2bc", 107: "I4mm", 108: "I4cm", 109: "I4_1md",
    110: "I4_1cd", 111: "P-42m", 112: "P-42c", 113: "P-42_1m", 114: "P-42_1c",
    115: "P-4m2", 116: "P-4c2", 117: "P-4b2", 118: "P-4n2", 119: "I-4m2",
    120: "I-4c2", 121: "I-42m", 122: "I-42d", 123: "P4/mmm", 124: "P4/mcc",
    125: "P4/nbm", 126: "P4/nnc", 127: "P4/mbm", 128: "P4/mnc", 129: "P4/nmm",
    130: "P4/ncc", 131: "P4_2/mmc", 132: "P4_2/mcm", 133: "P4_2/nbc", 134: "P4_2/nnm",
    135: "P4_2/mbc", 136: "P4_2/mnm", 137: "P4_2/nmc", 138: "P4_2/ncm", 139: "I4/mmm",
    140: "I4/mcm", 141: "I4_1/amd", 142: "I4_1/acd",
    143: "P3", 144: "P3_1", 145: "P3_2", 146: "R3", 147: "P-3",
    148: "R-3", 149: "P312", 150: "P321", 151: "P3_112", 152: "P3_121",
    153: "P3_212", 154: "P3_221", 155: "R32", 156: "P3m1", 157: "P31m",
    158: "P3c1", 159: "P31c", 160: "R3m", 161: "R3c", 162: "P-31m",
    163: "P-31c", 164: "P-3m1", 165: "P-3c1", 166: "R-3m", 167: "R-3c",
    168: "P6", 169: "P6_1", 170: "P6_5", 171: "P6_2", 172: "P6_4",
    173: "P6_3", 174: "P-6", 175: "P6/m", 176: "P6_3/m", 177: "P622",
    178: "P6_122", 179: "P6_522", 180: "P6_222", 181: "P6_422", 182: "P6_322",
    183: "P6mm", 184: "P6cc", 185: "P6_3cm", 186: "P6_3mc", 187: "P-6m2",
    188: "P-6c2", 189: "P-62m", 190: "P-62c", 191: "P6/mmm", 192: "P6/mcc",
    193: "P6_3/mcm", 194: "P6_3/mmc",
    195: "P23", 196: "F23", 197: "I23", 198: "P2_13", 199: "I2_13",
    200: "Pm-3", 201: "Pn-3", 202: "Fm-3", 203: "Fd-3", 204: "Im-3",
    205: "Pa-3", 206: "Ia-3", 207: "P432", 208: "P4_232", 209: "F432",
    210: "F4_132", 211: "I432", 212: "P4_332", 213: "P4_132", 214: "I4_132",
    215: "P-43m", 216: "F-43m", 217: "I-43m", 218: "P-43n", 219: "F-43c",
    220: "I-43d", 221: "Pm-3m", 222: "Pn-3n", 223: "Pm-3n", 224: "Pn-3m",
    225: "Fm-3m", 226: "Fm-3c", 227: "Fd-3m", 228: "Fd-3c", 229: "Im-3m",
    230: "Ia-3d"
}

SG_META_3D: Dict[int, Tuple[str, str]] = {
    num: (sym, _get_3d_crystal_system(num)) for num, sym in SG_SYMBOLS_3D.items()
}


def patch_file(
    filename: str,
    dim_tag: str,
    root_key: str,
    meta_mapping: Dict[int, Any],
) -> None:
    """Safely patches the local JSON database in-place."""
    target_path = Path.cwd() / filename
    if not target_path.is_file():
        print(f"[-] [Skip] File not found in current directory: {filename}")
        return

    with open(target_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    groups_dict = data.get(root_key, {})
    patched_count = 0

    for num_str, entry in groups_dict.items():
        try:
            num = int(num_str)
        except ValueError:
            continue

        if num not in meta_mapping:
            continue

        # In-place patch: Wyckoff positions and all sub-structures remain untouched
        if dim_tag == "0D":
            hm, sch, sym_type = meta_mapping[num]
            entry["hermann_mauguin"] = hm
            entry["schoenflies"] = sch
            entry["symmetry_type"] = sym_type
            # 彻底清理误入的晶系字段（如果之前误注入过）
            entry.pop("crystal_system", None)
        elif dim_tag == "2D":
            hm, system, mesh = meta_mapping[num]
            entry["hermann_mauguin"] = hm
            entry["crystal_system"] = system
            entry["mesh_system"] = mesh
        else:  # 1D & 3D
            hm, system = meta_mapping[num]
            entry["hermann_mauguin"] = hm
            entry["crystal_system"] = system

        patched_count += 1

    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"[+] [{dim_tag}] Successfully patched {patched_count} entries in: {filename}")


def main() -> None:
    print("=" * 80)
    print(f"{'CANVAS SYMMETRY DATABASE PATCHER (PHYSICALLY RIGOROUS)':^80}")
    print("=" * 80)

    # 1. 0D Molecular/Cluster Point Groups (No crystal_system)
    patch_file("point_groups_0d_db.json", "0D", "point_groups", PG_META_0D)

    # 2. 1D Rod Groups
    patch_file("rod_groups_1d_db.json", "1D", "rod_groups", RG_META_1D)

    # 3. 2D Layer Groups (Mesh + Crystal System)
    patch_file("layer_groups_2d_db.json", "2D", "layer_groups", LG_META_2D)

    # 4. 3D Space Groups
    patch_file("space_groups_3d_db.json", "3D", "space_groups", SG_META_3D)

    print("-" * 80)
    print("[+] All databases patched: 0D preserves molecular physics, 1D-3D strictly standardized.")
    print("=" * 80)


if __name__ == "__main__":
    main()
