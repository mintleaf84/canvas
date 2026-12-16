# elements.py
"""
Element Data Repository

This module contains comprehensive data dictionaries for chemical elements,
including:
1. Color Schemes (VESTA, Jmol, PyMOL, VMD, Material, Alloy)
2. Atomic Radii (Atomic, van der Waals, Covalent, Ionic)
3. Periodic Table Layout and Metadata

Removed: Muted and Pastel schemes to streamline the interface.
"""

# =============================================================================
# 1. Color Schemes
# =============================================================================

# Source: VESTA (Visualization for Electronic and STructural Analysis)
# Description: Standard color palette used in VESTA software.
VESTA_COLORS = {
    'H': 0xFFCCCC, 'D': 0xCCCCFF, 'He': 0xFCEDCF, 'Li': 0x87E074, 'Be': 0x5FD87B,
    'B': 0x20A20F, 'C': 0x814929, 'N': 0xB0BABA, 'O': 0xFF0300, 'F': 0xB0BABA,
    'Ne': 0xFF38B5, 'Na': 0xFAEAD6, 'Mg': 0xFBC816, 'Al': 0x82B3D6, 'Si': 0x1B3BFA,
    'P': 0xC19DC3, 'S': 0xFFFA00, 'Cl': 0x32FC03, 'Ar': 0xD0FEC5, 'K': 0xA222F7,
    'Ca': 0x5BE2BD, 'Sc': 0xB663AC, 'Ti': 0x78CBFF, 'V': 0xE61A00, 'Cr': 0x00009E,
    'Mn': 0xA9099E, 'Fe': 0xB57200, 'Co': 0x0000B0, 'Ni': 0xB8BCBE, 'Cu': 0x2247DD,
    'Zn': 0x8F9082, 'Ga': 0x9FE474, 'Ge': 0x7E6FA6, 'As': 0x75D157, 'Se': 0x9AF010,
    'Br': 0x7F3103, 'Kr': 0xFAC2F3, 'Rb': 0xFF0099, 'Sr': 0x00FF27, 'Y': 0x67988E,
    'Zr': 0x00FF00, 'Nb': 0x4DB377, 'Mo': 0xB486B0, 'Tc': 0xCDAFCA, 'Ru': 0xCFB8AD,
    'Rh': 0xCFD2AB, 'Pd': 0xC2C4B9, 'Ag': 0xB8BCBE, 'Cd': 0xF21FDB, 'In': 0xD781BA,
    'Sn': 0x9B90BA, 'Sb': 0xD88350, 'Te': 0xAD9052, 'I': 0x8F1F8B, 'Xe': 0x9B9FD0,
    'Cs': 0x0FFFE0, 'Ba': 0x1EF02D, 'La': 0x5AC449, 'Ce': 0xD1FE06, 'Pr': 0xFDE206,
    'Nd': 0xFB8E07, 'Pm': 0x0000F5, 'Sm': 0xFD067E, 'Eu': 0xFA08D5, 'Gd': 0xC004FF,
    'Tb': 0x7104FD, 'Dy': 0x3106FE, 'Ho': 0x0742FA, 'Er': 0x49733B, 'Tm': 0x0000E0,
    'Yb': 0x27FEF5, 'Lu': 0x26FFB5, 'Hf': 0xB5B45A, 'Ta': 0xB89B56, 'W': 0x8E8A80,
    'Re': 0xB3B18E, 'Os': 0xC9B279, 'Ir': 0xCAD073, 'Pt': 0xCCC5BF, 'Au': 0xFFB338,
    'Hg': 0xD4B8CC, 'Tl': 0x96896D, 'Pb': 0x53535B, 'Bi': 0xD22FF8, 'Po': 0x0000FF,
    'At': 0x0000FF, 'Rn': 0xFFFF00, 'Fr': 0x000000, 'Ra': 0x6EAA59, 'Ac': 0x649EB3,
    'Th': 0x26FE78, 'Pa': 0x29FBAF, 'U': 0x7AC0AA, 'Np': 0x4D4D4D, 'Pu': 0x4D4D4D,
    'Am': 0x4D4D4D, 'XX': 0x4D4D4D
}

# Source: Jmol (Open-source Java viewer for chemical structures in 3D)
# Description: Widely accepted standard colors (CPK based).
JMOL_COLORS = {
    'H': 0xFFFFFF, 'He': 0xD9FFFF, 'Li': 0xCC80FF, 'Be': 0xC2FF00, 'B': 0xFFB5B5,
    'C': 0x909090, 'N': 0x3050F8, 'O': 0xFF0D0D, 'F': 0x90E050, 'Ne': 0xB3E3F5,
    'Na': 0xAB5CF2, 'Mg': 0x8AFF00, 'Al': 0xBFA6A6, 'Si': 0xF0C8A0, 'P': 0xFF8000,
    'S': 0xFFFF30, 'Cl': 0x1FF01F, 'Ar': 0x80D1E3, 'K': 0x8F40D4, 'Ca': 0x3DFF00,
    'Sc': 0xE6E6E6, 'Ti': 0xBFC2C7, 'V': 0xA6A6AB, 'Cr': 0x8A99C7, 'Mn': 0x9C7AC7,
    'Fe': 0xE06633, 'Co': 0xF090A0, 'Ni': 0x50D050, 'Cu': 0xC88033, 'Zn': 0x7D80B0,
    'Ga': 0xC28F8F, 'Ge': 0x668F8F, 'As': 0xBD80E3, 'Se': 0xFFA100, 'Br': 0xA62929,
    'Kr': 0x5CB8D1, 'Rb': 0x702EB0, 'Sr': 0x00FF00, 'Y': 0x94FFFF, 'Zr': 0x94E0E0,
    'Nb': 0x73C2C9, 'Mo': 0x54B5B5, 'Tc': 0x3B9E9E, 'Ru': 0x248F8F, 'Rh': 0x0A7D8C,
    'Pd': 0x006985, 'Ag': 0xC0C0C0, 'Cd': 0xFFD98F, 'In': 0xA67573, 'Sn': 0x668080,
    'Sb': 0x9E63B5, 'Te': 0xD47A00, 'I': 0x940094, 'Xe': 0x429EB0, 'Cs': 0x57178F,
    'Ba': 0x00C900, 'La': 0x70D4FF, 'Ce': 0xFFFFC7, 'Pr': 0xD9FFC7, 'Nd': 0xC7FFC7,
    'Pm': 0xA3FFC7, 'Sm': 0x8FFFC7, 'Eu': 0x61FFC7, 'Gd': 0x45FFC7, 'Tb': 0x30FFC7,
    'Dy': 0x1FFFC7, 'Ho': 0x00FF9C, 'Er': 0x00E675, 'Tm': 0x00D452, 'Yb': 0x00BF38,
    'Lu': 0x00AB24, 'Hf': 0x4DC2FF, 'Ta': 0x4DA6FF, 'W': 0x2194D6, 'Re': 0x267DAB,
    'Os': 0x266696, 'Ir': 0x175487, 'Pt': 0xD0D0E0, 'Au': 0xFFD123, 'Hg': 0xB8B8D0,
    'Tl': 0xA6544D, 'Pb': 0x575961, 'Bi': 0x9E4FB5, 'Po': 0xAB5C00, 'At': 0x754F45,
    'Rn': 0x428296, 'Fr': 0x420066, 'Ra': 0x007D00, 'Ac': 0x70ABFA, 'Th': 0x00BAFF,
    'Pa': 0x00A1FF, 'U': 0x008FFF, 'Np': 0x0080FF, 'Pu': 0x006BFF, 'Am': 0x545CF2,
    'Cm': 0x785CE3, 'Bk': 0x8A4FE3, 'Cf': 0xA136D4, 'Es': 0xB31FD4, 'Fm': 0xB31FBA,
    'Md': 0xB30DA6, 'No': 0xBD0D87, 'Lr': 0xC70066, 'Rf': 0xCC0059, 'Db': 0xD1004F,
    'Sg': 0xD90045, 'Bh': 0xE00038, 'Hs': 0xE6002E, 'Mt': 0xEB0026, 'XX': 0xFFC0CB
}

# Description: Custom alloy scheme, emphasizing metals.
ALLOY_COLORS = {
    'Ac': 0x70ABFA, 'Ag': 0x6C60D0, 'Al': 0x66D3BC, 'Am': 0x545CF2, 'Ar': 0xCFFEC4,
    'As': 0x74D057, 'At': 0x754F45, 'Au': 0x838F5D, 'B': 0x1FA20F, 'Ba': 0x0096FF,
    'Be': 0xFF00FF, 'Bh': 0xE00038, 'Bi': 0x00FF79, 'Bk': 0x8A4FE3, 'Br': 0x7E3102,
    'C': 0x4C4C4C, 'Ca': 0xFFFFFF, 'Cd': 0xFFD98F, 'Ce': 0xFFFFC7, 'Cf': 0xA136D4,
    'Cl': 0x31FC02, 'Cm': 0x785CE3, 'Co': 0x00FF79, 'Cr': 0xC5A3FF, 'Cs': 0xFF0000,
    'Cu': 0x8100FF, 'Db': 0xD1004F, 'Dy': 0x1FFFC7, 'Er': 0x00E675, 'Es': 0xB31FD4,
    'Eu': 0x61FFC7, 'F': 0xB0B9E6, 'Fe': 0x009786, 'Fm': 0xB31FBA, 'Fr': 0x420066,
    'Ga': 0xFF798F, 'Gd': 0x45FFC7, 'Ge': 0x7E6EA6, 'H': 0xFFCCCC, 'He': 0xFCE8CE,
    'Hf': 0x4DC2FF, 'Hg': 0xB8B8D0, 'Ho': 0x00FF9C, 'Hs': 0xE6002E, 'I': 0x940094,
    'In': 0x838F5D, 'Ir': 0x66D3BC, 'K': 0x00FF00, 'Kr': 0xFAC1F3, 'La': 0x5AC449,
    'Li': 0x003500, 'Lr': 0xC70066, 'Lu': 0x00AB24, 'Md': 0xB30DA6, 'Mg': 0xFFFF00,
    'Mn': 0x002E85, 'Mo': 0x54B5B5, 'Mt': 0xEB0026, 'N': 0xB0B9E6, 'Na': 0x0029FF,
    'Nb': 0x86E40F, 'Nd': 0xC7FFC7, 'Ne': 0xFE37B5, 'Ni': 0x63003E, 'No': 0xBD0D87,
    'Np': 0x0080FF, 'O': 0xFE0300, 'Os': 0x86E40F, 'P': 0xC09CC2, 'Pa': 0x00A1FF,
    'Pb': 0x009786, 'Pd': 0xA84A00, 'Pm': 0xA3FFC7, 'Po': 0xAB5C00, 'Pr': 0xD9FFC7,
    'Pt': 0xFF798F, 'Pu': 0x006BFF, 'Ra': 0x007D00, 'Rb': 0x00FFFF, 'Re': 0x267DAB,
    'Rf': 0xCC0059, 'Rh': 0x8100FF, 'Rn': 0x428296, 'Ru': 0x63003E, 'S': 0xFFFA00,
    'Sb': 0x9E63B5, 'Sc': 0xCF1A80, 'Se': 0x9AEF0F, 'Sg': 0xD90045, 'Si': 0x1B3BFA,
    'Sm': 0x8FFFC7, 'Sn': 0xC5A3FF, 'Sr': 0x269A00, 'Ta': 0x4DA6FF, 'Tb': 0x30FFC7,
    'Tc': 0x3B9E9E, 'Te': 0xD47A00, 'Th': 0x00BAFF, 'Ti': 0xD8DB7F, 'Tl': 0x002E85,
    'Tm': 0x00D452, 'U': 0x008FFF, 'V': 0xFF9600, 'W': 0x2194D6, 'Xe': 0x429EB0,
    'Y': 0x94FFFF, 'Yb': 0x00BF38, 'Zn': 0xA84A00, 'Zr': 0x6C60D0, 'XX': 0xFFC0CB
}

# Description: High saturation colors for dark backgrounds.
LUMINOUS_COLORS = {
    'H': 0xFFDCDC, 'He': 0xB4C8FF, 'Li': 0xFFB4FF, 'Be': 0xB4FFB4, 'B': 0xFFC896,
    'C': 0xC8C8C8, 'N': 0x78B4FF, 'O': 0xFF6464, 'F': 0x64FF64, 'Ne': 0xFF96FF,
    'Na': 0xFFFF64, 'Mg': 0x96FF96, 'Al': 0xB4C8FF, 'Si': 0xFFB464, 'P': 0xFF96C8,
    'S': 0xFFFF96, 'Cl': 0x64FF96, 'Ar': 0xC8C8FF, 'K': 0xFF64FF, 'Ca': 0x96FFC8,
    'Sc': 0xFFC8FF, 'Ti': 0x64C8FF, 'V': 0xFF7878, 'Cr': 0x78FF78, 'Mn': 0xFF78FF,
    'Fe': 0xFFB450, 'Co': 0x5096FF, 'Ni': 0xC8FFC8, 'Cu': 0xFF9650, 'Zn': 0xB4B4FF,
    'Ga': 0xC8FF96, 'Ge': 0xC8B4FF, 'As': 0x96FF64, 'Se': 0xFFFF64, 'Br': 0xFF7850,
    'Kr': 0xFFB4FF, 'Rb': 0xFF50FF, 'Sr': 0x64FF64, 'Y': 0xB4FFFF, 'Zr': 0x78FFC8,
    'Nb': 0x96C8FF, 'Mo': 0x64C8C8, 'Tc': 0x78C8C8, 'Ru': 0x64B4FF, 'Rh': 0x50C8FF,
    'Pd': 0xC8C8FF, 'Ag': 0xFFFFFF, 'Cd': 0xFFFF96, 'In': 0xC8B4FF, 'Sn': 0xB4B4FF,
    'Sb': 0xFF96FF, 'Te': 0xFFC864, 'I': 0xFF64FF, 'Xe': 0x96C8FF, 'Cs': 0xFF64C8,
    'Ba': 0x64FF96, 'La': 0x96FF96, 'Ce': 0xFFFFC8, 'Pr': 0xC8FFB4, 'Nd': 0xB4FFB4,
    'Pm': 0xA0FFB4, 'Sm': 0x96FFB4, 'Eu': 0x8CFFB4, 'Gd': 0x82FFB4, 'Tb': 0x78FFB4,
    'Dy': 0x6EFFB4, 'Ho': 0x64FFA0, 'Er': 0x5AFF96, 'Tm': 0x50FF8C, 'Yb': 0x46FF82,
    'Lu': 0x3CFF78, 'Hf': 0x78B4FF, 'Ta': 0x6EAAFF, 'W': 0x64A0FF, 'Re': 0x5AAAFF,
    'Os': 0x50A0FF, 'Ir': 0x4696FF, 'Pt': 0xDCDCFF, 'Au': 0xFFDC64, 'Hg': 0xC8C8FF,
    'Tl': 0xFFB4B4, 'Pb': 0xB4B4C8, 'Bi': 0xFF96FF, 'Po': 0xFFC896, 'At': 0xFF9696,
    'Rn': 0xB4C8FF, 'Fr': 0xFF78C8, 'Ra': 0x78FF78, 'Ac': 0x96C8FF, 'Th': 0x82BEFF,
    'Pa': 0x78B4FF, 'U': 0x6EAAFF, 'Np': 0x64A0FF, 'Pu': 0x5A96FF, 'Am': 0x648CFF,
    'Cm': 0x968CFF, 'Bk': 0xAA8CFF, 'Cf': 0xBE8CFF, 'Es': 0xD28CFF, 'Fm': 0xE68CFF,
    'Md': 0xFA8CFF, 'No': 0xFF8CE6, 'Lr': 0xFF8CC8, 'Rf': 0xFFA0B4, 'Db': 0xFFB4A0,
    'Sg': 0xFFC88C, 'Bh': 0xFFDC78, 'Hs': 0xFFF064, 'Mt': 0xFFFF50,
}

# --- Extended Color Schemes ---

# 1. PyMOL Style
# Description: Mimics PyMOL's standard colors. Carbon is bright green.
# Inherits from JMOL_COLORS to ensure all 118 elements are covered.
PYMOL_COLORS = JMOL_COLORS.copy()
PYMOL_COLORS.update({
    # Basic Organics
    'H': 0xFFFFFF, 'C': 0x33FF33, 'N': 0x3333FF, 'O': 0xFF3333,
    'S': 0xE5C540, 'P': 0xFF8000,

    # Halogens (PyMOL prefers Cyan/Green shades)
    'F': 0x33CCCC, 'Cl': 0x1F7A1F, 'Br': 0xA52A2A, 'I': 0xA020F0,

    # Alkali & Alkaline Earth
    'Li': 0xCC80FF, 'Na': 0xAB5CF2, 'K': 0x8F40D4, 'Rb': 0x702EB0, 'Cs': 0x57178F,
    'Be': 0xC2FF00, 'Mg': 0x8AFF00, 'Ca': 0x3DFF00, 'Sr': 0x00FF00, 'Ba': 0x00C900,

    # Transition Metals (Darker shades)
    'Fe': 0xE06633, 'Co': 0xF090A0, 'Ni': 0x50D050, 'Cu': 0xC88033, 'Zn': 0x7D80B0,
    'Ti': 0xBFC2C7, 'Ag': 0xC0C0C0, 'Au': 0xFFD123, 'Pt': 0xD0D0E0, 'Hg': 0xB8B8D0,

    # Others
    'B': 0xFFB5B5, 'Al': 0xBFA6A6, 'Si': 0xF0C8A0, 'As': 0xBD80E3, 'Se': 0xFFA100,

    # Noble Gases
    'He': 0xD9FFFF, 'Ne': 0xB3E3F5, 'Ar': 0x80D1E3, 'Kr': 0x5CB8D1, 'Xe': 0x429EB0
})

# 2. VMD Style
# Description: Mimics VMD (Visual Molecular Dynamics). Carbon is Cyan.
# Features high contrast colors. Inherits from JMOL_COLORS.
VMD_COLORS = JMOL_COLORS.copy()
VMD_COLORS.update({
    # VMD Classics
    'H': 0xFFFFFF, 'C': 0x00FFFF, 'N': 0x0000FF, 'O': 0xFF0000,
    'S': 0xFFFF00, 'P': 0xD4A017,

    # Halogens
    'F': 0xDAA520, 'Cl': 0x00FF00, 'Br': 0xA52A2A, 'I': 0xA020F0,

    # Metals
    'Li': 0xB22222, 'Na': 0xDAA520, 'K': 0xFFA500,
    'Mg': 0x228B22, 'Ca': 0x808080, 'Zn': 0x7B68EE,
    'Fe': 0xFFA500, 'Ag': 0x808090, 'Au': 0xFFD700,

    # Noble Gases (Often pinkish in VMD)
    'He': 0xFFC0CB, 'Ne': 0xFFC0CB, 'Ar': 0xFFC0CB
})

# 3. Material Design
# Description: Modern, flat, matte colors based on Google's Material Design.
# Features lower saturation and consistent grouping colors.
MATERIAL_COLORS = JMOL_COLORS.copy()
MATERIAL_COLORS.update({
    # Non-metals (Matte)
    'H': 0xF5F5F5, 'C': 0x37474F, 'N': 0x5C6BC0, 'O': 0xEF5350,
    'S': 0xFDD835, 'P': 0xFFA726, 'Se': 0xFFB74D,

    # Halogens (Green/Cyan/Brown)
    'F': 0x26C6DA, 'Cl': 0x66BB6A, 'Br': 0x8D6E63, 'I': 0x7E57C2, 'At': 0x5D4037,

    # Alkali Metals (Purple)
    'Li': 0xCE93D8, 'Na': 0x9575CD, 'K': 0x7986CB, 'Rb': 0x5E35B1, 'Cs': 0x4527A0,

    # Alkaline Earth (Green/Lime)
    'Be': 0xDCE775, 'Mg': 0x81C784, 'Ca': 0xAED581, 'Sr': 0x9CCC65, 'Ba': 0x8BC34A,

    # Transition Metals (Blue Grey / Metallic)
    'Sc': 0xE0E0E0, 'Ti': 0xCFD8DC, 'V': 0xB0BEC5, 'Cr': 0x90A4AE, 'Mn': 0x78909C,
    'Fe': 0xFF7043,  # Deep Orange for Iron
    'Co': 0x546E7A, 'Ni': 0x455A64, 'Cu': 0xA1887F, 'Zn': 0x78909C,
    'Y': 0xEEEEEE, 'Zr': 0xE0E0E0, 'Nb': 0xBDBDBD, 'Mo': 0x9E9E9E,
    'Ag': 0xF5F5F5, 'Au': 0xFFD54F, 'Pt': 0xE0E0E0, 'Hg': 0xBDBDBD,

    # Noble Gases (Indigo/Blue)
    'He': 0xE8EAF6, 'Ne': 0xC5CAE9, 'Ar': 0x9FA8DA, 'Kr': 0x7986CB, 'Xe': 0x5C6BC0,

    # Lanthanides/Actinides (Pink/Purple)
    'La': 0xF8BBD0, 'Ce': 0xF48FB1, 'Pr': 0xF06292, 'Nd': 0xEC407A,
    'Ac': 0xE1BEE7, 'Th': 0xCE93D8, 'U': 0xBA68C8
})

# Master dictionary mapping scheme names to data dictionaries
COLOR_SCHEMES = {
    'jmol': JMOL_COLORS,
    'vesta': VESTA_COLORS,
    'alloy': ALLOY_COLORS,
    'luminous': LUMINOUS_COLORS,
    # Removed 'muted' and 'pastel'
    'pymol': PYMOL_COLORS,
    'vmd': VMD_COLORS,
    'material': MATERIAL_COLORS,
}


# =============================================================================
# 2. Atomic Radii Data (Unit: Angstrom)
# =============================================================================

# Source: Empirical Atomic Radii
# Note: Used for standard "Atomic" radius visualization.
ATOMIC_RADII = {
    'H': 0.46, 'He': 1.60, 'Li': 0.68, 'Be': 0.35, 'B': 0.82, 'C': 0.85, 'N': 0.75,
    'O': 0.74, 'F': 0.72, 'Ne': 1.12, 'Na': 1.54, 'Mg': 1.37, 'Al': 1.33, 'Si': 1.17,
    'P': 1.06, 'S': 1.02, 'Cl': 0.99, 'Ar': 1.54, 'K': 1.33, 'Ca': 1.74, 'Sc': 1.91,
    'Ti': 1.63, 'V': 1.61, 'Cr': 1.55, 'Mn': 1.42, 'Fe': 1.37, 'Co': 1.55, 'Ni': 1.55,
    'Cu': 1.17, 'Zn': 1.47, 'Ga': 1.52, 'Ge': 1.53, 'As': 1.55, 'Se': 1.46, 'Br': 1.44,
    'Kr': 1.60, 'Rb': 2.78, 'Sr': 2.45, 'Y': 2.08, 'Zr': 1.89, 'Nb': 1.73, 'Mo': 1.56,
    'Tc': 1.65, 'Ru': 1.63, 'Rh': 1.65, 'Pd': 1.68, 'Ag': 1.75, 'Cd': 1.79, 'In': 1.93,
    'Sn': 1.71, 'Sb': 1.75, 'Te': 1.73, 'I': 1.63, 'Xe': 1.70, 'Cs': 2.95, 'Ba': 2.47,
    'La': 2.17, 'Ce': 1.82, 'Pr': 2.12, 'Nd': 2.11, 'Pm': 2.11, 'Sm': 2.10, 'Eu': 2.29,
    'Gd': 2.09, 'Tb': 2.06, 'Dy': 2.05, 'Ho': 2.04, 'Er': 2.03, 'Tm': 2.03, 'Yb': 2.24,
    'Lu': 2.02, 'Hf': 1.86, 'Ta': 1.73, 'W': 1.58, 'Re': 1.67, 'Os': 1.64, 'Ir': 1.66,
    'Pt': 1.69, 'Au': 1.74, 'Hg': 1.80, 'Tl': 2.00, 'Pb': 2.05, 'Bi': 1.85, 'Po': 1.48,
    'At': 5.43, 'Rn': 1.90, 'Fr': 3.15, 'Ra': 2.52, 'Ac': 2.18, 'Th': 2.10, 'Pa': 1.91,
    'U': 1.69, 'Np': 0.95, 'Pu': 1.81, 'Am': 1.61, 'Cm': 0.91, 'Bk': 0.90, 'Cf': 1.85,
    'Es': 2.22, 'Fm': 0.87, 'Md': 0.86, 'No': 0.85, 'Lr': 0.84, 'Rf': 0.84, 'Db': 1.85,
    'Sg': 0.84, 'Bh': 0.84, 'Hs': 0.84, 'Mt': 0.84, 'X': 0.40, 'XX': 0.40
}

# Source: GaussView 6 "Rstd" column
# Description: Standard radii for visualization rendering, not strict physical values.
STD_RADII = {
    'H': 0.395, 'He': 0.395, 'Li': 0.495, 'Be': 0.495, 'B': 0.545, 'C': 0.545, 'N': 0.545,
    'O': 0.545, 'F': 0.545, 'Ne': 0.545, 'Na': 0.595, 'Mg': 0.595, 'Al': 0.595, 'Si': 0.595,
    'P': 0.595, 'S': 0.595, 'Cl': 0.595, 'Ar': 0.595, 'K': 0.625, 'Ca': 0.625, 'Sc': 0.625,
    'Ti': 0.625, 'V': 0.625, 'Cr': 0.625, 'Mn': 0.625, 'Fe': 0.625, 'Co': 0.625, 'Ni': 0.625,
    'Cu': 0.625, 'Zn': 0.625, 'Ga': 0.625, 'Ge': 0.625, 'As': 0.625, 'Se': 0.625, 'Br': 0.625,
    'Kr': 0.625, 'Rb': 0.645, 'Sr': 0.645, 'Y': 0.645, 'Zr': 0.645, 'Nb': 0.645, 'Mo': 0.645,
    'Tc': 0.645, 'Ru': 0.645, 'Rh': 0.645, 'Pd': 0.645, 'Ag': 0.645, 'Cd': 0.645, 'In': 0.645,
    'Sn': 0.645, 'Sb': 0.645, 'Te': 0.645, 'I': 0.645, 'Xe': 0.645, 'Cs': 0.675, 'Ba': 0.675,
    'La': 0.675, 'Ce': 0.675, 'Pr': 0.675, 'Nd': 0.675, 'Pm': 0.675, 'Sm': 0.675, 'Eu': 0.675,
    'Gd': 0.675, 'Tb': 0.675, 'Dy': 0.675, 'Ho': 0.675, 'Er': 0.675, 'Tm': 0.675, 'Yb': 0.675,
    'Lu': 0.675, 'Hf': 0.675, 'Ta': 0.675, 'W': 0.675, 'Re': 0.675, 'Os': 0.675, 'Ir': 0.675,
    'Pt': 0.675, 'Au': 0.675, 'Hg': 0.675, 'Tl': 0.675, 'Pb': 0.675, 'Bi': 0.675, 'Po': 0.675,
    'At': 0.675, 'Rn': 0.675, 'Fr': 0.695, 'Ra': 0.695, 'Ac': 0.695, 'Th': 0.695, 'Pa': 0.695,
    'U': 0.695, 'Np': 0.695, 'Pu': 0.695, 'Am': 0.695, 'Cm': 0.695, 'Bk': 0.695, 'Cf': 0.695,
    'Es': 0.695, 'Fm': 0.695, 'Md': 0.695, 'No': 0.695, 'Lr': 0.695, 'Rf': 0.695, 'Db': 0.695,
    'Sg': 0.695, 'Bh': 0.695, 'Hs': 0.695, 'Mt': 0.695, 'Ds': 0.695, 'Rg': 0.695, 'Cn': 0.295,
    'Nh': 0.295
}

# Source: Alvarez 2013 (S. Alvarez, Dalton Trans, 2013, 42, 8617)
# Supplement: Mantina 2009 (For elements missing in Alvarez, e.g., At)
VDW_RADII = {
    'H': 1.20, 'He': 1.40, 'Li': 2.12, 'Be': 1.98, 'B': 1.91, 'C': 1.77, 'N': 1.66,
    'O': 1.50, 'F': 1.46, 'Ne': 1.58, 'Na': 2.50, 'Mg': 2.51, 'Al': 2.25, 'Si': 2.19,
    'P': 1.90, 'S': 1.89, 'Cl': 1.82, 'Ar': 1.83, 'K': 2.73, 'Ca': 2.62, 'Sc': 2.58,
    'Ti': 2.46, 'V': 2.42, 'Cr': 2.45, 'Mn': 2.45, 'Fe': 2.44, 'Co': 2.40, 'Ni': 2.40,
    'Cu': 2.38, 'Zn': 2.39, 'Ga': 2.32, 'Ge': 2.29, 'As': 1.88, 'Se': 1.82, 'Br': 1.86,
    'Kr': 2.25, 'Rb': 3.21, 'Sr': 2.84, 'Y': 2.75, 'Zr': 2.52, 'Nb': 2.56, 'Mo': 2.45,
    'Tc': 2.44, 'Ru': 2.46, 'Rh': 2.44, 'Pd': 2.15, 'Ag': 2.53, 'Cd': 2.49, 'In': 2.43,
    'Sn': 2.42, 'Sb': 2.47, 'Te': 1.99, 'I': 2.04, 'Xe': 2.06, 'Cs': 3.48, 'Ba': 3.03,
    'La': 2.98, 'Ce': 2.88, 'Pr': 2.92, 'Nd': 2.95, 'Sm': 2.90, 'Eu': 2.87, 'Gd': 2.83,
    'Tb': 2.79, 'Dy': 2.87, 'Ho': 2.81, 'Er': 2.83, 'Tm': 2.79, 'Yb': 2.80, 'Lu': 2.74,
    'Hf': 2.63, 'Ta': 2.53, 'W': 2.57, 'Re': 2.49, 'Os': 2.48, 'Ir': 2.41, 'Pt': 2.29,
    'Au': 2.32, 'Hg': 2.45, 'Tl': 2.47, 'Pb': 2.60, 'Bi': 2.54, 'Po': 1.97,  # Mantina
    'At': 2.02,  # Mantina
    'Rn': 2.20,  # Mantina
    'Fr': 3.48,  # Mantina
    'Ra': 2.83,  # Mantina
    'Ac': 2.80, 'Th': 2.93, 'Pa': 2.88, 'U': 2.71, 'Np': 2.82, 'Pu': 2.81, 'Am': 2.83,
    'Cm': 3.05, 'Bk': 3.40, 'Cf': 3.05, 'Es': 2.70
}

# Source: Cordero 2008 (Based on CSD crystal data statistics)
# Supplement: Pyykko 2014 (For theoretical values of superheavy elements > Bk)
COVALENT_RADII = {
    'H': 0.31, 'He': 0.28, 'Li': 1.28, 'Be': 0.96, 'B': 0.84, 'C': 0.76, 'N': 0.71,
    'O': 0.66, 'F': 0.57, 'Ne': 0.58, 'Na': 1.66, 'Mg': 1.41, 'Al': 1.21, 'Si': 1.11,
    'P': 1.07, 'S': 1.05, 'Cl': 1.02, 'Ar': 1.06, 'K': 2.03, 'Ca': 1.76, 'Sc': 1.70,
    'Ti': 1.60, 'V': 1.53, 'Cr': 1.39, 'Mn': 1.39, 'Fe': 1.32, 'Co': 1.26, 'Ni': 1.24,
    'Cu': 1.32, 'Zn': 1.22, 'Ga': 1.22, 'Ge': 1.20, 'As': 1.19, 'Se': 1.20, 'Br': 1.20,
    'Kr': 1.16, 'Rb': 2.20, 'Sr': 1.95, 'Y': 1.90, 'Zr': 1.75, 'Nb': 1.64, 'Mo': 1.54,
    'Tc': 1.47, 'Ru': 1.46, 'Rh': 1.42, 'Pd': 1.39, 'Ag': 1.45, 'Cd': 1.44, 'In': 1.42,
    'Sn': 1.39, 'Sb': 1.39, 'Te': 1.38, 'I': 1.39, 'Xe': 1.40, 'Cs': 2.44, 'Ba': 2.15,
    'La': 2.07, 'Ce': 2.04, 'Pr': 2.03, 'Nd': 2.01, 'Pm': 1.99, 'Sm': 1.98, 'Eu': 1.98,
    'Gd': 1.96, 'Tb': 1.94, 'Dy': 1.92, 'Ho': 1.92, 'Er': 1.89, 'Tm': 1.90, 'Yb': 1.87,
    'Lu': 1.87, 'Hf': 1.75, 'Ta': 1.70, 'W': 1.62, 'Re': 1.51, 'Os': 1.44, 'Ir': 1.41,
    'Pt': 1.36, 'Au': 1.36, 'Hg': 1.32, 'Tl': 1.45, 'Pb': 1.46, 'Bi': 1.48, 'Po': 1.40,
    'At': 1.50, 'Rn': 1.50, 'Fr': 2.60, 'Ra': 2.21, 'Ac': 2.15, 'Th': 2.06, 'Pa': 2.00,
    'U': 1.96, 'Np': 1.90, 'Pu': 1.87, 'Am': 1.80, 'Cm': 1.69,
    # Pyykko 2014 data for heavier elements
    'Bk': 1.68, 'Cf': 1.68, 'Es': 1.65, 'Fm': 1.67, 'Md': 1.73, 'No': 1.76, 'Lr': 1.61,
    'Rf': 1.57, 'Db': 1.49, 'Sg': 1.43, 'Bh': 1.41, 'Hs': 1.34, 'Mt': 1.29, 'Ds': 1.28,
    'Rg': 1.21, 'Cn': 1.22, 'Nh': 1.36, 'Fl': 1.43, 'Mc': 1.62, 'Lv': 1.75, 'Ts': 1.65,
    'Og': 1.57
}

# Source: VESTA elements.ini
# Description: Default ionic radii used in Bond Valence Sum (BVS) calculations.
# Values typically correspond to the most common oxidation state (Shannon radii).
IONIC_RADII = {
    'H': 0.200, 'D': 0.200, 'He': 1.220, 'Li': 0.590, 'Be': 0.270, 'B': 0.110,
    'C': 0.150, 'N': 1.460, 'O': 1.400, 'F': 1.330, 'Ne': 1.600, 'Na': 1.020,
    'Mg': 0.720, 'Al': 0.390, 'Si': 0.260, 'P': 0.170, 'S': 1.840, 'Cl': 1.810,
    'Ar': 1.920, 'K': 1.510, 'Ca': 1.120, 'Sc': 0.745, 'Ti': 0.605, 'V': 0.580,
    'Cr': 0.615, 'Mn': 0.830, 'Fe': 0.780, 'Co': 0.745, 'Ni': 0.690, 'Cu': 0.730,
    'Zn': 0.740, 'Ga': 0.620, 'Ge': 0.530, 'As': 0.335, 'Se': 1.980, 'Br': 1.960,
    'Kr': 1.980, 'Rb': 1.610, 'Sr': 1.260, 'Y': 1.019, 'Zr': 0.720, 'Nb': 0.640,
    'Mo': 0.590, 'Tc': 0.560, 'Ru': 0.620, 'Rh': 0.665, 'Pd': 0.860, 'Ag': 1.150,
    'Cd': 0.950, 'In': 0.800, 'Sn': 0.690, 'Sb': 0.760, 'Te': 2.210, 'I': 2.200,
    'Xe': 0.480, 'Cs': 1.740, 'Ba': 1.420, 'La': 1.160, 'Ce': 0.970, 'Pr': 1.126,
    'Nd': 1.109, 'Pm': 1.093, 'Sm': 1.270, 'Eu': 1.066, 'Gd': 1.053, 'Tb': 1.040,
    'Dy': 1.027, 'Ho': 1.015, 'Er': 1.004, 'Tm': 0.994, 'Yb': 0.985, 'Lu': 0.977,
    'Hf': 0.710, 'Ta': 0.640, 'W': 0.600, 'Re': 0.530, 'Os': 0.630, 'Ir': 0.625,
    'Pt': 0.625, 'Au': 1.370, 'Hg': 1.020, 'Tl': 0.885, 'Pb': 1.190, 'Bi': 1.030,
    'Po': 0.940, 'At': 0.620, 'Rn': 0.800, 'Fr': 1.800, 'Ra': 1.480, 'Ac': 1.120,
    'Th': 1.050, 'Pa': 0.780, 'U': 0.730, 'Np': 0.750, 'Pu': 0.860, 'Am': 0.975,
    'XX': 0.800
}

# Master dictionary for Radius lookups
# Note: 'Uniform' logic is handled dynamically in callbacks, not stored here.
RADIUS_PRESETS = {
    'atomic': ATOMIC_RADII,
    'vdw': VDW_RADII,
    'covalent': COVALENT_RADII,
    'ionic': IONIC_RADII
}


# =============================================================================
# 3. Periodic Table Metadata
# =============================================================================

# Colors used for background shading in the Periodic Table UI
GROUP_COLORS = {
    "alkali_metal": "#ffc4c4",
    "alkaline_earth_metal": "#ffdac4",
    "lanthanide": "#c4ffff",
    "actinide": "#ffc4f4",
    "transition_metal": "#d4d4ff",
    "post_transition_metal": "#c4ffc4",
    "metalloid": "#d4d4aa",
    "reactive_non_metal": "#ffffc4",
    "noble_gas": "#f4c4ff",
    "hydrogen_special": "#c4ffff"
}

# Metadata for every element (Group, Atomic Number, Name)
ELEMENT_DETAILS = {
    'H': {'group': 'hydrogen_special', 'number': 1, 'name': 'Hydrogen'},
    'He': {'group': 'noble_gas', 'number': 2, 'name': 'Helium'},
    'Li': {'group': 'alkali_metal', 'number': 3, 'name': 'Lithium'},
    'Be': {'group': 'alkaline_earth_metal', 'number': 4, 'name': 'Beryllium'},
    'B': {'group': 'metalloid', 'number': 5, 'name': 'Boron'},
    'C': {'group': 'reactive_non_metal', 'number': 6, 'name': 'Carbon'},
    'N': {'group': 'reactive_non_metal', 'number': 7, 'name': 'Nitrogen'},
    'O': {'group': 'reactive_non_metal', 'number': 8, 'name': 'Oxygen'},
    'F': {'group': 'reactive_non_metal', 'number': 9, 'name': 'Fluorine'},
    'Ne': {'group': 'noble_gas', 'number': 10, 'name': 'Neon'},
    'Na': {'group': 'alkali_metal', 'number': 11, 'name': 'Sodium'},
    'Mg': {'group': 'alkaline_earth_metal', 'number': 12, 'name': 'Magnesium'},
    'Al': {'group': 'post_transition_metal', 'number': 13, 'name': 'Aluminium'},
    'Si': {'group': 'metalloid', 'number': 14, 'name': 'Silicon'},
    'P': {'group': 'reactive_non_metal', 'number': 15, 'name': 'Phosphorus'},
    'S': {'group': 'reactive_non_metal', 'number': 16, 'name': 'Sulfur'},
    'Cl': {'group': 'reactive_non_metal', 'number': 17, 'name': 'Chlorine'},
    'Ar': {'group': 'noble_gas', 'number': 18, 'name': 'Argon'},
    'K': {'group': 'alkali_metal', 'number': 19, 'name': 'Potassium'},
    'Ca': {'group': 'alkaline_earth_metal', 'number': 20, 'name': 'Calcium'},
    'Sc': {'group': 'transition_metal', 'number': 21, 'name': 'Scandium'},
    'Ti': {'group': 'transition_metal', 'number': 22, 'name': 'Titanium'},
    'V': {'group': 'transition_metal', 'number': 23, 'name': 'Vanadium'},
    'Cr': {'group': 'transition_metal', 'number': 24, 'name': 'Chromium'},
    'Mn': {'group': 'transition_metal', 'number': 25, 'name': 'Manganese'},
    'Fe': {'group': 'transition_metal', 'number': 26, 'name': 'Iron'},
    'Co': {'group': 'transition_metal', 'number': 27, 'name': 'Cobalt'},
    'Ni': {'group': 'transition_metal', 'number': 28, 'name': 'Nickel'},
    'Cu': {'group': 'transition_metal', 'number': 29, 'name': 'Copper'},
    'Zn': {'group': 'transition_metal', 'number': 30, 'name': 'Zinc'},
    'Ga': {'group': 'post_transition_metal', 'number': 31, 'name': 'Gallium'},
    'Ge': {'group': 'metalloid', 'number': 32, 'name': 'Germanium'},
    'As': {'group': 'metalloid', 'number': 33, 'name': 'Arsenic'},
    'Se': {'group': 'reactive_non_metal', 'number': 34, 'name': 'Selenium'},
    'Br': {'group': 'reactive_non_metal', 'number': 35, 'name': 'Bromine'},
    'Kr': {'group': 'noble_gas', 'number': 36, 'name': 'Krypton'},
    'Rb': {'group': 'alkali_metal', 'number': 37, 'name': 'Rubidium'},
    'Sr': {'group': 'alkaline_earth_metal', 'number': 38, 'name': 'Strontium'},
    'Y': {'group': 'transition_metal', 'number': 39, 'name': 'Yttrium'},
    'Zr': {'group': 'transition_metal', 'number': 40, 'name': 'Zirconium'},
    'Nb': {'group': 'transition_metal', 'number': 41, 'name': 'Niobium'},
    'Mo': {'group': 'transition_metal', 'number': 42, 'name': 'Molybdenum'},
    'Tc': {'group': 'transition_metal', 'number': 43, 'name': 'Technetium'},
    'Ru': {'group': 'transition_metal', 'number': 44, 'name': 'Ruthenium'},
    'Rh': {'group': 'transition_metal', 'number': 45, 'name': 'Rhodium'},
    'Pd': {'group': 'transition_metal', 'number': 46, 'name': 'Palladium'},
    'Ag': {'group': 'transition_metal', 'number': 47, 'name': 'Silver'},
    'Cd': {'group': 'transition_metal', 'number': 48, 'name': 'Cadmium'},
    'In': {'group': 'post_transition_metal', 'number': 49, 'name': 'Indium'},
    'Sn': {'group': 'post_transition_metal', 'number': 50, 'name': 'Tin'},
    'Sb': {'group': 'metalloid', 'number': 51, 'name': 'Antimony'},
    'Te': {'group': 'metalloid', 'number': 52, 'name': 'Tellurium'},
    'I': {'group': 'reactive_non_metal', 'number': 53, 'name': 'Iodine'},
    'Xe': {'group': 'noble_gas', 'number': 54, 'name': 'Xenon'},
    'Cs': {'group': 'alkali_metal', 'number': 55, 'name': 'Caesium'},
    'Ba': {'group': 'alkaline_earth_metal', 'number': 56, 'name': 'Barium'},
    'La': {'group': 'transition_metal', 'number': 57, 'name': 'Lanthanum'},
    'Ce': {'group': 'lanthanide', 'number': 58, 'name': 'Cerium'},
    'Pr': {'group': 'lanthanide', 'number': 59, 'name': 'Praseodymium'},
    'Nd': {'group': 'lanthanide', 'number': 60, 'name': 'Neodymium'},
    'Pm': {'group': 'lanthanide', 'number': 61, 'name': 'Promethium'},
    'Sm': {'group': 'lanthanide', 'number': 62, 'name': 'Samarium'},
    'Eu': {'group': 'lanthanide', 'number': 63, 'name': 'Europium'},
    'Gd': {'group': 'lanthanide', 'number': 64, 'name': 'Gadolinium'},
    'Tb': {'group': 'lanthanide', 'number': 65, 'name': 'Terbium'},
    'Dy': {'group': 'lanthanide', 'number': 66, 'name': 'Dysprosium'},
    'Ho': {'group': 'lanthanide', 'number': 67, 'name': 'Holmium'},
    'Er': {'group': 'lanthanide', 'number': 68, 'name': 'Erbium'},
    'Tm': {'group': 'lanthanide', 'number': 69, 'name': 'Thulium'},
    'Yb': {'group': 'lanthanide', 'number': 70, 'name': 'Ytterbium'},
    'Lu': {'group': 'lanthanide', 'number': 71, 'name': 'Lutetium'},
    'Hf': {'group': 'transition_metal', 'number': 72, 'name': 'Hafnium'},
    'Ta': {'group': 'transition_metal', 'number': 73, 'name': 'Tantalum'},
    'W': {'group': 'transition_metal', 'number': 74, 'name': 'Tungsten'},
    'Re': {'group': 'transition_metal', 'number': 75, 'name': 'Rhenium'},
    'Os': {'group': 'transition_metal', 'number': 76, 'name': 'Osmium'},
    'Ir': {'group': 'transition_metal', 'number': 77, 'name': 'Iridium'},
    'Pt': {'group': 'transition_metal', 'number': 78, 'name': 'Platinum'},
    'Au': {'group': 'transition_metal', 'number': 79, 'name': 'Gold'},
    'Hg': {'group': 'transition_metal', 'number': 80, 'name': 'Mercury'},
    'Tl': {'group': 'post_transition_metal', 'number': 81, 'name': 'Thallium'},
    'Pb': {'group': 'post_transition_metal', 'number': 82, 'name': 'Lead'},
    'Bi': {'group': 'post_transition_metal', 'number': 83, 'name': 'Bismuth'},
    'Po': {'group': 'post_transition_metal', 'number': 84, 'name': 'Polonium'},
    'At': {'group': 'metalloid', 'number': 85, 'name': 'Astatine'},
    'Rn': {'group': 'noble_gas', 'number': 86, 'name': 'Radon'},
    'Fr': {'group': 'alkali_metal', 'number': 87, 'name': 'Francium'},
    'Ra': {'group': 'alkaline_earth_metal', 'number': 88, 'name': 'Radium'},
    'Ac': {'group': 'transition_metal', 'number': 89, 'name': 'Actinium'},
    'Th': {'group': 'actinide', 'number': 90, 'name': 'Thorium'},
    'Pa': {'group': 'actinide', 'number': 91, 'name': 'Protactinium'},
    'U': {'group': 'actinide', 'number': 92, 'name': 'Uranium'},
    'Np': {'group': 'actinide', 'number': 93, 'name': 'Neptunium'},
    'Pu': {'group': 'actinide', 'number': 94, 'name': 'Plutonium'},
    'Am': {'group': 'actinide', 'number': 95, 'name': 'Americium'},
    'Cm': {'group': 'actinide', 'number': 96, 'name': 'Curium'},
    'Bk': {'group': 'actinide', 'number': 97, 'name': 'Berkelium'},
    'Cf': {'group': 'actinide', 'number': 98, 'name': 'Californium'},
    'Es': {'group': 'actinide', 'number': 99, 'name': 'Einsteinium'},
    'Fm': {'group': 'actinide', 'number': 100, 'name': 'Fermium'},
    'Md': {'group': 'actinide', 'number': 101, 'name': 'Mendelevium'},
    'No': {'group': 'actinide', 'number': 102, 'name': 'Nobelium'},
    'Lr': {'group': 'actinide', 'number': 103, 'name': 'Lawrencium'},
    'Rf': {'group': 'transition_metal', 'number': 104, 'name': 'Rutherfordium'},
    'Db': {'group': 'transition_metal', 'number': 105, 'name': 'Dubnium'},
    'Sg': {'group': 'transition_metal', 'number': 106, 'name': 'Seaborgium'},
    'Bh': {'group': 'transition_metal', 'number': 107, 'name': 'Bohrium'},
    'Hs': {'group': 'transition_metal', 'number': 108, 'name': 'Hassium'},
    'Mt': {'group': 'transition_metal', 'number': 109, 'name': 'Meitnerium'},
    'Ds': {'group': 'transition_metal', 'number': 110, 'name': 'Darmstadtium'},
    'Rg': {'group': 'transition_metal', 'number': 111, 'name': 'Roentgenium'},
    'Cn': {'group': 'transition_metal', 'number': 112, 'name': 'Copernicium'},
    'Nh': {'group': 'post_transition_metal', 'number': 113, 'name': 'Nihonium'},
    'Fl': {'group': 'post_transition_metal', 'number': 114, 'name': 'Flerovium'},
    'Mc': {'group': 'post_transition_metal', 'number': 115, 'name': 'Moscovium'},
    'Lv': {'group': 'post_transition_metal', 'number': 116, 'name': 'Livermorium'},
    'Ts': {'group': 'metalloid', 'number': 117, 'name': 'Tennessine'},
    'Og': {'group': 'noble_gas', 'number': 118, 'name': 'Oganesson'},
}

# Layout grid for the Periodic Table UI
periodic_table_layout_data = [
    ['H', None, None, None, None, None, None, None, None, None, None, None,
     None, None, None, None, None, 'He'],
    ['Li', 'Be', None, None, None, None, None, None, None, None, None, None,
     'B', 'C', 'N', 'O', 'F', 'Ne'],
    ['Na', 'Mg', None, None, None, None, None, None, None, None, None, None,
     'Al', 'Si', 'P', 'S', 'Cl', 'Ar'],
    ['K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
     'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr'],
    ['Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
     'In', 'Sn', 'Sb', 'Te', 'I', 'Xe'],
    ['Cs', 'Ba', 'La', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
     'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn'],
    ['Fr', 'Ra', 'Ac', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds', 'Rg', 'Cn',
     'Nh', 'Fl', 'Mc', 'Lv', 'Ts', 'Og']
]

lanthanides_data = [
    'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm',
    'Yb', 'Lu'
]

actinides_data = [
    'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm', 'Md',
    'No', 'Lr'
]

METAL_GROUPS = {
    "alkali_metal", "alkaline_earth_metal", "lanthanide",
    "actinide", "transition_metal", "post_transition_metal"
}

# Set of metal symbols derived from the details dictionary
METAL_ELEMENTS = {
    symbol for symbol, details in ELEMENT_DETAILS.items()
    if details['group'] in METAL_GROUPS
}