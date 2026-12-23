"""Molecular presets from bond parameters or equilibrium Cartesian coordinates.

坐标由键长/键角或平衡笛卡尔坐标给定, `--ratio` 和 geo.jl 一样整体缩放. 单位 Angstrom.
点群 GROUPS 只列 Abelian 群; 非 Abelian 群在 pyscf_integrals.py 里落到子群.
"""

import math
import re


# 点群 -> 不可约表示个数 (PySCF 的 irrep 编号从 0 开始).
GROUPS = {"C1": 1, "Cs": 2, "Ci": 2, "C2": 2, "C2v": 4, "C2h": 4, "D2": 4, "D2h": 8}

# Non 组的平衡笛卡尔坐标 (Angstrom). 构型和文献来源见 docs/common-systems.md.
_C1_EQUILIBRIUM = {
    # 以下五个构型用 PySCF 2.12.1 做 DF-PBE0/def2-SVP 优化, 积分网格 level 3.
    "chbrclf": (
        ("C", -0.007856554274, -0.008542776112, -0.018231027008),
        ("H", 0.606545666942, 0.622958801834, 0.636142641380),
        ("F", 0.768700378988, -0.778717768815, -0.777337431495),
        ("Cl", -0.998058789109, 1.035955439692, -1.032411773893),
        ("Br", -1.093327940110, -1.125687815043, 1.135257264636),
    ),
    "ethanol_gauche": (
        ("C", -1.209864804839, -0.235631558257, 0.002266572507),
        ("C", 0.111386030293, 0.509175429442, 0.021659360213),
        ("O", 1.224995880569, -0.343606638849, -0.017792200102),
        ("H", -1.326677484823, -0.862569221272, 0.902495865206),
        ("H", -1.268277193692, -0.894385145932, -0.877478656239),
        ("H", -2.062141598564, 0.461226955372, -0.026579352129),
        ("H", 0.147509859318, 1.187595785639, 0.899093367090),
        ("H", 0.189741781795, 1.153912311562, -0.868566922228),
        ("H", 1.194372656984, -0.906387023518, 0.762809901373),
    ),
    "ethanethiol_gauche": (
        ("C", -0.029137582834, 0.008087671207, -0.026500881290),
        ("C", 1.485665712530, -0.026609756404, 0.031427322769),
        ("S", 2.177531290520, 0.019492753851, 1.715876392698),
        ("H", 1.665520158921, -1.161135301881, 2.127682918074),
        ("H", 1.890608741804, -0.900803757212, -0.501595930016),
        ("H", 1.916330176043, 0.862738312535, -0.455126314834),
        ("H", -0.423924220798, 0.894302289832, 0.492015433058),
        ("H", -0.378548504652, 0.032030231039, -1.071670539904),
        ("H", -0.467252520149, -0.882219285816, 0.451472739174),
    ),
    "ethylamine_gauche": (
        ("C", 0.015508099874, 0.000810748837, 0.000735269848),
        ("C", 1.532675727868, 0.025831360463, 0.001463262025),
        ("N", 2.049236713882, -0.015606110142, 1.356780981538),
        ("H", 3.066933581548, -0.028229069180, 1.352340136550),
        ("H", 1.779829235474, 0.828933043945, 1.859692546763),
        ("H", 1.907283285451, -0.864622480803, -0.532374789730),
        ("H", 1.878150717936, 0.900677816124, -0.592727110267),
        ("H", -0.396037601568, 0.894127307237, 0.499826401203),
        ("H", -0.385539412654, -0.018949336395, -1.024011315649),
        ("H", -0.354004582315, -0.882861394469, 0.542469208454),
    ),
    "propargyl_alcohol": (
        ("C", 0.009665233413, 0.002783125584, -0.006192163050),
        ("C", 1.220699324256, 0.020109480089, -0.005111789963),
        ("C", 2.685149109130, 0.042952215831, 0.049057644911),
        ("O", 3.210050636528, 1.131540547375, 0.756254899784),
        ("H", -1.064757625330, -0.009002949520, -0.020941279553),
        ("H", 3.033896709267, -0.929589460059, 0.453052398165),
        ("H", 3.082200522849, 0.108779525612, -0.976975262867),
        ("H", 2.813402516419, 1.132751203496, 1.634126813085),
    ),
    # 乙二醇的 aGg' 构型, RHF/6-31G(d).
    "ethylene_glycol": (
        ("O", 0.027540513368, 0.018533186764, 0.026304856829),
        ("C", 1.434261992589, 0.026293666665, -0.008334458964),
        ("C", 1.905885177353, -0.006144217260, 1.429573531518),
        ("O", 1.464039193484, -1.158994433046, 2.082565950228),
        ("H", -0.320712340350, -0.114234876513, -0.843944890030),
        ("H", 0.522774286541, -1.210371431068, 1.971718511438),
        ("H", 1.807150528147, 0.918349028437, -0.506991007109),
        ("H", 1.810514297377, -0.847595264166, -0.533317474607),
        ("H", 2.987990923962, -0.013599153550, 1.464051111312),
        ("H", 1.556766360546, 0.889135904928, 1.939510603482),
    ),
    # 环氧丙烷, RHF/STO-3G.
    "propylene_oxide": (
        ("O", -0.075928738905, -0.124172992243, 0.870014613922),
        ("C", -0.028509625381, 0.720688204809, -0.287010470452),
        ("C", 0.040844474323, -0.757994777025, -0.410291599455),
        ("H", -0.829666847439, -1.307077523152, -0.761426732173),
        ("C", -1.290829734870, 1.500974357130, -0.661410458661),
        ("H", 0.992261161598, -1.235433437275, -0.632803167534),
        ("H", 0.900491749533, 1.277768997262, -0.411248896306),
        ("H", -1.354374492519, 2.417926653282, -0.082046283470),
        ("H", -1.269676246565, 1.761693522772, -1.716129110707),
        ("H", -2.177077467283, 0.905259951112, -0.465931890811),
    ),
    # 1,2-丙二醇, B3LYP/cc-pVTZ, Table S9 构象 5_1.
    "propanediol": (
        ("O", -1.933152, -0.059366, -0.117305),
        ("C", -0.737331, -0.732922, 0.225335),
        ("C", 0.488030, -0.021954, -0.338272),
        ("O", 0.465559, 1.353937, 0.077688),
        ("C", 1.794679, -0.704304, 0.031245),
        ("H", -1.753844, 0.882289, -0.003329),
        ("H", -0.631498, -0.819310, 1.318045),
        ("H", -0.809114, -1.744076, -0.179254),
        ("H", 0.385508, 0.028285, -1.423900),
        ("H", 0.730494, 1.394015, 1.003604),
        ("H", 1.914709, -0.757750, 1.116880),
        ("H", 2.640643, -0.154426, -0.379565),
        ("H", 1.826970, -1.723757, -0.356488),
    ),
    # 氟烷, MP2/6-311++G(d,p), Table S1.
    "halothane": (
        ("C", 1.204317, -0.569893, -0.001178),
        ("C", 0.108685, 0.362298, -0.519957),
        ("H", 0.146518, 0.343538, -1.607867),
        ("Cl", 0.420213, 2.004987, 0.029439),
        ("Br", -1.631275, -0.284479, 0.012702),
        ("F", 1.015108, -1.810712, -0.466809),
        ("F", 2.398894, -0.150853, -0.441004),
        ("F", 1.244495, -0.619099, 1.328886),
    ),
}

SYSTEMS = [
    "h2", "h4", "h6", "li2", "lih", "beh2", "b2", "bn", "n2", "n2o", "hno", "co", "co2", "hcn",
    "hf", "hcl", "o2", "f2", "cl2", "c2", "cr2", "h2o", "h2s", "h2s2", "nh3", "n2h4", "ph3", "h2co",
    "ch4", "sih4", "cf4", "ccl4", "sicl4", "c2h2", "c2h4", "c2h6", "c2h4o", "c2h4s", "c2h4f2", "c2f4",
    "c2h2o2", "c2h2cl2", "c3h4", "allene", "c3h6", "cyclopropane", "c3h8", "c4h6", "c4h10", "c6h6",
    "h2o2", "ch3f", "ch3cn", "ch3cho", "ch3oh", "ch3ooh", "c2h5oh", "hcooh", "hconh2", "ch3cooh", "lif",
    "licl", "beo", "cah2", "si2h6", "nabh4",
    *_C1_EQUILIBRIUM,
]


def _coord(value):
    return f"{value:.15f}"


def _geo(atoms):
    return "; ".join(f"{s} {_coord(x)} {_coord(y)} {_coord(z)}" for s, x, y, z in atoms)


def _inversion_symmetric_geo(half):
    return _geo(half + [(s, -x, -y, -z) for s, x, y, z in half])


def _tetrahedral_geo(center, ligand, bond):
    x = bond / math.sqrt(3)
    return _geo([
        (center, 0, 0, 0),
        (ligand, x, x, x), (ligand, x, -x, -x),
        (ligand, -x, x, -x), (ligand, -x, -x, x),
    ])


def _three_member_ring(bridge, carbon_yz, hydrogen_xyz, ratio):
    symbol, bridge_z = bridge
    carbon_y, carbon_z = carbon_yz
    hydrogen_x, hydrogen_y, hydrogen_z = hydrogen_xyz
    atoms = [(symbol, 0, 0, bridge_z), ("C", 0, carbon_y, carbon_z), ("C", 0, -carbon_y, carbon_z)]
    atoms.extend(("H", x, y, hydrogen_z) for x in (-hydrogen_x, hydrogen_x) for y in (-hydrogen_y, hydrogen_y))
    return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in atoms])


def _methyl_axis_geo(axial_atoms, ch, angle, ratio):
    theta = math.radians(angle)
    radius, hydrogen_z = ch * math.sin(theta), ch * math.cos(theta)
    hydrogen_y = radius * math.sqrt(3) / 2
    atoms = [("C", 0, 0, 0)]
    atoms.extend((s, 0, 0, z) for s, z in axial_atoms)
    atoms.extend([
        ("H", radius, 0, hydrogen_z),
        ("H", -radius / 2, hydrogen_y, hydrogen_z),
        ("H", -radius / 2, -hydrogen_y, hydrogen_z),
    ])
    return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in atoms])


def _h_chain(nh, ratio):
    a = 0.74 * ratio
    return _geo([("H", 0.0, 0.0, i * a) for i in range(nh)])


def geometry(mole, ratio=1.0):
    """返回 PySCF 的 atom 字符串, 长度单位 Angstrom, 几何参数保留 15 位小数.

    绝大多数分子给出笛卡尔坐标。n2h4 和 nabh4 用 Z-matrix 的键长/键角写法.
    """
    m = re.fullmatch(r"h(\d+)", mole)
    if m and int(m.group(1)) % 2 == 0:
        return _h_chain(int(m.group(1)), ratio)

    equilibrium = _C1_EQUILIBRIUM.get(mole)
    if equilibrium is not None:
        return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in equilibrium])

    if mole == "h2":
        return _h_chain(2, ratio)

    if mole == "lih":
        a = 1.595 * ratio
        return _geo([("Li", 0, 0, 0), ("H", 0, 0, a)])

    if mole == "beh2":
        a = 1.34 * ratio
        return _geo([("H", 0, 0, -a), ("Be", 0, 0, 0), ("H", 0, 0, a)])

    if mole == "nh3":
        # r(N-H) = 1.01, H-N-H = 107.3 度
        a = 1.01 * ratio
        theta = math.radians(107.3)
        w1, w2 = math.sin(math.pi / 3), math.cos(math.pi / 3)
        s = a * math.sin(theta / 2)
        c = a * math.cos(theta / 2)
        return _geo([("N", 0, 0, 0),
                     ("H", s, c, 0),
                     ("H", -s * w2, c, s * w1),
                     ("H", -s * w2, c, -s * w1)])

    if mole == "n2h4":
        # 肼的复合理论平衡结构, DOI: 10.1021/acs.jpca.7b06017, Table 3.
        nn, nh_a, nh_b = 1.4330 * ratio, 1.0119 * ratio, 1.0090 * ratio
        return ("N\n"
                f"N 1 {_coord(nn)}\n"
                f"H 2 {_coord(nh_a)} 1 {_coord(111.5)}\n"
                f"H 2 {_coord(nh_b)} 1 {_coord(107.0)} 3 {_coord(117.4)}\n"
                f"H 1 {_coord(nh_a)} 2 {_coord(111.5)} 4 {_coord(90.2)}\n"
                f"H 1 {_coord(nh_b)} 2 {_coord(107.0)} 3 {_coord(90.2)}")

    if mole == "ph3":
        # r(P-H) = 1.42, H-P-H = 93.5 度
        a = 1.42 * ratio
        alpha = math.radians(93.5)
        beta = math.acos(math.sqrt((2 * math.cos(alpha) + 1) / 3))
        w1, w2 = math.sin(math.pi / 3), math.cos(math.pi / 3)
        s = a * math.sin(beta)
        c = a * math.cos(beta)
        return _geo([("P", 0, 0, 0),
                     ("H", s, c, 0),
                     ("H", -s * w2, c, s * w1),
                     ("H", -s * w2, c, -s * w1)])

    if mole == "h2o":
        # r(O-H) = 0.958, H-O-H = 104.5 度
        a = 0.958 * ratio
        theta = math.radians(104.5)
        s = a * math.sin(theta / 2)
        c = a * math.cos(theta / 2)
        return _geo([("H", 0, c, -s), ("O", 0, 0, 0), ("H", 0, c, s)])

    if mole == "h2s":
        # H2S 的经验平衡结构, DOI: 10.1016/j.jqsrt.2015.03.029.
        sh = 1.3356 * ratio
        theta = math.radians(92.11 / 2)
        y, z = sh * math.sin(theta), sh * math.cos(theta)
        return _geo([("S", 0, 0, 0), ("H", 0, y, z), ("H", 0, -y, z)])

    if mole == "h2s2":
        # H2S2 的半实验平衡结构, DOI: 10.1016/j.molstruc.2020.127933.
        ss, sh = 2.0513 * ratio, 1.3401 * ratio
        theta, phi = math.radians(98.07), math.radians(90.72 / 2)
        radius = sh * math.sin(theta)
        h_x, h_y = radius * math.cos(phi), radius * math.sin(phi)
        h_z = -ss / 2 + sh * math.cos(theta)
        return _geo([
            ("S", 0, 0, -ss / 2), ("H", h_x, h_y, h_z),
            ("S", 0, 0, ss / 2), ("H", h_x, -h_y, -h_z),
        ])

    if mole == "b2":
        a = 0.8207 * 2 * ratio
        return _geo([("B", 0, 0, 0), ("B", 0, 0, a)])

    if mole == "bn":
        a = 1.2921 * ratio
        return _geo([("B", 0, 0, 0), ("N", 0, 0, a)])

    if mole == "n2":
        a = 1.10 * ratio
        return _geo([("N", 0, 0, 0), ("N", 0, 0, a)])

    if mole == "n2o":
        # N2O 的势能面极小值, DOI: 10.1080/00268976.2023.2232892.
        nn, no = 1.12820 * ratio, 1.18454 * ratio
        return _geo([("N", 0, 0, -nn), ("N", 0, 0, 0), ("O", 0, 0, no)])

    if mole == "hno":
        # HNO 的 CCSD(T)/aug-cc-pV5Z 平衡结构, Pseudo-Equilibrium Geometry of HNO, Table 2.
        nh, no = 1.0534 * ratio, 1.2100 * ratio
        theta = math.radians(108.092)
        return _geo([("N", 0, 0, 0), ("O", no, 0, 0), ("H", nh * math.cos(theta), nh * math.sin(theta), 0)])

    if mole == "hcn":
        # r(C-H) = 1.06, r(C-N) = 1.16
        a_ch = 1.06 * ratio
        a_cn = 1.16 * ratio
        return _geo([("H", 0, 0, -a_ch), ("C", 0, 0, 0), ("N", 0, 0, a_cn)])

    if mole == "h2co":
        # r(C=O) = 1.21, r(C-H) = 1.11, H-C-H = 118 度
        a1 = 1.21 * ratio
        a2 = 1.11 * ratio
        theta = math.radians(118)
        w1, w2 = math.sin(theta / 2), math.cos(theta / 2)
        return _geo([("C", 0, 0, 0),
                     ("O", 0, 0, a1),
                     ("H", a2 * w1, 0, -a2 * w2),
                     ("H", -a2 * w1, 0, -a2 * w2)])

    if mole == "co":
        a = 1.128 * ratio
        return _geo([("C", 0, 0, 0), ("O", 0, 0, a)])

    if mole == "co2":
        a = 1.16 * ratio
        return _geo([("O", 0, 0, -a), ("C", 0, 0, 0), ("O", 0, 0, a)])

    if mole == "c2":
        a = 1.24 * ratio
        return _geo([("C", 0, 0, 0), ("C", 0, 0, a)])

    if mole == "o2":
        a = 1.21 * ratio
        return _geo([("O", 0, 0, 0), ("O", 0, 0, a)])

    if mole == "f2":
        # NIST Chemistry WebBook, ground-state r_e.
        a = 1.41193 * ratio
        return _geo([("F", 0, 0, 0), ("F", 0, 0, a)])

    if mole == "cl2":
        # NIST CCCBDB, ground-state r_e.
        a = 1.9879 * ratio
        return _geo([("Cl", 0, 0, 0), ("Cl", 0, 0, a)])

    if mole == "hf":
        a = 0.917 * ratio
        return _geo([("H", 0, 0, 0), ("F", 0, 0, a)])

    if mole == "hcl":
        a = 1.274 * ratio
        return _geo([("H", 0, 0, 0), ("Cl", 0, 0, a)])

    if mole == "cr2":
        a = 1.68 * ratio
        return _geo([("Cr", 0, 0, 0), ("Cr", 0, 0, a)])

    if mole == "lif":
        a = 1.5651 * ratio
        return _geo([("Li", 0, 0, 0), ("F", 0, 0, a)])

    if mole == "licl":
        # NIST Chemistry WebBook, ground-state r_e for 7Li35Cl.
        a = 2.020673 * ratio
        return _geo([("Li", 0, 0, 0), ("Cl", 0, 0, a)])

    if mole == "li2":
        a = 2.767 * ratio
        return _geo([("Li", 0, 0, 0), ("Li", 0, 0, a)])

    if mole == "ch4":
        # r(C-H) = 1.09, 正四面体
        return _tetrahedral_geo("C", "H", 1.09 * ratio)

    if mole == "sih4":
        # r(Si-H) = 1.48, 正四面体
        return _tetrahedral_geo("Si", "H", 1.48 * ratio)

    # CF4, CCl4 和 SiCl4 的 DF-PBE0/def2-TZVP 四面体平衡键长, 网格 level 4.
    if mole == "cf4":
        return _tetrahedral_geo("C", "F", 1.317997 * ratio)

    if mole == "ccl4":
        return _tetrahedral_geo("C", "Cl", 1.763349 * ratio)

    if mole == "sicl4":
        return _tetrahedral_geo("Si", "Cl", 2.022359 * ratio)

    if mole == "c2h4":
        # r(C=C) = 1.33, r(C-H) = 1.08, H-C-C = 121.3 度, 平面
        a1 = 1.33 * ratio
        a2 = 1.08 * ratio
        theta = math.radians(180 - 121.3)
        c1x, c2x = -a1 / 2, a1 / 2
        dx, dy = a2 * math.cos(theta), a2 * math.sin(theta)
        return _geo([("C", c1x, 0, 0), ("C", c2x, 0, 0),
                     ("H", c1x - dx, dy, 0), ("H", c1x - dx, -dy, 0),
                     ("H", c2x + dx, dy, 0), ("H", c2x + dx, -dy, 0)])

    if mole == "c2h4o":
        # 环氧乙烷, NIST CCCBDB 的全电子 MP3/6-31+G(d,p) 优化构型.
        return _three_member_ring(("O", 0.854), (0.734, -0.373), (0.916, 1.266, -0.588), ratio)

    if mole == "c2h4s":
        # 环硫乙烷, NIST CCCBDB 的 CCSD(T)/aug-cc-pVQZ 优化构型.
        return _three_member_ring(("S", 0.866), (0.742, -0.797), (0.916, 1.249, -1.070), ratio)

    if mole == "c2h4f2":
        # gauche-1,2-二氟乙烷, NIST CCCBDB 的全电子 CCSD/TZVP 优化构型.
        atoms = [
            ("C", 0.265, 0.704, 0.510), ("C", -0.265, -0.704, 0.510),
            ("F", -0.265, 1.425, -0.546), ("F", 0.265, -1.425, -0.546),
            ("H", -0.023, 1.199, 1.440), ("H", 1.351, 0.704, 0.413),
            ("H", 0.023, -1.199, 1.440), ("H", -1.351, -0.704, 0.413),
        ]
        return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in atoms])

    if mole == "c2f4":
        # 四氟乙烯的半实验平衡结构, Medcraft et al. (2012), DOI: 10.1063/1.4768417.
        carbon_x = 1.3236 * ratio / 2
        cf = 1.3111 * ratio
        theta = math.radians(180 - 123.3)
        fluorine_x = carbon_x + cf * math.cos(theta)
        fluorine_y = cf * math.sin(theta)
        return _inversion_symmetric_geo([
            ("C", carbon_x, 0, 0),
            ("F", fluorine_x, fluorine_y, 0),
            ("F", fluorine_x, -fluorine_y, 0),
        ])

    if mole == "c2h2o2":
        # 反式乙二醛的半实验平衡结构, Larsen et al. (2003), DOI: 10.1039/B310331E.
        carbon_x = 1.51453 * ratio / 2
        ch, co = 1.10071 * ratio, 1.20450 * ratio
        angle_cch, angle_hco = 115.251, 123.472
        theta_h = math.radians(180 - angle_cch)
        theta_o = math.radians(angle_cch + angle_hco - 180)
        return _inversion_symmetric_geo([
            ("C", carbon_x, 0, 0),
            ("H", carbon_x + ch * math.cos(theta_h), ch * math.sin(theta_h), 0),
            ("O", carbon_x + co * math.cos(theta_o), -co * math.sin(theta_o), 0),
        ])

    if mole == "c2h2cl2":
        # 反式 1,2-二氯乙烯, PySCF 2.12.1 DF-B3LYP/cc-pVTZ 平衡结构, grid level 4.
        return _inversion_symmetric_geo([
            ("C", 0.660744 * ratio, 0, 0),
            ("H", 1.264036 * ratio, -0.893676 * ratio, 0),
            ("Cl", 1.572156 * ratio, 1.479607 * ratio, 0),
        ])

    if mole == "c2h6":
        # r(C-C) = 1.54, r(C-H) = 1.09, C-C-H = 109.5 度, 交叉式
        a1 = 1.54 * ratio
        a2 = 1.09 * ratio
        theta = math.radians(109.5)
        atoms = [("C", 0, 0, 0), ("C", a1, 0, 0)]
        for k in (0, 120, 240):
            atoms.append(("H", a2 * math.cos(theta),
                          a2 * math.sin(theta) * math.cos(math.radians(k)),
                          a2 * math.sin(theta) * math.sin(math.radians(k))))
        for k in (60, 180, 300):
            atoms.append(("H", a1 - a2 * math.cos(theta),
                          a2 * math.sin(theta) * math.cos(math.radians(k)),
                          a2 * math.sin(theta) * math.sin(math.radians(k))))
        return _geo(atoms)

    if mole == "c6h6":
        # r(C-C) = 1.39, r(C-H) = 1.08, 平面正六边形
        cc = 1.39 * ratio
        ch = 1.08 * ratio
        radius = cc / (2 * math.sin(math.pi / 6))
        atoms = []
        for i in range(6):
            angle = math.radians(60 * i)
            atoms.append(("C", radius * math.cos(angle), radius * math.sin(angle), 0))
        for i in range(6):
            angle = math.radians(60 * i + 30)
            atoms.append(("H", radius * math.cos(angle) + ch * math.cos(angle),
                          radius * math.sin(angle) + ch * math.sin(angle), 0))
        return _geo(atoms)

    if mole == "c2h2":
        # r(C-C) = 1.20, r(C-H) = 1.06, 直线
        return _geo([("C", 0, 0, 0.6 * ratio), ("C", 0, 0, -0.6 * ratio),
                     ("H", 0, 0, 1.66 * ratio), ("H", 0, 0, -1.66 * ratio)])

    if mole == "c3h4":
        # 丙炔, 直线骨架 + 甲基
        z_c1, z_c2, z_c3 = 1.189 * ratio, 0.0, -1.459 * ratio
        z_h1, z_hm, r_hm = 2.253 * ratio, -1.834 * ratio, 1.023 * ratio
        h3x, h3y = r_hm * math.cos(2 * math.pi / 3), r_hm * math.sin(2 * math.pi / 3)
        return _geo([("C", 0, 0, z_c1), ("C", 0, 0, z_c2), ("C", 0, 0, z_c3),
                     ("H", 0, 0, z_h1),
                     ("H", r_hm, 0, z_hm), ("H", h3x, h3y, z_hm), ("H", h3x, -h3y, z_hm)])

    if mole == "allene":
        # 丙二烯的半实验平衡结构, DOI: 10.1039/B103342P.
        cc, ch = 1.307 * ratio, 1.081 * ratio
        theta = math.radians(118.35 / 2)
        h_perp, h_z = ch * math.sin(theta), cc + ch * math.cos(theta)
        return _geo([
            ("C", 0, 0, 0), ("C", 0, 0, -cc), ("C", 0, 0, cc),
            ("H", h_perp, 0, -h_z), ("H", -h_perp, 0, -h_z),
            ("H", 0, h_perp, h_z), ("H", 0, -h_perp, h_z),
        ])

    if mole == "c3h8":
        # 丙烷, C2v
        p = [("C", 0.000, 0.000, 0.586), ("C", 0.000, 1.276, -0.259), ("C", 0.000, -1.276, -0.259),
             ("H", 0.885, 0.000, 1.229), ("H", -0.885, 0.000, 1.229),
             ("H", 0.000, 2.164, 0.379), ("H", 0.882, 1.328, -0.895), ("H", -0.882, 1.328, -0.895),
             ("H", 0.000, -2.164, 0.379), ("H", 0.882, -1.328, -0.895), ("H", -0.882, -1.328, -0.895)]
        return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in p])

    if mole == "c3h6":
        # 丙烯, Cs
        p = [("C", 1.274, 0.273, 0.000), ("C", 0.000, -0.188, 0.000), ("C", -1.196, 0.725, 0.000),
             ("H", 1.442, 1.343, 0.000), ("H", 2.133, -0.385, 0.000), ("H", -0.134, -1.268, 0.000),
             ("H", -2.146, 0.187, 0.000), ("H", -1.157, 1.365, 0.880), ("H", -1.157, 1.365, -0.880)]
        return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in p])

    if mole == "cyclopropane":
        # 环丙烷, NIST CCCBDB 平衡参数 r(C-C), r(C-H) 和 H-C-H.
        carbon_radius = 1.501 * ratio / math.sqrt(3)
        ch = 1.083 * ratio
        theta = math.radians(114.5 / 2)
        hydrogen_radius = carbon_radius + ch * math.cos(theta)
        hydrogen_z = ch * math.sin(theta)
        atoms = []
        for i in range(3):
            phi = 2 * math.pi * i / 3
            x, y = math.cos(phi), math.sin(phi)
            atoms.append(("C", carbon_radius * x, carbon_radius * y, 0))
            atoms.append(("H", hydrogen_radius * x, hydrogen_radius * y, hydrogen_z))
            atoms.append(("H", hydrogen_radius * x, hydrogen_radius * y, -hydrogen_z))
        return _geo(atoms)

    if mole == "c4h6":
        # s-trans-1,3-丁二烯的半实验平衡结构, Craig et al. (2006), DOI: 10.1021/jp060695b, Table 8.
        inner_x = 1.4539 * ratio / 2
        cc = 1.3376 * ratio
        theta = math.radians(180 - 123.62)
        outer_x, outer_y = inner_x + cc * math.cos(theta), cc * math.sin(theta)
        ch_inner, ch_cis, ch_trans = 1.0847 * ratio, 1.0819 * ratio, 1.0793 * ratio
        theta_inner = theta - math.radians(119.91)
        theta_cis = theta + math.radians(180 - 120.97)
        theta_trans = theta - math.radians(180 - 121.47)
        return _inversion_symmetric_geo([
            ("C", inner_x, 0, 0),
            ("C", outer_x, outer_y, 0),
            ("H", inner_x + ch_inner * math.cos(theta_inner), ch_inner * math.sin(theta_inner), 0),
            ("H", outer_x + ch_cis * math.cos(theta_cis), outer_y + ch_cis * math.sin(theta_cis), 0),
            ("H", outer_x + ch_trans * math.cos(theta_trans), outer_y + ch_trans * math.sin(theta_trans), 0),
        ])

    if mole == "c4h10":
        # 丁烷, 反式
        p = [("C", -1.921, 0.313, 0.000), ("C", -0.583, -0.428, 0.000),
             ("C", 0.583, 0.428, 0.000), ("C", 1.921, -0.313, 0.000),
             ("H", -1.961, 1.399, 0.000), ("H", -2.428, -0.066, 0.885), ("H", -2.428, -0.066, -0.885),
             ("H", -0.543, -1.072, 0.879), ("H", -0.543, -1.072, -0.879),
             ("H", 0.543, 1.072, 0.879), ("H", 0.543, 1.072, -0.879),
             ("H", 1.961, -1.399, 0.000), ("H", 2.428, 0.066, 0.885), ("H", 2.428, 0.066, -0.885)]
        return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in p])

    if mole == "ch3f":
        # 氟甲烷, CBS-F12HL 势能面极小值, DOI: 10.1039/C8CP01721B, Table 1.
        return _methyl_axis_geo([("F", 1.38242)], 1.08698, 108.746, ratio)

    if mole == "ch3cn":
        # 乙腈, NIST CCCBDB 的全电子 CCSD(T)/6-311+G(3df,2p) 优化构型.
        cc, cn = 1.4615, 1.1590
        return _methyl_axis_geo([("C", cc), ("N", cc + cn)], 1.0884, 109.915, ratio)

    if mole == "ch3cho":
        # 乙醛, NIST CCCBDB 的全电子 CCSD/cc-pVQZ 优化构型.
        atoms = [
            ("C", 0.000, 0.461, 0.000), ("C", -0.929, -0.711, 0.000),
            ("O", 1.197, 0.377, 0.000), ("H", -0.485, 1.450, 0.000),
            ("H", -0.370, -1.639, 0.000),
            ("H", -1.573, -0.663, 0.875), ("H", -1.573, -0.663, -0.875),
        ]
        return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in atoms])

    if mole == "ch3oh":
        p = [("C", -0.046, 0.662, 0.000), ("O", -0.046, -0.758, 0.000),
             ("H", -1.085, 1.030, 0.000), ("H", 0.468, 1.034, 0.887), ("H", 0.468, 1.034, -0.887),
             ("H", 0.865, -1.077, 0.000)]
        return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in p])

    if mole == "ch3ooh":
        # B200 积分准备作业 84752 的原始坐标和原子顺序, C-O-O-H 二面角为 120 度.
        atoms = [
            ("C", -0.374699730951, 1.369671534210, 0),
            ("O", 0, 0, 0),
            ("O", 1.460000000000, 0, 0),
            ("H", 1.628438732337, -0.477631760211, 0.827282475994),
            ("H", 0.520352907005, 1.991749322986, 0),
            ("H", -0.966241156593, 1.585063207556, 0.889823110962),
            ("H", -0.966241156593, 1.585063207556, -0.889823110962),
        ]
        return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in atoms])

    if mole == "c2h5oh":
        p = [("C", -1.196, -0.231, 0.000), ("C", 0.117, 0.525, 0.000), ("O", 1.213, -0.380, 0.000),
             ("H", -1.258, -0.871, 0.886), ("H", -1.258, -0.871, -0.886), ("H", -2.053, 0.446, 0.000),
             ("H", 0.158, 1.176, 0.888), ("H", 0.158, 1.176, -0.888), ("H", 2.000, 0.165, 0.000)]
        return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in p])

    if mole == "hcooh":
        p = [("C", 0.138, 0.370, 0.000), ("O", -0.957, -0.347, 0.000), ("O", 1.196, -0.187, 0.000),
             ("H", -1.745, 0.218, 0.000), ("H", 0.091, 1.464, 0.000)]
        return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in p])

    if mole == "hconh2":
        # 甲酰胺, CCSD(T)/CBS+CV 平衡结构, DOI: 10.1021/acs.jpca.6c02029, Table 1.
        co, cn, ch = 1.2097 * ratio, 1.3543 * ratio, 1.0997 * ratio
        ocn = 124.58
        theta_n, theta_ch = math.radians(ocn), math.radians(-122.70)
        n_x, n_y = cn * math.cos(theta_n), cn * math.sin(theta_n)
        atoms = [
            ("C", 0, 0, 0), ("O", co, 0, 0), ("N", n_x, n_y, 0),
            ("H", ch * math.cos(theta_ch), ch * math.sin(theta_ch), 0),
        ]
        # 先列与 O 位于 C-N 键同侧的 H.
        for nh, angle in ((1.0034, 119.18), (1.0007, -121.08)):
            theta_nh = math.radians(ocn - 180 + angle)
            atoms.append(("H", n_x + nh * ratio * math.cos(theta_nh), n_y + nh * ratio * math.sin(theta_nh), 0))
        return _geo(atoms)

    if mole == "ch3cooh":
        p = [("C", -1.396, 0.103, 0.000), ("C", 0.061, 0.125, 0.000),
             ("O", 0.638, -1.073, 0.000), ("O", 0.730, 1.139, 0.000),
             ("H", 1.597, -0.958, 0.000), ("H", -1.761, 0.627, 0.888),
             ("H", -1.761, 0.627, -0.888), ("H", -1.803, -0.906, 0.000)]
        return _geo([(s, x * ratio, y * ratio, z * ratio) for s, x, y, z in p])

    if mole == "nabh4":
        # 正四面体 BH4, B-Na 沿 C3 轴; 用 PySCF 的 Z-matrix 键长/键角写法.
        dbh = 1.25 * ratio
        dbna = 2.30 * ratio
        theta = math.degrees(math.acos(-1 / 3))
        return ("H\n"
                f"B 1 {_coord(dbh)}\n"
                f"H 2 {_coord(dbh)} 1 {_coord(theta)}\n"
                f"H 2 {_coord(dbh)} 1 {_coord(theta)} 3 {_coord(120.0)}\n"
                f"H 2 {_coord(dbh)} 1 {_coord(theta)} 3 {_coord(-120.0)}\n"
                f"Na 2 {_coord(dbna)} 1 {_coord(180.0)} 3 {_coord(0.0)}")

    if mole == "beo":
        # r(Be-O) = 1.2965, 直线 (与 v1.12.1 的 pyscf_dist 坐标一致)
        return _geo([("Be", 0, 0, -0.8643 * ratio), ("O", 0, 0, 0.4322 * ratio)])

    if mole == "cah2":
        # r(Ca-H) = 2.1121, 直线
        a = 2.1121 * ratio
        return _geo([("Ca", 0, 0, 0), ("H", 0, 0, a), ("H", 0, 0, -a)])

    if mole == "si2h6":
        # 乙硅烷: r(Si-Si) = 2.341, r(Si-H) = 1.482, H-Si-Si = 110.2 度, 交叉式
        a1 = 2.341 * ratio
        a2 = 1.482 * ratio
        theta = math.radians(110.2)
        sx, sz = a2 * math.sin(theta), a2 * math.cos(theta)
        atoms = [("Si", 0, 0, -a1 / 2), ("Si", 0, 0, a1 / 2)]
        for k in (0, 120, 240):
            atoms.append(("H", sx * math.cos(math.radians(k)),
                          sx * math.sin(math.radians(k)), -a1 / 2 + sz))
        for k in (180, 300, 60):
            atoms.append(("H", sx * math.cos(math.radians(k)),
                          sx * math.sin(math.radians(k)), a1 / 2 - sz))
        return _geo(atoms)

    if mole == "h2o2":
        # r(O-H) = 0.950, r(O-O) = 1.475, H-O-O = 94.8 度, 二面角 111.5 度
        r_oh, r_oo = 0.950 * ratio, 1.475 * ratio
        theta, phi = math.radians(94.8), math.radians(111.5)
        s, c = r_oh * math.sin(theta), r_oh * math.cos(theta)
        return _geo([("O", 0, 0, 0), ("O", 0, 0, r_oo),
                     ("H", s, 0, c),
                     ("H", s * math.cos(phi), s * math.sin(phi), r_oo - c)])

    raise ValueError(f"unknown molecule: {mole} (known: {', '.join(SYSTEMS)})")
