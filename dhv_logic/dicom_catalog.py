# -*- coding: utf-8 -*-
"""Index a PACS export tree into Patient -> exam-date, without loading pixels."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import threading

SKIP_DIR_NAMES = {
    "viewer",
    "dicomviewer",
    "__pycache__",
    ".git",
    "bin",
    "temp",
}
SKIP_FILE_NAMES = {"dicomdir", "studyinfo.dat", "viewer.exe"}
FAT_SAT_WORDS = ("spair", "stir", "dixon", "fat sat", "fatsat", "tirm", "fat-sat")
SAG_HINTS = ("sag", "sagittal")
AX_HINTS = ("ax", "axial", "tra", "trans", "tar")
CONTRAST_DESC_RE = re.compile(
    r"(?:\+c\b|\bc\+|\bgd\b|gad|\bce\b|enh|增强|post[_\s-]*contrast|disco\+c)",
    re.I,
)
PHILIPS_MASK_RE = re.compile(r"\bmask\b", re.I)
PHILIPS_CE_TAR_RE = re.compile(r"t1w[_\s-]*tse[_\s-]*fs[_\s-]*(?:tar|tra|cor)\b", re.I)
SUPPLEMENT_CE_MAX_DAYS = 60
LOCALIZER_WORDS = (
    "localizer",
    "localisation",
    "localization",
    "scout",
    "survey",
    "3-plane",
    "3plane",
    "three plane",
    "calibration",
)
JUNK_WORDS = (
    "dwi",
    "adc",
    "flair",
    "brain",
    "mpr",
    "mip",
    "tof",
    "angio",
    "ciss",
    "myelo",
    "cube",
    "localiser",
    # 2026-08-30 补：合成 T2 与定量图不是真实采集的 T2，对比度特性不同，
    # 不能拿来量突出体积。原先 `MAGiC T2`(6) 与 `QMaps (T1T2PD)`(6) 都得 9 分，
    # 与普通非压脂 T2 打平，靠排序先后决定胜负。
    "magic",
    "qmaps",
    "t2_map",
    "t2_images",
    "t1_map",
    "t1_images",
)

_REFORMAT_RE = re.compile(
    r"(?<![a-z0-9])(?:mpr|mip|minip|reformat\w*|recon\w*|locali[sz]er)(?![a-z0-9])",
    re.I,
)


def is_original_image_type(image_type, series_description: str = "") -> bool:
    """判定是否为原始采集切层（排除 DERIVED/REFORMAT/MPR/MIP/合成图）。"""
    values = image_type or ()
    if isinstance(values, str):
        values = values.split("\\")
    types = tuple(str(v).strip().upper() for v in values)
    if not types or types[0] != "ORIGINAL":
        return False
    if any(
        "REFORMAT" in v or "RESAMP" in v or v in {"DERIVED", "MPR", "MIP", "MINIP"}
        for v in types
    ):
        return False
    if series_description and _REFORMAT_RE.search(series_description):
        return False
    return True


# 2026-11-14 新增：解剖部位规则。BodyPartExamined 在部分旧设备上有模板错标
# （腰椎序列被标 HEAD/BRAIN/KNEE，见 R0673/R0419/P0036 的协议名与部位标签），
# 因此只采信 部位标签 + 序列描述 的联合判定，**不扫 ProtocolName**（噪声源：
# R0168 的腰椎 Sag T2 协议名里含 HIP、R0673 含 HEAD，扫协议名会误杀正确的腰椎序列）。
NON_SPINE_BODY_PARTS = (
    "KNEE", "SHOULDER", "HIP", "ANKLE", "WRIST", "ELBOW", "HAND", "FOOT",
    "BRAIN", "HEAD", "TMJ", "ORBIT", "MAXILLA", "ABDOMEN", "CHEST", "PELVIS",
    "LEG", "FEMUR", "THIGH", "CALF", "FOREARM", "HUMERUS",
)
NON_SPINE_DESC_WORDS = (
    "KNEE", "SHOULDER", "HIP", "ANKLE", "WRIST", "ELBOW", "HAND", "FOOT",
    "BRAIN", "TMJ", "LEG", "FEMUR", "THIGH", "CALF", "FOREARM", "HUMERUS",
)
NON_SPINE_DESC_CHARS = "膝肩髋踝腕肘"
CERVICAL_BODY_PARTS = ("CSPINE", "TSPINE", "CERVICAL", "THORACIC", "NECK")
CERVICAL_DESC_WORDS = ("CERVICAL", "THORACIC")
CERVICAL_DESC_PHRASES = ("颈椎", "胸椎", "颈段", "胸段")  # 按词组匹配：单字"椎"会误杀"腰椎"
LUMBAR_TOKENS = ("LSPINE", "LUMBAR")


def study_covers_lumbar(study_description: str) -> bool:
    """StudyDescription(0008,1030) 是否声明覆盖腰段。

    'h c t l' / 'c t l' / 't+l' / 'l-spine' / 'lumbar' / 腰 / 全脊柱短语。
    **不认泛 'SPINE' 子串**：'c-spine'/'t-spine' 也含 SPINE，v8 曾因此把整批
    纯颈椎/胸椎检查（Suzhou TCM Hospital^c-spine）误判为覆盖腰段。
    """
    sd = (study_description or "").strip().upper()
    if not sd:
        return False
    if "腰" in study_description or "LUMBAR" in sd:
        return True
    if any(w in sd for w in ("WHOLE SPINE", "TOTAL SPINE", "ENTIRE SPINE",
                             "全脊柱", "SPINE SURVEY", "WB SPINE")):
        return True
    tokens = [t for t in re.split(r"[\s,+/^\-]+", sd) if t]
    return any(t in ("L", "LS", "CL", "TL", "CTL", "HCL", "CTLS", "HCTL") for t in tokens)


def study_has_upper_and_lumbar(study_description: str) -> bool:
    """StudyDescription 是否声明为颈/胸 + 腰联合多节段扫描（如 C+L, T+L, CTL, H+C+L）。"""
    sd = (study_description or "").strip().upper()
    if not sd or not study_covers_lumbar(study_description):
        return False
    if any(w in sd for w in ("WHOLE SPINE", "TOTAL SPINE", "ENTIRE SPINE",
                             "全脊柱", "SPINE SURVEY", "WB SPINE")):
        return True
    if "颈" in study_description or "胸" in study_description:
        return True
    tokens = [t for t in re.split(r"[\s,+/^\-]+", sd) if t]
    return any(
        t in ("C", "T", "CL", "TL", "CTL", "HCL", "CTLS", "HCTL",
              "CSPINE", "TSPINE", "CERVICAL", "THORACIC")
        for t in tokens
    )


def study_has_lumbar_and_sacral(study_description: str) -> bool:
    """StudyDescription 是否声明为腰 + 骶尾联合扫描（如 L+S, LS，且不含颈/胸）。"""
    sd = (study_description or "").strip().upper()
    if not sd or study_has_upper_and_lumbar(study_description):
        return False
    tokens = [t for t in re.split(r"[\s,+/^\-]+", sd) if t]
    has_l = "L" in tokens or "LS" in tokens or "LUMBAR" in sd or "腰" in study_description
    has_s = (
        any(t in ("S", "LS", "SACRUM", "SACRAL", "COCCYX") for t in tokens)
        or "骶" in study_description
        or "尾" in study_description
    )
    return bool(has_l and has_s)


def study_is_cervical_scoped(study_description: str) -> bool:
    """StudyDescription 是否声明为颈/胸段检查（且不含腰）。

    两类证据：① 含 C-SPINE/CSPINE/CERVICAL/NECK/T-SPINE/TSPINE/THORACIC/
    颈椎/胸椎 字样（'Suzhou TCM Hospital^c-spine'、'Suzhou TCM Hospital^t-spine'）；
    ② 纯分段缩写且无 L/LS（如研究描述就是 'C' 或 'h c'——R0161 study='C'
    是纯颈椎 GE 检查，序列标签干净，只有研究描述能暴露它）。
    """
    sd = (study_description or "").strip().upper()
    if not sd or study_covers_lumbar(study_description):
        return False
    if "颈椎" in study_description or "胸椎" in study_description:
        return True
    if any(w in sd for w in ("C-SPINE", "CSPINE", "CERVICAL", "NECK",
                             "T-SPINE", "TSPINE", "THORACIC",
                             "C SPINE", "T SPINE")):
        return True
    tokens = [t for t in re.split(r"[\s,+/^\-]+", sd) if t]
    seg = [t for t in tokens if t in ("H", "C", "T", "S", "SACRUM", "SACRAL", "COCCYX")]
    return bool(seg) and len(seg) == len(tokens)


def anatomy_adjustment(body_part: str, series_description: str,
                       study_description: str = "") -> int:
    """按部位标签/序列描述/研究描述给出解剖罚分与腰椎加分。

    非脊柱部位（膝/肩/髋/头等）-30：低于 junk 罚分，混排文件夹里必被腰椎序列压过；
    整夹都是 BRAIN 标签的纯头颈检查（如 R0251/R0600）会全员转负，pick_best_series
    得分为正才入选 → 该检查不出最佳序列，正确暴露"这里没有腰椎"。
    颈/胸椎 -15：序列证据（CSPINE/TSPINE 标签或描述含 CERVICAL/颈椎等）或研究级
    证据（study_is_cervical_scoped：研究描述声明 c-spine/t-spine/'C' 等）任一成立；
    检查覆盖腰段（'h c t l'/'t+l' 等）时退为 -3 分段标签轻罚——真 LSPINE 序列（+2）
    仍能压过它，但被模板错标 CSPINE 的腰段序列（如 R0577）不会被误杀。
    明确腰椎标签 +2。
    """
    bp = (body_part or "").upper()
    desc = (series_description or "").strip()
    desc_u = desc.upper()
    for word in NON_SPINE_DESC_WORDS:
        if re.search(rf"(^|[^A-Z]){word}([^A-Z]|$)", desc_u):
            return -30
    if any(ch in desc for ch in NON_SPINE_DESC_CHARS):
        return -30
    if any(word in bp for word in NON_SPINE_BODY_PARTS):
        # 2026-11-19：外院部分 Philips 设备把纯腰椎检查（StudyDescription='l'/'L-spine' 等）
        # 的 BodyPartExamined 模板错标成 HEAD；若 StudyDescription 明确覆盖腰段
        # 且序列描述本身不含非脊柱部位词，仅作轻罚 -3，避免误杀整次检查。
        if study_covers_lumbar(study_description):
            return -3
        return -30
    cervical = any(word in bp for word in CERVICAL_BODY_PARTS)
    cervical = cervical or any(word in desc_u for word in CERVICAL_DESC_WORDS)
    cervical = cervical or any(word in desc for word in CERVICAL_DESC_PHRASES)
    if not cervical and study_is_cervical_scoped(study_description):
        cervical = True
    if cervical:
        return -3 if study_covers_lumbar(study_description) else -15
    if any(token in bp for token in LUMBAR_TOKENS) or "腰椎" in desc:
        return 2
    return 0
LEGACY_CACHE_DIR = ""


def _default_cache_dir() -> str:
    """目录索引缓存的落盘位置。

    2026-08-30：原为 ...\\图像\\herniation_volume（另一台笔记本的路径，且位于 PHI
    影像树内），本机不存在，导致每次全量重扫、缓存还写进影像目录。
    2026-08-31：改为可移植——换电脑/给别人用时**不需要改源码**。优先级：
      1) 环境变量 DHV_CACHE_DIR
      2) 本院既有路径（存在才用，避免本机丢缓存）
      3) 用户目录 ~/DiscHerniationVolume/cache
    """
    env = os.environ.get("DHV_CACHE_DIR")
    if env:
        return env
    if os.path.isdir(LEGACY_CACHE_DIR):
        return LEGACY_CACHE_DIR
    return os.path.join(os.path.expanduser("~"), "DiscHerniationVolume", "cache")


DEFAULT_CACHE_DIR = _default_cache_dir()
# 2026-08-30：由 2 提到 3。选序评分改过（水像/脂肪像/合成图降权），旧缓存里存的是
# 按旧规则选中的序列，而 catalog_is_current() 只比对 根目录/版本号/检查数，
# **察觉不到评分规则变化** —— 不提版本号的话旧的错误选序会被继续沿用。
# 今后凡改动 score_sagittal_t2 / score_axial_t2 / pick_best_series，必须同步 +1。
# 2026-11-14：由 6 提到 7。新增解剖部位规则 anatomy_adjustment（见下）：同次多部位
# 导出（膝/头颈等混进一个检查文件夹）里，膝关节轴位 T2（BLADE，层数多）与
# 颈椎 OAx 曾凭并列最高分 + 文件数优势抢走最佳轴位/矢状位（R0221/R0567 实测）。
# 同日再提到 8：颈胸椎标签在 StudyDescription 声明含腰（'h c t l' 全脊柱等）的
# 检查里是分段位置标签而非颈椎证据，罚分 -15 退为 -3——否则 R0577 'h c t l'
# 检查里被模板错标 CSPINE 的腰段 T2W_TSE sag（已人工测过体积）会被误杀。
# 同日第三次提到 9：v8 的 study_covers_lumbar 用了 'SPINE' 子串，'c-spine'/
# 't-spine' 纯颈/胸检查（Suzhou TCM Hospital^c-spine 一批）被误判覆盖腰段而漏网；
# 改为只认明确腰证据（L/LS 分段、LUMBAR、腰、全脊柱短语），并新增
# study_is_cervical_scoped：研究描述声明颈/胸段时（含纯分段缩写 'C'）整检查按
# 颈胸处理（R0161 study='C' 序列标签干净，只有研究描述能暴露它）。
# 同日第四次提到 10：姓名修复——① _repair_dicom_name 还原旧 GE 导出 GBK 姓名
# （R0001-R0005 共 18 检查声明 latin-1 实为 GBK，树显乱码）；② name_from_folder
# 适配 2026-09 改名后的「编号_姓名_日期」文件夹命名（旧正则只认「姓名_日期」，
# 导致 StudyInfo.dat 缺失时中文名落空）。姓名变化影响分组键，缓存必须重建。
# 2026-11-15：由 10 提到 11。全库 675 患者 / 1465 检查三维空间与选序配对治理：
#   ① 同日多部位混排目录（膝/肩/踝 + 腰椎两个独立 Study）按最佳腰椎序列锚定主 study_uid，
#      修复 8 例检查在 GUI 中因 study_uid 锚定到关节而丢弃腰椎序列的问题；
#   ② 补充 LEG/FEMUR 等非脊柱部位词与 T2_map/T2_Images 定量合成图过滤，并在评分阶段排除
#      非 ORIGINAL 衍生/重建序列，统一 catalog 与 GUI 选序；
#   ③ 同一 FrameOfReferenceUID 下多节段脊柱联扫（C+L、T+L、CTL、H+C+L、L+S）按 LPS Z 轴
#      物理坐标自动锁定腰椎节段矢状位，并要求轴位/冠状位与主序列同坐标系且三维交线覆盖最优。
# 2026-11-15（续）：由 11 提到 12：
#   ① 支持加载 T1相（sagittal_t1 / sagittal_t1_fs）、T2压脂相（sagittal_t2_fs）及增强MRI
#      （ce_sagittal / ce_axial / ce_coronal），兼容 GE (+C/Gd)、Siemens (ContrastBolusAgent=Gd_DTPA)
#      及 Philips (T1W_TSE_FS Mask + T1W_TSE_FS sag/tar/cor) 协议；
#   ② 纯增强检查（无普通 T2）自动以增强矢状位/轴位/冠状位作为主视图序列并建立三维定位；
#   ③ 若患者在 A 时间点行普通 MRI，并在 A+1月左右（≤60天）行单独增强 MRI，自动将单独增强
#      作为 A 时间点普通检查的补充增强检查合并为一次复查/随访。
# 2026-11-17：递归识别 PACS 解压后嵌套的序列目录，重建漏扫检查的旧索引。
CATALOG_VERSION = 14


def is_fat_sat_name(name: str) -> bool:
    n = (name or "").lower()
    if any(word in n for word in FAT_SAT_WORDS):
        return True
    return re.search(r"(^|[^a-z])fs([^a-z]|$)", n) is not None


def is_contrast_series(series_description: str, contrast_agent: str = "") -> bool:
    """判定是否为增强 (+C / Gd) 序列（结合 ContrastBolusAgent 标签与序列描述）。"""
    ca = (contrast_agent or "").strip()
    if ca and ca.upper() not in {"NONE", "NO", "0", "0.0", "FALSE", "NULL"}:
        return True
    desc = series_description or ""
    if PHILIPS_MASK_RE.search(desc):
        return False
    if CONTRAST_DESC_RE.search(desc):
        return True
    if PHILIPS_CE_TAR_RE.search(desc):
        return True
    return False


def is_dixon_in_phase(name: str) -> bool:
    n = (name or "").lower()
    return bool(
        "in_phase" in n
        or "in-phase" in n
        or re.search(r"(^|_| )in($|_| )", n)
        or n.endswith("_in")
    )


def is_dixon_fat_or_opp(name: str) -> bool:
    n = (name or "").lower()
    return bool(
        "opp" in n
        or "out_phase" in n
        or "out-phase" in n
        or n.endswith("_f")
        or re.search(r"(^|[^a-z])fat([^a-z]|$)", n)
    )


def is_t2_fatsat_series(series_description: str, is_ce: bool = False) -> bool:
    """判定是否为平扫 T2 压脂相（含 FS / SPAIR / STIR / TIRM / DIXON 水像，排除 DIXON 同反相与脂肪像）。"""
    if is_ce:
        return False
    desc = series_description or ""
    n = desc.lower()
    has_t2_like = ("t2" in n) or any(w in n for w in ("stir", "tirm", "spair"))
    if not has_t2_like:
        return False
    if is_dixon_in_phase(desc) or is_dixon_fat_or_opp(desc):
        return False
    if any(w in n for w in ("stir", "tirm", "spair")):
        return True
    if "water" in n or n.endswith("_w") or "_w_" in n:
        return True
    return is_fat_sat_name(desc)


def is_t1_series(series_description: str, is_ce: bool = False) -> bool:
    """判定是否为平扫 T1 相（排除增强 T1+C 及 DIXON 脂肪/反相）。"""
    if is_ce:
        return False
    desc = series_description or ""
    n = desc.lower()
    if "t1" not in n or "t2" in n:
        return False
    if is_dixon_fat_or_opp(desc):
        return False
    return True


def is_localizer_name(name: str, image_type=None) -> bool:
    n = (name or "").lower()
    if any(word in n for word in LOCALIZER_WORDS):
        return True
    if re.search(r"(^|[^a-z])loc([^a-z]|$)", n):
        return True
    if image_type is not None:
        joined = " ".join(str(item) for item in image_type).upper()
        if "LOCALIZER" in joined:
            return True
    return False


def is_junk_series_name(name: str) -> bool:
    n = (name or "").lower()
    return any(word in n for word in JUNK_WORDS)


def dixon_variant_bonus(name: str) -> int:
    n = (name or "").lower()
    if "in_phase" in n or "in-phase" in n or re.search(r"(^|_| )in($|_| )", n) or n.endswith("_in"):
        return 2
    # 2026-08-30：水像原为 +1，导致 `WATER: Sag T2 Flex`(10) 反超 `OSag T2 frFSE`(9)，
    # 全批 34 个检查明明有普通非压脂 T2 却被水像顶掉（分差恒为 1）。
    # 水像是**脂肪抑制后**的图，SOP 明确「优先普通非压脂 T2，没有才用 DIXON in-phase / water」。
    # 改为 -3，使优先级回到 普通T2(9) > in-phase(8) > 水像(6)。
    if "water" in n or n.endswith("_w") or "_w_" in n:
        return -3
    # 2026-08-30：脂肪像原用 `(^|_)fat($|_)`，而 GE 的实际命名是 `FAT: Sag T2 Flex`
    # —— "fat" 后面是冒号，既不是 `$` 也不是 `_`，罚分从未生效，该序列得 9 分与普通 T2 打平。
    # 改为非字母边界，并把罚分从 -1 提到 -3（脂肪像对量突出物完全没用）。
    if "opp" in n or "out_phase" in n or "out-phase" in n or n.endswith("_f") \
            or re.search(r"(^|[^a-z])fat([^a-z]|$)", n):
        return -3
    return 0


def plane_from_iop(iop) -> str:
    if iop is None or len(iop) < 6:
        return "unknown"
    a = [float(x) for x in iop]
    nx = a[1] * a[5] - a[2] * a[4]
    ny = a[2] * a[3] - a[0] * a[5]
    nz = a[0] * a[4] - a[1] * a[3]
    an = [abs(nx), abs(ny), abs(nz)]
    return ("sagittal", "coronal", "axial")[an.index(max(an))]


def score_sagittal_t2(
    series_description: str,
    plane: str,
    n_files: int = 0,
    slice_thickness_mm=None,
    image_type=None,
    body_part: str = "",
    study_description: str = "",
) -> int:
    desc = series_description or ""
    n = desc.lower()
    if is_localizer_name(desc, image_type):
        return -100
    if image_type is not None and not is_original_image_type(image_type, desc):
        return -100
    score = 0
    if is_junk_series_name(desc):
        score -= 20
    score += anatomy_adjustment(body_part, desc, study_description)
    if plane == "sagittal" or any(h in n for h in SAG_HINTS):
        score += 4
    else:
        score -= 8
    if "t2" in n:
        score += 4
    else:
        score -= 8
    if is_fat_sat_name(desc):
        score -= 3
    score += dixon_variant_bonus(desc)
    if any(h in n for h in AX_HINTS) and plane != "sagittal":
        score -= 3
    if "t1" in n and "t2" not in n:
        score -= 4
    if slice_thickness_mm is not None:
        try:
            if float(slice_thickness_mm) >= 8:
                score -= 8
        except (TypeError, ValueError):
            pass
    if n_files and n_files < 6:
        score -= 8
    if n_files and 8 <= n_files <= 30:
        score += 1
    return score


def score_axial_t2(
    series_description: str,
    plane: str,
    n_files: int = 0,
    slice_thickness_mm=None,
    image_type=None,
    body_part: str = "",
    study_description: str = "",
) -> int:
    desc = series_description or ""
    n = desc.lower()
    if is_localizer_name(desc, image_type):
        return -100
    if image_type is not None and not is_original_image_type(image_type, desc):
        return -100
    score = 0
    if is_junk_series_name(desc):
        score -= 20
    score += anatomy_adjustment(body_part, desc, study_description)
    if plane == "axial" or any(h in n for h in AX_HINTS):
        score += 4
    else:
        score -= 8
    if "t2" in n:
        score += 4
    else:
        score -= 8
    if is_fat_sat_name(desc):
        score -= 2
    score += dixon_variant_bonus(desc)
    if plane == "sagittal" or any(h in n for h in SAG_HINTS):
        score -= 5
    if "t1" in n and "t2" not in n:
        score -= 4
    if plane == "coronal":
        score -= 4
    if slice_thickness_mm is not None:
        try:
            if float(slice_thickness_mm) >= 8:
                score -= 8
        except (TypeError, ValueError):
            pass
    if n_files and n_files < 6:
        score -= 8
    if n_files and 8 <= n_files <= 30:
        score += 1
    return score


def _slice_count_bonus(n_files: int) -> int:
    if 8 <= n_files <= 16:
        return 2
    if 17 <= n_files <= 25:
        return 1
    return 0


def pick_best_series(series_rows: list, score_key: str) -> dict | None:
    eligible = [row for row in series_rows if int(row.get(score_key) or 0) > 0]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda row: (
            int(row.get(score_key) or 0),
            _slice_count_bonus(int(row.get("n_files") or 0)),
            int(row.get("n_files") or 0),
        ),
    )


def _clean(value) -> str:
    if value is None:
        return ""
    return str(value).replace("^", " ").strip()


def _repair_dicom_name(value) -> str:
    """还原旧 GE 导出的 GBK 姓名（QWEN.md 开发约定 §7 方法论）。

    最早一批 PACS 导出（早期批次共 18 个检查）
    声明 SpecificCharacterSet=ISO_IR 100(latin-1) 但姓名实为 GBK 字节，pydicom 按
    声明解出「±«ÁÁ」类乱码；latin-1 回编码再 gb18030 解码即可还原，且该批无
    有损字符（U+FFFD），100% 可还原。仅当还原结果确含中文时采信。
    """
    text = _clean(value)
    if not text or re.search(r"[\u4e00-\u9fff]", text):
        return text
    try:
        fixed = text.encode("latin-1").decode("gb18030")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text
    return fixed if re.search(r"[\u4e00-\u9fff]", fixed) else text


def format_study_date(raw: str) -> str:
    text = (raw or "").strip()
    if len(text) >= 8 and text[:8].isdigit():
        return f"{text[0:4]}-{text[4:6]}-{text[6:8]}"
    return text or "未知日期"


def cache_path_for_root(root: str | Path, cache_dir: str | Path | None = None) -> Path:
    root_resolved = str(Path(root).resolve())
    digest = hashlib.sha1(root_resolved.encode("utf-8")).hexdigest()[:12]
    base = Path(cache_dir or DEFAULT_CACHE_DIR)
    base.mkdir(parents=True, exist_ok=True)
    return base / f"dicom_index_{digest}.json"


def _is_dcm(path: Path) -> bool:
    if not path.is_file():
        return False
    name = path.name.lower()
    if name in SKIP_FILE_NAMES:
        return False
    return path.suffix.lower() in {".dcm", ".dicom"} or name.endswith(".dcm")


SERIES_UID_SEP = "#uid="
_DIR_UID_GROUPS_CACHE: dict[tuple[str, int], dict[str, list[str]]] = {}
_DIR_UID_CACHE_LOCK = threading.Lock()
_HEADER_TAGS = [
    "ImageOrientationPatient", "ImagePositionPatient", "PixelSpacing", "Rows", "Columns",
    "SeriesDescription", "ImageType", "SliceThickness", "BodyPartExamined",
    "StudyDescription", "Modality", "FrameOfReferenceUID", "ContrastBolusAgent",
    "SeriesNumber", "PatientName", "PatientID", "PatientSex", "StudyDate",
    "StudyInstanceUID", "SeriesInstanceUID", "SpecificCharacterSet",
]


def split_series_ref(series_ref: str | Path) -> tuple[Path, str]:
    """拆分虚拟序列标识符 `<dir>#uid=<SeriesInstanceUID>`；普通目录返回 `(Path, "")`。"""
    text = str(series_ref)
    if SERIES_UID_SEP in text:
        base, uid = text.split(SERIES_UID_SEP, 1)
        return Path(base), uid.strip()
    return Path(text), ""


def make_series_ref(directory: str | Path, series_uid: str = "") -> str:
    return f"{directory}{SERIES_UID_SEP}{series_uid}" if series_uid else str(directory)


def _raw_dcm_files(directory: Path) -> list[str]:
    try:
        entries = [
            entry.path
            for entry in os.scandir(directory)
            if entry.is_file()
            and entry.name.lower() not in SKIP_FILE_NAMES
            and (entry.name.lower().endswith(".dcm") or entry.name.lower().endswith(".dicom"))
        ]
    except OSError:
        return []
    entries.sort()
    return entries


def _read_uid_fast(fp: str) -> str:
    import pydicom

    try:
        ds = pydicom.dcmread(
            fp, stop_before_pixels=True, force=True, specific_tags=["SeriesInstanceUID"]
        )
        return _clean(getattr(ds, "SeriesInstanceUID", ""))
    except Exception:
        return ""


def _group_dir_by_series_uid(directory: Path, raw_files: list[str] | None = None) -> dict[str, list[str]]:
    """按 SeriesInstanceUID 分组同一目录下的全部 DICOM 文件（带进程内缓存，避免重复读盘）。"""
    if raw_files is None:
        raw_files = _raw_dcm_files(directory)
    if not raw_files:
        return {}
    cache_key = (str(directory), len(raw_files))
    with _DIR_UID_CACHE_LOCK:
        cached = _DIR_UID_GROUPS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    groups: dict[str, list[str]] = {}
    for fp in raw_files:
        uid = _read_uid_fast(fp)
        groups.setdefault(uid, []).append(fp)
    with _DIR_UID_CACHE_LOCK:
        if len(_DIR_UID_GROUPS_CACHE) > 2048:
            _DIR_UID_GROUPS_CACHE.clear()
        _DIR_UID_GROUPS_CACHE[cache_key] = groups
    return groups


def _is_probable_single_series_dir(raw_files: list[str], n_leaf_dirs: int) -> bool:
    """快速判定一个目录是否为标准的单序列目录（99% 本院目录走此快路径，零额外读盘）。

    判定条件：
    - 拥有 >=4 个含 .dcm 的序列子目录且单目录文件数 <=45 的标准本院导出：直接跳过多序列抽样；
    - 其余情况（如 n_leaf_dirs <= 3 的外院单/双文件夹结构，或单目录 >45 文件）：
      抽查首、中、尾 3 个切片的 SeriesInstanceUID，仅在 n_leaf_dirs > 1 且三者一致时跳过全扫。
    """
    if n_leaf_dirs >= 4 and len(raw_files) <= 45:
        return True
    if n_leaf_dirs <= 1 or len(raw_files) <= 3:
        return False
    u_first = _read_uid_fast(raw_files[0])
    if not u_first:
        return False
    u_last = _read_uid_fast(raw_files[-1])
    if u_last != u_first:
        return False
    u_mid = _read_uid_fast(raw_files[len(raw_files) // 2])
    return u_mid == u_first


def list_dcm_files(series_dir: str | Path) -> list[str]:
    directory, target_uid = split_series_ref(series_dir)
    if not target_uid:
        return _raw_dcm_files(directory)
    groups = _group_dir_by_series_uid(directory)
    return list(groups.get(target_uid, ()))


def iter_series_dirs(exam_dir: Path):
    """Find series directories inside a PACS export's container folders.

    若单个叶子文件夹内平铺混放了多个 SeriesInstanceUID（外院导出的常见结构），
    则按 SeriesInstanceUID 拆成虚拟序列标识 `<dir>#uid=<SeriesInstanceUID>`；
    对本院标准多子目录结构采用首/中/尾 3 点抽样秒判，避免逐张读取全部 19 万个切片。
    """
    if exam_dir.name.lower() in SKIP_DIR_NAMES:
        return
    leaf_dirs: list[tuple[Path, list[str]]] = []
    for folder, children, _files in os.walk(exam_dir, followlinks=False):
        directory = Path(folder)
        raw = _raw_dcm_files(directory)
        if raw:
            children.clear()
            leaf_dirs.append((directory, raw))
        else:
            children[:] = [name for name in children if name.lower() not in SKIP_DIR_NAMES]

    n_leaves = len(leaf_dirs)
    for directory, raw in leaf_dirs:
        if _is_probable_single_series_dir(raw, n_leaves):
            yield directory
            continue
        groups = _group_dir_by_series_uid(directory, raw)
        non_empty_uids = [u for u in groups if u]
        if len(non_empty_uids) > 1:
            for uid in sorted(non_empty_uids):
                yield make_series_ref(directory, uid)
        else:
            yield directory


def _decode_studyinfo_bytes(raw: bytes) -> str:
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="ignore")
    if len(raw) >= 4 and raw[1:2] == b"\x00" and raw[3:4] == b"\x00":
        return raw.decode("utf-16-le", errors="ignore")
    for encoding in ("utf-8", "gb18030", "gbk"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("gbk", errors="ignore")


def name_from_folder(exam_dir: Path) -> str:
    """从检查文件夹名提取中文姓名。

    旧命名「姓名_日期」姓名在开头；2026-09 批量改名后为「编号_姓名_日期」
    （如 R0001_20210810）姓名在第二段——统一取第一个 2-4 字纯中文段。
    """
    match = re.match(r"^([\u4e00-\u9fff]{2,4})[_-]", exam_dir.name)
    if match:
        return match.group(1)
    for token in re.split(r"[_\-]", exam_dir.name):
        if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", token):
            return token
    return ""


def patient_group_key(name_cn: str, dicom_name: str, patient_id: str) -> tuple:
    if name_cn and re.fullmatch(r"[\u4e00-\u9fff]{2,4}", name_cn):
        return ("cn", name_cn)
    if dicom_name:
        return ("dicom", dicom_name.upper())
    return ("id", patient_id or "unknown")


def parse_studyinfo_dat(exam_dir: Path) -> dict:
    info = {"patient_name_cn": name_from_folder(exam_dir), "patient_id": "", "sex": ""}
    path = exam_dir / "StudyInfo.dat"
    if not path.is_file():
        return info
    text = _decode_studyinfo_bytes(path.read_bytes())
    tokens = re.findall(r"[\u4e00-\u9fff]+|[A-Za-z0-9][A-Za-z0-9._\-]*", text)
    for token in tokens:
        if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", token) and token not in {"男", "女"}:
            if not info["patient_name_cn"]:
                info["patient_name_cn"] = token
        elif token in {"男", "女"}:
            info["sex"] = token
        elif re.fullmatch(r"\d{5,}-\d+", token) or re.fullmatch(r"\d{6,}", token):
            if not info["patient_id"] and "-" in token:
                info["patient_id"] = token
    return info


def read_series_header(series_dir: str | Path) -> dict | None:
    files = list_dcm_files(series_dir)
    if not files:
        return None
    import pydicom

    try:
        ds = pydicom.dcmread(files[0], stop_before_pixels=True, force=True, specific_tags=_HEADER_TAGS)
    except Exception:
        return None
    iop = getattr(ds, "ImageOrientationPatient", None)
    plane = plane_from_iop(iop)
    desc = _clean(getattr(ds, "SeriesDescription", ""))
    image_type = getattr(ds, "ImageType", None)
    thickness = getattr(ds, "SliceThickness", None)
    body_part = _clean(getattr(ds, "BodyPartExamined", ""))
    study_description = _clean(getattr(ds, "StudyDescription", ""))
    modality = _clean(getattr(ds, "Modality", ""))
    frame_uid = _clean(getattr(ds, "FrameOfReferenceUID", ""))
    contrast_agent = _clean(getattr(ds, "ContrastBolusAgent", ""))
    series_num_raw = getattr(ds, "SeriesNumber", None)
    try:
        series_number = int(series_num_raw) if series_num_raw not in (None, "") else 0
    except (TypeError, ValueError):
        series_number = 0
    is_loc = is_localizer_name(desc, image_type)
    original = bool(
        modality == "MR"
        and is_original_image_type(image_type, desc)
        and not is_loc
        and not is_junk_series_name(desc)
    )
    is_ce = is_contrast_series(desc, contrast_agent)
    is_t2_fs = is_t2_fatsat_series(desc, is_ce=is_ce)
    is_t1 = is_t1_series(desc, is_ce=is_ce)
    n_files = len(files)
    try:
        thickness_mm = float(thickness) if thickness not in (None, "") else None
    except (TypeError, ValueError):
        thickness_mm = None
    first_geom = _parse_slice_geom(ds)
    z_min = first_geom["z_min"] if first_geom else None
    z_max = first_geom["z_max"] if first_geom else None
    z_center = 0.5 * (z_min + z_max) if (z_min is not None and z_max is not None) else None
    return {
        "series_dir": str(series_dir),
        "n_files": n_files,
        "patient_name": _repair_dicom_name(getattr(ds, "PatientName", "")),
        "patient_id": _clean(getattr(ds, "PatientID", "")),
        "patient_sex": _clean(getattr(ds, "PatientSex", "")),
        "study_date": _clean(getattr(ds, "StudyDate", "")),
        "study_uid": _clean(getattr(ds, "StudyInstanceUID", "")),
        "series_uid": _clean(getattr(ds, "SeriesInstanceUID", "")),
        "series_number": series_number,
        "frame_uid": frame_uid,
        "series_description": desc,
        "modality": modality,
        "plane": plane,
        "body_part": body_part,
        "study_description": study_description,
        "slice_thickness_mm": thickness_mm,
        "contrast_agent": contrast_agent,
        "is_contrast": is_ce,
        "is_t2_fs": is_t2_fs,
        "is_t1": is_t1,
        "is_fat_sat": is_fat_sat_name(desc),
        "is_localizer": is_loc,
        "original": original,
        "t2": "t2" in desc.lower(),
        "z_min": z_min,
        "z_max": z_max,
        "z_center": z_center,
        "sagittal_t2_score": score_sagittal_t2(desc, plane, n_files, thickness_mm, image_type, body_part, study_description),
        "axial_t2_score": score_axial_t2(desc, plane, n_files, thickness_mm, image_type, body_part, study_description),
    }


def _parse_slice_geom(ds) -> dict | None:
    try:
        ipp = tuple(float(x) for x in ds.ImagePositionPatient)
        iop = tuple(float(x) for x in ds.ImageOrientationPatient)
        ps = tuple(float(x) for x in ds.PixelSpacing)
        rows = int(ds.Rows)
        cols = int(ds.Columns)
        if len(ipp) != 3 or len(iop) != 6 or len(ps) != 2 or rows <= 0 or cols <= 0:
            return None
        di = iop[:3]
        dj = iop[3:]
        pi = ps[1]
        pj = ps[0]
        if pi <= 0 or pj <= 0:
            return None
        ni = math.sqrt(sum(x * x for x in di))
        nj = math.sqrt(sum(x * x for x in dj))
        if abs(ni - 1.0) > 1e-3 or abs(nj - 1.0) > 1e-3:
            return None
        if abs(sum(a * b for a, b in zip(di, dj))) > 1e-3:
            return None
        normal = (
            di[1] * dj[2] - di[2] * dj[1],
            di[2] * dj[0] - di[0] * dj[2],
            di[0] * dj[1] - di[1] * dj[0],
        )
        nn = math.sqrt(sum(x * x for x in normal))
        if nn < 1e-6:
            return None
        normal = tuple(x / nn for x in normal)
        zs = [
            ipp[2] + i * pi * di[2] + j * pj * dj[2]
            for i in (0, cols - 1)
            for j in (0, rows - 1)
        ]
        return {
            "study_uid": _clean(getattr(ds, "StudyInstanceUID", "")),
            "series_uid": _clean(getattr(ds, "SeriesInstanceUID", "")),
            "frame_uid": _clean(getattr(ds, "FrameOfReferenceUID", "")),
            "sop_uid": _clean(getattr(ds, "SOPInstanceUID", "")),
            "origin": ipp,
            "di": di,
            "dj": dj,
            "normal": normal,
            "pi": pi,
            "pj": pj,
            "rows": rows,
            "cols": cols,
            "z_min": min(zs),
            "z_max": max(zs),
        }
    except Exception:
        return None


def _line_bounds(start, direction, sizes):
    lo, hi = -math.inf, math.inf
    eps = 1e-9
    for x, dx, size in zip(start, direction, sizes):
        if abs(dx) < 1e-10:
            if not (-0.5 - eps <= x <= size - 0.5 + eps):
                return None
            continue
        t1 = (-0.5 - x) / dx
        t2 = (size - 0.5 - x) / dx
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > lo:
            lo = t1
        if t2 < hi:
            hi = t2
    return (lo, hi) if lo < hi else None


def _slices_intersect(target: dict, source: dict) -> bool:
    if (
        not target
        or not source
        or not target["study_uid"]
        or target["study_uid"] != source["study_uid"]
        or not target["frame_uid"]
        or target["frame_uid"] != source["frame_uid"]
        or not target["series_uid"]
        or not source["series_uid"]
        or not target["sop_uid"]
        or not source["sop_uid"]
    ):
        return False
    sn = source["normal"]
    c0 = sum(sn[k] * target["di"][k] for k in range(3)) * target["pi"]
    c1 = sum(sn[k] * target["dj"][k] for k in range(3)) * target["pj"]
    mag = math.hypot(c0, c1)
    if mag < 1e-9 * max(target["pi"], target["pj"]):
        return False
    c0 /= mag
    c1 /= mag
    od = tuple(target["origin"][k] - source["origin"][k] for k in range(3))
    sn_od = sum(sn[k] * od[k] for k in range(3))
    s0 = -(sn_od / mag) * c0
    s1 = -(sn_od / mag) * c1
    d0, d1 = c1, -c0
    on_target = _line_bounds((s0, s1), (d0, d1), (target["cols"], target["rows"]))
    if on_target is None:
        return False
    vs = tuple(
        od[k] + target["di"][k] * target["pi"] * s0 + target["dj"][k] * target["pj"] * s1
        for k in range(3)
    )
    vd = tuple(
        target["di"][k] * target["pi"] * d0 + target["dj"][k] * target["pj"] * d1
        for k in range(3)
    )
    ps0 = sum(vs[k] * source["di"][k] for k in range(3)) / source["pi"]
    ps1 = sum(vs[k] * source["dj"][k] for k in range(3)) / source["pj"]
    pd0 = sum(vd[k] * source["di"][k] for k in range(3)) / source["pi"]
    pd1 = sum(vd[k] * source["dj"][k] for k in range(3)) / source["pj"]
    on_source = _line_bounds((ps0, ps1), (pd0, pd1), (source["cols"], source["rows"]))
    if on_source is None:
        return False
    return max(on_target[0], on_source[0]) < min(on_target[1], on_source[1])


def ensure_series_geoms(row: dict) -> list[dict]:
    if "_geoms" not in row:
        import pydicom

        files = list_dcm_files(row["series_dir"])
        geoms = []
        for f in files:
            try:
                ds = pydicom.dcmread(
                    f,
                    stop_before_pixels=True,
                    force=True,
                    specific_tags=[
                        "StudyInstanceUID",
                        "SeriesInstanceUID",
                        "FrameOfReferenceUID",
                        "SOPInstanceUID",
                        "ImagePositionPatient",
                        "ImageOrientationPatient",
                        "PixelSpacing",
                        "Rows",
                        "Columns",
                    ],
                )
                g = _parse_slice_geom(ds)
                if g:
                    geoms.append(g)
            except Exception:
                pass
        row["_geoms"] = geoms
        if geoms:
            row["z_min"] = min(g["z_min"] for g in geoms)
            row["z_max"] = max(g["z_max"] for g in geoms)
            row["z_center"] = 0.5 * (row["z_min"] + row["z_max"])
    return row["_geoms"]


def series_intersection_stats(anchor_row: dict, target_row: dict) -> tuple[int, int]:
    if not anchor_row or not target_row:
        return 0, 0
    if not anchor_row.get("frame_uid") or anchor_row.get("frame_uid") != target_row.get("frame_uid"):
        return 0, int(target_row.get("n_files") or 0)
    a_geoms = ensure_series_geoms(anchor_row)
    t_geoms = ensure_series_geoms(target_row)
    if not a_geoms or not t_geoms:
        return 0, len(t_geoms)
    hits = sum(1 for tg in t_geoms if any(_slices_intersect(ag, tg) for ag in a_geoms))
    return hits, len(t_geoms)


def _parse_study_date(raw: str):
    text = (raw or "").strip()
    if len(text) >= 8 and text[:8].isdigit():
        try:
            return datetime.strptime(text[:8], "%Y%m%d").date()
        except ValueError:
            return None
    return None


def select_exam_roles(rows: list[dict], *, study_uid: str = "", compute_coronal: bool = False) -> dict:
    """统一选定检查的主 study_uid 以及腰椎 T2、T2压脂、T1 与增强 MRI 序列。"""
    by_study = {}
    for r in rows:
        suid = r.get("study_uid") or ""
        by_study.setdefault(suid, []).append(r)

    for _suid, srows in by_study.items():
        has_philips_ce_marker = any(
            r.get("original")
            and (
                PHILIPS_MASK_RE.search(r.get("series_description") or "")
                or PHILIPS_CE_TAR_RE.search(r.get("series_description") or "")
            )
            for r in srows
        )
        for r in srows:
            desc = r.get("series_description") or ""
            ca = r.get("contrast_agent") or ""
            is_ce = is_contrast_series(desc, ca)
            if not is_ce and has_philips_ce_marker:
                if "t1w_tse_fs" in desc.lower() and not PHILIPS_MASK_RE.search(desc):
                    is_ce = True
            r["is_contrast"] = is_ce
            r["is_t2_fs"] = is_t2_fatsat_series(desc, is_ce=is_ce)
            r["is_t1"] = is_t1_series(desc, is_ce=is_ce)

    def study_rank(suid_and_rows):
        suid, srows = suid_and_rows
        orig_mr = [r for r in srows if r.get("original")]
        best_orig_sag = max(
            (int(r.get("sagittal_t2_score") or -999) for r in orig_mr if r.get("plane") == "sagittal" and r.get("t2") and not r.get("is_contrast")),
            default=-999,
        )
        best_orig_ax = max(
            (int(r.get("axial_t2_score") or -999) for r in orig_mr if r.get("plane") == "axial" and r.get("t2") and not r.get("is_contrast")),
            default=-999,
        )
        has_both = best_orig_sag > 0 and best_orig_ax > 0
        has_any_orig = best_orig_sag > 0 or best_orig_ax > 0
        best_orig = max(best_orig_sag, best_orig_ax)
        has_orig_ce_or_t1 = any(
            (r.get("is_contrast") or r.get("is_t1") or r.get("is_t2_fs"))
            and r.get("plane") in ("sagittal", "axial")
            and anatomy_adjustment(r.get("body_part", ""), r.get("series_description", ""), r.get("study_description", "")) > -15
            for r in orig_mr
        )
        best_any = max(
            (max(int(r.get("sagittal_t2_score") or -999), int(r.get("axial_t2_score") or -999)) for r in srows),
            default=-999,
        )
        has_demo = any(bool(r.get("patient_id") and r.get("patient_name")) for r in srows)
        has_mr = any(r.get("modality") == "MR" for r in srows)
        return (has_both, has_any_orig, best_orig, has_orig_ce_or_t1, best_any > 0, best_any, has_demo, has_mr)

    winning_study_uid = study_uid
    if not winning_study_uid or not any(
        r.get("original")
        and r.get("study_uid") == winning_study_uid
        and (
            int(r.get("sagittal_t2_score") or 0) > 0
            or int(r.get("axial_t2_score") or 0) > 0
            or r.get("is_contrast")
            or r.get("is_t1")
            or r.get("is_t2_fs")
        )
        for r in rows
    ):
        winning_study_uid = max(by_study.items(), key=study_rank)[0] if by_study else study_uid

    acquired = [
        r for r in rows
        if r.get("original") and winning_study_uid and r.get("study_uid") == winning_study_uid
    ]
    sag_candidates = [
        r for r in acquired
        if r.get("plane") == "sagittal" and r.get("t2") and not r.get("is_contrast") and int(r.get("sagittal_t2_score") or 0) > 0
    ]
    ax_candidates = [
        r for r in acquired
        if r.get("plane") == "axial" and r.get("t2") and not r.get("is_contrast") and int(r.get("axial_t2_score") or 0) > 0
    ]

    lumbar_z_bonus = {}
    if len(sag_candidates) >= 2:
        by_frame = {}
        for r in sag_candidates:
            if r.get("z_center") is None:
                ensure_series_geoms(r)
            by_frame.setdefault(r.get("frame_uid") or "", []).append(r)
        for fuid, frows in by_frame.items():
            if not fuid or len(frows) < 2:
                continue
            top_score = max(int(r.get("sagittal_t2_score") or 0) for r in frows)
            near_top = [
                r for r in frows
                if int(r.get("sagittal_t2_score") or 0) >= top_score - 2 and r.get("z_center") is not None
            ]
            if len(near_top) < 2:
                continue
            z_centers = [r["z_center"] for r in near_top]
            if max(z_centers) - min(z_centers) > 80.0:
                study_desc = next((r.get("study_description") for r in frows if r.get("study_description")), "")
                if study_has_lumbar_and_sacral(study_desc):
                    target_z = max(z_centers)
                    for r in frows:
                        if r.get("z_center") is not None and abs(r["z_center"] - target_z) > 50.0:
                            lumbar_z_bonus[r["series_dir"]] = -1
                elif study_has_upper_and_lumbar(study_desc):
                    target_z = min(z_centers)
                    for r in frows:
                        if r.get("z_center") is not None and abs(r["z_center"] - target_z) > 50.0:
                            lumbar_z_bonus[r["series_dir"]] = -1

    ax_frames = {r.get("frame_uid") for r in ax_candidates if r.get("frame_uid")}
    sagittal = None
    if sag_candidates:
        sagittal = max(
            sag_candidates,
            key=lambda r: (
                bool(ax_frames and r.get("frame_uid") in ax_frames),
                lumbar_z_bonus.get(r["series_dir"], 0),
                int(r.get("sagittal_t2_score") or 0),
                _slice_count_bonus(int(r.get("n_files") or 0)),
                int(r.get("n_files") or 0),
            ),
        )

    remaining_ax = [r for r in ax_candidates if not sagittal or r["series_dir"] != sagittal["series_dir"]]
    axial = None
    if len(remaining_ax) == 1:
        axial = remaining_ax[0]
    elif len(remaining_ax) >= 2:
        if sagittal:
            same_fr_count = sum(
                1 for r in remaining_ax
                if sagittal.get("frame_uid") and r.get("frame_uid") == sagittal.get("frame_uid")
            )
            def ax_key(r):
                same_fr = bool(sagittal.get("frame_uid") and r.get("frame_uid") == sagittal.get("frame_uid"))
                if same_fr and same_fr_count >= 2:
                    hits, tot = series_intersection_stats(sagittal, r)
                elif same_fr:
                    hits, tot = int(r.get("n_files") or 0), int(r.get("n_files") or 0)
                else:
                    hits, tot = 0, int(r.get("n_files") or 0)
                has_hit = hits > 0
                well_cov = hits >= max(3, int(round(0.6 * max(tot, 1))))
                hit_ratio = round(hits / max(tot, 1), 2)
                return (
                    same_fr,
                    has_hit,
                    well_cov,
                    int(r.get("axial_t2_score") or 0),
                    hit_ratio,
                    _slice_count_bonus(int(r.get("n_files") or 0)),
                    int(r.get("n_files") or 0),
                )
            axial = max(remaining_ax, key=ax_key)
        else:
            axial = pick_best_series(remaining_ax, "axial_t2_score")

    coronal = None
    if compute_coronal:
        anchor = sagittal or axial
        if anchor and anchor.get("frame_uid"):
            cor_candidates = [
                r for r in acquired
                if r.get("plane") == "coronal"
                and r.get("frame_uid") == anchor.get("frame_uid")
                and anatomy_adjustment(
                    r.get("body_part", ""),
                    r.get("series_description", ""),
                    r.get("study_description", ""),
                ) > -15
            ]
            valid_cors = []
            for r in cor_candidates:
                hits, _ = series_intersection_stats(anchor, r)
                if hits > 0:
                    valid_cors.append(r)
            coronal = min(
                valid_cors,
                key=lambda r: (
                    not r.get("t2"),
                    -int(r.get("n_files") or 0),
                    r.get("series_uid") or "",
                    r.get("series_dir") or "",
                ),
                default=None,
            )

    has_plain_t2 = bool(sagittal or axial)
    anchor_sag = sagittal
    anchor_frame = (sagittal or axial or {}).get("frame_uid") or ""

    def _lumbar_z_match(row: dict) -> int:
        if not anchor_sag:
            return 0
        if anchor_sag.get("z_center") is None:
            ensure_series_geoms(anchor_sag)
        az = anchor_sag.get("z_center")
        if az is None:
            return 0
        if row.get("z_center") is None:
            ensure_series_geoms(row)
        rz = row.get("z_center")
        if rz is None:
            return 0
        return 1 if abs(rz - az) <= 50.0 else -1

    # 1) 矢状位 T2 压脂相 (sagittal_t2_fs)
    t2_fs_candidates = [
        r for r in acquired
        if r.get("plane") == "sagittal"
        and r.get("is_t2_fs")
        and int(r.get("n_files") or 0) >= 6
        and anatomy_adjustment(r.get("body_part", ""), r.get("series_description", ""), r.get("study_description", "")) > -15
    ]
    sagittal_t2_fs = max(
        t2_fs_candidates,
        key=lambda r: (
            bool(anchor_frame and r.get("frame_uid") == anchor_frame),
            _lumbar_z_match(r),
            lumbar_z_bonus.get(r["series_dir"], 0),
            anatomy_adjustment(r.get("body_part", ""), r.get("series_description", ""), r.get("study_description", "")),
            not ("water" in (r.get("series_description") or "").lower() or (r.get("series_description") or "").lower().endswith("_w")),
            _slice_count_bonus(int(r.get("n_files") or 0)),
            int(r.get("n_files") or 0),
        ),
        default=None,
    )

    # 2) 矢状位 T1 相 (sagittal_t1 及可选 sagittal_t1_fs)
    t1_candidates = [
        r for r in acquired
        if r.get("plane") == "sagittal"
        and r.get("is_t1")
        and int(r.get("n_files") or 0) >= 6
        and anatomy_adjustment(r.get("body_part", ""), r.get("series_description", ""), r.get("study_description", "")) > -15
    ]
    def _t1_key(r: dict):
        return (
            bool(anchor_frame and r.get("frame_uid") == anchor_frame),
            _lumbar_z_match(r),
            anatomy_adjustment(r.get("body_part", ""), r.get("series_description", ""), r.get("study_description", "")),
            _slice_count_bonus(int(r.get("n_files") or 0)),
            int(r.get("n_files") or 0),
        )
    plain_t1_non_fs = [
        r for r in t1_candidates
        if not r.get("is_fat_sat") and not PHILIPS_MASK_RE.search(r.get("series_description") or "")
    ]
    plain_t1_fs = [
        r for r in t1_candidates
        if r.get("is_fat_sat") or PHILIPS_MASK_RE.search(r.get("series_description") or "")
    ]
    if plain_t1_non_fs:
        sagittal_t1 = max(plain_t1_non_fs, key=_t1_key)
        sagittal_t1_fs = max(plain_t1_fs, key=_t1_key) if plain_t1_fs else None
    else:
        sagittal_t1 = max(plain_t1_fs, key=_t1_key) if plain_t1_fs else None
        sagittal_t1_fs = None

    # 3) 增强 MRI (ce_sagittal / ce_axial / ce_coronal)
    ce_pool = [
        r for r in acquired
        if r.get("is_contrast")
        and int(r.get("n_files") or 0) >= 4
        and anatomy_adjustment(r.get("body_part", ""), r.get("series_description", ""), r.get("study_description", "")) > -15
    ]
    ce_sag_candidates = [r for r in ce_pool if r.get("plane") == "sagittal"]
    ce_ax_candidates = [r for r in ce_pool if r.get("plane") == "axial"]
    ce_cor_candidates = [r for r in ce_pool if r.get("plane") == "coronal"]
    ce_ax_frames = {r.get("frame_uid") for r in ce_ax_candidates if r.get("frame_uid")}

    ce_sagittal = max(
        ce_sag_candidates,
        key=lambda r: (
            bool(ce_ax_frames and r.get("frame_uid") in ce_ax_frames),
            bool(anchor_frame and r.get("frame_uid") == anchor_frame),
            _lumbar_z_match(r),
            anatomy_adjustment(r.get("body_part", ""), r.get("series_description", ""), r.get("study_description", "")),
            _slice_count_bonus(int(r.get("n_files") or 0)),
            int(r.get("n_files") or 0),
            int(r.get("series_number") or 0),
        ),
        default=None,
    )

    ce_anchor = ce_sagittal or sagittal
    ce_axial = None
    if len(ce_ax_candidates) == 1:
        ce_axial = ce_ax_candidates[0]
    elif len(ce_ax_candidates) >= 2:
        if ce_anchor:
            same_ce_fr_count = sum(
                1 for r in ce_ax_candidates
                if ce_anchor.get("frame_uid") and r.get("frame_uid") == ce_anchor.get("frame_uid")
            )
            def _ce_ax_key(r: dict):
                same_fr = bool(ce_anchor.get("frame_uid") and r.get("frame_uid") == ce_anchor.get("frame_uid"))
                if same_fr and same_ce_fr_count >= 2:
                    hits, tot = series_intersection_stats(ce_anchor, r)
                elif same_fr:
                    hits, tot = int(r.get("n_files") or 0), int(r.get("n_files") or 0)
                else:
                    hits, tot = 0, int(r.get("n_files") or 0)
                has_hit = hits > 0
                well_cov = hits >= max(3, int(round(0.6 * max(tot, 1))))
                hit_ratio = round(hits / max(tot, 1), 2)
                return (
                    same_fr,
                    has_hit,
                    well_cov,
                    anatomy_adjustment(r.get("body_part", ""), r.get("series_description", ""), r.get("study_description", "")),
                    hit_ratio,
                    _slice_count_bonus(int(r.get("n_files") or 0)),
                    int(r.get("n_files") or 0),
                )
            ce_axial = max(ce_ax_candidates, key=_ce_ax_key)
        else:
            ce_axial = max(ce_ax_candidates, key=lambda r: (_slice_count_bonus(int(r.get("n_files") or 0)), int(r.get("n_files") or 0)))

    ce_coronal = None
    if ce_cor_candidates:
        cor_anchor = ce_sagittal or ce_axial or sagittal or axial
        if cor_anchor and cor_anchor.get("frame_uid") and compute_coronal:
            valid_ce_cors = [
                r for r in ce_cor_candidates
                if r.get("frame_uid") == cor_anchor.get("frame_uid")
                and series_intersection_stats(cor_anchor, r)[0] > 0
            ]
            if valid_ce_cors:
                ce_coronal = max(valid_ce_cors, key=lambda r: int(r.get("n_files") or 0))
        if ce_coronal is None:
            ce_coronal = max(
                ce_cor_candidates,
                key=lambda r: (
                    bool(cor_anchor and r.get("frame_uid") == cor_anchor.get("frame_uid")),
                    int(r.get("n_files") or 0),
                ),
            )

    # 纯增强检查（无普通 T2）回退使用增强序列或 T1 序列作为主视图，确保双窗与定位线立即可用
    if sagittal is None:
        sagittal = ce_sagittal or sagittal_t1 or sagittal_t2_fs
    if axial is None:
        axial = ce_axial
    if coronal is None and compute_coronal and not has_plain_t2:
        coronal = ce_coronal

    return {
        "study_uid": winning_study_uid,
        "sagittal": sagittal,
        "axial": axial,
        "coronal": coronal,
        "sagittal_t2_fs": sagittal_t2_fs,
        "sagittal_t1": sagittal_t1,
        "sagittal_t1_fs": sagittal_t1_fs,
        "ce_sagittal": ce_sagittal,
        "ce_axial": ce_axial,
        "ce_coronal": ce_coronal,
        "has_plain_t2": has_plain_t2,
        "has_contrast": bool(ce_sagittal or ce_axial or ce_coronal),
        "acquired": acquired,
    }


def _exam_folders(root: Path):
    skip = SKIP_DIR_NAMES | {"2026.8.5"}
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        if child.name.lower() in SKIP_DIR_NAMES:
            continue
        if child.name.lower() == "viewer":
            continue
        yield child


def build_catalog(root: str | Path, progress_callback=None) -> dict:
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(str(root_path))

    names_path = root_path / "dhv_patient_names.json"
    confirmed_names = json.loads(names_path.read_text(encoding="utf-8")) if names_path.is_file() else {}
    groups_path = root_path / "dhv_patient_groups.json"
    confirmed_groups = json.loads(groups_path.read_text(encoding="utf-8")) if groups_path.is_file() else {}
    exam_dirs = list(_exam_folders(root_path))
    patients = {}
    skipped = []
    total = max(len(exam_dirs), 1)

    def _scan_one_exam_dir(exam_dir: Path) -> tuple[Path, list[dict]]:
        rows = []
        for series_dir in iter_series_dirs(exam_dir):
            header = read_series_header(series_dir)
            if header:
                rows.append(header)
        return exam_dir, rows

    with ThreadPoolExecutor(max_workers=8) as executor:
        scanned = executor.map(_scan_one_exam_dir, exam_dirs)
        for index, (exam_dir, series_rows) in enumerate(scanned, start=1):
            if progress_callback:
                progress_callback(index, len(exam_dirs), exam_dir.name)
            if not series_rows:
                skipped.append({"exam_dir": str(exam_dir), "reason": "no_dicom"})
                continue

            studyinfo = parse_studyinfo_dat(exam_dir)
            # 若一个顶层患者目录内直接套了多个不同日期的检查子目录（如外院患者目录：PatientA/20250306..., 20250611...），
            # 按 StudyInstanceUID 拆成多次独立检查，防止把不同随访时间点误并成 1 次检查。
            rows_by_study: dict[str, list[dict]] = {}
            for row in series_rows:
                suid = row.get("study_uid") or "__single__"
                rows_by_study.setdefault(suid, []).append(row)
            distinct_dates = {
                (r.get("study_date") or "") for r in series_rows if r.get("study_date")
            }
            if len(rows_by_study) > 1 and len(distinct_dates) > 1:
                study_groups = list(rows_by_study.values())
            else:
                study_groups = [series_rows]

            for group_rows in study_groups:
                roles = select_exam_roles(group_rows, compute_coronal=False)
                sagittal = roles["sagittal"]
                axial = roles["axial"]
                winning_study_uid = roles["study_uid"]
                # Auxiliary objects (e.g. OT) may precede the actual MRI and have no
                # demographics. Keep identity fields from one complete imaging header.
                first = max(group_rows, key=lambda row: (
                    bool(winning_study_uid and row.get("study_uid") == winning_study_uid),
                    bool(row.get("patient_id") and row.get("patient_name")),
                    row.get("modality") == "MR",
                    sum(bool(row.get(key)) for key in (
                        "patient_id", "patient_name", "study_date", "study_uid", "patient_sex")),
                ))
                patient_id = studyinfo.get("patient_id") or first.get("patient_id") or exam_dir.name
                name_cn = studyinfo.get("patient_name_cn") or ""
                dicom_name = first.get("patient_name") or ""
                patient_name = name_cn or dicom_name or patient_id
                sex = studyinfo.get("sex") or first.get("patient_sex") or ""
                study_date = first.get("study_date") or ""
                study_uid = winning_study_uid or first.get("study_uid") or f"{patient_id}-{study_date}-{exam_dir.name}"
                confirmed_name = confirmed_names.get(study_uid) or next(
                    (confirmed_names[r["study_uid"]] for r in group_rows if r.get("study_uid") in confirmed_names),
                    None,
                )
                if confirmed_name:
                    patient_name = str(confirmed_name)
                group_key = patient_group_key(name_cn, dicom_name, patient_id)
                confirmed_group = confirmed_groups.get(study_uid) or next(
                    (confirmed_groups[r["study_uid"]] for r in group_rows if r.get("study_uid") in confirmed_groups),
                    None,
                )
                if confirmed_group:
                    group_key = ("confirmed", confirmed_group["group"])
                    patient_name = confirmed_group.get("display_name") or patient_name

                # 多检查拆出时尽量把 exam_dir 指向该次检查对应的物理子目录，保持与单检查结构一致
                group_physical_dirs = {split_series_ref(r["series_dir"])[0] for r in group_rows}
                actual_exam_dir = (
                    next(iter(group_physical_dirs))
                    if len(study_groups) > 1 and len(group_physical_dirs) == 1
                    else exam_dir
                )
                exam_folder_label = (
                    f"{exam_dir.name}/{actual_exam_dir.name}"
                    if actual_exam_dir != exam_dir
                    else exam_dir.name
                )
                exam = {
                    "exam_dir": str(actual_exam_dir),
                    "exam_folder": exam_folder_label,
                    "patient_id": patient_id,
                    "study_date": study_date,
                    "study_date_display": format_study_date(study_date),
                    "study_uid": study_uid,
                    "sagittal": _thin_series(sagittal) if sagittal else None,
                    "axial": _thin_series(axial) if axial else None,
                    "sagittal_t2_fs": _thin_series(roles.get("sagittal_t2_fs")),
                    "sagittal_t1": _thin_series(roles.get("sagittal_t1")),
                    "sagittal_t1_fs": _thin_series(roles.get("sagittal_t1_fs")),
                    "ce_sagittal": _thin_series(roles.get("ce_sagittal")),
                    "ce_axial": _thin_series(roles.get("ce_axial")),
                    "ce_coronal": _thin_series(roles.get("ce_coronal")),
                    "has_plain_t2": bool(roles.get("has_plain_t2")),
                    "has_contrast": bool(roles.get("has_contrast")),
                    "series_count": len(group_rows),
                }

                bucket = patients.setdefault(
                    group_key,
                    {
                        "patient_id": patient_id,
                        "patient_ids": [],
                        "patient_name": patient_name,
                        "sex": sex,
                        "exams": [],
                    },
                )
                if patient_id and patient_id not in bucket["patient_ids"]:
                    bucket["patient_ids"].append(patient_id)
                if confirmed_group:
                    bucket["patient_name"] = patient_name
                elif confirmed_name:
                    bucket["patient_name"] = str(confirmed_name)
                elif name_cn and re.search(r"[\u4e00-\u9fff]", name_cn):
                    bucket["patient_name"] = name_cn
                elif patient_name and not re.search(r"[\u4e00-\u9fff]", bucket.get("patient_name") or ""):
                    bucket["patient_name"] = patient_name
                if sex and not bucket["sex"]:
                    bucket["sex"] = sex

                duplicate = False
                for existing in bucket["exams"]:
                    if existing.get("study_uid") == study_uid or (
                        existing.get("study_date") == study_date and existing.get("exam_folder") == exam_folder_label
                    ):
                        duplicate = True
                        break
                if not duplicate:
                    bucket["exams"].append(exam)

    patient_list = list(patients.values())
    for patient in patient_list:
        patient["exams"].sort(key=lambda exam: (not bool(exam.get("study_date")), exam.get("study_date") or "", exam.get("exam_dir") or ""))
        raw_exams = patient["exams"]
        merged_exams = []
        supp_count = 0
        idx = 0
        while idx < len(raw_exams):
            cur = raw_exams[idx]
            if (
                idx + 1 < len(raw_exams)
                and cur.get("has_plain_t2")
                and not cur.get("has_contrast")
            ):
                nxt = raw_exams[idx + 1]
                if nxt.get("has_contrast") and not nxt.get("has_plain_t2"):
                    d1 = _parse_study_date(cur.get("study_date") or "")
                    d2 = _parse_study_date(nxt.get("study_date") or "")
                    if d1 is not None and d2 is not None and 0 <= (d2 - d1).days <= SUPPLEMENT_CE_MAX_DAYS:
                        delta_days = (d2 - d1).days
                        ce_date_fmt = format_study_date(nxt.get("study_date") or "")
                        ce_short = ce_date_fmt[5:] if len(ce_date_fmt) == 10 else ce_date_fmt
                        cur["study_date_display"] = f"{cur['study_date_display']} (+{ce_short}补充增强)"
                        cur["supplement_exam_dir"] = nxt["exam_dir"]
                        cur["supplement_exam_folder"] = nxt["exam_folder"]
                        cur["supplement_study_date"] = nxt["study_date"]
                        cur["supplement_study_uid"] = nxt["study_uid"]
                        cur["supplement_days"] = delta_days
                        cur["has_contrast"] = True
                        for ce_key, fallback_key in (
                            ("ce_sagittal", "sagittal"),
                            ("ce_axial", "axial"),
                            ("ce_coronal", "coronal"),
                        ):
                            chosen = nxt.get(ce_key) or nxt.get(fallback_key)
                            if chosen and not cur.get(ce_key):
                                item_copy = dict(chosen)
                                item_copy["is_supplement"] = True
                                item_copy["supplement_study_date"] = nxt["study_date"]
                                cur[ce_key] = item_copy
                        if not cur.get("sagittal_t1") and nxt.get("sagittal_t1"):
                            t1_copy = dict(nxt["sagittal_t1"])
                            t1_copy["is_supplement"] = True
                            t1_copy["supplement_study_date"] = nxt["study_date"]
                            cur["sagittal_t1"] = t1_copy
                        elif nxt.get("sagittal_t1") and not cur.get("sagittal_t1_fs"):
                            t1_copy = dict(nxt["sagittal_t1"])
                            t1_copy["is_supplement"] = True
                            t1_copy["supplement_study_date"] = nxt["study_date"]
                            cur["sagittal_t1_fs"] = t1_copy
                        cur["series_count"] = int(cur.get("series_count") or 0) + int(nxt.get("series_count") or 0)
                        merged_exams.append(cur)
                        supp_count += 1
                        idx += 2
                        continue
            if cur.get("has_contrast") and not cur.get("has_plain_t2"):
                cur["study_date_display"] = f"{cur['study_date_display']} (单独增强)"
            merged_exams.append(cur)
            idx += 1

        patient["exams"] = merged_exams
        patient["exam_count"] = len(merged_exams)
        patient["raw_exam_count"] = len(raw_exams)
        patient["supplement_ce_count"] = supp_count
        ids = patient.get("patient_ids") or ([patient.get("patient_id")] if patient.get("patient_id") else [])
        patient["patient_id"] = ids[0] if ids else patient.get("patient_id") or ""
        id_hint = ids[0] if len(ids) == 1 else f"{len(ids)}个ID"
        if supp_count > 0:
            if len(merged_exams) == 1:
                count_label = "1次复查/含补充增强"
            else:
                count_label = f"{len(merged_exams)}次/含补充增强"
        else:
            count_label = f"{patient['exam_count']}次"
        patient["display_name"] = f"{patient['patient_name']}  ({count_label}, {id_hint})"
    patient_list.sort(key=lambda patient: (patient.get("patient_name") or "", patient.get("patient_id") or ""))

    return {
        "root": str(root_path.resolve()),
        "catalog_version": CATALOG_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "exam_folder_count": len(exam_dirs),
        "patient_count": len(patient_list),
        "skipped": skipped,
        "patients": patient_list,
    }


def _thin_series(row: dict | None) -> dict | None:
    if not row:
        return None
    out = {
        "series_dir": row["series_dir"],
        "n_files": row["n_files"],
        "series_description": row["series_description"],
        "series_uid": row["series_uid"],
        "plane": row["plane"],
        "is_fat_sat": row["is_fat_sat"],
        "is_contrast": bool(row.get("is_contrast")),
        "is_t2_fs": bool(row.get("is_t2_fs")),
        "is_t1": bool(row.get("is_t1")),
        "sagittal_t2_score": row["sagittal_t2_score"],
        "axial_t2_score": row["axial_t2_score"],
    }
    if row.get("is_supplement"):
        out["is_supplement"] = True
        out["supplement_study_date"] = row.get("supplement_study_date", "")
    return out


def save_catalog(catalog: dict, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def load_catalog(path: str | Path) -> dict | None:
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def catalog_is_current(catalog: dict | None, root: str | Path) -> bool:
    if not catalog:
        return False
    root_path = Path(root).resolve()
    if Path(catalog.get("root", "")).resolve() != root_path:
        return False
    if int(catalog.get("catalog_version") or 0) != CATALOG_VERSION:
        return False
    exam_dirs = list(_exam_folders(root_path))
    return int(catalog.get("exam_folder_count") or -1) == len(exam_dirs)


def get_or_build_catalog(root: str | Path, progress_callback=None, force=False, cache_dir=None) -> dict:
    root_path = Path(root)
    cache_file = cache_path_for_root(root_path, cache_dir)
    if not force:
        cached = load_catalog(cache_file)
        if catalog_is_current(cached, root_path):
            return cached
    catalog = build_catalog(root_path, progress_callback=progress_callback)
    catalog["cache_path"] = save_catalog(catalog, cache_file)
    return catalog


def _orientation_key_from_ds(ds):
    iop = getattr(ds, "ImageOrientationPatient", None)
    if iop is None or len(iop) < 6:
        return None
    return tuple(round(float(x), 3) for x in iop)


def series_orientation_count(files: list[str]) -> int:
    try:
        import pydicom
    except ImportError:
        return 1
    keys = set()
    for path in files:
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
        except Exception:
            continue
        key = _orientation_key_from_ds(ds)
        if key is not None:
            keys.add(key)
    return max(len(keys), 1)


def sort_dicom_files(files: list[str]) -> list[str]:
    try:
        import pydicom
    except ImportError:
        return list(files)
    items = []
    for path in files:
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
            inst = getattr(ds, "InstanceNumber", None)
            loc = getattr(ds, "SliceLocation", None)
            ipp = getattr(ds, "ImagePositionPatient", None)
            inst_n = int(inst) if inst not in (None, "") else 0
            if loc not in (None, ""):
                loc_n = float(loc)
            elif ipp is not None and len(ipp) >= 3:
                loc_n = float(ipp[2])
            else:
                loc_n = 0.0
        except Exception:
            inst_n, loc_n = 0, 0.0
        items.append((inst_n, loc_n, path))
    items.sort()
    return [path for _inst, _loc, path in items]


def load_series_as_sequence(files: list[str], node_name: str):
    """Load slices with differing orientations as a sequence so none are dropped."""
    import slicer

    files = sort_dicom_files(files)
    if not files:
        raise FileNotFoundError("No DICOM files to load as sequence")

    sequence_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSequenceNode", f"{node_name}_seq")
    sequence_node.SetIndexName("slice")
    sequence_node.SetIndexUnit("")
    try:
        sequence_node.SetIndexType(sequence_node.NumericIndex)
    except Exception:
        pass

    loaded_count = 0
    for index, path in enumerate(files):
        frame = slicer.util.loadVolume(
            path,
            {"singleFile": True, "show": False, "name": f"{node_name}_{index}"},
        )
        if frame is None:
            continue
        sequence_node.SetDataNodeAtValue(frame, str(index))
        slicer.mrmlScene.RemoveNode(frame)
        loaded_count += 1

    if loaded_count == 0:
        slicer.mrmlScene.RemoveNode(sequence_node)
        raise RuntimeError(f"Could not load sequence frames for {node_name}")

    browser_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSequenceBrowserNode", f"{node_name}_browser")
    browser_node.SetAndObserveMasterSequenceNodeID(sequence_node.GetID())
    try:
        browser_node.SetPlaybackActive(False)
    except Exception:
        pass
    try:
        slicer.modules.sequences.logic().UpdateProxyNodesFromSequences(browser_node)
    except Exception:
        pass
    try:
        browser_node.SetSelectedItemNumber(loaded_count // 2)
    except Exception:
        pass

    proxy = browser_node.GetProxyNode(sequence_node)
    if proxy is None:
        raise RuntimeError(f"Sequence proxy was not created for {node_name}")
    proxy.SetName(node_name)
    proxy.SetAttribute("Herniation.SequenceBrowserID", browser_node.GetID())
    proxy.SetAttribute("Herniation.SequenceNodeID", sequence_node.GetID())
    proxy.SetAttribute("Herniation.FrameCount", str(loaded_count))
    try:
        slicer.modules.sequences.setToolBarVisible(True)
        slicer.modules.sequences.toolBar().setActiveBrowserNode(browser_node)
    except Exception:
        pass
    return proxy


def load_series_into_slicer(series_dir: str, node_name: str | None = None):
    """Load one DICOM series. Irregular OAx stacks become a sequence."""
    import slicer

    files = list_dcm_files(series_dir)
    if not files:
        raise FileNotFoundError(f"No DICOM files in {series_dir}")
    display_name = node_name or Path(series_dir).name
    n_orient = series_orientation_count(files)
    if n_orient > 1:
        return load_series_as_sequence(files, display_name)

    plugins = getattr(slicer.modules, "dicomPlugins", {}) or {}
    plugin_class = plugins.get("DICOMScalarVolumePlugin")
    node = None
    if plugin_class is not None:
        plugin = plugin_class()
        loadables = plugin.examineForImport([files])
        if loadables:
            loadables = sorted(loadables, key=lambda item: getattr(item, "confidence", 0), reverse=True)
            loadable = loadables[0]
            loadable.selected = True
            node = plugin.load(loadable)
            if node is not None and node_name:
                node.SetName(node_name)

    if node is None:
        node = slicer.util.loadVolume(files[0], {"name": display_name} if display_name else {})

    if node is None:
        raise RuntimeError(f"Could not load series from {series_dir}")

    image = node.GetImageData()
    dims = image.GetDimensions() if image is not None else (0, 0, 0)
    if len(files) >= 6 and int(dims[2]) <= 2:
        unload_volume_node(node)
        return load_series_as_sequence(files, display_name)

    # 2026-08-30：把原始序列目录与首个文件记在节点属性上。
    # 上面优先走 DICOMScalarVolumePlugin.load()，**该路径不会建带文件名的存储节点**，
    # 于是 statistics_export._storage_file_path() 取不到路径，姓名/ID/t/g 全读不到，
    # 只能回退成 t=层间距、g=0（用户实测 g 恒为 0 即此故）。
    _tag_source_files(node, series_dir, files)
    return node


def _tag_source_files(node, series_dir, files):
    """在体积节点上留下原始 DICOM 路径，供后续读取 DICOM 头。"""
    if node is None:
        return
    try:
        node.SetAttribute("Herniation.SeriesDir", str(series_dir))
        if files:
            node.SetAttribute("Herniation.FirstFile", str(files[0]))
    except Exception:
        pass


def unload_volume_node(node):
    import slicer

    if node is None:
        return
    try:
        browser_id = node.GetAttribute("Herniation.SequenceBrowserID") if hasattr(node, "GetAttribute") else None
        sequence_id = node.GetAttribute("Herniation.SequenceNodeID") if hasattr(node, "GetAttribute") else None
        storage = node.GetStorageNode()
        display = node.GetDisplayNode()
        slicer.mrmlScene.RemoveNode(node)
        if storage:
            slicer.mrmlScene.RemoveNode(storage)
        if display:
            slicer.mrmlScene.RemoveNode(display)
        if browser_id:
            browser = slicer.mrmlScene.GetNodeByID(browser_id)
            if browser:
                slicer.mrmlScene.RemoveNode(browser)
        if sequence_id:
            sequence = slicer.mrmlScene.GetNodeByID(sequence_id)
            if sequence:
                slicer.mrmlScene.RemoveNode(sequence)
    except Exception:
        pass


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Build a patient/exam DICOM catalog")
    parser.add_argument("root")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    def _progress(current, total, name):
        print(f"[{current}/{total}] {name}", flush=True)

    catalog = get_or_build_catalog(args.root, progress_callback=_progress, force=args.force)
    print(
        f"patients={catalog['patient_count']} exams={sum(p['exam_count'] for p in catalog['patients'])} "
        f"skipped={len(catalog.get('skipped') or [])}"
    )
    for patient in catalog["patients"][:5]:
        print(f"- {patient['display_name']}  {patient['exam_count']} exams")
        for exam in patient["exams"][:3]:
            sag = (exam.get("sagittal") or {}).get("series_description") or "-"
            ax = (exam.get("axial") or {}).get("series_description") or "-"
            print(f"    {exam['study_date_display']}  sag={sag}  ax={ax}")
    sys.exit(0)
