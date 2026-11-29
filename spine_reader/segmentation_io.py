"""Exact mapping between Slicer segment labelmaps and DICOM acquired pixels."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
from math import prod
from pathlib import Path
import re

import numpy as np

from .geometry import POSITION_TOLERANCE_MM


# Rounding here is for the decimal encoding of DICOM IPP/IOP, not resampling.
GRID_TOLERANCE_VOX = 0.01
DRAFT_GRID = "SOP-index-draft"
_VECTOR = re.compile(r"\([^()]+\)")
_TYPE_DTYPES = {
    "unsigned char": "u1", "uchar": "u1", "uint8": "u1", "uint8_t": "u1",
    "signed char": "i1", "char": "i1", "int8": "i1", "int8_t": "i1",
    "unsigned short": "u2", "ushort": "u2", "uint16": "u2", "uint16_t": "u2",
    "short": "i2", "short int": "i2", "int16": "i2", "int16_t": "i2",
    "unsigned int": "u4", "uint32": "u4", "uint32_t": "u4",
    "int": "i4", "int32": "i4", "int32_t": "i4",
}


@dataclass(frozen=True)
class Segmentation:
    mask: np.ndarray                # (K, J, I), exactly one named segment
    origin: np.ndarray | None       # LPS mm
    directions: np.ndarray | None   # columns are (I, J, K) steps in LPS mm
    fields: dict[str, str]


@dataclass(frozen=True)
class MappedSegmentation:
    mask: np.ndarray
    nrrd_k_by_dicom_k: tuple[int, ...]
    max_error_vox: float


def _header(stream) -> dict[str, str]:
    if not re.fullmatch(rb"NRRD000[1-5][\r\n]+", stream.readline(16)):
        raise ValueError("不是支持的 NRRD 文件")
    fields = {}
    remaining = 1024 * 1024
    while remaining > 0:
        line = stream.readline(remaining)
        remaining -= len(line)
        if line in (b"\n", b"\r\n"):
            return fields
        if not line:
            break
        if line.startswith(b"#"):
            continue
        key, separator, value = line.decode("utf-8").strip().partition(":")
        if not separator or key in fields:
            raise ValueError("NRRD 头字段无效或重复")
        fields[key] = value.removeprefix("=").strip()
    raise ValueError("NRRD 头未结束或过大")


def _segment(fields, name):
    prefixes = [
        key.removesuffix("_LabelValue")
        for key in fields if re.fullmatch(r"Segment\d+_LabelValue", key)
    ]
    matches = [
        key for key in prefixes
        if name is None or fields.get(key + "_Name") == name
    ]
    if len(matches) != 1 or int(fields[matches[0] + "_LabelValue"]) <= 0:
        raise ValueError("NRRD 中无法唯一定位所记录的勾画")
    key = matches[0]
    return int(fields.get(key + "_Layer", 0)), int(fields[key + "_LabelValue"])


def _vector(text: str) -> np.ndarray:
    if not _VECTOR.fullmatch(text):
        raise ValueError("NRRD 坐标不是三维向量")
    result = np.array([float(x) for x in text[1:-1].split(",")])
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError("NRRD 坐标不是有限三维向量")
    return result


def _patient_geometry(fields, direction_tokens, layer_axis):
    axes = [item for i, item in enumerate(direction_tokens) if i != layer_axis]
    if len(axes) != 3:
        raise ValueError("NRRD 缺少三维患者坐标")
    directions = np.column_stack([_vector(item) for item in axes])
    origin = _vector(fields.get("space origin", ""))
    space = fields.get("space", "").lower()
    if space in ("right-anterior-superior", "ras"):
        flip = np.diag([-1, -1, 1])
        directions = flip @ directions
        origin = flip @ origin
    elif space not in ("left-posterior-superior", "lps"):
        raise ValueError("NRRD 缺少可验证的 LPS 或 RAS 坐标系")
    if np.linalg.matrix_rank(directions) != 3 or np.linalg.cond(directions) > 1e6:
        raise ValueError("NRRD 空间方向矩阵不可逆")
    units = fields.get("space units")
    if units and units.lower() != '"mm" "mm" "mm"':
        raise ValueError("NRRD 空间单位不是毫米")
    return origin, directions


def read_segmentation(path, segment_name=None, *, allow_draft=False) -> Segmentation:
    """Read an embedded raw/gzip Slicer .seg.nrrd with one selected label."""
    with Path(path).open("rb") as stream:
        fields = _header(stream)
        sizes = tuple(int(item) for item in fields.get("sizes", "").split())
        if (len(sizes) not in (3, 4) or len(sizes) != int(fields.get("dimension", 0))
                or any(size <= 0 for size in sizes) or "data file" in fields
                or fields.get("line skip", "0") != "0" or fields.get("byte skip", "0") != "0"):
            raise ValueError("不支持的 NRRD 维数、大小或数据存储方式")
        dtype_string = _TYPE_DTYPES.get(fields.get("type", ""))
        if dtype_string is None:
            raise ValueError("仅支持整数 NRRD 标签图")
        dtype = np.dtype(dtype_string)
        if dtype.itemsize > 1:
            endian = fields.get("endian")
            if endian not in ("little", "big"):
                raise ValueError("NRRD 未指定字节顺序")
            dtype = dtype.newbyteorder("<" if endian == "little" else ">")
        layer, label = _segment(fields, segment_name)
        tokens = re.findall(r"\([^()]+\)|none", fields.get("space directions", ""))
        layer_axes = [i for i, token in enumerate(tokens) if token == "none"]
        layer_axis = None
        if len(sizes) == 4:
            if len(tokens) != 4 or len(layer_axes) != 1:
                raise ValueError("4D NRRD 未指定唯一的标签图图层轴")
            layer_axis = layer_axes[0]
        if (layer_axis is None and layer != 0) or (layer_axis is not None and
                                                  not 0 <= layer < sizes[layer_axis]):
            raise ValueError("NRRD 勾画的图层编号无效")
        if allow_draft and fields.get("DicomReader_Grid") == DRAFT_GRID:
            if len(sizes) != 3 or "space" in fields or "space origin" in fields or tokens:
                raise ValueError("待核对勾画的索引网格无效")
            origin = directions = None
        else:
            origin, directions = _patient_geometry(fields, tokens, layer_axis)
        size_bytes = prod(sizes) * dtype.itemsize
        if size_bytes > 2 ** 30:
            raise ValueError("NRRD 标签图超过 1 GiB")
        if fields.get("encoding", "").lower() in ("gzip", "gz"):
            try:
                with gzip.GzipFile(fileobj=stream) as compressed:
                    payload = compressed.read(size_bytes + 1)
            except EOFError as exc:
                raise ValueError("NRRD 压缩像素数据不完整") from exc
        elif fields.get("encoding", "").lower() == "raw":
            payload = stream.read(size_bytes + 1)
        else:
            raise ValueError("仅支持 raw 或 gzip NRRD 标签图")
    if len(payload) != size_bytes:
        raise ValueError("NRRD 像素数据长度与头信息不一致")
    data = np.frombuffer(payload, dtype=dtype).reshape(sizes[::-1])
    if layer_axis is not None:
        data = np.take(data, layer, axis=len(sizes) - 1 - layer_axis)
    return Segmentation(data == label, origin, directions, fields)


def map_segmentation(seg: Segmentation, frames, *,
                     index_tolerance=GRID_TOLERANCE_VOX) -> MappedSegmentation:
    """Map every NRRD layer and active pixel to one unique native image sample."""
    if seg.origin is None or seg.directions is None:
        raise ValueError("标签图缺少患者坐标")
    if not frames or any(not frame.valid for frame in frames):
        raise ValueError("原始切片缺少可核对的物理坐标")
    frame_uids = {frame.frame_uid for frame in frames}
    if len(frame_uids) != 1 or not next(iter(frame_uids)):
        raise ValueError("原始切片坐标系 UID 缺失或不一致")
    rows, cols = frames[0].rows, frames[0].cols
    if any((frame.rows, frame.cols) != (rows, cols) for frame in frames):
        raise ValueError("原始切片矩阵尺寸不一致")
    inverse = np.linalg.inv(seg.directions)
    output = np.zeros((len(frames), rows, cols), dtype=bool)
    indices = []
    mapped_layers = set()
    max_error = 0.0
    for k, frame in enumerate(frames):
        origin = inverse @ (np.array(frame.origin) - seg.origin)
        step_i = inverse @ (np.array(frame.direction_i) * frame.pixel_i_mm)
        step_j = inverse @ (np.array(frame.direction_j) * frame.pixel_j_mm)
        integer_origin = np.rint(origin).astype(int)
        integer_steps = np.rint(np.column_stack([step_i, step_j])).astype(int)
        if (np.any(integer_steps[2]) or
                not np.array_equal(np.abs(integer_steps[:2]).sum(axis=0), [1, 1]) or
                not np.array_equal(np.abs(integer_steps[:2]).sum(axis=1), [1, 1])):
            raise ValueError(f"第 {k + 1} 层标签图与 DICOM 面内像素网格不一致")
        for i, j in ((0, 0), (cols - 1, 0), (0, rows - 1), (cols - 1, rows - 1)):
            location = origin + i * step_i + j * step_j
            rounded = integer_origin + integer_steps @ [i, j]
            delta = location - rounded
            residual = float(np.max(np.abs(delta)))
            max_error = max(residual, max_error)
            if (residual > index_tolerance or
                    np.linalg.norm(seg.directions @ delta) > POSITION_TOLERANCE_MM + 1e-9):
                raise ValueError(f"第 {k + 1} 层标签图的角点坐标与 DICOM 网格不一致")
        nrrd_k = int(integer_origin[2])
        indices.append(nrrd_k)
        if not 0 <= nrrd_k < seg.mask.shape[0]:
            continue
        if nrrd_k in mapped_layers:
            raise ValueError("多个 DICOM 切片对应同一个标签图平面")
        mapped_layers.add(nrrd_k)
        nrrd_j, nrrd_i = np.nonzero(seg.mask[nrrd_k])
        target_i, target_j = integer_steps[:2].T @ [
            nrrd_i - integer_origin[0], nrrd_j - integer_origin[1],
        ]
        if np.any((target_j < 0) | (target_j >= rows) | (target_i < 0) | (target_i >= cols)):
            raise ValueError("标签图存在落在原始切片视野外的像素")
        output[k, target_j, target_i] = True
    if len(mapped_layers) != seg.mask.shape[0]:
        raise ValueError("标签图存在无法定位到原始 DICOM 的平面")
    return MappedSegmentation(output, tuple(indices), max_error)


def write_segmentation(path, mask, grid, *, study_uid, series_uid, revision_id,
                       segment_name="Disc herniation", kind="positive"):
    """Write a Slicer binary segment. A draft has index axes and no patient affine."""
    nz, ny, nx = mask.shape
    occupied = np.flatnonzero(np.any(mask, axis=(1, 2)))
    if occupied.size:
        js = np.flatnonzero(np.any(mask, axis=(0, 2)))
        ix = np.flatnonzero(np.any(mask, axis=(0, 1)))
        extent = f"{ix[0]} {ix[-1]} {js[0]} {js[-1]} {occupied[0]} {occupied[-1]}"
    else:
        extent = "0 -1 0 -1 0 -1"
    fields = [
        "NRRD0004", "type: unsigned char", "dimension: 3",
        f"sizes: {nx} {ny} {nz}", "kinds: domain domain domain", "encoding: gzip",
    ]
    if grid is not None:
        def vec(values):
            return "(" + ",".join(format(float(value), ".17g") for value in values) + ")"

        affine = grid.affine
        fields.extend([
            "space: left-posterior-superior",
            "space directions: " + " ".join(vec(affine[:3, i]) for i in range(3)),
            "space origin: " + vec(affine[:3, 3]),
            'space units: "mm" "mm" "mm"',
        ])
    else:
        fields.append(f"DicomReader_Grid:={DRAFT_GRID}")
    fields.extend([
        "Segmentation_ContainedRepresentationNames:=Binary labelmap|",
        "Segmentation_MasterRepresentation:=Binary labelmap",
        "Segmentation_SourceRepresentation:=Binary labelmap",
        "Segmentation_ReferenceImageExtentOffset:=0 0 0",
        "Segment0_ID:=DiscHerniation", f"Segment0_Name:={segment_name}",
        "Segment0_Color:=0.96 0.33 0.23", "Segment0_ColorAutoGenerated:=0",
        "Segment0_NameAutoGenerated:=0", f"Segment0_Extent:={extent}",
        "Segment0_Layer:=0", "Segment0_LabelValue:=1",
        f"DicomReader_StudyInstanceUID:={study_uid}",
        f"DicomReader_SeriesInstanceUID:={series_uid}",
        f"DicomReader_RevisionID:={revision_id}", f"DicomReader_MeasurementKind:={kind}",
    ])
    with Path(path).open("wb") as stream:
        stream.write(("\n".join(fields) + "\n\n").encode("utf-8"))
        with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=3, mtime=0) as compressed:
            compressed.write(np.ascontiguousarray(mask, dtype=np.uint8).tobytes())
