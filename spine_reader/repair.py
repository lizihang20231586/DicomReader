# -*- coding: utf-8 -*-
"""损坏 DCM（8-bit 像素 + 16-bit 头）检测与修复。

背景：PACS 导出工具把像素写成 8-bit 却保留 16-bit 头，标准解码按头校验失败。
小赛看看 / NEUPACS 仍能显示这类文件（见 reverse_eng\\REA_findings.md）。

修复策略（合并 .codex_work\\repair_truncated_dcm.py 与 SpineScan maybe_repair）：
只改内存中的 dataset（BitsAllocated/BitsStored/HighBit/PixelRepresentation），
**绝不写回源文件**（图像\\ 目录只读，隐私红线）。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RepairReport:
    n_total: int = 0
    n_broken: int = 0
    n_ok16: int = 0
    n_unknown: int = 0
    broken_files: list = field(default_factory=list)

    @property
    def has_broken(self) -> bool:
        return self.n_broken > 0

    def note(self, path, state: str):
        self.n_total += 1
        if state == "broken8":
            self.n_broken += 1
            self.broken_files.append(path)
        elif state == "ok16":
            self.n_ok16 += 1
        else:
            self.n_unknown += 1


def classify_pixel_mismatch(ds) -> str:
    """按 PixelData 字节数与 Rows*Columns 判定文件状态。

    返回:
      "ok16"    正常 16-bit（字节数 = 行*列*2）
      "broken8" 8-bit 像素 + 16-bit 头（字节数 = 行*列）
      "unknown" 其他（多帧/压缩/截断等，交给上层报错）
    """
    try:
        rows, cols = int(ds.Rows), int(ds.Columns)
        n_bytes = len(ds.PixelData)
    except Exception:
        return "unknown"
    if n_bytes == rows * cols * 2:
        return "ok16"
    if n_bytes == rows * cols:
        return "broken8"
    return "unknown"


def repair_dataset(ds) -> bool:
    """对内存中的 dataset 做 8-bit 头修正；返回是否发生了修复。"""
    if classify_pixel_mismatch(ds) != "broken8":
        return False
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    return True
