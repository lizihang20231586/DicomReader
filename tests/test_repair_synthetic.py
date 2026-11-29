# -*- coding: utf-8 -*-
"""验证 2：损坏 DCM（8-bit像素+16-bit头）修复机制——用健康文件合成损坏样本。

当前批次（2026.8.5 前 60 检查）实测 0 个真实损坏文件，故以合成样本验证机制；
分类/修复逻辑与 .codex_work/repair_truncated_dcm.py、SpineScan maybe_repair 同源。
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pydicom

from spine_reader.repair import classify_pixel_mismatch, repair_dataset


def find_uncompressed_series() -> Path:
    """找一个未压缩 16-bit 序列（GE Sag T2 512×512 int16）。"""
    from spine_reader import catalog
    data = catalog.get_catalog(r"D:\2026.8.2COA投稿时序模型\图像\2026.8.5")
    for patient in data["patients"]:
        for exam in patient["exams"]:
            sag = exam.get("sagittal")
            if not sag:
                continue
            d = Path(sag["series_dir"])
            files = catalog.list_dcm_files(d)
            if not files:
                continue
            ds = pydicom.dcmread(files[0], force=True)
            rows, cols = int(ds.Rows), int(ds.Columns)
            if (len(ds.PixelData) == rows * cols * 2
                    and "JPEG" not in str(getattr(ds.file_meta, "TransferSyntaxUID", ""))):
                return d
    raise RuntimeError("没找到未压缩 16-bit 序列")


def main():
    series_dir = find_uncompressed_series()
    files = sorted(series_dir.glob("*.dcm"))
    src = pydicom.dcmread(files[0], force=True)
    rows, cols = int(src.Rows), int(src.Columns)
    assert classify_pixel_mismatch(src) == "ok16"
    print(f"源文件（健康 16-bit）: {series_dir.name}/{files[0].name} {rows}x{cols}")

    # 合成损坏：像素砍半，保留 16-bit 头 —— 复刻 PACS 导出工具的 bug 形态
    broken = pydicom.dcmread(files[0], force=True)
    broken.PixelData = broken.PixelData[: rows * cols]
    with tempfile.TemporaryDirectory() as tmp:
        broken_dir = Path(tmp) / "synthetic_broken"
        broken_dir.mkdir()
        broken_path = broken_dir / "1.dcm"
        broken.save_as(broken_path, write_like_original=False)

        ds = pydicom.dcmread(broken_path, force=True)
        assert classify_pixel_mismatch(ds) == "broken8", "合成样本未被识别为 broken8"
        assert repair_dataset(ds) is True
        arr = ds.pixel_array
        assert arr.shape == (rows, cols) and arr.dtype == np.uint8
        assert arr.min() >= 0 and arr.max() <= 255
        print(f"合成损坏样本: 分类=broken8 -> 修复后 pixel_array {arr.shape} {arr.dtype} "
              f"min={arr.min()} max={arr.max()} ✓")

        # 未修复对照组：标准解码路径直接读合成文件会怎样（记录行为，不作断言）
        ds_raw = pydicom.dcmread(broken_path, force=True)
        try:
            _ = ds_raw.pixel_array
            print("（注：本例 pydicom 未修复直读未抛错——字节当 16-bit 解释会得到错误图像）")
        except Exception as exc:
            print(f"（未修复直读行为: {type(exc).__name__}，符合预期——标准查看器会失败）")

    # repair_dataset 对健康文件的幂等性
    assert repair_dataset(src) is False
    print("健康文件 repair_dataset 返回 False（幂等）✓")
    print("损坏 DCM 修复测试 通过")


if __name__ == "__main__":
    main()
