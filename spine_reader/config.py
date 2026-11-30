# -*- coding: utf-8 -*-
"""路径与配置：默认值 + config.json 覆盖。

config.json 放在本项目根目录（DicomReader_20261114\），键：
  data_root   数据根目录（默认 图像\\2026.8.5）
  export_root 导出根目录（默认 图像\\模型输入）
  measurement_root DicomReader 测量结果目录（默认 图像\\DicomReader测量结果）
  measurement_history_roots 以前的 DicomReader 保存目录（只读）
  legacy_measurement_root 历史勾画只读目录（默认 图像\\测量结果）
  dhv_logic   DHV 插件 Logic 目录（含 dicom_catalog.py，选序评分单一来源）
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

READER_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = READER_DIR.parent

_SIBLING_DHV_LOGIC = (
    PROJECT_ROOT / "Slicer-DiscHerniationVolume_20260905"
    / "DiscHerniationVolume" / "Logic"
)
DEFAULT_DHV_LOGIC = (
    _SIBLING_DHV_LOGIC
    if (_SIBLING_DHV_LOGIC / "dicom_catalog.py").is_file()
    else READER_DIR / "dhv_logic"
)
if (PROJECT_ROOT / "图像").is_dir():
    DEFAULT_DATA_ROOT = PROJECT_ROOT / "图像" / "2026.8.5"
    DEFAULT_EXPORT_ROOT = PROJECT_ROOT / "图像" / "模型输入"
    DEFAULT_MEASUREMENT_ROOT = PROJECT_ROOT / "图像" / "DicomReader测量结果"
    DEFAULT_LEGACY_MEASUREMENT_ROOT = PROJECT_ROOT / "图像" / "测量结果"
    DEFAULT_TRAINING_DATASET_ROOT = PROJECT_ROOT / "图像" / "LDH分割训练集"
else:
    _LOCAL_DATA = READER_DIR / "workspace_data"
    DEFAULT_DATA_ROOT = _LOCAL_DATA / "dicoms"
    DEFAULT_EXPORT_ROOT = _LOCAL_DATA / "exports"
    DEFAULT_MEASUREMENT_ROOT = _LOCAL_DATA / "measurements"
    DEFAULT_LEGACY_MEASUREMENT_ROOT = _LOCAL_DATA / "legacy_measurements"
    DEFAULT_TRAINING_DATASET_ROOT = _LOCAL_DATA / "training_dataset"

_CONFIG_FILE = READER_DIR / "config.json"


def _read_overrides() -> dict:
    try:
        settings = json.loads(_CONFIG_FILE.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    if not isinstance(settings, dict):
        raise ValueError("config.json 的内容应为 JSON 对象")
    return settings


def _load_overrides() -> dict:
    try:
        return _read_overrides()
    except (OSError, ValueError):
        return {}


_OVERRIDES = _load_overrides()


def _resolve(key: str, default: Path) -> Path:
    value = os.environ.get(key.upper()) or _OVERRIDES.get(key) or str(default)
    return Path(value)


DATA_ROOT = _resolve("data_root", DEFAULT_DATA_ROOT)
EXPORT_ROOT = _resolve("export_root", DEFAULT_EXPORT_ROOT)
MEASUREMENT_ROOT = _resolve("measurement_root", DEFAULT_MEASUREMENT_ROOT)
LEGACY_MEASUREMENT_ROOT = _resolve("legacy_measurement_root", DEFAULT_LEGACY_MEASUREMENT_ROOT)
TRAINING_DATASET_ROOT = _resolve("training_dataset_root", DEFAULT_TRAINING_DATASET_ROOT)
DHV_LOGIC = _resolve("dhv_logic", DEFAULT_DHV_LOGIC)

# 与 DHV 插件共用同一份目录索引缓存（~/DiscHerniationVolume/cache），
# 避免对 710 个检查文件夹重复全量扫描。
DICOM_CATALOG_PATH = DHV_LOGIC / "dicom_catalog.py"


def _measurement_history(settings: dict) -> tuple[Path, ...]:
    roots = settings.get("measurement_history_roots")
    if not isinstance(roots, list):
        return ()
    return tuple(Path(root) for root in roots if isinstance(root, str) and root)


def measurement_locations() -> tuple[Path, tuple[Path, ...]]:
    settings = _load_overrides()
    selected = settings.get("measurement_root")
    root = Path(selected) if isinstance(selected, str) and selected else MEASUREMENT_ROOT
    return root, _measurement_history(settings)


def save_measurement_location(root: Path, previous_roots: Iterable[Path]) -> tuple[Path, ...]:
    settings = _read_overrides()
    old_root = settings.get("measurement_root")
    roots = (*previous_roots, *_measurement_history(settings))
    if isinstance(old_root, str) and old_root:
        roots += (Path(old_root),)
    history = tuple(path for path in dict.fromkeys(p.resolve() for p in roots) if path != root)
    settings["measurement_root"] = str(root)
    settings["measurement_history_roots"] = [str(path) for path in history]
    with TemporaryDirectory(prefix=".config-", dir=_CONFIG_FILE.parent) as temporary:
        staged = Path(temporary) / _CONFIG_FILE.name
        staged.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(_CONFIG_FILE)
    return history


VALID_DHI_METHODS = ("original", "four_corner")


def _normalize_dhi_method(value) -> str:
    cleaned = str(value or "").strip().lower()
    return cleaned if cleaned in VALID_DHI_METHODS else "original"


def spinodyne_settings() -> dict:
    """读取 Spinodyne 推理服务连接设置（env 优先于 config.json）。"""
    settings = _load_overrides()
    raw = settings.get("spinodyne")
    cfg = dict(raw) if isinstance(raw, dict) else {}
    dhi_method = _normalize_dhi_method(
        os.environ.get("SPINODYNE_DHI_METHOD") or cfg.get("dhi_method") or "original"
    )
    return {
        "base_url": str(
            os.environ.get("SPINODYNE_URL")
            or cfg.get("base_url")
            or "http://127.0.0.1:25025"
        ).rstrip("/"),
        "token": str(os.environ.get("SPINODYNE_TOKEN") or cfg.get("token") or "").strip(),
        "timeout_sec": int(cfg.get("timeout_sec") or 900),
        "cache_root": str(
            cfg.get("cache_root") or (MEASUREMENT_ROOT / "_spinodyne_cache")
        ),
        "dhi_method": dhi_method,
    }


def save_spinodyne_settings(
    *,
    base_url: str | None = None,
    token: str | None = None,
    timeout_sec: int | None = None,
    cache_root: str | Path | None = None,
    dhi_method: str | None = None,
) -> dict:
    settings = _read_overrides()
    current = settings.get("spinodyne")
    cfg = dict(current) if isinstance(current, dict) else {}
    if base_url is not None:
        cfg["base_url"] = base_url.strip().rstrip("/") or "http://127.0.0.1:25025"
    elif "base_url" not in cfg:
        cfg["base_url"] = "http://127.0.0.1:25025"
    if token is not None:
        cfg["token"] = token.strip()
    if timeout_sec is not None:
        cfg["timeout_sec"] = max(30, int(timeout_sec))
    elif "timeout_sec" not in cfg:
        cfg["timeout_sec"] = 900
    if cache_root is not None:
        cleaned = str(cache_root).strip()
        if cleaned:
            cfg["cache_root"] = str(Path(cleaned))
        else:
            cfg.pop("cache_root", None)
    if dhi_method is not None:
        cfg["dhi_method"] = _normalize_dhi_method(dhi_method)
    settings["spinodyne"] = cfg
    with TemporaryDirectory(prefix=".config-", dir=_CONFIG_FILE.parent) as temporary:
        staged = Path(temporary) / _CONFIG_FILE.name
        staged.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(_CONFIG_FILE)
    return spinodyne_settings()


def training_dataset_settings() -> dict:
    """读取分割训练集导出与自动同步设置（env 优先于 config.json）。"""
    settings = _load_overrides()
    raw = settings.get("training_dataset")
    cfg = dict(raw) if isinstance(raw, dict) else {}
    label_mode = str(cfg.get("label_mode") or "binary").strip()
    if label_mode not in ("binary", "multi_level"):
        label_mode = "binary"
    env_root = os.environ.get("TRAINING_DATASET_ROOT")
    dataset_root = str(
        Path(env_root) if env_root else Path(cfg.get("dataset_root") or TRAINING_DATASET_ROOT)
    )
    return {
        "configured": bool(cfg.get("configured", False)),
        "dataset_root": dataset_root,
        "auto_sync": bool(cfg.get("auto_sync", True)),
        "label_mode": label_mode,
        "include_legacy": bool(cfg.get("include_legacy", True)),
        "include_spine_prior": bool(cfg.get("include_spine_prior", True)),
    }


def save_training_dataset_settings(
    *,
    dataset_root: str | Path,
    auto_sync: bool = True,
    label_mode: str = "binary",
    include_legacy: bool = True,
    include_spine_prior: bool = True,
) -> dict:
    """原子保存分割训练集配置，并标记已完成初始化设置（configured=True）。"""
    if label_mode not in ("binary", "multi_level"):
        raise ValueError(f"不支持的标签编码方式：{label_mode}")
    cleaned_root = str(dataset_root or "").strip()
    if not cleaned_root:
        raise ValueError("请选择训练集保存目录")
    settings = _read_overrides()
    settings["training_dataset"] = {
        "configured": True,
        "dataset_root": str(Path(cleaned_root)),
        "auto_sync": bool(auto_sync),
        "label_mode": label_mode,
        "include_legacy": bool(include_legacy),
        "include_spine_prior": bool(include_spine_prior),
    }
    with TemporaryDirectory(prefix=".config-", dir=_CONFIG_FILE.parent) as temporary:
        staged = Path(temporary) / _CONFIG_FILE.name
        staged.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(_CONFIG_FILE)
    return training_dataset_settings()


__all__ = [
    "READER_DIR", "PROJECT_ROOT", "DATA_ROOT", "EXPORT_ROOT",
    "MEASUREMENT_ROOT", "LEGACY_MEASUREMENT_ROOT", "TRAINING_DATASET_ROOT",
    "DHV_LOGIC", "DICOM_CATALOG_PATH", "VALID_DHI_METHODS",
    "measurement_locations", "save_measurement_location",
    "spinodyne_settings", "save_spinodyne_settings",
    "training_dataset_settings", "save_training_dataset_settings",
]
