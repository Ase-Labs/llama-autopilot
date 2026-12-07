#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
llama-autopilot – Ein Modell wählen, Port wählen, fertig.

Startet llama.cpp (llama-server) mit automatisch berechneten Einstellungen.
Die GGUF-Datei wird direkt gelesen (Layer, Head-Dims, Tensorgrößen), Hardware
wird gemessen und der Speicherplan berechnet. Ab v1.3.2 lernt Autopilot Sweetspots
kontextgrößenabhängig, speichert eine Performance-Kurve pro Modell + Hardware +
llama.cpp-Build und wählt im Betrieb automatisch das kleinste ausreichend große
Kontextprofil. Ein lokaler Completion Guardian entfernt künstliche Antwortlimits.

Voraussetzungen: Python 3.9+. Keine externen Pakete.
Start:  python llama_autopilot.py
"""

from __future__ import annotations

import ctypes
import copy
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import statistics
import traceback
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections import deque
from dataclasses import dataclass, field, asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

APP_NAME = "llama-autopilot"
APP_VERSION = "1.3.2.1"

IS_WIN = os.name == "nt"
IS_MAC = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")

MB = 1024 * 1024
GB = 1024 * 1024 * 1024

# Windows: Unterprozesse ohne aufpoppendes Konsolenfenster starten.
_CREATE_NO_WINDOW = 0x08000000 if IS_WIN else 0
_CREATE_NEW_PROCESS_GROUP = 0x00000200 if IS_WIN else 0


def log_debug(msg: str) -> None:
    if os.environ.get("AUTOPILOT_DEBUG"):
        sys.stderr.write("[debug] %s\n" % msg)


def run_cmd(args: List[str], timeout: float = 12.0) -> Tuple[int, str]:
    """Kommando ausführen, stdout+stderr zurückgeben. Wirft nie."""
    try:
        proc = subprocess.run(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            creationflags=_CREATE_NO_WINDOW,
        )
        return proc.returncode, proc.stdout.decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001
        log_debug("run_cmd %s -> %s" % (args[:2], exc))
        return -1, ""


# ---------------------------------------------------------------------------
# Konfiguration (persistent)
# ---------------------------------------------------------------------------

def config_dir() -> Path:
    if IS_WIN:
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    elif IS_MAC:
        base = str(Path.home() / "Library" / "Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    path = Path(base) / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def runtime_logs_dir() -> Path:
    path = config_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _append_text_durable(path: Path, text: str) -> None:
    """Best-effort persistenter Textlog. Fehler im Logger dürfen Autopilot nie stoppen."""
    try:
        with path.open("a", encoding="utf-8", errors="replace") as fh:
            fh.write(text)
            fh.flush()
    except Exception:
        pass


def write_crash_record(title: str, detail: str) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = runtime_logs_dir() / ("autopilot-crash-%s.log" % stamp)
    _append_text_durable(path, "%s\n%s\n" % (title, detail))
    return str(path)


DEFAULT_CONFIG: Dict[str, Any] = {
    "llama_server_path": "",
    "model_dirs": [],
    "last_model": "",
    "port": 8080,
    "profile": "sweetspot",
    "expose_lan": False,
    "jinja": True,
    "extra_args": "",
    "reserve_override_mb": 0,
    "manual": {},          # {"ngl": int, "ctx": int, ...} -> nur wenn gesetzt
    "gguf_cache": {},      # key -> geparste Metadaten
    "model_signature_cache": {}, # pfadunabhängige Stichproben-Signaturen
    "autotune_apply": True, # gelerntes Profil automatisch anwenden
    "autotune_first_use": True, # neues Modell beim ersten Start automatisch tief einmessen
    "context_autotune": True, # Kontextgrößen bekommen eigene Sweetspots
    "context_cuda_only": True, # Kontextkurve verschiebt Modellgewichte nicht in den RAM
    "context_output_reserve": 8192, # Reserve für lange Antworten bei Profilwahl
    "start_context_policy": "max_confirmed", # normaler Start nutzt größten bereits gemessenen Kontext-Sweetspot
    "runtime_optimizer": True, # reale Sessions fließen als Laufzeitstatistik ein
    "guardian_enabled": True, # stabiler öffentlicher API-Port vor internem llama-server
    "guardian_unlimited_output": True, # max_tokens/n_predict werden nicht als Abschneidegrenze akzeptiert
    "guardian_max_continuations": 16, # nur Recovery-Sicherung gegen fehlerhafte Endlosschleifen
    "binary_failures": {},   # CUDA/Backend-Inkompatibilitäten pro Hardware+Binary
    "binary_quirks": {},     # gelernte sichere Workarounds, z. B. fit_off
}


class Config:
    def __init__(self) -> None:
        self.path = config_dir() / "config.json"
        self.data: Dict[str, Any] = dict(DEFAULT_CONFIG)
        self._lock = threading.Lock()
        self.load()

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged = dict(DEFAULT_CONFIG)
                merged.update(raw)
                self.data = merged
        except FileNotFoundError:
            pass
        except Exception as exc:  # noqa: BLE001
            log_debug("config load failed: %s" % exc)

    def save(self) -> None:
        with self._lock:
            try:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
                tmp.replace(self.path)
            except Exception as exc:  # noqa: BLE001
                log_debug("config save failed: %s" % exc)

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value


CONFIG = Config()


# ---------------------------------------------------------------------------
# GGUF-Reader
# ---------------------------------------------------------------------------
# Format: "GGUF" | version u32 | tensor_count u64 | kv_count u64
#         dann KV-Paare, dann Tensor-Infos, dann (aligned) Tensordaten.

GGUF_MAGIC = b"GGUF"

_T_UINT8, _T_INT8, _T_UINT16, _T_INT16, _T_UINT32, _T_INT32 = 0, 1, 2, 3, 4, 5
_T_FLOAT32, _T_BOOL, _T_STRING, _T_ARRAY = 6, 7, 8, 9
_T_UINT64, _T_INT64, _T_FLOAT64 = 10, 11, 12

_SCALAR_FMT = {
    _T_UINT8: ("<B", 1), _T_INT8: ("<b", 1),
    _T_UINT16: ("<H", 2), _T_INT16: ("<h", 2),
    _T_UINT32: ("<I", 4), _T_INT32: ("<i", 4),
    _T_FLOAT32: ("<f", 4), _T_BOOL: ("<B", 1),
    _T_UINT64: ("<Q", 8), _T_INT64: ("<q", 8),
    _T_FLOAT64: ("<d", 8),
}

# ggml-Typ -> (Name, Blockgröße, Bytes pro Block). Nur für die Anzeige der
# Quantisierung; die Größenberechnung nutzt die Tensor-Offsets.
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
}


class GGUFError(Exception):
    pass


class _Reader:
    """Kleiner Cursor über einen gepufferten Datei-Handle."""

    def __init__(self, fh, version: int = 3) -> None:
        self.fh = fh
        self.version = version

    def raw(self, n: int) -> bytes:
        data = self.fh.read(n)
        if len(data) != n:
            raise GGUFError("Datei endet vorzeitig")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.raw(4))[0]

    def count(self) -> int:
        # GGUF v1 nutzte 32-Bit-Längen, ab v2 64-Bit.
        if self.version == 1:
            return struct.unpack("<I", self.raw(4))[0]
        return struct.unpack("<Q", self.raw(8))[0]

    def string(self) -> str:
        n = self.count()
        if n > 64 * MB:
            raise GGUFError("unplausible Stringlänge")
        return self.raw(n).decode("utf-8", errors="replace")

    def skip_string(self) -> None:
        n = self.count()
        self.fh.seek(n, os.SEEK_CUR)

    def value(self, vtype: int, keep: bool = True) -> Any:
        if vtype in _SCALAR_FMT:
            fmt, size = _SCALAR_FMT[vtype]
            val = struct.unpack(fmt, self.raw(size))[0]
            return bool(val) if vtype == _T_BOOL else val
        if vtype == _T_STRING:
            if keep:
                return self.string()
            self.skip_string()
            return None
        if vtype == _T_ARRAY:
            etype = self.u32()
            n = self.count()
            if etype in _SCALAR_FMT:
                fmt, size = _SCALAR_FMT[etype]
                total = size * n
                if keep and n <= 4096:
                    data = self.raw(total)
                    return list(struct.unpack("<%d%s" % (n, fmt[1]), data))
                self.fh.seek(total, os.SEEK_CUR)
                return {"__array_len__": n}
            if etype == _T_STRING:
                for _ in range(n):
                    self.skip_string()
                return {"__array_len__": n}
            raise GGUFError("unbekannter Array-Typ %d" % etype)
        raise GGUFError("unbekannter Werttyp %d" % vtype)


# Diese Schlüssel werden vollständig gelesen, alles andere wird übersprungen.
_KEEP_PREFIXES = ("general.", "split.", "tokenizer.ggml.model", "tokenizer.ggml.tokens")
_KEEP_SUFFIXES = (
    ".block_count", ".context_length", ".embedding_length", ".feed_forward_length",
    ".attention.head_count", ".attention.head_count_kv", ".attention.key_length",
    ".attention.value_length", ".expert_count", ".expert_used_count",
    ".rope.freq_base", ".vocab_size", ".expert_feed_forward_length",
    ".attention.sliding_window", ".ssm.state_size", ".ssm.conv_kernel",
    ".ssm.inner_size", ".ssm.time_step_rank", ".ssm.group_count",
)


def _want_key(key: str) -> bool:
    if key.startswith("general.chat_template") or key.startswith("tokenizer.chat_template"):
        return False
    if key.startswith(_KEEP_PREFIXES):
        return True
    return key.endswith(_KEEP_SUFFIXES)


def _parse_gguf_header(path: Path) -> Dict[str, Any]:
    """Liest KV-Metadaten und Tensor-Infos einer einzelnen GGUF-Datei."""
    with open(path, "rb") as fh:
        if fh.read(4) != GGUF_MAGIC:
            raise GGUFError("keine GGUF-Datei")
        version = struct.unpack("<I", fh.read(4))[0]
        if version not in (1, 2, 3):
            raise GGUFError("GGUF-Version %d wird nicht unterstützt" % version)
        rd = _Reader(fh, version)
        tensor_count = rd.count()
        kv_count = rd.count()
        if tensor_count > 1_000_000 or kv_count > 100_000:
            raise GGUFError("unplausible Header-Zähler")

        meta: Dict[str, Any] = {}
        has_chat_template = False
        for _ in range(kv_count):
            key = rd.string()
            vtype = rd.u32()
            if "chat_template" in key:
                has_chat_template = True
            keep = _want_key(key)
            val = rd.value(vtype, keep=keep)
            if keep and val is not None:
                meta[key] = val

        tensors: List[Tuple[str, int, int]] = []  # (name, offset, ggml_type)
        for _ in range(tensor_count):
            name = rd.string()
            ndim = rd.u32()
            if ndim > 8:
                raise GGUFError("unplausible Tensor-Dimension")
            fh.seek(8 * ndim if version >= 2 else 4 * ndim, os.SEEK_CUR)
            ttype = rd.u32()
            offset = struct.unpack("<Q", rd.raw(8))[0]
            tensors.append((name, offset, ttype))

        alignment = int(meta.get("general.alignment", 32) or 32)
        pos = fh.tell()
        data_start = pos + ((alignment - (pos % alignment)) % alignment)
        file_size = path.stat().st_size

    return {
        "version": version,
        "meta": meta,
        "tensors": tensors,
        "data_start": data_start,
        "file_size": file_size,
        "has_chat_template": has_chat_template,
    }


def _tensor_sizes(header: Dict[str, Any]) -> Dict[str, int]:
    """Größe jedes Tensors aus den Offset-Abständen (robust, typunabhängig)."""
    tensors = sorted(header["tensors"], key=lambda t: t[1])
    payload = max(0, header["file_size"] - header["data_start"])
    sizes: Dict[str, int] = {}
    for i, (name, offset, _ttype) in enumerate(tensors):
        end = tensors[i + 1][1] if i + 1 < len(tensors) else payload
        sizes[name] = max(0, end - offset)
    return sizes


_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


def shard_files(path: Path) -> List[Path]:
    """Alle Teile eines gesplitteten Modells (sonst nur die Datei selbst)."""
    m = _SHARD_RE.match(path.name)
    if not m:
        return [path]
    total = int(m.group("total"))
    stem = m.group("stem")
    parts = []
    for i in range(1, total + 1):
        cand = path.parent / ("%s-%05d-of-%05d.gguf" % (stem, i, total))
        if cand.exists():
            parts.append(cand)
    return parts or [path]


def is_first_shard(path: Path) -> bool:
    m = _SHARD_RE.match(path.name)
    return (m is None) or (int(m.group("idx")) == 1)


@dataclass
class ModelInfo:
    path: str = ""
    name: str = ""
    arch: str = "?"
    size_bytes: int = 0
    n_layer: int = 0
    n_embd: int = 0
    n_head: int = 0
    n_head_kv: int = 0
    key_length: int = 0
    value_length: int = 0
    n_ctx_train: int = 0
    n_ff: int = 0
    n_vocab: int = 0
    n_expert: int = 0
    n_expert_used: int = 0
    quant: str = "?"
    layer_bytes: List[int] = field(default_factory=list)
    expert_bytes: List[int] = field(default_factory=list)   # MoE-Anteil je Layer
    overhead_bytes: int = 0                                  # Embeddings, Output, Norms
    shards: int = 1
    has_chat_template: bool = False
    recurrent: bool = False
    mtp_layers: int = 0
    mtp_hint: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def is_moe(self) -> bool:
        return self.n_expert > 1 and any(b > 0 for b in self.expert_bytes)

    def kv_bytes_per_token(self, kv_bits: float) -> float:
        """KV-Cache-Bytes pro Token über alle Layer."""
        per_layer = self.n_head_kv * (self.key_length + self.value_length) * kv_bits
        return per_layer * self.n_layer

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["is_moe"] = self.is_moe
        d.pop("layer_bytes", None)
        d.pop("expert_bytes", None)
        return d


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, list) and value:
        # z. B. head_count_kv als Liste pro Layer (hybride Architekturen)
        nums = [v for v in value if isinstance(v, (int, float))]
        return int(max(nums)) if nums else default
    if isinstance(value, dict):
        return int(value.get("__array_len__", default))
    return default


def read_model(path: Path) -> ModelInfo:
    """GGUF lesen, inkl. aller Shards. Wirft GGUFError bei kaputten Dateien."""
    parts = shard_files(path)
    head = _parse_gguf_header(parts[0])
    meta = head["meta"]
    arch = str(meta.get("general.architecture", "?"))

    def mv(suffix: str, default: Any = 0) -> Any:
        return meta.get("%s%s" % (arch, suffix), default)

    info = ModelInfo(path=str(path), name=str(meta.get("general.name") or path.stem))
    info.arch = arch
    info.n_layer = _as_int(mv(".block_count"))
    info.n_embd = _as_int(mv(".embedding_length"))
    info.n_head = _as_int(mv(".attention.head_count"))
    info.n_head_kv = _as_int(mv(".attention.head_count_kv")) or info.n_head
    info.n_ctx_train = _as_int(mv(".context_length"))
    info.n_ff = _as_int(mv(".feed_forward_length"))
    info.n_expert = _as_int(mv(".expert_count"))
    info.n_expert_used = _as_int(mv(".expert_used_count"))
    info.has_chat_template = bool(head["has_chat_template"])
    info.shards = len(parts)

    head_dim = (info.n_embd // info.n_head) if info.n_head else 0
    info.key_length = _as_int(mv(".attention.key_length")) or head_dim
    info.value_length = _as_int(mv(".attention.value_length")) or head_dim

    vocab = meta.get("tokenizer.ggml.tokens")
    info.n_vocab = _as_int(vocab) or _as_int(mv(".vocab_size"))

    # Tensorgrößen über alle Shards einsammeln
    sizes: Dict[str, int] = {}
    types: Dict[str, int] = {}
    total = 0
    for i, part in enumerate(parts):
        h = head if i == 0 else _parse_gguf_header(part)
        sizes.update(_tensor_sizes(h))
        for name, _off, ttype in h["tensors"]:
            types[name] = ttype
        total += h["file_size"]
    info.size_bytes = total

    layer_bytes = [0] * max(info.n_layer, 1)
    expert_bytes = [0] * max(info.n_layer, 1)
    overhead = 0
    blk_re = re.compile(r"^blk\.(\d+)\.")
    for name, size in sizes.items():
        m = blk_re.match(name)
        if m:
            idx = int(m.group(1))
            if 0 <= idx < len(layer_bytes):
                layer_bytes[idx] += size
                if "exps" in name or "experts" in name:
                    expert_bytes[idx] += size
                continue
        overhead += size
    info.layer_bytes = layer_bytes
    info.expert_bytes = expert_bytes
    info.overhead_bytes = overhead

    if info.n_layer and not any(layer_bytes):
        # Sollte nicht vorkommen; dann gleichmäßig verteilen.
        per = max(0, total - overhead) // info.n_layer
        info.layer_bytes = [per] * info.n_layer
        info.notes.append("Layergrößen geschätzt (Tensornamen unbekannt)")

    # Dominierender Quantisierungstyp der Gewichte
    counts: Dict[int, int] = {}
    for name, ttype in types.items():
        if name.endswith(".weight") and "norm" not in name:
            counts[ttype] = counts.get(ttype, 0) + sizes.get(name, 0)
    ftype = str(meta.get("general.file_type", "")) if meta.get("general.file_type") is not None else ""
    if counts:
        best = max(counts.items(), key=lambda kv: kv[1])[0]
        info.quant = GGML_TYPES.get(best, ("TYPE_%d" % best, 0, 0))[0]
    elif ftype:
        info.quant = "ftype %s" % ftype

    # Architekturen mit nicht-standardmäßigem KV-Cache
    if any(k.startswith("%s.ssm." % arch) for k in meta):
        info.recurrent = True
        info.notes.append("Rekurrente/hybride Architektur – KV-Bedarf wird konservativ geschätzt")
    if arch.startswith("deepseek2") or _as_int(mv(".attention.kv_lora_rank")) > 0:
        info.notes.append("MLA-Attention – tatsächlicher KV-Cache ist meist kleiner als berechnet")

    # Eingebettete Multi-Token-Prediction (MTP) möglichst aus dem GGUF selbst
    # erkennen. Qwen3.6-MTP trägt z. B. ``<arch>.nextn_predict_layers``.
    # Zusätzlich bleibt ein konservativer Namens-/Tensor-Hinweis als Fallback.
    mtp_layers = 0
    for key, value in meta.items():
        lk = str(key).lower()
        if lk.endswith(".nextn_predict_layers") or lk.endswith(".nextn_predict_layer_count") or lk.endswith(".mtp.layer_count"):
            mtp_layers = max(mtp_layers, _as_int(value))
    tensor_mtp_hint = any(("mtp" in str(name).lower() or "nextn" in str(name).lower()) for name in sizes)
    name_mtp_hint = "mtp" in (info.name + " " + path.name).lower()
    info.mtp_layers = mtp_layers
    info.mtp_hint = bool(mtp_layers > 0 or tensor_mtp_hint or name_mtp_hint)
    if info.mtp_layers > 0:
        info.notes.append("MTP im GGUF erkannt (%d Predict-Layer)" % info.mtp_layers)
    elif info.mtp_hint:
        info.notes.append("MTP-Hinweis erkannt – Autotuner verifiziert Nutzen durch reale Messung")

    if info.n_layer == 0 or info.n_embd == 0:
        info.notes.append("Unvollständige Metadaten – Plan ist eine grobe Schätzung")

    return info


def read_model_cached(path: Path) -> ModelInfo:
    st = path.stat()
    key = "%s|%d|%d" % (str(path), st.st_size, int(st.st_mtime))
    cache = CONFIG.get("gguf_cache") or {}
    hit = cache.get(key)
    if isinstance(hit, dict) and "mtp_hint" in hit and "mtp_layers" in hit:
        try:
            return ModelInfo(**hit)
        except Exception:  # noqa: BLE001
            pass
    info = read_model(path)
    if len(cache) > 200:
        cache = {}
    cache[key] = asdict(info)
    CONFIG.set("gguf_cache", cache)
    CONFIG.save()
    return info


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------

@dataclass
class Gpu:
    index: int
    name: str
    total_mb: int
    free_mb: int
    backend: str = "cuda"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Hardware:
    os_name: str = ""
    cpu_name: str = ""
    logical_cores: int = 0
    physical_cores: int = 0
    cpu_sockets: int = 1
    ram_total_mb: int = 0
    ram_free_mb: int = 0
    gpus: List[Gpu] = field(default_factory=list)
    unified_memory: bool = False
    backend: str = "cpu"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["gpus"] = [g.to_dict() for g in self.gpus]
        return d


def _physical_cores() -> int:
    try:
        if IS_LINUX:
            rc, out = run_cmd(["lscpu", "-p=Core,Socket"], timeout=5)
            if rc == 0 and out:
                pairs = {line for line in out.splitlines() if line and not line.startswith("#")}
                if pairs:
                    return len(pairs)
            seen = set()
            cur: Dict[str, str] = {}
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    cur[k.strip()] = v.strip()
                elif cur:
                    seen.add((cur.get("physical id"), cur.get("core id")))
                    cur = {}
            seen.discard((None, None))
            if seen:
                return len(seen)
        elif IS_MAC:
            rc, out = run_cmd(["sysctl", "-n", "hw.physicalcpu"], timeout=5)
            if rc == 0 and out.strip().isdigit():
                return int(out.strip())
        elif IS_WIN:
            rc, out = run_cmd(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"],
                timeout=20)
            digits = re.findall(r"\d+", out)
            if rc == 0 and digits:
                return int(digits[0])
    except Exception as exc:  # noqa: BLE001
        log_debug("physical cores: %s" % exc)
    logical = os.cpu_count() or 4
    return max(1, logical // 2)


def _cpu_sockets() -> int:
    """Best-effort Anzahl physischer CPU-Sockel; relevant für NUMA-Tuning."""
    try:
        if IS_LINUX:
            rc, out = run_cmd(["lscpu", "-p=Socket"], timeout=5)
            if rc == 0:
                vals = {line.strip() for line in out.splitlines() if line.strip() and not line.startswith("#")}
                if vals:
                    return max(1, len(vals))
        elif IS_WIN:
            ps = shutil.which("powershell") or shutil.which("powershell.exe")
            if ps:
                rc, out = run_cmd([ps, "-NoProfile", "-Command",
                                   "(Get-CimInstance Win32_Processor | Measure-Object).Count"], timeout=8)
                m = re.search(r"\d+", out or "")
                if rc == 0 and m:
                    return max(1, int(m.group(0)))
        elif IS_MAC:
            rc, out = run_cmd(["sysctl", "-n", "hw.packages"], timeout=5)
            if rc == 0 and out.strip().isdigit():
                return max(1, int(out.strip()))
    except Exception as exc:  # noqa: BLE001
        log_debug("cpu sockets: %s" % exc)
    return 1


def _cpu_name() -> str:
    try:
        if IS_LINUX:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif IS_MAC:
            rc, out = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=5)
            if rc == 0 and out.strip():
                return out.strip()
        elif IS_WIN:
            name = os.environ.get("PROCESSOR_IDENTIFIER", "")
            if name:
                return name
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or platform.machine() or "CPU"


def _ram_mb() -> Tuple[int, int]:
    """(gesamt, verfügbar) in MB."""
    try:
        if IS_LINUX:
            total = avail = 0
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) // 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) // 1024
            if total:
                return total, (avail or total // 2)
        elif IS_MAC:
            rc, out = run_cmd(["sysctl", "-n", "hw.memsize"], timeout=5)
            if rc == 0 and out.strip().isdigit():
                total = int(out.strip()) // MB
                free = total // 2
                rc2, vm = run_cmd(["vm_stat"], timeout=5)
                if rc2 == 0:
                    page = 16384 if platform.machine() == "arm64" else 4096
                    m = re.search(r"Pages free:\s+(\d+)", vm)
                    m2 = re.search(r"Pages inactive:\s+(\d+)", vm)
                    if m:
                        free = (int(m.group(1)) + (int(m2.group(1)) if m2 else 0)) * page // MB
                return total, free
        elif IS_WIN:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return int(stat.ullTotalPhys // MB), int(stat.ullAvailPhys // MB)
    except Exception as exc:  # noqa: BLE001
        log_debug("ram: %s" % exc)
    return 8192, 4096


def _nvidia_gpus() -> List[Gpu]:
    exe = shutil.which("nvidia-smi")
    if not exe and IS_WIN:
        cand = Path(os.environ.get("SystemRoot", "C:\\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.exists() else None
    if not exe:
        return []
    rc, out = run_cmd([exe, "--query-gpu=index,name,memory.total,memory.free",
                       "--format=csv,noheader,nounits"], timeout=15)
    if rc != 0:
        return []
    gpus: List[Gpu] = []
    for line in out.strip().splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) < 4 or not cells[0].isdigit():
            continue
        try:
            gpus.append(Gpu(index=int(cells[0]), name=cells[1],
                            total_mb=int(float(cells[2])), free_mb=int(float(cells[3])),
                            backend="cuda"))
        except ValueError:
            continue
    return gpus


def _amd_gpus() -> List[Gpu]:
    exe = shutil.which("rocm-smi")
    if not exe:
        return []
    rc, out = run_cmd([exe, "--showmeminfo", "vram", "--csv"], timeout=15)
    if rc != 0:
        return []
    gpus: List[Gpu] = []
    for line in out.strip().splitlines():
        if not line.lower().startswith("card"):
            continue
        nums = re.findall(r"\d{6,}", line)
        if len(nums) >= 2:
            total = int(nums[0]) // MB
            used = int(nums[1]) // MB
            idx = len(gpus)
            gpus.append(Gpu(index=idx, name="AMD GPU %d" % idx, total_mb=total,
                            free_mb=max(0, total - used), backend="rocm"))
    return gpus


def detect_hardware() -> Hardware:
    hw = Hardware()
    hw.os_name = "%s %s" % (platform.system(), platform.release())
    hw.cpu_name = _cpu_name()
    hw.logical_cores = os.cpu_count() or 4
    hw.physical_cores = _physical_cores()
    hw.cpu_sockets = _cpu_sockets()
    hw.ram_total_mb, hw.ram_free_mb = _ram_mb()

    gpus = _nvidia_gpus() or _amd_gpus()
    if gpus:
        hw.gpus = gpus
        hw.backend = gpus[0].backend
    elif IS_MAC and platform.machine() == "arm64":
        # Unified Memory: Metal darf per Default rund 70 % belegen.
        budget = int(hw.ram_total_mb * 0.72)
        free_budget = min(budget, int(hw.ram_free_mb * 0.85))
        hw.gpus = [Gpu(index=0, name="Apple Silicon (Metal, Unified Memory)",
                       total_mb=budget, free_mb=max(free_budget, 1024), backend="metal")]
        hw.unified_memory = True
        hw.backend = "metal"
    else:
        hw.backend = "cpu"
    return hw


# ---------------------------------------------------------------------------
# llama-server finden
# ---------------------------------------------------------------------------

BIN_NAMES = ["llama-server.exe", "llama-server"] if IS_WIN else ["llama-server"]
LEGACY_NAMES = ["server.exe", "server"] if IS_WIN else ["server"]

_SKIP_DIRS = {
    "windows", "system32", "syswow64", "$recycle.bin", "system volume information",
    "node_modules", ".git", "proc", "sys", "dev", "snap", "appdata\\locallow",
    "winsxs", "installer", "driverstore", "site-packages", "__pycache__",
}


def _binary_candidates_roots() -> List[Path]:
    roots: List[Path] = []
    home = Path.home()
    env = os.environ.get("LLAMA_CPP_DIR") or os.environ.get("LLAMA_HOME")
    if env:
        roots.append(Path(env))
    if IS_WIN:
        drives = []
        for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
            root = Path("%s:\\" % letter)
            try:
                if root.exists():
                    drives.append(root)
            except OSError:
                continue
        for drive in drives:
            for sub in ("Tools", "llama.cpp", "llama", "AI", "KI", "Programme", "opt",
                        "Program Files", "Program Files (x86)"):
                roots.append(drive / sub)
            roots.append(drive)
        roots += [
            home / "AppData" / "Local" / "Programs",
            home / "scoop" / "apps",
            home / "Downloads",
            home / "Desktop",
        ]
    else:
        roots += [
            Path("/usr/local/bin"), Path("/usr/bin"), Path("/opt"),
            Path("/opt/homebrew/bin"), Path("/usr/local/opt"),
            home / ".local" / "bin", home / "llama.cpp", home / "Downloads",
            home / "opt", home,
        ]
    seen, out = set(), []
    for r in roots:
        try:
            key = str(r).lower()
        except Exception:  # noqa: BLE001
            continue
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _scan_for_binary(root: Path, names: Iterable[str], max_depth: int,
                     deadline: float, results: List[Path]) -> None:
    if time.time() > deadline:
        return
    try:
        entries = list(os.scandir(root))
    except (PermissionError, OSError):
        return
    subdirs: List[Path] = []
    for entry in entries:
        if time.time() > deadline:
            return
        try:
            if entry.is_file():
                if entry.name in names:
                    results.append(Path(entry.path))
            elif entry.is_dir(follow_symlinks=False):
                low = entry.name.lower()
                if low in _SKIP_DIRS or low.startswith("."):
                    continue
                subdirs.append(Path(entry.path))
        except OSError:
            continue
    if max_depth <= 0:
        return
    # Ordner mit "llama"/"bin" im Namen zuerst
    subdirs.sort(key=lambda p: (0 if ("llama" in p.name.lower() or p.name.lower() in
                                      ("bin", "build", "tools", "release")) else 1, p.name.lower()))
    for sub in subdirs:
        _scan_for_binary(sub, names, max_depth - 1, deadline, results)


def _binary_score(path: Path) -> int:
    """Höher ist besser: GPU-Builds bevorzugen, danach Aktualität."""
    text = str(path).lower()
    score = 0
    for token, points in (("cuda", 60), ("hip", 55), ("rocm", 55), ("vulkan", 40),
                          ("metal", 40), ("sycl", 35), ("blas", 10), ("avx512", 8),
                          ("cpu", -10), ("openblas", 8)):
        if token in text:
            score += points
    if "llama.cpp" in text or "llama-cpp" in text:
        score += 15
    try:
        score += min(20, int((path.stat().st_mtime - 1_600_000_000) / (86400 * 120)))
    except OSError:
        pass
    return score


def find_llama_server(time_budget: float = 12.0) -> List[Dict[str, Any]]:
    """Alle gefundenen llama-server-Binaries, bestes zuerst."""
    found: List[Path] = []
    for name in BIN_NAMES:
        which = shutil.which(name)
        if which:
            found.append(Path(which))
    env_bin = os.environ.get("LLAMA_SERVER")
    if env_bin and Path(env_bin).exists():
        found.append(Path(env_bin))

    deadline = time.time() + time_budget
    for root in _binary_candidates_roots():
        if time.time() > deadline:
            break
        try:
            if not root.exists():
                continue
        except OSError:
            continue
        depth = 2 if str(root) in ("C:\\", "D:\\", str(Path.home())) else 4
        _scan_for_binary(root, set(BIN_NAMES), depth, deadline, found)

    uniq: Dict[str, Path] = {}
    for p in found:
        try:
            key = str(p.resolve()).lower()
        except OSError:
            key = str(p).lower()
        uniq.setdefault(key, p)

    out = []
    for p in sorted(uniq.values(), key=_binary_score, reverse=True):
        out.append({"path": str(p), "version": "", "score": _binary_score(p)})
    return out[:12]


def _parse_cuda_archs(text: str) -> List[int]:
    """Extrahiert ggml/llama.cpp Build-Architekturen, z.B. ``ARCHS = 750;860``."""
    out: List[int] = []
    for line in (text or "").splitlines():
        low = line.lower()
        if "arch" not in low or "cuda" not in low:
            continue
        # Nur der ARCHS-Teil, damit Buildnummern/Versionszahlen nicht hineinrutschen.
        m = re.search(r"archs?\s*[=:]\s*([^|]+)", line, re.I)
        if not m:
            continue
        for token in re.findall(r"(?<!\d)(\d{2,3})(?!\d)", m.group(1)):
            n = int(token)
            if n < 100:
                n *= 10
            if 300 <= n <= 2000 and n not in out:
                out.append(n)
    return sorted(out)


def _normalize_compute_cap(value: str) -> Optional[int]:
    try:
        text = str(value).strip()
        if "." in text:
            major, minor = text.split(".", 1)
            return int(major) * 100 + int(re.sub(r"\D", "", minor)[:1] or "0") * 10
        n = int(text)
        return n * 10 if n < 100 else n
    except Exception:
        return None


def cuda_arch_compatibility(caps: Dict[str, Any], runtime: Dict[str, Any]) -> str:
    """``likely`` / ``mismatch`` / ``unknown`` anhand expliziter Build-ARCHS.

    Das ist absichtlich konservativ: ohne explizite ARCHS wird nichts blockiert.
    """
    archs = [int(x) for x in (caps.get("cuda_archs") or [])]
    devs = [_normalize_compute_cap(x) for x in (runtime.get("compute_caps") or [])]
    devs = [x for x in devs if x]
    if not archs or not devs:
        return "unknown"
    for dev in devs:
        # CUDA-Cubin-Kompatibilität innerhalb derselben Major-Generation: ein für
        # niedrigere/e gleiche Minor-Stufe gebauter Kernel kann auf einer höheren
        # Minor-Stufe derselben Major-Generation laufen.
        if not any((a // 100 == dev // 100 and a <= dev) for a in archs):
            return "mismatch"
    return "likely"


def probe_binary(path: str) -> Dict[str, Any]:
    """Version + unterstützte Flags ermitteln (macht den Start versionsfest).

    ``gpu_backend_hint`` ist absichtlich nur ein Hinweis. Ein Build kann GPU-Support
    besitzen, ohne dies in ``--version`` zu nennen. "no" wird nur gesetzt, wenn ein
    expliziter Device-Listing-Aufruf ausschließlich CPU meldet.
    """
    rc, out = run_cmd([path, "--version"], timeout=20)
    version = ""
    for line in out.splitlines():
        if "version" in line.lower() or "build" in line.lower():
            version = line.strip()
            break
    cuda_archs = _parse_cuda_archs(out)
    rc_h, help_text = run_cmd([path, "--help"], timeout=25)
    flags = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9-]*", help_text))
    fa_needs_value = False
    for line in help_text.splitlines():
        if "--flash-attn" in line:
            tail = line.split("--flash-attn", 1)[1]
            if re.match(r"\s*[\[{<]", tail) or "on|off" in tail.replace(" ", ""):
                fa_needs_value = True
            break

    gpu_hint = "unknown"
    devices_text = ""
    if "--list-devices" in flags:
        rc_d, devices_text = run_cmd([path, "--list-devices"], timeout=20)
        if rc_d == 0 and devices_text.strip():
            low = devices_text.lower()
            if any(tok in low for tok in ("cuda", "nvidia", "rocm", "hip", "vulkan", "metal", "gpu")):
                gpu_hint = "yes"
            elif "cpu" in low:
                gpu_hint = "no"
    if gpu_hint == "unknown":
        low = (out + "\n" + str(path)).lower()
        if any(tok in low for tok in ("cuda", "nvidia", "rocm", "hip", "vulkan", "metal")):
            gpu_hint = "yes"

    return {
        "path": path,
        "version": version or ("gefunden" if rc == 0 or rc_h == 0 else "unbekannt"),
        "flags": sorted(flags),
        "flash_attn_value": fa_needs_value,
        "ok": bool(flags) or rc == 0,
        "help_len": len(help_text),
        "no_kv_offload": "--no-kv-offload" in flags,
        "mtp": ("--spec-type" in flags and
                ("--spec-draft-n" in flags or "--spec-draft-n-max" in flags)),
        "split_mode": "--split-mode" in flags,
        "mtp_p_min": "--spec-draft-p-min" in flags,
        "numa": "--numa" in flags,
        "mmap_control": "--no-mmap" in flags,
        "op_offload": "--op-offload" in flags or "--no-op-offload" in flags,
        "gpu_backend_hint": gpu_hint,
        "cuda_archs": cuda_archs,
        "devices_text": devices_text[-2000:],
    }


# ---------------------------------------------------------------------------
# Modelle finden
# ---------------------------------------------------------------------------

def default_model_dirs() -> List[Path]:
    home = Path.home()
    cands = [
        home / "models", home / "Models", home / "gguf", home / "GGUF",
        home / ".cache" / "llama.cpp",
        home / ".cache" / "huggingface" / "hub",
        home / ".lmstudio" / "models",
        home / "AppData" / "Local" / "nomic.ai" / "GPT4All",
        home / "Downloads",
    ]
    if IS_WIN:
        for letter in "CDEFGH":
            root = Path("%s:\\" % letter)
            try:
                if not root.exists():
                    continue
            except OSError:
                continue
            cands += [root / "Lokal_Modelle", root / "Models", root / "models",
                      root / "gguf", root / "LLM", root / "AI" / "models"]
    else:
        cands += [Path("/opt/models"), Path("/srv/models"), Path("/mnt/models")]
    out = []
    for c in cands:
        try:
            if c.exists() and c.is_dir():
                out.append(c)
        except OSError:
            continue
    return out


def scan_models(dirs: Iterable[Path], time_budget: float = 20.0) -> List[Dict[str, Any]]:
    deadline = time.time() + time_budget
    results: Dict[str, Dict[str, Any]] = {}
    for base in dirs:
        if time.time() > deadline:
            break
        try:
            if not base.exists():
                continue
        except OSError:
            continue
        for root, dirnames, filenames in os.walk(base):
            if time.time() > deadline:
                break
            dirnames[:] = [d for d in dirnames
                           if d.lower() not in _SKIP_DIRS and not d.startswith(".")][:60]
            if root.count(os.sep) - str(base).count(os.sep) > 5:
                dirnames[:] = []
            for fn in filenames:
                if not fn.lower().endswith(".gguf"):
                    continue
                p = Path(root) / fn
                if not is_first_shard(p):
                    continue
                try:
                    size = sum(sp.stat().st_size for sp in shard_files(p))
                except OSError:
                    continue
                key = str(p).lower()
                if key not in results:
                    results[key] = {
                        "path": str(p),
                        "name": p.stem,
                        "dir": str(p.parent),
                        "size_bytes": size,
                        "shards": len(shard_files(p)),
                    }
    return sorted(results.values(), key=lambda m: m["name"].lower())


# ---------------------------------------------------------------------------
# Planer - hier fällt die eigentliche Entscheidung
# ---------------------------------------------------------------------------

def de_num(value: int) -> str:
    """Zahl mit deutschem Tausenderpunkt."""
    return "{:,}".format(int(value)).replace(",", ".")


KV_BYTES = {"f16": 2.0, "q8_0": 34.0 / 32.0, "q5_1": 24.0 / 32.0, "q4_0": 18.0 / 32.0}

MIN_GOOD_CTX = 4096   # darunter ist ein Kontextfenster im Alltag unbrauchbar

CTX_LADDER = [131072, 98304, 65536, 49152, 32768, 24576, 16384,
              12288, 8192, 6144, 4096, 3072, 2048]

PROFILES = {
    "sweetspot": {"label": "Sweetspot", "ctx_cap": 32768, "reserve_factor": 1.0,
                  "desc": "Alle Layer auf die GPU, dann so viel Kontext wie sinnvoll passt."},
    "speed":     {"label": "Maximale Geschwindigkeit", "ctx_cap": 8192, "reserve_factor": 1.0,
                  "desc": "Kurzer Kontext, dafür garantiert alles auf der GPU."},
    "context":   {"label": "Maximaler Kontext", "ctx_cap": 1_000_000, "reserve_factor": 0.9,
                  "desc": "Nutzt den vollen Trainingskontext, notfalls mit KV-Quantisierung."},
    "safe":      {"label": "Sparsam", "ctx_cap": 16384, "reserve_factor": 1.8,
                  "desc": "Größerer Sicherheitspuffer – für Rechner, die nebenbei noch anderes tun."},
}


@dataclass
class Plan:
    ngl: int = 0
    n_layer: int = 0
    ctx: int = 4096
    kv_type: str = "f16"
    threads: int = 4
    threads_batch: int = 4
    batch: int = 2048
    ubatch: int = 512
    flash_attn: bool = False
    flash_attn_explicit: bool = False
    n_cpu_moe: int = 0
    tensor_split: str = ""
    split_mode: str = ""
    main_gpu: int = 0
    parallel: int = 1
    kv_offload: bool = True
    mtp_draft: int = 0
    mtp_p_min: float = 0.0
    numa_mode: str = ""
    mmap_mode: str = ""
    repack_mode: str = ""
    op_offload: Optional[bool] = None
    auto_fit: bool = False
    fit_target_mb: int = 0
    learned: bool = False
    learned_key: str = ""
    weights_gpu_mb: float = 0.0
    weights_cpu_mb: float = 0.0
    kv_gpu_mb: float = 0.0
    kv_cpu_mb: float = 0.0
    overhead_mb: float = 0.0
    budget_mb: float = 0.0
    vram_total_mb: float = 0.0
    devices: List[Dict[str, Any]] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    mode: str = "gpu"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _compute_reserve_mb(gpu: Gpu, ubatch: int, n_embd: int, n_ff: int,
                        n_vocab: int, factor: float) -> float:
    """Backend-Kontext + Rechenpuffer + Fragmentierung."""
    backend_ctx = 400.0 if gpu.backend == "cuda" else 250.0
    act = ubatch * max(n_embd, 1) * 4 * 2 / MB
    ffn = ubatch * max(n_ff, n_embd) * 2 * 2 / MB
    logits = max(n_vocab, 32000) * 4 * 8 / MB
    compute = max(160.0, act + ffn + logits)
    frag = gpu.total_mb * 0.03
    return (backend_ctx + compute + frag) * factor


def build_plan(model: ModelInfo, hw: Hardware, profile: str = "sweetspot",
               overrides: Optional[Dict[str, Any]] = None,
               reserve_extra_mb: float = 0.0,
               caps: Optional[Dict[str, Any]] = None) -> Plan:
    """Berechnet den Speicherplan. Reine Funktion – gut testbar."""
    overrides = overrides or {}
    caps = caps or {}
    prof = PROFILES.get(profile, PROFILES["sweetspot"])
    plan = Plan()
    plan.n_layer = model.n_layer

    has_fa = caps.get("flash_attn", True)
    plan.flash_attn = bool(has_fa)

    # --- Threads -----------------------------------------------------------
    phys = max(1, hw.physical_cores or (hw.logical_cores // 2) or 4)
    gpu_mode = bool(hw.gpus)
    plan.threads = min(phys, 8) if gpu_mode else max(1, phys - (1 if phys > 8 else 0))
    plan.threads_batch = phys

    # --- Batchgrößen -----------------------------------------------------
    if gpu_mode:
        plan.batch, plan.ubatch = 2048, 512
    else:
        plan.batch, plan.ubatch = 512, 128

    layer_bytes = model.layer_bytes or []
    total_weights_mb = model.size_bytes / MB
    overhead_mb = model.overhead_bytes / MB

    # --- Budget ------------------------------------------------------------
    devices: List[Dict[str, Any]] = []
    budget_mb = 0.0
    for gpu in hw.gpus:
        reserve = _compute_reserve_mb(gpu, plan.ubatch, model.n_embd, model.n_ff,
                                      model.n_vocab, prof["reserve_factor"])
        reserve += reserve_extra_mb
        usable = max(0.0, gpu.free_mb - reserve)
        if usable < 512:
            usable = 0.0
        devices.append({"index": gpu.index, "name": gpu.name, "total_mb": gpu.total_mb,
                        "free_mb": gpu.free_mb, "reserve_mb": round(reserve, 1),
                        "usable_mb": round(usable, 1), "backend": gpu.backend,
                        "weights_mb": 0.0, "kv_mb": 0.0})
        budget_mb += usable
    plan.devices = devices
    plan.budget_mb = budget_mb
    plan.vram_total_mb = sum(g.total_mb for g in hw.gpus)

    if not hw.gpus:
        plan.mode = "cpu"
        plan.reasons.append("Keine nutzbare GPU gefunden – Modell läuft auf der CPU.")

    kv_per_token_f16 = model.kv_bytes_per_token(KV_BYTES["f16"])
    if model.recurrent and kv_per_token_f16 <= 0:
        kv_per_token_f16 = model.n_layer * model.n_embd * 4.0
    per_layer_kv_f16 = kv_per_token_f16 / max(1, model.n_layer)

    ctx_cap = min(prof["ctx_cap"], model.n_ctx_train or prof["ctx_cap"])
    if model.n_ctx_train and model.n_ctx_train < 2048:
        ctx_cap = model.n_ctx_train
    ladder = [c for c in CTX_LADDER if c <= ctx_cap] or [min(2048, ctx_cap or 2048)]

    def kv_mb(ctx: int, layers: int, kv_type: str) -> float:
        scale = KV_BYTES[kv_type] / KV_BYTES["f16"]
        return per_layer_kv_f16 * layers * ctx * scale / MB

    # ---------------- CPU-Modus -------------------------------------------
    if plan.mode == "cpu":
        ram_budget = max(1024.0, hw.ram_free_mb * 0.85 - 1024)
        plan.ngl = 0
        chosen = ladder[-1]
        for ctx in ladder:
            if total_weights_mb + kv_mb(ctx, model.n_layer, "f16") <= ram_budget:
                chosen = ctx
                break
        plan.ctx = chosen
        plan.kv_type = "f16"
        plan.flash_attn = False
        plan.weights_cpu_mb = total_weights_mb
        plan.kv_cpu_mb = kv_mb(chosen, model.n_layer, "f16")
        plan.batch, plan.ubatch = 512, 128
        plan.reasons.append("%d %s (physische Kerne), Kontext %s Token."
                            % (plan.threads, "Thread" if plan.threads == 1 else "Threads",
                               de_num(chosen)))
        if total_weights_mb > ram_budget:
            plan.warnings.append("Modell ist größer als der freie Arbeitsspeicher – es wird sehr langsam.")
        return plan

    # ---------------- GPU-Modus -------------------------------------------
    # Reihenfolge der Strategien, jeweils von der besten zur schlechtesten:
    #   1. alles auf die GPU, KV in f16
    #   2. alles auf die GPU, KV quantisiert     (minimaler Qualitätsverlust)
    #   3. MoE: nur die Expertengewichte auf die CPU  (Attention bleibt schnell)
    #   4. ganze Layer auf die CPU                    (kostet am meisten Tempo)
    # Erst wenn keine Strategie mit brauchbarem Kontext klappt, wird der
    # Kontext unter MIN_GOOD_CTX gesenkt. Ein 2048-Token-Fenster ist im Alltag
    # unbrauchbar - dann lieber Layer auslagern.
    kv_alt = "q8_0" if has_fa else "f16"

    def full_fit(lad: List[int], kv_type: str) -> Optional[int]:
        for ctx in lad:
            if total_weights_mb + kv_mb(ctx, model.n_layer, kv_type) <= budget_mb:
                return ctx
        return None

    def moe_fit(lad: List[int], kv_type: str) -> Optional[Tuple[int, int, float]]:
        if not (model.is_moe and caps.get("n_cpu_moe", False)):
            return None
        for ctx in lad:
            need = total_weights_mb + kv_mb(ctx, model.n_layer, kv_type)
            moved, n_cpu = 0.0, 0
            # llama.cpp legt die Experten der ERSTEN N Layer auf die CPU
            for i in range(model.n_layer):
                if need - moved <= budget_mb:
                    break
                if model.expert_bytes[i] <= 0:
                    continue
                moved += model.expert_bytes[i] / MB
                n_cpu = i + 1
            if need - moved <= budget_mb and n_cpu < model.n_layer:
                return ctx, n_cpu, moved
        return None

    def partial_fit(lad: List[int], kv_type: str) -> Optional[Tuple[int, int]]:
        best_ngl, best_ctx = 0, lad[-1]
        scale = KV_BYTES[kv_type] / KV_BYTES["f16"]
        for ctx in lad:
            used, ngl = 0.0, 0
            # llama.cpp lädt die letzten N Layer auf die GPU
            for i in range(model.n_layer - 1, -1, -1):
                cost = layer_bytes[i] / MB + per_layer_kv_f16 * ctx * scale / MB
                if used + cost > budget_mb:
                    break
                used += cost
                ngl += 1
            if ngl > best_ngl:
                best_ngl, best_ctx = ngl, ctx
            if ngl >= model.n_layer:
                break
        return (best_ngl, best_ctx) if best_ngl > 0 else None

    for floor in (MIN_GOOD_CTX, 0):
        lad = [c for c in ladder if c >= floor]
        if not lad:
            continue

        ctx_hit = full_fit(lad, "f16")
        if ctx_hit is not None:
            plan.ngl = model.n_layer + 1      # +1 = Output-Layer mit auf die GPU
            plan.ctx = ctx_hit
            plan.kv_type = "f16"
            plan.weights_gpu_mb = total_weights_mb
            plan.kv_gpu_mb = kv_mb(ctx_hit, model.n_layer, "f16")
            plan.reasons.append(
                "Alle %d Layer passen in den VRAM: %.1f GB Gewichte plus %.1f GB "
                "KV-Cache für %s Token." % (model.n_layer, total_weights_mb / 1024,
                                            plan.kv_gpu_mb / 1024, de_num(ctx_hit)))
            _finish_gpu(plan, model, hw, devices, has_fa)
            return plan

        if has_fa:
            ctx_hit = full_fit(lad, "q8_0")
            if ctx_hit is not None:
                plan.ngl = model.n_layer + 1
                plan.ctx = ctx_hit
                plan.kv_type = "q8_0"
                plan.weights_gpu_mb = total_weights_mb
                plan.kv_gpu_mb = kv_mb(ctx_hit, model.n_layer, "q8_0")
                plan.reasons.append(
                    "KV-Cache auf q8_0 quantisiert - dadurch bleiben alle %d Layer "
                    "auf der GPU, was deutlich mehr bringt als der minimale "
                    "Qualitätsverlust kostet." % model.n_layer)
                _finish_gpu(plan, model, hw, devices, has_fa)
                return plan

        # llama.cpp kann den KV-Cache im Host-RAM halten. Das ist kein pauschaler
        # Geschwindigkeitsgewinn, aber im Max-Context-Profil eine echte Kapazitätsoption:
        # die Gewichte bleiben auf der GPU, statt ganze Layer auf die CPU zu schieben.
        # Der Autotuner kann später messen, ob diese Strategie auf der konkreten
        # Maschine sinnvoll ist.
        if (profile == "context" and caps.get("no_kv_offload", False) and
                total_weights_mb <= budget_mb):
            ram_budget = max(1024.0, hw.ram_free_mb * 0.80 - 1024.0)
            for ctx in lad:
                host_kv = kv_mb(ctx, model.n_layer, "q8_0" if has_fa else "f16")
                if host_kv <= ram_budget:
                    plan.ngl = model.n_layer + 1
                    plan.ctx = ctx
                    plan.kv_type = "q8_0" if has_fa else "f16"
                    plan.kv_offload = False
                    plan.weights_gpu_mb = total_weights_mb
                    plan.kv_cpu_mb = host_kv
                    plan.mode = "gpu-host-kv"
                    plan.reasons.append(
                        "Max-Context: Gewichte bleiben vollständig auf der GPU; "
                        "der KV-Cache liegt mit --no-kv-offload im RAM.")
                    plan.warnings.append(
                        "Host-KV erhöht die mögliche Kontextgröße, kann aber Decode-Tempo kosten. "
                        "Mit Auto-Tuning lässt sich der reale Sweetspot messen.")
                    _finish_gpu(plan, model, hw, devices, has_fa)
                    return plan

        hit = moe_fit(lad, kv_alt)
        if hit is not None:
            ctx_hit, n_cpu, moved = hit
            plan.ngl = model.n_layer + 1
            plan.n_cpu_moe = n_cpu
            plan.ctx = ctx_hit
            plan.kv_type = kv_alt
            plan.weights_gpu_mb = total_weights_mb - moved
            plan.weights_cpu_mb = moved
            plan.kv_gpu_mb = kv_mb(ctx_hit, model.n_layer, kv_alt)
            plan.reasons.append(
                "Mixture-of-Experts: Attention aller %d Layer bleibt auf der GPU, "
                "die Expertengewichte von %d Layern (%.1f GB) rechnet die CPU. "
                "Das ist schneller, als ganze Layer auszulagern." %
                (model.n_layer, n_cpu, moved / 1024))
            _finish_gpu(plan, model, hw, devices, has_fa)
            return plan

        hit = partial_fit(lad, kv_alt)
        if hit is not None:
            best_ngl, best_ctx = hit
            plan.ngl = best_ngl
            plan.ctx = best_ctx
            plan.kv_type = kv_alt
            gpu_weights = sum(layer_bytes[model.n_layer - best_ngl:]) / MB
            plan.weights_gpu_mb = gpu_weights
            plan.weights_cpu_mb = max(0.0, total_weights_mb - gpu_weights)
            plan.kv_gpu_mb = kv_mb(best_ctx, best_ngl, kv_alt)
            plan.kv_cpu_mb = kv_mb(best_ctx, model.n_layer - best_ngl, "f16")
            plan.mode = "hybrid"
            plan.threads = max(1, phys - (1 if phys > 8 else 0))
            plan.reasons.append(
                "Modell ist größer als der freie VRAM: %d von %d Layern liegen "
                "auf der GPU, der Rest auf der CPU. Kontext %s Token."
                % (best_ngl, model.n_layer, de_num(best_ctx)))
            plan.warnings.append(
                "Teilweise Auslagerung kostet spürbar Tempo. Ein kleineres Quant "
                "wäre hier die wirksamste Verbesserung.")
            _finish_gpu(plan, model, hw, devices, has_fa)
            return plan

    # Nicht einmal ein einzelner Layer passt.
    plan.mode = "cpu"
    plan.ngl = 0
    plan.ctx = ladder[-1]
    plan.kv_type = "f16"
    plan.flash_attn = False
    plan.weights_cpu_mb = total_weights_mb
    plan.kv_cpu_mb = kv_mb(plan.ctx, model.n_layer, "f16")
    plan.threads = max(1, phys - (1 if phys > 8 else 0))
    plan.reasons.append("Selbst ein einzelner Layer passt nicht in den freien VRAM - "
                        "das Modell läuft komplett auf der CPU.")
    plan.warnings.append("Ein kleineres Quant oder ein kleineres Modell wäre hier "
                         "die richtige Wahl.")
    _finish_gpu(plan, model, hw, devices, False)
    return plan


def _finish_gpu(plan: Plan, model: ModelInfo, hw: Hardware,
                devices: List[Dict[str, Any]], has_fa: bool) -> None:
    """Verteilung auf mehrere GPUs + Feinschliff."""
    usable = [d["usable_mb"] for d in devices]
    total_usable = sum(usable) or 1.0
    load = plan.weights_gpu_mb + plan.kv_gpu_mb
    for d, u in zip(devices, usable):
        share = u / total_usable
        d["weights_mb"] = round(plan.weights_gpu_mb * share, 1)
        d["kv_mb"] = round(plan.kv_gpu_mb * share, 1)
        d["used_mb"] = round(load * share, 1)

    if len(devices) > 1:
        parts = [max(0.0, u / total_usable) for u in usable]
        plan.tensor_split = ",".join("%.3f" % p for p in parts)
        biggest = max(range(len(usable)), key=lambda i: usable[i])
        plan.main_gpu = devices[biggest]["index"]
        plan.reasons.append(
            "%d GPUs erkannt – Layer werden im Verhältnis %s verteilt (nach freiem VRAM)."
            % (len(devices), plan.tensor_split))

    if has_fa:
        plan.reasons.append("Flash Attention aktiv.")
    if plan.kv_type != "f16":
        plan.reasons.append("KV-Cache-Typ: %s." % plan.kv_type)
    if model.n_ctx_train and plan.ctx >= model.n_ctx_train:
        plan.reasons.append("Kontext entspricht dem Trainingsmaximum des Modells (%s Token)."
                            % de_num(model.n_ctx_train))
    plan.overhead_mb = sum(d["reserve_mb"] for d in devices)


# ---------------------------------------------------------------------------
# Kommandozeile bauen
# ---------------------------------------------------------------------------

def build_command(binary: str, model: ModelInfo, plan: Plan, port: int,
                  caps: Dict[str, Any], host: str = "127.0.0.1",
                  jinja: bool = True, extra: str = "") -> List[str]:
    flags = set(caps.get("flags") or [])

    def has(flag: str) -> bool:
        return (not flags) or (flag in flags)

    args: List[str] = [binary, "-m", model.path, "--host", host, "--port", str(port)]
    args += ["-c", str(plan.ctx)]
    if not (plan.auto_fit and has("--fit")):
        args += ["-ngl", str(plan.ngl)]
    else:
        args += ["--fit", "on"]
        if plan.fit_target_mb and has("--fit-target"):
            args += ["--fit-target", str(plan.fit_target_mb)]
        if has("--fit-ctx"):
            args += ["--fit-ctx", str(plan.ctx)]
    if has("--threads"):
        args += ["-t", str(plan.threads)]
    if has("--threads-batch"):
        args += ["-tb", str(plan.threads_batch)]
    if has("--batch-size"):
        args += ["-b", str(plan.batch)]
    if has("--ubatch-size"):
        args += ["-ub", str(plan.ubatch)]
    if has("--flash-attn"):
        if plan.flash_attn_explicit and caps.get("flash_attn_value"):
            args += ["--flash-attn", "on" if plan.flash_attn else "off"]
        elif plan.flash_attn:
            if caps.get("flash_attn_value"):
                args += ["--flash-attn", "on"]
            else:
                args += ["--flash-attn"]
    if plan.kv_type != "f16" and has("--cache-type-k"):
        args += ["-ctk", plan.kv_type, "-ctv", plan.kv_type]
    if (not plan.kv_offload) and has("--no-kv-offload"):
        args += ["--no-kv-offload"]
    if plan.mtp_draft > 0 and has("--spec-type"):
        args += ["--spec-type", "draft-mtp"]
        if has("--spec-draft-n"):
            args += ["--spec-draft-n", str(plan.mtp_draft)]
        elif has("--spec-draft-n-max"):
            args += ["--spec-draft-n-max", str(plan.mtp_draft)]
        if plan.mtp_p_min > 0 and has("--spec-draft-p-min"):
            args += ["--spec-draft-p-min", ("%.2f" % plan.mtp_p_min).rstrip("0").rstrip(".")]
    if (not plan.auto_fit) and plan.n_cpu_moe and has("--n-cpu-moe"):
        args += ["--n-cpu-moe", str(plan.n_cpu_moe)]
    if plan.split_mode and has("--split-mode"):
        args += ["--split-mode", plan.split_mode]
    if plan.numa_mode and has("--numa"):
        args += ["--numa", plan.numa_mode]
    if plan.mmap_mode == "off" and has("--no-mmap"):
        args += ["--no-mmap"]
    elif plan.mmap_mode == "on" and has("--mmap"):
        args += ["--mmap"]
    if plan.repack_mode == "off" and has("--no-repack"):
        args += ["--no-repack"]
    elif plan.repack_mode == "on" and has("--repack"):
        args += ["--repack"]
    if plan.op_offload is not None:
        if plan.op_offload and has("--op-offload"):
            args += ["--op-offload"]
        elif (not plan.op_offload) and has("--no-op-offload"):
            args += ["--no-op-offload"]
    if (not plan.auto_fit) and plan.tensor_split and has("--tensor-split"):
        args += ["--tensor-split", plan.tensor_split]
        if has("--main-gpu"):
            args += ["--main-gpu", str(plan.main_gpu)]
    if has("--parallel"):
        args += ["--parallel", str(plan.parallel)]
    if jinja and model.has_chat_template and has("--jinja"):
        args += ["--jinja"]
    if has("--alias"):
        args += ["--alias", Path(model.path).stem]
    if extra.strip():
        args += _split_args(extra)
    return args


def _split_args(text: str) -> List[str]:
    import shlex
    try:
        return shlex.split(text, posix=not IS_WIN)
    except ValueError:
        return text.split()


def quote_for_shell(args: List[str]) -> str:
    import shlex
    out = []
    for a in args:
        if not IS_WIN:
            out.append(shlex.quote(a))
        elif a and (" " in a or '"' in a):
            out.append('"%s"' % a.replace('"', '\\"'))
        else:
            out.append(a or '""')
    return " ".join(out)



# ---------------------------------------------------------------------------
# Adaptive Tuning – reale Messung statt statischer Vermutung
# ---------------------------------------------------------------------------

def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def hardware_fingerprint(hw: Hardware) -> str:
    parts = [hw.cpu_name, str(hw.physical_cores), str(getattr(hw, "cpu_sockets", 1)), str(int(hw.ram_total_mb))]
    for g in hw.gpus:
        parts += [str(g.index), g.name, str(int(g.total_mb)), g.backend]
    return _sha16("|".join(parts))


def legacy_model_fingerprint_v12(model: ModelInfo) -> str:
    """v1.2.x-Schlüssel, damit bereits gemessene Profile nicht verloren gehen."""
    try:
        st = Path(model.path).stat()
        stamp = "%d|%d" % (st.st_size, int(st.st_mtime))
    except OSError:
        stamp = str(model.size_bytes)
    return _sha16("|".join([model.path, stamp, model.arch, model.quant,
                              str(model.n_layer), str(model.n_ctx_train)]))


def _sampled_model_content_signature(model: ModelInfo) -> str:
    """Schnelle, pfadunabhängige Modell-ID.

    Liest pro GGUF-Shard nur Anfang und Ende statt dutzende Gigabyte zu hashen.
    Größe + Stichproben + Architekturmerkmale ergeben eine stabile Identität, auch
    wenn dasselbe Modell in einen anderen Ordner verschoben wird.
    """
    cache = dict(CONFIG.get("model_signature_cache") or {})
    try:
        parts = shard_files(Path(model.path))
    except Exception:
        parts = [Path(model.path)]
    cache_key_parts: List[str] = []
    for part in parts:
        try:
            st = part.stat()
            cache_key_parts.append("%s|%d|%d" % (str(part.resolve()), st.st_size, int(st.st_mtime)))
        except OSError:
            cache_key_parts.append(str(part))
    cache_key = _sha16("||".join(cache_key_parts))
    hit = cache.get(cache_key)
    if isinstance(hit, str) and hit:
        return hit
    h = hashlib.sha256()
    sample = 256 * 1024
    any_bytes = False
    for part in parts:
        try:
            st = part.stat()
            h.update(struct.pack("<Q", int(st.st_size)))
            with part.open("rb") as fh:
                head = fh.read(sample)
                h.update(head); any_bytes = any_bytes or bool(head)
                if st.st_size > sample * 3:
                    fh.seek(max(0, st.st_size // 2 - sample // 2))
                    middle = fh.read(sample)
                    h.update(middle); any_bytes = any_bytes or bool(middle)
                if st.st_size > sample:
                    fh.seek(max(0, st.st_size - sample))
                    tail = fh.read(sample)
                    h.update(tail); any_bytes = any_bytes or bool(tail)
        except OSError:
            continue
    if not any_bytes:
        h.update(str(model.size_bytes).encode())
        h.update(model.name.encode("utf-8", errors="replace"))
    sig = h.hexdigest()[:24]
    cache[cache_key] = sig
    if len(cache) > 300:
        # Cache ist nur Beschleunigung; bei Überlauf gefahrlos neu beginnen.
        cache = {cache_key: sig}
    CONFIG.set("model_signature_cache", cache)
    CONFIG.save()
    return sig


def model_fingerprint(model: ModelInfo) -> str:
    return _sha16("|".join([_sampled_model_content_signature(model), model.arch, model.quant,
                              str(model.size_bytes), str(model.n_layer), str(model.n_ctx_train),
                              str(model.n_expert), str(model.mtp_layers)]))


def build_fingerprint(caps: Dict[str, Any]) -> str:
    path = str(caps.get("path") or "")
    try:
        st = Path(path).stat()
        stamp = "%d|%d" % (st.st_size, int(st.st_mtime))
    except OSError:
        stamp = ""
    return _sha16("|".join([path, stamp, str(caps.get("version") or "")]))


def binary_file_fingerprint(path: str) -> str:
    """Ändert sich automatisch, wenn ein llama-server-Binary ersetzt/neu gebaut wird."""
    try:
        p = Path(path)
        st = p.stat()
        stamp = "%d|%d" % (st.st_size, int(st.st_mtime))
        return _sha16("|".join([str(p.resolve()).lower(), stamp]))
    except OSError:
        return _sha16(str(path).lower())


_NVIDIA_RUNTIME_CACHE: Dict[str, Any] = {"time": 0.0, "value": None}


def nvidia_runtime_info(force: bool = False) -> Dict[str, Any]:
    """Treiber-/CUDA-API-Info für Diagnose. Keine Toolkit-Version wird erfunden.

    ``nvidia-smi`` wird kurz gecacht, weil die Binary-Suche denselben Zustand
    mehrfach abfragt.
    """
    now = time.time()
    cached = _NVIDIA_RUNTIME_CACHE.get("value")
    if not force and isinstance(cached, dict) and now - float(_NVIDIA_RUNTIME_CACHE.get("time") or 0) < 10.0:
        return copy.deepcopy(cached)
    exe = shutil.which("nvidia-smi")
    if not exe and IS_WIN:
        cand = Path(os.environ.get("SystemRoot", "C:\\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.exists() else None
    if not exe:
        result = {"available": False, "driver": "", "cuda_api": "", "compute_caps": []}
        _NVIDIA_RUNTIME_CACHE.update(time=now, value=result)
        return copy.deepcopy(result)
    driver = ""
    compute_caps: List[str] = []
    rc, out = run_cmd([exe, "--query-gpu=driver_version,compute_cap",
                       "--format=csv,noheader,nounits"], timeout=12)
    if rc == 0:
        for line in out.splitlines():
            cells = [c.strip() for c in line.split(",")]
            if cells:
                driver = driver or cells[0]
            if len(cells) > 1 and cells[1]:
                compute_caps.append(cells[1])
    if not driver:
        rc2, out2 = run_cmd([exe, "--query-gpu=driver_version",
                             "--format=csv,noheader,nounits"], timeout=8)
        if rc2 == 0 and out2.strip():
            driver = out2.splitlines()[0].strip()
    rc3, banner = run_cmd([exe], timeout=8)
    cuda_api = ""
    if rc3 == 0:
        m = re.search(r"CUDA Version:\s*([0-9.]+)", banner, re.I)
        if m:
            cuda_api = m.group(1)
    result = {"available": True, "driver": driver, "cuda_api": cuda_api,
              "compute_caps": compute_caps}
    _NVIDIA_RUNTIME_CACHE.update(time=now, value=result)
    return copy.deepcopy(result)


def _driver_signature() -> str:
    info = nvidia_runtime_info()
    return str(info.get("driver") or "none")


def binary_failure_key(path: str, hw: Optional[Hardware]) -> str:
    hw_key = hardware_fingerprint(hw) if hw else "nohw"
    return "%s:%s:%s" % (hw_key, _driver_signature(), binary_file_fingerprint(path))


def known_binary_failure(path: str, hw: Optional[Hardware]) -> Optional[Dict[str, Any]]:
    failures = CONFIG.get("binary_failures") or {}
    item = failures.get(binary_failure_key(path, hw)) if isinstance(failures, dict) else None
    return copy.deepcopy(item) if isinstance(item, dict) else None


def remember_binary_failure(path: str, hw: Optional[Hardware], diagnosis: Dict[str, Any],
                            caps: Optional[Dict[str, Any]] = None) -> None:
    failures = dict(CONFIG.get("binary_failures") or {})
    key = binary_failure_key(path, hw)
    failures[key] = {
        "time": time.time(), "path": path,
        "reason": diagnosis.get("kind", "runtime"),
        "message": diagnosis.get("message", ""),
        "version": (caps or {}).get("version", ""),
        "driver": _driver_signature(),
    }
    if len(failures) > 60:
        oldest = sorted(failures.items(), key=lambda kv: kv[1].get("time", 0))
        for old_key, _ in oldest[:len(failures) - 40]:
            failures.pop(old_key, None)
    CONFIG.set("binary_failures", failures)
    CONFIG.save()


def known_binary_quirks(path: str, hw: Optional[Hardware]) -> Dict[str, Any]:
    quirks = CONFIG.get("binary_quirks") or {}
    item = quirks.get(binary_failure_key(path, hw)) if isinstance(quirks, dict) else None
    return copy.deepcopy(item) if isinstance(item, dict) else {}


def remember_binary_quirk(path: str, hw: Optional[Hardware], name: str, value: Any = True) -> None:
    quirks = dict(CONFIG.get("binary_quirks") or {})
    key = binary_failure_key(path, hw)
    item = dict(quirks.get(key) or {})
    item[name] = value
    item["time"] = time.time()
    item["path"] = path
    quirks[key] = item
    if len(quirks) > 80:
        oldest = sorted(quirks.items(), key=lambda kv: kv[1].get("time", 0))
        for old_key, _ in oldest[:len(quirks) - 60]:
            quirks.pop(old_key, None)
    CONFIG.set("binary_quirks", quirks)
    CONFIG.save()


CUDA_TOOLCHAIN_PATTERNS = re.compile(
    r"(provided PTX was compiled with an unsupported toolchain|unsupported PTX version|"
    r"CUDA_ERROR_UNSUPPORTED_PTX_VERSION|the provided ptx was compiled with an unsupported toolchain)",
    re.I)
CUDA_ARCH_PATTERNS = re.compile(
    r"(no kernel image is available for execution on the device|invalid device function|"
    r"unsupported gpu architecture|does not have a suitable kernel image)", re.I)
CUDA_DRIVER_PATTERNS = re.compile(
    r"(CUDA driver version is insufficient|system has unsupported display driver|"
    r"initialization error.*cuda|failed to initialize CUDA)", re.I)


def classify_runtime_failure(text: str) -> Dict[str, Any]:
    """Erkennt nur belastbare Runtime-Klassen; keine Spekulation über exakte Toolkit-Versionen."""
    if CUDA_TOOLCHAIN_PATTERNS.search(text or ""):
        return {
            "kind": "cuda_ptx_toolchain",
            "message": ("CUDA/PTX-Build inkompatibel: Der verwendete llama-server enthält PTX, "
                        "das der aktuell installierte NVIDIA-Treiber nicht akzeptiert."),
        }
    if CUDA_ARCH_PATTERNS.search(text or ""):
        return {
            "kind": "cuda_architecture",
            "message": ("CUDA-Kernel passt nicht zur GPU-Architektur. Es wird ein anderer "
                        "llama.cpp-CUDA-Build benötigt."),
        }
    if CUDA_DRIVER_PATTERNS.search(text or ""):
        return {
            "kind": "cuda_driver",
            "message": ("CUDA konnte mit diesem llama-server/Treiber nicht initialisiert werden. "
                        "Autopilot versucht einen anderen GPU-Build."),
        }
    return {"kind": "", "message": ""}


def tuning_key(model: ModelInfo, hw: Hardware, caps: Dict[str, Any], profile: str) -> str:
    return "%s:%s:%s:%s" % (hardware_fingerprint(hw), model_fingerprint(model),
                              build_fingerprint(caps), profile)


def context_tuning_key(model: ModelInfo, hw: Hardware, caps: Dict[str, Any],
                       profile: str, ctx: int) -> str:
    """Kontextgrößenabhängiger Profil-Schlüssel ab v1.3.2."""
    return "%s:ctx=%d" % (tuning_key(model, hw, caps, profile), int(ctx))


def _entry_context(item: Optional[Dict[str, Any]]) -> int:
    if not isinstance(item, dict):
        return 0
    try:
        if int(item.get("context_size") or 0) > 0:
            return int(item["context_size"])
    except Exception:
        pass
    ov = item.get("overrides") if isinstance(item.get("overrides"), dict) else {}
    try:
        if int(ov.get("ctx") or 0) > 0:
            return int(ov["ctx"])
    except Exception:
        pass
    for r in item.get("results") or []:
        if isinstance(r, dict):
            try:
                if int(r.get("ctx") or 0) > 0:
                    return int(r["ctx"])
            except Exception:
                pass
    return 0


def legacy_tuning_key_v12(model: ModelInfo, hw: Hardware, caps: Dict[str, Any], profile: str) -> str:
    return "%s:%s:%s:%s" % (hardware_fingerprint(hw), legacy_model_fingerprint_v12(model),
                              build_fingerprint(caps), profile)


class TuningProfileStore:
    def __init__(self) -> None:
        self.path = config_dir() / "tuning_profiles.json"
        self.lock = threading.Lock()
        self.data: Dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self.data = raw
        except Exception:
            self.data = {}

    def save(self) -> None:
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        item = self.data.get(key)
        return copy.deepcopy(item) if isinstance(item, dict) else None

    def get_current(self, model: ModelInfo, hw: Hardware, caps: Dict[str, Any],
                    profile: str, migrate_legacy: bool = True) -> Optional[Dict[str, Any]]:
        """Exaktes Profil für Modell + Hardware + llama.cpp-Build.

        v1.3 nutzt eine pfadunabhängige Modell-ID. Bereits unter v1.2.x gemessene
        Profile werden beim ersten Zugriff automatisch auf den neuen Schlüssel kopiert.
        """
        key = tuning_key(model, hw, caps, profile)
        item = self.get(key)
        if item:
            return item
        if migrate_legacy:
            legacy_key = legacy_tuning_key_v12(model, hw, caps, profile)
            legacy = self.get(legacy_key)
            if legacy:
                migrated = copy.deepcopy(legacy)
                migrated["migrated_from"] = "v1.2.x"
                migrated["model_fingerprint"] = model_fingerprint(model)
                migrated["hardware_fingerprint"] = hardware_fingerprint(hw)
                migrated["build_fingerprint"] = build_fingerprint(caps)
                migrated.setdefault("tuning_schema", 1)
                self.put(key, migrated)
                return migrated
        return None

    def get_context_current(self, model: ModelInfo, hw: Hardware, caps: Dict[str, Any],
                            profile: str, ctx: int, migrate_legacy: bool = True) -> Optional[Dict[str, Any]]:
        ctx = int(ctx)
        key = context_tuning_key(model, hw, caps, profile, ctx)
        item = self.get(key)
        if item:
            return item
        if migrate_legacy:
            legacy = self.get_current(model, hw, caps, profile, migrate_legacy=True)
            if legacy and _entry_context(legacy) == ctx:
                migrated = copy.deepcopy(legacy)
                migrated["context_size"] = ctx
                migrated["tuning_schema"] = max(4, int(migrated.get("tuning_schema") or 0))
                migrated["migrated_context_profile"] = True
                ov = dict(migrated.get("overrides") or {})
                ov["ctx"] = ctx
                migrated["overrides"] = ov
                self.put(key, migrated)
                return migrated
        return None

    def context_profiles(self, model: ModelInfo, hw: Hardware, caps: Dict[str, Any],
                         profile: str) -> List[Dict[str, Any]]:
        mf, hf, bf = model_fingerprint(model), hardware_fingerprint(hw), build_fingerprint(caps)
        out: List[Dict[str, Any]] = []
        for item in self.data.values():
            if not isinstance(item, dict):
                continue
            if item.get("profile") != profile:
                continue
            if item.get("model_fingerprint") != mf or item.get("hardware_fingerprint") != hf:
                continue
            if item.get("build_fingerprint") != bf:
                continue
            # Ein altes v1.3.0/v1.3.1-Einzelprofil kann zwar einen ctx-Override
            # enthalten, ist aber noch keine gelernte Kontextkurve. Es bleibt als
            # Seed wertvoll, darf jedoch die einmalige v1.3.2-Kurvenmessung nicht
            # fälschlich als bereits erledigt markieren.
            explicit_ctx = int(item.get("context_size") or 0) if str(item.get("context_size") or "").isdigit() else 0
            schema = int(item.get("tuning_schema") or 0)
            if explicit_ctx <= 0 and schema < 4:
                continue
            ctx = explicit_ctx or _entry_context(item)
            if ctx <= 0:
                continue
            row = copy.deepcopy(item); row["context_size"] = ctx
            out.append(row)
        out.sort(key=lambda x: int(x.get("context_size") or 0))
        return out

    def best_for_required_context(self, model: ModelInfo, hw: Hardware, caps: Dict[str, Any],
                                  profile: str, required_ctx: int) -> Optional[Dict[str, Any]]:
        profiles = self.context_profiles(model, hw, caps, profile)
        if not profiles:
            return None
        required_ctx = max(1, int(required_ctx))
        enough = [p for p in profiles if int(p.get("context_size") or 0) >= required_ctx]
        if enough:
            # kleinstes ausreichend großes Fenster; innerhalb gleicher Größe höchste reale TPS
            min_ctx = min(int(p.get("context_size") or 0) for p in enough)
            same = [p for p in enough if int(p.get("context_size") or 0) == min_ctx]
            return max(same, key=lambda x: float(x.get("runtime_decode_tps") or x.get("decode_tps") or 0.0))
        # Nie still ein zu kleines Profil als "passend" deklarieren. Der Guardian
        # kann dann bewusst auf das größte Profil gehen (Reserve knapp) oder eine
        # Eingabe, die selbst das Maximum überschreitet, explizit ablehnen.
        return None

    def nearest_context_seed(self, model: ModelInfo, hw: Hardware, caps: Dict[str, Any],
                             profile: str, ctx: int) -> Optional[Dict[str, Any]]:
        profiles = self.context_profiles(model, hw, caps, profile)
        if not profiles:
            # Ein v1.3.0/v1.3.1-Einzelprofil desselben Builds ist ein besonders
            # guter Startwert für die erste v1.3.2-Kontextkurve, aber kein Beweis,
            # dass die Kurve bereits gemessen wurde. Erst danach auf ältere Builds.
            current = self.get_current(model, hw, caps, profile, migrate_legacy=True)
            return current or self.find_seed(model, hw, caps, profile)
        return min(profiles, key=lambda x: abs(int(x.get("context_size") or 0) - int(ctx)))

    def update_runtime_sample(self, model: ModelInfo, hw: Hardware, caps: Dict[str, Any],
                              profile: str, ctx: int, decode_tps: float, prompt_tps: float = 0.0,
                              input_tokens: int = 0, output_tokens: int = 0) -> None:
        key = context_tuning_key(model, hw, caps, profile, int(ctx))
        item = self.get(key)
        if not item:
            return
        samples = list(item.get("runtime_samples") or [])
        samples.append({"time": time.time(), "decode_tps": round(float(decode_tps or 0), 3),
                        "prompt_tps": round(float(prompt_tps or 0), 3),
                        "input_tokens": int(input_tokens or 0), "output_tokens": int(output_tokens or 0)})
        samples = samples[-64:]
        vals = [float(x.get("decode_tps") or 0) for x in samples if float(x.get("decode_tps") or 0) > 0]
        if vals:
            item["runtime_decode_tps"] = round(statistics.median(vals[-15:]), 3)
        item["runtime_samples"] = samples
        item["runtime_last_seen"] = time.time()
        self.put(key, item)

    def adaptive_output_reserve(self, model: ModelInfo, hw: Hardware, caps: Dict[str, Any],
                                profile: str, base_reserve: int) -> int:
        """Lernt aus echten Antwortlängen eine vorsichtige zukünftige Reserve.

        Die Konfiguration bleibt die harte Untergrenze. Erst ab mehreren realen
        Antworten wird das 90%-Quantil der jüngsten Ausgabelängen mit Puffer
        verwendet. So zwingt ein einzelner Ausreißer nicht dauerhaft riesige
        Kontexte, lange reale Antworten verschieben den Startpunkt aber rechtzeitig.
        """
        base = max(1024, int(base_reserve or 8192))
        lengths: List[int] = []
        for prof in self.context_profiles(model, hw, caps, profile):
            for row in (prof.get("runtime_samples") or [])[-24:]:
                try:
                    n = int(row.get("output_tokens") or 0)
                except Exception:
                    n = 0
                if n > 0:
                    lengths.append(n)
        if len(lengths) < 3:
            return base
        lengths = sorted(lengths[-96:])
        idx = min(len(lengths) - 1, max(0, int(math.ceil(len(lengths) * 0.90)) - 1))
        learned = int(lengths[idx] * 1.35) + 512
        train = int(model.n_ctx_train or 262144)
        return max(base, min(max(base, train // 2), learned))

    def find_seed(self, model: ModelInfo, hw: Hardware, caps: Dict[str, Any],
                  profile: str) -> Optional[Dict[str, Any]]:
        """Bestes älteres Profil desselben Modells/Hardware als Startwert nach Buildwechsel."""
        mf = model_fingerprint(model)
        hf = hardware_fingerprint(hw)
        bf = build_fingerprint(caps)
        candidates: List[Dict[str, Any]] = []
        for item in self.data.values():
            if not isinstance(item, dict):
                continue
            if item.get("profile") != profile:
                continue
            if item.get("model_fingerprint") != mf or item.get("hardware_fingerprint") != hf:
                continue
            if item.get("build_fingerprint") == bf:
                continue
            if not isinstance(item.get("overrides"), dict):
                continue
            candidates.append(item)
        if not candidates:
            return None
        candidates.sort(key=lambda x: (float(x.get("decode_tps") or 0), float(x.get("created_at") or 0)), reverse=True)
        return copy.deepcopy(candidates[0])

    def put(self, key: str, item: Dict[str, Any]) -> None:
        self.data[key] = copy.deepcopy(item)
        if len(self.data) > 1200:
            oldest = sorted(self.data.items(), key=lambda kv: kv[1].get("created_at", 0))
            for k, _ in oldest[:len(self.data) - 1000]:
                self.data.pop(k, None)
        self.save()

    def delete(self, key: str) -> bool:
        if key not in self.data:
            return False
        self.data.pop(key, None)
        self.save()
        return True

    def delete_model_profiles(self, model: ModelInfo, hw: Hardware, caps: Dict[str, Any],
                              profile: str) -> int:
        mf, hf, bf = model_fingerprint(model), hardware_fingerprint(hw), build_fingerprint(caps)
        doomed = []
        for k, item in self.data.items():
            if not isinstance(item, dict):
                continue
            if item.get("profile") == profile and item.get("model_fingerprint") == mf and \
                    item.get("hardware_fingerprint") == hf and item.get("build_fingerprint") == bf:
                doomed.append(k)
        for k in doomed:
            self.data.pop(k, None)
        if doomed:
            self.save()
        return len(doomed)


TUNING_PROFILES = TuningProfileStore()


def _kv_mb_for_plan(model: ModelInfo, ctx: int, kv_type: str, layers: Optional[int] = None) -> float:
    layers = model.n_layer if layers is None else max(0, layers)
    if model.n_layer <= 0:
        return 0.0
    f16 = model.kv_bytes_per_token(KV_BYTES["f16"])
    if model.recurrent and f16 <= 0:
        f16 = model.n_layer * model.n_embd * 4.0
    per_layer = f16 / max(1, model.n_layer)
    return per_layer * layers * ctx * (KV_BYTES[kv_type] / KV_BYTES["f16"]) / MB


def apply_tuning_overrides(plan: Plan, model: ModelInfo, hw: Hardware,
                           overrides: Dict[str, Any], key: str = "") -> Plan:
    """Wendet nur gemessene, sichere Laufzeitparameter auf einen frischen Plan an."""
    if not isinstance(overrides, dict):
        return plan
    if "ubatch" in overrides:
        plan.ubatch = max(16, min(4096, int(overrides["ubatch"])))
    if "batch" in overrides:
        plan.batch = max(plan.ubatch, min(8192, int(overrides["batch"])))
    if "threads" in overrides:
        plan.threads = max(1, min(512, int(overrides["threads"])))
    if "threads_batch" in overrides:
        plan.threads_batch = max(1, min(512, int(overrides["threads_batch"])))
    if "ngl" in overrides:
        plan.ngl = max(0, min(model.n_layer + 1, int(overrides["ngl"])))
    if "ctx" in overrides:
        plan.ctx = max(256, min(int(model.n_ctx_train or 4_000_000), int(overrides["ctx"])))
    if "n_cpu_moe" in overrides and model.is_moe:
        plan.n_cpu_moe = max(0, min(max(0, model.n_layer - 1), int(overrides["n_cpu_moe"])))
        moved = sum((model.expert_bytes[i] if i < len(model.expert_bytes) else 0)
                    for i in range(min(plan.n_cpu_moe, model.n_layer))) / MB
        if moved > 0:
            total = model.size_bytes / MB
            plan.weights_cpu_mb = moved
            plan.weights_gpu_mb = max(0.0, total - moved)
    if "tensor_split" in overrides and len(hw.gpus) > 1:
        plan.tensor_split = str(overrides["tensor_split"])
        try:
            parts = [max(0.0, float(x)) for x in plan.tensor_split.split(",")]
            if len(parts) == len(plan.devices) and sum(parts) > 0:
                total = sum(parts)
                shares = [x / total for x in parts]
                for d, share in zip(plan.devices, shares):
                    d["weights_mb"] = round(plan.weights_gpu_mb * share, 1)
                    d["kv_mb"] = round(plan.kv_gpu_mb * share, 1)
                    d["used_mb"] = round((plan.weights_gpu_mb + plan.kv_gpu_mb) * share, 1)
                plan.main_gpu = plan.devices[max(range(len(shares)), key=lambda i: shares[i])]["index"]
        except Exception:
            pass
    if "split_mode" in overrides:
        mode = str(overrides["split_mode"]).lower().strip()
        if mode in ("layer", "row", "tensor", "none"):
            plan.split_mode = mode
    if "main_gpu" in overrides and hw.gpus:
        valid_gpu_ids = {int(g.index) for g in hw.gpus}
        mg = int(overrides["main_gpu"])
        if mg in valid_gpu_ids:
            plan.main_gpu = mg
    if "flash_attn" in overrides:
        plan.flash_attn = bool(overrides["flash_attn"])
        plan.flash_attn_explicit = True
    if "mtp_draft" in overrides:
        plan.mtp_draft = max(0, min(32, int(overrides["mtp_draft"])))
    if "mtp_p_min" in overrides:
        plan.mtp_p_min = max(0.0, min(1.0, float(overrides["mtp_p_min"])))
    if "numa_mode" in overrides:
        mode = str(overrides["numa_mode"]).lower().strip()
        if mode in ("", "distribute", "isolate", "numactl"):
            plan.numa_mode = mode
    if "mmap_mode" in overrides:
        mode = str(overrides["mmap_mode"]).lower().strip()
        if mode in ("", "on", "off"):
            plan.mmap_mode = mode
    if "repack_mode" in overrides:
        mode = str(overrides["repack_mode"]).lower().strip()
        if mode in ("", "on", "off"):
            plan.repack_mode = mode
    if "op_offload" in overrides:
        plan.op_offload = bool(overrides["op_offload"])
    if "auto_fit" in overrides:
        plan.auto_fit = bool(overrides["auto_fit"])
    if "fit_target_mb" in overrides:
        plan.fit_target_mb = max(256, min(16384, int(overrides["fit_target_mb"])))
    if plan.auto_fit:
        plan.reasons.append("llama.cpp Auto-Fit wird als gemessene Platzierungsstrategie verwendet.")
    if "kv_offload" in overrides:
        plan.kv_offload = bool(overrides["kv_offload"])
    if overrides.get("kv_type") in KV_BYTES:
        old = plan.kv_type
        plan.kv_type = str(overrides["kv_type"])
        if old != plan.kv_type:
            plan.reasons.append("Auto-Tuning hat KV-Typ %s als schnellste gemessene Variante gewählt." % plan.kv_type)

    # Kontext ist ab v1.3.2 selbst eine gelernte Achse. Deshalb müssen die
    # Speicherzahlen nach *jeder* Änderung von ctx/ngl/KV-Offload/KV-Typ neu
    # berechnet werden; sonst würde die UI noch den KV-Bedarf des Seed-Kontexts
    # anzeigen, obwohl llama-server bereits mit einer anderen -c Größe startet.
    gpu_layers = model.n_layer if plan.ngl >= model.n_layer else min(model.n_layer, plan.ngl)
    if plan.kv_offload:
        plan.kv_gpu_mb = _kv_mb_for_plan(model, plan.ctx, plan.kv_type, gpu_layers)
        cpu_layers = max(0, model.n_layer - gpu_layers)
        plan.kv_cpu_mb = (_kv_mb_for_plan(model, plan.ctx, "f16", cpu_layers) if cpu_layers else 0.0)
    else:
        plan.kv_gpu_mb = 0.0
        plan.kv_cpu_mb = _kv_mb_for_plan(model, plan.ctx, plan.kv_type, model.n_layer)
    if plan.devices:
        shares = None
        if plan.tensor_split:
            try:
                parts = [max(0.0, float(x)) for x in str(plan.tensor_split).split(",")]
                if len(parts) == len(plan.devices) and sum(parts) > 0:
                    total = sum(parts); shares = [x / total for x in parts]
            except Exception:
                shares = None
        if shares is None:
            wsum = sum(max(0.0, float(d.get("weights_mb") or 0)) for d in plan.devices)
            if wsum > 0:
                shares = [max(0.0, float(d.get("weights_mb") or 0)) / wsum for d in plan.devices]
            else:
                shares = [1.0 / len(plan.devices)] * len(plan.devices)
        for d, share in zip(plan.devices, shares):
            d["kv_mb"] = round(plan.kv_gpu_mb * share, 1)
            d["used_mb"] = round(float(d.get("weights_mb") or 0) + float(d.get("kv_mb") or 0), 1)

    plan.learned = True
    plan.learned_key = key
    plan.reasons.append("Gemessenes Auto-Tuning-Profil angewendet.")
    return plan


def _post_json(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    obj = json.loads(raw.decode("utf-8", errors="replace"))
    return obj if isinstance(obj, dict) else {}


def _get_json(url: str, timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    obj = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
    return obj if isinstance(obj, dict) else {}


def _http_error_text(exc: Exception) -> str:
    """Kurze belastbare HTTP-Diagnose für Tuning-Logs."""
    if isinstance(exc, urllib.error.HTTPError):
        body = b""
        try:
            body = exc.read()
        except Exception:
            pass
        text = body.decode("utf-8", errors="replace").strip() if body else ""
        return "HTTP %s%s" % (exc.code, (": " + text[:280]) if text else "")
    if isinstance(exc, urllib.error.URLError):
        return "URL-Fehler: %s" % getattr(exc, "reason", exc)
    return "%s: %s" % (type(exc).__name__, exc)


def _response_output_text(obj: Dict[str, Any]) -> str:
    """Extrahiert deterministischen Modelltext aus Legacy-/OpenAI-Antworten."""
    parts: List[str] = []
    if isinstance(obj, dict):
        for key in ("content", "response", "text"):
            val = obj.get(key)
            if isinstance(val, str) and val:
                parts.append(val)
        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            c = choices[0] if isinstance(choices[0], dict) else {}
            if isinstance(c.get("text"), str) and c.get("text"):
                parts.append(c["text"])
            msg = c.get("message") if isinstance(c.get("message"), dict) else {}
            for key in ("content", "reasoning_content", "reasoning"):
                val = msg.get(key)
                if isinstance(val, str) and val:
                    parts.append(val)
    return "\n".join(parts)


def _response_output_sig(obj: Dict[str, Any]) -> str:
    text = _response_output_text(obj)
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:20] if text else ""


def _wait_port(port: int, proc: subprocess.Popen, timeout: float = 240.0) -> bool:
    """Nur TCP-Bindung. Für Modellbereitschaft _wait_server_ready verwenden."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.4):
                return True
        except OSError:
            time.sleep(0.4)
    return False


def _wait_server_ready(port: int, proc: subprocess.Popen, timeout: float = 300.0) -> Tuple[bool, str]:
    """Wartet auf *Modellbereitschaft*, nicht bloß auf einen offenen TCP-Port.

    llama-server bindet den HTTP-Port bereits während das Modell noch geladen wird.
    /health liefert in dieser Phase offiziell HTTP 503 "Loading model" und erst nach
    vollständigem Laden HTTP 200. Bis v1.2.3 hielt der Tuner den ersten offenen
    Socket irrtümlich für "ready" und schickte sofort eine Completion-Anfrage.
    """
    deadline = time.time() + timeout
    last = "HTTP-Server noch nicht erreichbar"
    tcp_seen = False
    health_supported = None
    health_paths = ("/health", "/v1/health")
    while time.time() < deadline:
        if proc.poll() is not None:
            return False, "llama-server wurde während des Ladens beendet"

        if not tcp_seen:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.35):
                    tcp_seen = True
            except OSError as exc:
                last = "TCP noch nicht bereit: %s" % exc
                time.sleep(0.35)
                continue

        # Bevorzugt den offiziellen Health-Endpunkt. HTTP 503 bedeutet hier nicht
        # "kaputt", sondern explizit "Modell lädt noch".
        if health_supported is not False:
            any_known = False
            all_404 = True
            for ep in health_paths:
                try:
                    obj = _get_json("http://127.0.0.1:%d%s" % (port, ep), 2.0)
                    any_known = True
                    all_404 = False
                    health_supported = True
                    if str(obj.get("status") or "").lower() == "ok":
                        return True, "health=ok"
                    last = "%s antwortet, Modell aber noch nicht ready" % ep
                except urllib.error.HTTPError as exc:
                    if exc.code == 503:
                        any_known = True
                        all_404 = False
                        health_supported = True
                        last = "%s: Modell lädt noch (HTTP 503)" % ep
                    elif exc.code in (404, 405, 501):
                        continue
                    else:
                        any_known = True
                        all_404 = False
                        last = "%s: %s" % (ep, _http_error_text(exc))
                except Exception as exc:
                    all_404 = False
                    last = "%s: %s" % (ep, _http_error_text(exc))
            if all_404 and not any_known:
                health_supported = False

        # Fallback für ältere Builds ohne /health: /v1/models ist erst dann ein
        # brauchbares Ready-Signal, wenn die Model-Metadaten vorhanden sind.
        if health_supported is False:
            models_supported = True
            try:
                obj = _get_json("http://127.0.0.1:%d/v1/models" % port, 2.0)
                data = obj.get("data") if isinstance(obj, dict) else None
                if isinstance(data, list) and data:
                    meta = data[0].get("meta") if isinstance(data[0], dict) else None
                    if meta is not None:
                        return True, "v1/models ready"
                last = "/v1/models erreichbar, Modell lädt noch"
            except urllib.error.HTTPError as exc:
                if exc.code in (404, 405, 501):
                    models_supported = False
                else:
                    last = "/v1/models: %s" % _http_error_text(exc)
            except Exception as exc:
                last = "/v1/models: %s" % _http_error_text(exc)

            # Sehr alte/minimale Builds besitzen weder /health noch /v1/models.
            # Dann ist ein 1-Token-Legacy-Completion-Probe das belastbarste Ready-Signal.
            if not models_supported:
                try:
                    _post_json("http://127.0.0.1:%d/completion" % port,
                               {"prompt": "ready", "n_predict": 1, "temperature": 0,
                                "stream": False, "cache_prompt": False}, 4.0)
                    return True, "completion probe ready"
                except urllib.error.HTTPError as exc:
                    if exc.code == 503:
                        last = "/completion: Modell lädt noch (HTTP 503)"
                    else:
                        last = "/completion: %s" % _http_error_text(exc)
                except Exception as exc:
                    last = "/completion: %s" % _http_error_text(exc)

        time.sleep(0.5)
    return False, "Timeout beim Warten auf Modellbereitschaft; letzter Status: %s" % last


def _stop_proc(proc: Optional[subprocess.Popen]) -> None:
    if not proc:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=8)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


BENCH_PROMPT = (
    "You are measuring local inference throughput. Explain in compact technical prose "
    "why overlapping memory transfer with GPU compute can improve an LLM runtime, "
    "and include one short pseudocode example. Focus on concrete mechanisms."
)


@dataclass
class TuneCandidate:
    label: str
    overrides: Dict[str, Any]


def context_target_ladder(model: ModelInfo, base_ctx: int = 32768) -> List[int]:
    """Sinnvolle Kontextanker bis zum Trainingsmaximum.

    Die Punkte sind absichtlich dichter um typische 32k-128k-Bereiche und werden
    pro Modell einmalig real eingemessen. Feineres Lernen kann später aus echten
    Laufzeitanfragen ergänzt werden.
    """
    train = int(model.n_ctx_train or max(base_ctx, 32768))
    anchors = [4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536,
               98304, 131072, 196608, 262144, 393216, 524288, 786432, 1048576]
    vals = {int(base_ctx)}
    for c in anchors:
        if 4096 <= c <= train:
            vals.add(c)
    vals.add(max(4096, train))
    out = sorted(c for c in vals if c <= train)
    # Unterhalb 8k sind lokale Chat-Modelle selten sinnvoll; sehr große Modelle
    # sollen trotzdem nicht mit 15+ Volltunings überladen werden.
    if len(out) > 10:
        keep = {out[0], out[-1], int(base_ctx)}
        stride = max(1, len(out) // 8)
        keep.update(out[::stride])
        out = sorted(keep)[:10]
        if train not in out:
            out[-1] = train
    return out


class AdaptiveTuner:
    """Kurzer Black-Box-Tuner für vorhandene llama.cpp-Fähigkeiten.

    Er verändert keine Gewichte und keine Ausgabequalität absichtlich. Kandidaten werden
    auf einem temporären lokalen llama-server gestartet, mehrfach gemessen und über den
    Median der final ausgegebenen Token/s verglichen.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state = "idle"
        self.message = ""
        self.progress = 0.0
        self.current = ""
        self.results: List[Dict[str, Any]] = []
        self.best: Optional[Dict[str, Any]] = None
        self.cancel_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.auto_start_after = False
        self.auto_failed_keys: set = set()
        self.mode = "single"
        self.target_ctx: Optional[int] = None
        self.context_summary: List[Dict[str, Any]] = []
        self.context_ceiling = 0

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {"state": self.state, "message": self.message, "progress": self.progress,
                    "current": self.current, "results": copy.deepcopy(self.results[-20:]),
                    "best": copy.deepcopy(self.best), "mode": self.mode,
                    "target_ctx": self.target_ctx,
                    "context_summary": copy.deepcopy(self.context_summary),
                    "context_ceiling": int(self.context_ceiling or 0)}

    def is_busy(self) -> bool:
        return bool(self.thread and self.thread.is_alive()) or self.state in ("starting", "running")

    def _set(self, **kw: Any) -> None:
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, v)

    def start(self, deep: bool = False, auto_start_after: bool = False,
              target_ctx: Optional[int] = None) -> Tuple[bool, str]:
        if self.thread and self.thread.is_alive():
            return False, "Auto-Tuning läuft bereits."
        if not STATE.model or not STATE.hardware or not STATE.caps.get("path") or not STATE.plan:
            return False, "Modell, Hardware oder llama-server fehlen."
        manual = CONFIG.get("manual") or {}
        if any(v not in (None, "") for v in manual.values()):
            return False, "Auto-Tuning benötigt automatische Feineinstellungen. Manuelle Kontext/GPU/Thread/KV-Werte bitte zuerst leeren."
        extra = str(CONFIG.get("extra_args") or "")
        if re.search(r"(^|\s)(-ub|--ubatch-size|-b|--batch-size|-t|--threads|-tb|--threads-batch|--tensor-split|-ts|--split-mode|-sm|--flash-attn|-fa|-ctk|-ctv|--cache-type-[kv]|--spec-|--no-kv-offload|--n-cpu-moe|-ncmoe|--numa|--mmap|--no-mmap|--repack|--no-repack|--op-offload|--no-op-offload)(\s|$)", extra):
            return False, "Zusätzliche Argumente überschreiben Tuning-Parameter. Performance-Flags dort bitte für die Messung entfernen."
        self.cancel_event.clear()
        self.auto_start_after = bool(auto_start_after)
        self.mode = "single-context" if target_ctx else "single"
        self.target_ctx = int(target_ctx) if target_ctx else None
        self.context_summary = []
        self.context_ceiling = 0
        if SERVER.is_running() or SERVER.state in ("starting", "ready", "stopping"):
            message = "Laufender Server wird für Auto-Tuning automatisch gestoppt …"
            current = "Server stoppen"
        else:
            message = "Kandidaten werden vorbereitet …"
            current = ""
        self._set(state="starting", message=message, progress=0.0,
                  current=current, results=[], best=None)
        self.thread = threading.Thread(target=self._prepare_and_run, args=(deep, self.target_ctx), daemon=True)
        self.thread.start()
        return True, "gestartet"

    def start_context_curve(self, auto_start_after: bool = True) -> Tuple[bool, str]:
        if self.thread and self.thread.is_alive():
            return False, "Auto-Tuning läuft bereits."
        if not STATE.model or not STATE.hardware or not STATE.caps.get("path") or not STATE.plan:
            return False, "Modell, Hardware oder llama-server fehlen."
        manual = CONFIG.get("manual") or {}
        if any(v not in (None, "") for v in manual.values()):
            return False, "Kontext-Einmessung benötigt automatische Einstellungen. Manuelle Werte bitte leeren."
        # Dieses Entwicklungsziel gilt ausdrücklich für Modelle, deren Gewichte auf CUDA passen.
        base = build_plan(STATE.model, STATE.hardware, profile=CONFIG.get("profile", "sweetspot"),
                          reserve_extra_mb=STATE.reserve_extra_mb + float(CONFIG.get("reserve_override_mb") or 0),
                          caps=STATE.caps)
        if bool(CONFIG.get("context_cuda_only", True)) and (base.weights_cpu_mb > 64 or base.ngl < STATE.model.n_layer):
            return False, ("Kontext-Kurve ist auf vollständig CUDA-residente Modelle begrenzt. "
                           "Dieses Modell lagert bereits Gewichte in RAM/CPU aus.")
        self.cancel_event.clear()
        self.auto_start_after = bool(auto_start_after)
        self.mode = "context-curve"
        self.target_ctx = None
        self.context_summary = []
        self.context_ceiling = 0
        targets = context_target_ladder(STATE.model, base.ctx)
        self._set(state="starting", message="Kontext-Kurve wird vorbereitet …", progress=0.0,
                  current="", results=[], best=None)
        self.thread = threading.Thread(target=self._prepare_context_curve, args=(targets,), daemon=True)
        self.thread.start()
        return True, "Kontext-Kurve gestartet"

    def _prepare_and_run(self, deep: bool, target_ctx: Optional[int] = None) -> None:
        """Bereitet einen exklusiven Tuning-Lauf vor.

        Der normale Inferenzserver darf für den Nutzer weiterlaufen, bis er Tuning
        startet. Dann übernimmt Autopilot das Stoppen selbst. Damit gibt es keinen
        versteckten UI-Zustand mehr, in dem die Tuning-Schaltflächen nur deshalb
        deaktiviert sind, weil Port 8080 noch von der vorherigen Sitzung belegt ist.
        """
        try:
            if SERVER.is_running() or SERVER.state in ("starting", "ready", "stopping"):
                self._set(message="Laufender Server wird für Auto-Tuning automatisch gestoppt …",
                          current="Server stoppen", progress=0.0)
                SERVER.stop()
            if self.cancel_event.is_set():
                raise InterruptedError("abgebrochen")
            self._set(message="Kandidaten werden vorbereitet …", current="", progress=0.0)
            self._run(deep, 0, target_ctx=target_ctx)
        except InterruptedError:
            self._set(state="cancelled", message="Auto-Tuning abgebrochen.", progress=1.0, current="")
        except Exception as exc:
            log_debug(traceback.format_exc())
            if self.auto_start_after:
                self.mark_auto_failure()
                self.auto_start_after = False
            self._set(state="error", message="Auto-Tuning Vorbereitung: %s" % exc,
                      progress=1.0, current="")

    def _prepare_context_curve(self, targets: List[int]) -> None:
        """Misst pro Kontextgröße einen eigenen Sweetspot und speichert die Kurve.

        Höhere Anker werden beendet, sobald ein CUDA-residenter Kontext auch mit
        komprimiertem KV und kleinerem uBatch nicht mehr stabil lädt.
        """
        try:
            if SERVER.is_running() or SERVER.state in ("starting", "ready", "stopping"):
                self._set(message="Laufender Server wird für die einmalige Kontext-Einmessung gestoppt …",
                          current="Server stoppen", progress=0.0)
                SERVER.stop()
            summaries: List[Dict[str, Any]] = []
            for idx, ctx in enumerate(targets):
                if self.cancel_event.is_set():
                    raise InterruptedError("abgebrochen")
                self.target_ctx = int(ctx)
                self._set(state="running", current="Kontext %s" % de_num(ctx),
                          message="Kontext %s: eigener Sweetspot wird tief eingemessen." % de_num(ctx),
                          progress=idx / max(1, len(targets)))
                self._run(True, 0, target_ctx=int(ctx), context_curve=True)
                if self.state == "error":
                    # Bei einem echten CUDA-Kapazitätsende sind größere Kontexte nicht sinnvoll.
                    summaries.append({"context_size": int(ctx), "ok": False, "message": self.message})
                    self.context_ceiling = max((int(x.get("context_size") or 0) for x in summaries if x.get("ok")), default=0)
                    break
                prof = TUNING_PROFILES.get_context_current(STATE.model, STATE.hardware, STATE.caps,
                                                           CONFIG.get("profile", "sweetspot"), int(ctx))
                if prof:
                    summaries.append({"context_size": int(ctx), "ok": True,
                                      "decode_tps": float(prof.get("decode_tps") or 0),
                                      "overrides": dict(prof.get("overrides") or {})})
                    self.context_ceiling = max(self.context_ceiling, int(ctx))
                with self.lock:
                    self.context_summary = copy.deepcopy(summaries)
            self.target_ctx = None
            if summaries and any(x.get("ok") for x in summaries):
                self._set(state="done", progress=1.0, current="",
                          message="Kontext-Kurve gespeichert: %d stabile Kontextprofile bis %s Token." %
                                  (sum(1 for x in summaries if x.get("ok")), de_num(self.context_ceiling)),
                          context_summary=copy.deepcopy(summaries))
                STATE.replan(reserve_extra_mb=0.0)
                if self.auto_start_after:
                    self.auto_start_after = False
                    start_server_flow(skip_auto_tune=True)
            elif self.state != "error":
                self._set(state="error", progress=1.0, current="",
                          message="Keine stabile CUDA-Kontextgröße konnte eingemessen werden.")
        except InterruptedError:
            self._set(state="cancelled", message="Kontext-Einmessung abgebrochen.", progress=1.0, current="")
        except Exception as exc:
            log_debug(traceback.format_exc())
            self._set(state="error", message="Kontext-Einmessung: %s" % exc, progress=1.0, current="")
        finally:
            self.auto_start_after = False
            self.target_ctx = None

    def cancel(self) -> None:
        self.cancel_event.set()
        self.auto_start_after = False
        self._set(message="Abbruch angefordert …")

    def mark_auto_failure(self) -> None:
        if STATE.model and STATE.hardware and STATE.caps.get("path"):
            key = tuning_key(STATE.model, STATE.hardware, STATE.caps, CONFIG.get("profile", "sweetspot"))
            self.auto_failed_keys.add(key)

    def auto_failed_for_current(self) -> bool:
        if not (STATE.model and STATE.hardware and STATE.caps.get("path")):
            return False
        key = tuning_key(STATE.model, STATE.hardware, STATE.caps, CONFIG.get("profile", "sweetspot"))
        return key in self.auto_failed_keys

    @staticmethod
    def _merge_overrides(seed: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(seed or {})
        out.update(extra or {})
        return out

    def _capacity_candidates(self, base: Plan, cuda_only: bool = False) -> List[TuneCandidate]:
        """Stabile Speicherbasis finden, bevor Geschwindigkeit optimiert wird.

        Die Kandidaten erhalten *mehr* Reserve, ohne den gewünschten Kontext sofort
        zu verkleinern. MoE-Modelle verschieben zuerst zusätzliche Expert-Layer in
        den RAM; Dense-Modelle reduzieren GPU-Layer. uBatch wird erst danach kleiner.
        Diese Stufe ist absichtlich allgemein und modellunabhängig.
        """
        out: List[TuneCandidate] = []
        seen = set()

        def add(label: str, ov: Dict[str, Any]) -> None:
            key = json.dumps(ov, sort_keys=True)
            if key not in seen:
                seen.add(key)
                out.append(TuneCandidate(label, ov))

        if cuda_only:
            # Für die Kontextkurve bleiben Modellgewichte vollständig auf CUDA.
            # Wir gewinnen Platz nur über KV-Kompression und kleinere temporäre Puffer.
            flags = set(STATE.caps.get("flags") or [])
            if "--cache-type-k" in flags:
                for kv in ("q8_0", "q5_1", "q4_0"):
                    if kv in KV_BYTES and kv != base.kv_type:
                        add("CUDA-Kontext-Fit: KV %s" % kv, {"kv_type": kv})
            if "--flash-attn" in flags:
                add("CUDA-Kontext-Fit: Flash AN", {"flash_attn": True})
            for ub in (384, 256, 192, 128, 64):
                if ub < base.ubatch:
                    add("CUDA-Kontext-Fit: uBatch %d" % ub,
                        {"ubatch": ub, "batch": max(base.batch, ub)})
                    if "--cache-type-k" in flags:
                        add("CUDA-Kontext-Fit: KV q8_0 + uBatch %d" % ub,
                            {"kv_type": "q8_0", "ubatch": ub, "batch": max(base.batch, ub)})
            return out[:12]

        # MoE: mehr Experten im RAM schafft sehr viel VRAM, ohne Attention-Layer
        # vollständig auf die CPU zu verbannen.
        if STATE.model.is_moe and STATE.caps.get("n_cpu_moe"):
            start = max(0, int(base.n_cpu_moe))
            for step in (2, 4, 8, 12):
                n = min(max(0, STATE.model.n_layer - 1), start + step)
                if n > start:
                    add("Speicher-Fit: CPU-MoE %d" % n, {"n_cpu_moe": n})
            # Häufig reicht eine kleine MoE-Verschiebung plus kleinerer Rechenpuffer.
            n = min(max(0, STATE.model.n_layer - 1), start + 4)
            if n > start:
                add("Speicher-Fit: CPU-MoE %d + uBatch 256" % n,
                    {"n_cpu_moe": n, "ubatch": min(256, base.ubatch),
                     "batch": max(base.batch, min(256, base.ubatch))})

        # CPU_REPACK kann bei sehr großen/teilweise CPU-residenten Modellen selbst
        # zum Ladehindernis werden. Aktuelle llama.cpp-Builds bieten dafür no-repack.
        if "--no-repack" in set(STATE.caps.get("flags") or []):
            add("Speicher-Fit: no-repack", {"repack_mode": "off"})

        # Allgemeiner VRAM-Druck: physische Micro-Batch-Größe senken.
        for ub in (384, 256, 192, 128, 64):
            if ub < base.ubatch:
                add("Speicher-Fit: uBatch %d" % ub,
                    {"ubatch": ub, "batch": max(base.batch, ub)})

        # Dense / fallback: ein paar Layer weniger auf GPU. Das ist langsamer als
        # vollständiges Offload, aber besser als ein nicht startendes Modell.
        if base.ngl > 0:
            for step in (1, 2, 4, 8):
                ngl = max(0, int(base.ngl) - step)
                if ngl < base.ngl:
                    add("Speicher-Fit: GPU-Layer %d" % ngl, {"ngl": ngl})

        return out[:14]

    def _candidates(self, base: Plan, deep: bool,
                    seed_overrides: Optional[Dict[str, Any]] = None,
                    include_baseline: bool = True) -> List[TuneCandidate]:
        """Koarse Geschwindigkeitssuche um einen *stabilen* Sockel.

        v1.3.1 sucht nicht mehr nur uBatch + Split. Bei CPU-Offload werden auch
        Threadzahl und MoE-Grenze untersucht; auf Multi-GPU kann ein vom Build
        angebotener Tensor-Split-Modus als experimenteller Kandidat antreten.
        """
        seed = dict(seed_overrides or {})
        out: List[TuneCandidate] = []
        seen = set()

        def add(label: str, extra: Dict[str, Any], absolute: bool = False) -> None:
            ov = dict(extra) if absolute else self._merge_overrides(seed, extra)
            # Bei Kontext-Tuning ist ctx eine harte Achse und darf von einem Seed aus
            # einem anderen Kontext niemals zurücküberschrieben werden.
            if "ctx" in seed:
                ov["ctx"] = int(seed["ctx"])
            key = json.dumps(ov, sort_keys=True)
            if key not in seen:
                seen.add(key)
                out.append(TuneCandidate(label, ov))

        if include_baseline:
            add("Baseline" if not seed else "Stabiler Sockel", {})

        # Bereits gemessene Profile bleiben Kandidaten, aber werden nicht blind
        # als Baseline benutzt. Das verhindert geschönte Prozentwerte.
        profile_name = CONFIG.get("profile", "sweetspot")
        ctx_hint = int(seed.get("ctx") or base.ctx or 0)
        exact = (TUNING_PROFILES.get_context_current(STATE.model, STATE.hardware, STATE.caps, profile_name, ctx_hint)
                 if ctx_hint > 0 else None)
        if not exact:
            exact = TUNING_PROFILES.get_current(STATE.model, STATE.hardware, STATE.caps, profile_name)
        if exact and isinstance(exact.get("overrides"), dict) and exact.get("overrides"):
            add("Gespeicherter Sweetspot", dict(exact["overrides"]), absolute=True)
        seed_old = (TUNING_PROFILES.nearest_context_seed(STATE.model, STATE.hardware, STATE.caps, profile_name, ctx_hint)
                    if ctx_hint > 0 else TUNING_PROFILES.find_seed(STATE.model, STATE.hardware, STATE.caps, profile_name))
        if seed_old and isinstance(seed_old.get("overrides"), dict) and seed_old.get("overrides"):
            add("Sweetspot aus Nachbarkontext/älterem Build", dict(seed_old["overrides"]), absolute=True)

        tuned_seed = apply_tuning_overrides(copy.deepcopy(base), STATE.model, STATE.hardware, seed, key="") if seed else copy.deepcopy(base)
        ub = int(tuned_seed.ubatch)
        ub_values = {max(64, ub // 2), max(64, int(ub * 0.75)), min(2048, int(ub * 1.5))}
        if deep:
            ub_values |= {128, 192, 256, 384, 512, 768, 1024}
        for nub in sorted(ub_values):
            if nub != ub and nub <= 2048:
                add("uBatch %d" % nub, {"ubatch": nub, "batch": max(tuned_seed.batch, nub)})

        # Batch beeinflusst vor allem Prefill/Continuous Batching, kann aber bei
        # Multi-GPU auch Pipeline-Auslastung verändern. Nur tiefe Suche.
        if deep:
            for b in (1024, 2048, 4096):
                if b >= tuned_seed.ubatch and b != tuned_seed.batch:
                    add("Batch %d" % b, {"batch": b})

        if len(STATE.hardware.gpus) == 2 and tuned_seed.tensor_split:
            try:
                a, b = [float(x) for x in tuned_seed.tensor_split.split(",")[:2]]
                tot = a + b or 1.0
                a = a / tot
                deltas = (-0.04, 0.04) if not deep else (-0.08, -0.04, 0.04, 0.08)
                for delta in deltas:
                    na = max(0.10, min(0.90, a + delta)); nb = 1.0 - na
                    add("GPU-Split %.0f/%.0f" % (na * 100, nb * 100),
                        {"tensor_split": "%.3f,%.3f" % (na, nb)})
            except Exception:
                pass

        # CPU-Offload / MoE: Decode kann stark von CPU-Threads abhängen.
        cpu_weighted = tuned_seed.weights_cpu_mb > 256 or tuned_seed.n_cpu_moe > 0 or tuned_seed.ngl < STATE.model.n_layer
        if deep and cpu_weighted:
            phys = max(1, int(STATE.hardware.physical_cores or 1))
            for nt in sorted({max(1, phys // 2), min(phys, 8), phys}):
                if nt != tuned_seed.threads:
                    add("Decode-Threads %d" % nt, {"threads": nt})

        # Stabilen MoE-Sockel wieder zur GPU-Grenze zurückziehen. Ein kleineres
        # n_cpu_moe ist meist schneller, sofern es noch zuverlässig lädt.
        if deep and STATE.model.is_moe and STATE.caps.get("n_cpu_moe") and tuned_seed.n_cpu_moe > 0:
            for d in (-2, -1, 1, 2):
                n = max(0, min(STATE.model.n_layer - 1, tuned_seed.n_cpu_moe + d))
                if n != tuned_seed.n_cpu_moe:
                    add("CPU-MoE Feingrenze %d" % n, {"n_cpu_moe": n})

        # Multi-GPU-Split ist selbst eine Suchdimension. ROW benutzt die GPUs
        # parallel und legt Zwischenresultate/KV auf main_gpu; deshalb werden bei
        # zwei GPUs beide main_gpu-Varianten real gemessen. TENSOR ist neuer und
        # experimentell und darf nur auf vollständig GPU-residenten Sockeln antreten.
        flags = set(STATE.caps.get("flags") or [])
        fully_gpu = tuned_seed.weights_cpu_mb < 1 and tuned_seed.ngl >= STATE.model.n_layer
        if deep and len(STATE.hardware.gpus) >= 2 and tuned_seed.tensor_split and "--split-mode" in flags:
            if "--main-gpu" in flags:
                for gpu in STATE.hardware.gpus[:2]:
                    add("Split-Modus row · Main GPU %d" % int(gpu.index),
                        {"split_mode": "row", "main_gpu": int(gpu.index)})
            else:
                add("Split-Modus row", {"split_mode": "row"})
        if deep and len(STATE.hardware.gpus) >= 2 and fully_gpu and "--split-mode" in flags:
            add("Split-Modus tensor (experimentell)",
                {"split_mode": "tensor", "flash_attn": True, "kv_type": "f16"})

        return out[:25 if deep else 7]

    def _feature_candidates(self, base_overrides: Dict[str, Any], base_plan: Plan) -> List[TuneCandidate]:
        """Feature-Suche auf dem bisher schnellsten stabilen Sockel."""
        out: List[TuneCandidate] = []
        seen = set()

        def add(label: str, extra: Dict[str, Any]) -> None:
            ov = dict(base_overrides)
            ov.update(extra)
            key = json.dumps(ov, sort_keys=True)
            if key not in seen and ov != base_overrides:
                seen.add(key); out.append(TuneCandidate(label, ov))

        flags = set(STATE.caps.get("flags") or [])
        # Immer beide Richtungen messen. Heuristik ist nur der Startpunkt.
        if "--flash-attn" in flags:
            add("Sockel + Flash AUS", {"flash_attn": False})
            add("Sockel + Flash AN", {"flash_attn": True})

        if "--cache-type-k" in flags:
            if base_plan.kv_type != "q8_0":
                add("Sockel + KV q8_0", {"kv_type": "q8_0"})
            if base_plan.kv_type != "f16":
                add("Sockel + KV f16", {"kv_type": "f16"})

        if STATE.caps.get("mtp") and bool(getattr(STATE.model, "mtp_hint", False)):
            for n in (1, 2, 3, 4):
                add("Sockel + MTP %d" % n, {"mtp_draft": n, "mtp_p_min": 0.0})

        if (STATE.caps.get("no_kv_offload") and base_plan.kv_gpu_mb > 2048 and
                STATE.hardware.ram_free_mb > base_plan.kv_gpu_mb * 1.5):
            add("Sockel + KV im RAM", {"kv_offload": False})

        # CPU-residente Gewichte können je nach OS/NUMA von anderer Speicher- und
        # Threadplatzierung profitieren. Nur messen, wenn CPU wirklich beteiligt ist.
        cpu_weighted = base_plan.weights_cpu_mb > 256 or base_plan.n_cpu_moe > 0 or base_plan.ngl < STATE.model.n_layer
        if cpu_weighted and "--no-mmap" in flags:
            add("Sockel + no-mmap", {"mmap_mode": "off"})
        if cpu_weighted and "--no-repack" in flags:
            add("Sockel + no-repack", {"repack_mode": "off"})
        if cpu_weighted and getattr(STATE.hardware, "cpu_sockets", 1) > 1 and "--numa" in flags:
            add("Sockel + NUMA distribute", {"numa_mode": "distribute"})
            add("Sockel + NUMA isolate", {"numa_mode": "isolate"})
        if cpu_weighted and "--no-op-offload" in flags:
            add("Sockel + op-offload AUS", {"op_offload": False})

        # llama.cpp besitzt inzwischen einen eigenen Device-Memory-Fitter. Er darf
        # nur antreten, wenn der konkrete Build damit nicht bereits als instabil
        # gelernt wurde. Wichtig: Auto-Fit braucht *unset* Placement-Argumente;
        # build_command lässt ngl/n_cpu_moe/tensor_split dann bewusst weg.
        quirks = known_binary_quirks(str(STATE.caps.get("path") or ""), STATE.hardware)
        if "--fit" in flags and not quirks.get("fit_off") and (cpu_weighted or base_plan.weights_gpu_mb + base_plan.kv_gpu_mb > base_plan.budget_mb * 0.85):
            for margin in (1024, 1536, 2048):
                add("Sockel + llama.cpp Auto-Fit %d MiB" % margin,
                    {"auto_fit": True, "fit_target_mb": margin})

        return out[:17]

    def _apply_binary_quirks(self, args: List[str]) -> List[str]:
        """Wendet bereits gelernte Runtime-Workarounds auch auf Tuning-Server an.

        Der normale Serverpfad tat das bereits; bis v1.2.2 übersprang der Tuner diese
        Schicht. Auf Builds, die nur mit ``--fit off`` stabil starten, stürzte dadurch
        jeder Benchmark-Kandidat noch vor der Messung ab.
        """
        quirks = known_binary_quirks(str(STATE.caps.get("path") or ""), STATE.hardware)
        flags = set(STATE.caps.get("flags") or [])
        if quirks.get("fit_off") and "--fit" in flags:
            args = set_flag_value(args, "--fit", "off")
        return args

    @staticmethod
    def _has_fit_off(args: List[str]) -> bool:
        try:
            i = args.index("--fit")
            return i + 1 < len(args) and str(args[i + 1]).lower() == "off"
        except (ValueError, IndexError):
            return False

    def _measure(self, candidate: TuneCandidate, repeats: int) -> Dict[str, Any]:
        plan = copy.deepcopy(STATE.plan)
        # Das aktuell angewandte gelernte Profil darf nicht zur Baseline werden; wir
        # wollen bei erneutem Tuning vom frischen Heuristikplan starten.
        fresh = build_plan(STATE.model, STATE.hardware,
                           profile=CONFIG.get("profile", "sweetspot"),
                           reserve_extra_mb=STATE.reserve_extra_mb + float(CONFIG.get("reserve_override_mb") or 0),
                           caps=STATE.caps)
        plan = apply_tuning_overrides(fresh, STATE.model, STATE.hardware,
                                      candidate.overrides, key="") if candidate.overrides else fresh
        port = free_port(19080)
        args = build_command(STATE.caps["path"], STATE.model, plan, port, STATE.caps,
                             host="127.0.0.1", jinja=True,
                             extra=str(CONFIG.get("extra_args") or ""))
        args = self._apply_binary_quirks(args)
        creation = _CREATE_NO_WINDOW | (_CREATE_NEW_PROCESS_GROUP if IS_WIN else 0)
        proc = None
        log_lines: deque = deque(maxlen=80)
        fit_recovered = False
        try:
            # Ein Tuning-Server hat denselben nativen Startpfad wie der normale Server.
            # Deshalb muss auch hier der llama.cpp-Hinweis "bei Fit-Crash --fit off"
            # automatisch umgesetzt werden. Der erste erfolgreiche Retry wird als
            # Binary-Quirk gespeichert und gilt damit für alle folgenden Kandidaten.
            for launch_attempt in range(2):
                log_lines.clear()
                proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, creationflags=creation)
                proc_ref = proc
                def drain(p: subprocess.Popen = proc_ref) -> None:
                    if not p.stdout:
                        return
                    for raw in iter(p.stdout.readline, b""):
                        log_lines.append(raw.decode("utf-8", errors="replace").rstrip())
                threading.Thread(target=drain, daemon=True).start()
                ready, ready_detail = _wait_server_ready(port, proc, timeout=300.0)
                if ready:
                    if fit_recovered and args:
                        STATE.mark_binary_quirk(args[0], "fit_off", True)
                    break

                tail = "\n".join(log_lines)
                flags = set(STATE.caps.get("flags") or [])
                if (launch_attempt == 0 and FIT_STAGE_PATTERN.search(tail or "") and
                        "--fit" in flags and not self._has_fit_off(args)):
                    _stop_proc(proc)
                    proc = None
                    args = set_flag_value(args, "--fit", "off")
                    fit_recovered = True
                    continue

                diagnosis = classify_runtime_failure(tail)
                failure_kind = diagnosis.get("kind", "")
                error = diagnosis.get("message") or ready_detail or "llama-server wurde nicht bereit"
                if FIT_STAGE_PATTERN.search(tail or ""):
                    failure_kind = failure_kind or "native_crash_during_fit"
                    error = ("llama-server ist während 'fitting params to device memory' "
                             "beendet worden" +
                             ("; Retry mit --fit off blieb erfolglos." if self._has_fit_off(args)
                              else "."))
                return {"ok": False, "label": candidate.label, "overrides": candidate.overrides,
                        "error": error, "failure_kind": failure_kind,
                        "command": quote_for_shell(args),
                        "log": list(log_lines)[-12:]}
            else:
                return {"ok": False, "label": candidate.label, "overrides": candidate.overrides,
                        "error": "llama-server wurde nicht bereit",
                        "command": quote_for_shell(args), "log": list(log_lines)[-12:]}

            # Erst *nach* /health=200 eine echte Inferenzroute wählen. Der OAI-Chat-
            # Endpunkt steht zuerst, weil er auch dem normalen Autopilot-Serverpfad
            # entspricht und auf realen Qwen-Chat-Modellen bereits bewiesen funktioniert.
            alias = Path(STATE.model.path).stem
            endpoints = [
                ("/v1/chat/completions", "chat", {
                    "model": alias,
                    "messages": [{"role": "user", "content": BENCH_PROMPT}],
                    "max_tokens": 12, "temperature": 0, "seed": 1234, "stream": False,
                }),
                ("/completion", "legacy", {
                    "prompt": BENCH_PROMPT, "n_predict": 12, "temperature": 0,
                    "seed": 1234, "stream": False, "cache_prompt": False,
                }),
                ("/v1/completions", "oai_completion", {
                    "model": alias, "prompt": BENCH_PROMPT, "max_tokens": 12,
                    "temperature": 0, "seed": 1234, "stream": False,
                }),
            ]
            chosen = None
            probe_errors: List[str] = []
            for ep, kind, payload in endpoints:
                try:
                    _post_json("http://127.0.0.1:%d%s" % (port, ep), payload, 120.0)
                    chosen = (ep, kind)
                    break
                except Exception as exc:
                    probe_errors.append("%s -> %s" % (ep, _http_error_text(exc)))
            if not chosen:
                return {"ok": False, "label": candidate.label, "overrides": candidate.overrides,
                        "error": "Keine Inferenz-API erfolgreich: " + " | ".join(probe_errors),
                        "log": list(log_lines)[-12:]}

            decode: List[float] = []
            prompt_rates: List[float] = []
            wall_rates: List[float] = []
            output_sigs: List[str] = []
            chosen_ep, chosen_kind = chosen
            for _ in range(repeats):
                if self.cancel_event.is_set():
                    raise InterruptedError("abgebrochen")
                n_pred = 48 if repeats <= 2 else 64
                if chosen_kind == "legacy":
                    payload = {"prompt": BENCH_PROMPT, "n_predict": n_pred,
                               "temperature": 0, "seed": 1234, "stream": False,
                               "cache_prompt": False}
                elif chosen_kind == "chat":
                    payload = {"model": alias,
                               "messages": [{"role": "user", "content": BENCH_PROMPT}],
                               "max_tokens": n_pred, "temperature": 0, "seed": 1234, "stream": False}
                else:
                    payload = {"model": alias, "prompt": BENCH_PROMPT,
                               "max_tokens": n_pred, "temperature": 0, "seed": 1234, "stream": False}
                t0 = time.perf_counter()
                obj = _post_json("http://127.0.0.1:%d%s" % (port, chosen_ep), payload, 240.0)
                elapsed = max(1e-6, time.perf_counter() - t0)
                sig = _response_output_sig(obj)
                if sig:
                    output_sigs.append(sig)
                timings = obj.get("timings") if isinstance(obj.get("timings"), dict) else {}
                pred = timings.get("predicted_per_second") or timings.get("predicted_per_second_ms")
                pp = timings.get("prompt_per_second")
                try:
                    if pred:
                        decode.append(float(pred))
                except Exception:
                    pass
                try:
                    if pp:
                        prompt_rates.append(float(pp))
                except Exception:
                    pass
                # Fallback: Tokenzahl aus timings oder gewünschte Tokenzahl.
                n_done = timings.get("predicted_n") if timings else None
                try:
                    n_done = int(n_done or n_pred)
                except Exception:
                    n_done = n_pred
                wall_rates.append(n_done / elapsed)
            score = statistics.median(decode or wall_rates)
            prompt_score = statistics.median(prompt_rates) if prompt_rates else 0.0
            return {"ok": True, "label": candidate.label, "overrides": candidate.overrides,
                    "decode_tps": round(score, 3), "prompt_tps": round(prompt_score, 3),
                    "wall_tps": round(statistics.median(wall_rates), 3),
                    "ctx": plan.ctx, "ubatch": plan.ubatch, "batch": plan.batch,
                    "kv_type": plan.kv_type, "tensor_split": plan.tensor_split,
                    "split_mode": plan.split_mode, "main_gpu": plan.main_gpu,
                    "flash_attn": plan.flash_attn,
                    "n_cpu_moe": plan.n_cpu_moe, "ngl": plan.ngl,
                    "mtp_draft": plan.mtp_draft, "mtp_p_min": plan.mtp_p_min,
                    "numa_mode": plan.numa_mode, "mmap_mode": plan.mmap_mode,
                    "repack_mode": plan.repack_mode,
                    "auto_fit": plan.auto_fit, "fit_target_mb": plan.fit_target_mb,
                    "kv_offload": plan.kv_offload,
                    "decode_samples": [round(x, 3) for x in (decode or wall_rates)],
                    "output_sig": (output_sigs[0] if output_sigs else ""),
                    "output_stable": (len(set(output_sigs)) <= 1 if output_sigs else True)}
        except InterruptedError:
            return {"ok": False, "label": candidate.label, "overrides": candidate.overrides,
                    "error": "abgebrochen"}
        except Exception as exc:
            return {"ok": False, "label": candidate.label, "overrides": candidate.overrides,
                    "error": str(exc), "log": list(log_lines)[-8:]}
        finally:
            _stop_proc(proc)

    def _run(self, deep: bool, binary_retry: int = 0, target_ctx: Optional[int] = None,
             context_curve: bool = False) -> None:
        try:
            base_plan = build_plan(STATE.model, STATE.hardware,
                                   profile=CONFIG.get("profile", "sweetspot"),
                                   reserve_extra_mb=STATE.reserve_extra_mb + float(CONFIG.get("reserve_override_mb") or 0),
                                   caps=STATE.caps)
            if target_ctx:
                base_plan.ctx = max(4096, min(int(STATE.model.n_ctx_train or target_ctx), int(target_ctx)))
            repeats = 3 if deep else 2
            results: List[Dict[str, Any]] = []
            output_guard = {"baseline_sig": ""}
            profile_name = CONFIG.get("profile", "sweetspot")
            prior_profile = (TUNING_PROFILES.get_context_current(STATE.model, STATE.hardware, STATE.caps,
                                                                profile_name, int(base_plan.ctx))
                             if target_ctx else
                             TUNING_PROFILES.get_current(STATE.model, STATE.hardware, STATE.caps, profile_name))

            def apply_output_guard(res: Dict[str, Any]) -> Dict[str, Any]:
                """Speculative/MTP darf Geschwindigkeit nicht durch andere Zielausgabe erkaufen."""
                if not res.get("ok"):
                    return res
                mtp_n = int((res.get("overrides") or {}).get("mtp_draft", 0) or 0)
                base_sig = str(output_guard.get("baseline_sig") or "")
                sig = str(res.get("output_sig") or "")
                stable = bool(res.get("output_stable", True))
                if mtp_n > 0 and base_sig and sig and (sig != base_sig or not stable):
                    res["selectable"] = False
                    res["output_invariant"] = False
                    res["warning"] = "MTP-Ausgabe wich im deterministischen Referenzlauf von der Baseline ab."
                else:
                    res["selectable"] = True
                    if mtp_n > 0:
                        res["output_invariant"] = True
                return res

            def measured_overrides(ov: Dict[str, Any]) -> bool:
                return any((r.get("overrides") or {}) == ov for r in results)

            def measure(cand: TuneCandidate, total_hint: int,
                        repeat_count: Optional[int] = None) -> Dict[str, Any]:
                if self.cancel_event.is_set():
                    raise InterruptedError("abgebrochen")
                self._set(current=cand.label,
                          progress=min(0.98, len(results) / max(1, total_hint)),
                          message="Messung %d: %s" % (len(results) + 1, cand.label))
                res = apply_output_guard(self._measure(cand, repeat_count or repeats))
                results.append(res)
                with self.lock:
                    self.results = copy.deepcopy(results)
                return res

            def try_binary_fallback(failed: Dict[str, Any]) -> bool:
                if not failed.get("failure_kind", "").startswith("cuda_") or binary_retry >= 4:
                    return False
                failed_path = str(STATE.caps.get("path") or "")
                diagnosis = {"kind": failed.get("failure_kind", "cuda_runtime"),
                             "message": failed.get("error", "CUDA-Build inkompatibel")}
                if failed_path:
                    STATE.mark_binary_failure(failed_path, diagnosis)
                alt = STATE.next_binary_candidate({failed_path.lower()})
                if not alt:
                    return False
                self._set(message="CUDA-Build inkompatibel – wechsle automatisch zu %s" % alt.get("path", ""),
                          progress=0.0, current="")
                STATE.select_binary(str(alt.get("path")), persist=True)
                STATE.replan(reserve_extra_mb=0.0)
                self._run(deep, binary_retry + 1, target_ctx=target_ctx, context_curve=context_curve)
                return True

            self._set(state="running", message="Stabile Basis und Sweetspot werden real gemessen.")
            total_hint = 18 if deep else 7

            # -----------------------------------------------------------------
            # Phase 0: Stabiler Speicher-Sockel. Ein Tuner darf nicht versuchen,
            # Geschwindigkeit auf einer Konfiguration zu optimieren, die gar nicht
            # zuverlässig lädt. Genau das war beim 122B-Test die Lücke von v1.3.0.
            # -----------------------------------------------------------------
            context_seed: Dict[str, Any] = {"ctx": int(base_plan.ctx)} if target_ctx else {}
            baseline = measure(TuneCandidate("Baseline", dict(context_seed)), total_hint)
            stable_seed: Dict[str, Any] = dict(context_seed)
            original_plan_load_failed = False
            if not baseline.get("ok"):
                if try_binary_fallback(baseline):
                    return
                original_plan_load_failed = True
                self._set(message="Baseline lädt nicht stabil – Autopilot sucht automatisch einen Speicher-Sockel.")
                stable = None
                cuda_only = bool(context_curve and CONFIG.get("context_cuda_only", True))
                for cand in self._capacity_candidates(base_plan, cuda_only=cuda_only):
                    cand.overrides = self._merge_overrides(context_seed, cand.overrides)
                    res = measure(cand, total_hint + 10, repeat_count=1)
                    if res.get("ok"):
                        stable_seed = dict(cand.overrides)
                        # Der erste erfolgreiche Start wird noch einmal normal gemessen,
                        # damit eine 1-Run-Kapazitätsprobe nie die Prozentbasis bildet.
                        confirm = TuneCandidate("Stabiler Speicher-Sockel", stable_seed)
                        stable = measure(confirm, total_hint + 10, repeat_count=repeats)
                        if stable.get("ok"):
                            break
                if not stable or not stable.get("ok"):
                    first_failed = next((r for r in results if not r.get("ok")), baseline)
                    msg = ("Kein stabiler Speicher-Sockel gefunden. Erster Fehler: " +
                           str(first_failed.get("error") or "llama-server wurde während des Ladens beendet"))
                    if self.auto_start_after:
                        self.mark_auto_failure(); self.auto_start_after = False
                    self._set(state="error", message=msg, progress=1.0, current="")
                    return
                baseline = stable

            output_guard["baseline_sig"] = str(baseline.get("output_sig") or "")
            for r in results:
                apply_output_guard(r)

            # -----------------------------------------------------------------
            # Phase 1: Grobe Koordinaten. Alle Kandidaten werden auf dem stabilen
            # Speicher-Sockel aufgebaut. Damit gehen Recovery-Werte (z.B. n_cpu_moe)
            # bei der späteren Geschwindigkeitsoptimierung nicht verloren.
            # -----------------------------------------------------------------
            coarse = self._candidates(base_plan, deep, stable_seed, include_baseline=False)
            for cand in coarse:
                if not measured_overrides(cand.overrides):
                    measure(cand, total_hint + len(coarse))

            good = [r for r in results if r.get("ok") and r.get("selectable", True)]
            if not good:
                first_failed = next((r for r in results if not r.get("ok")), None)
                if first_failed and try_binary_fallback(first_failed):
                    return
                msg = "Keine Konfiguration konnte erfolgreich gemessen werden."
                if first_failed:
                    msg += " Erster Fehler: %s" % str(first_failed.get("error") or "unbekannter Benchmark-Fehler")
                if self.auto_start_after:
                    self.mark_auto_failure(); self.auto_start_after = False
                self._set(state="error", message=msg, progress=1.0, current="")
                return

            # uBatch und Split interagieren. Den jeweils besten Einzelwert gemeinsam
            # messen, bevor Feature-Tuning beginnt.
            ub_good = [r for r in good if "ubatch" in (r.get("overrides") or {})]
            sp_good = [r for r in good if "tensor_split" in (r.get("overrides") or {})]
            combined = dict(stable_seed)
            if ub_good:
                combined.update(max(ub_good, key=lambda r: (r["decode_tps"], r.get("prompt_tps", 0)))["overrides"])
            if sp_good:
                combined.update(max(sp_good, key=lambda r: (r["decode_tps"], r.get("prompt_tps", 0)))["overrides"])
            if combined and not measured_overrides(combined):
                measure(TuneCandidate("Kombinierter Sockel", combined), total_hint + 8)

            good = [r for r in results if r.get("ok") and r.get("selectable", True)]
            best_base = max(good, key=lambda r: (r["decode_tps"], r.get("prompt_tps", 0)))
            base_overrides = dict(best_base.get("overrides") or {})

            # -----------------------------------------------------------------
            # Phase 2: Runtime-Features.
            # -----------------------------------------------------------------
            if deep:
                tuned_base = apply_tuning_overrides(copy.deepcopy(base_plan), STATE.model, STATE.hardware,
                                                    base_overrides, key="") if base_overrides else copy.deepcopy(base_plan)
                for cand in self._feature_candidates(base_overrides, tuned_base):
                    if not measured_overrides(cand.overrides):
                        measure(cand, total_hint + 18)

                # MTP v1.3.1: n_max und p_min gemeinsam suchen. Aktuelle llama.cpp-
                # Builds bieten p_min explizit an; hohe n_max-Werte können mit einem
                # hohen p_min deutlich schneller sein als n_max=3/4.
                if STATE.caps.get("mtp") and bool(getattr(STATE.model, "mtp_hint", False)):
                    mtp_good = [r for r in results if r.get("ok") and r.get("selectable", True)
                                and int((r.get("overrides") or {}).get("mtp_draft", 0) or 0) > 0]
                    if mtp_good:
                        mtp_best = max(mtp_good, key=lambda r: (r["decode_tps"], r.get("prompt_tps", 0)))
                        mtp_seed = dict(mtp_best.get("overrides") or {})
                        best_n = int(mtp_seed.get("mtp_draft", 0) or 0)

                        flags = set(STATE.caps.get("flags") or [])
                        if "--spec-draft-p-min" in flags:
                            for pmin in (0.25, 0.50, 0.80):
                                ov = dict(mtp_seed); ov["mtp_p_min"] = pmin
                                if not measured_overrides(ov):
                                    measure(TuneCandidate("MTP p-min %.2f" % pmin, ov), total_hint + 24)
                            mtp_now = [r for r in results if r.get("ok") and r.get("selectable", True)
                                       and int((r.get("overrides") or {}).get("mtp_draft", 0) or 0) > 0]
                            mtp_best = max(mtp_now, key=lambda r: (r["decode_tps"], r.get("prompt_tps", 0)))
                            mtp_seed = dict(mtp_best.get("overrides") or {})
                            pbest = float(mtp_seed.get("mtp_p_min", 0.0) or 0.0)
                            # Direkte Interaktionskandidaten bis 16. p_min 0.8 ist
                            # besonders für lange sichere Draft-Sequenzen interessant.
                            for n, pmin in ((5, pbest), (6, max(pbest, 0.50)),
                                            (8, max(pbest, 0.80)), (12, max(pbest, 0.80)),
                                            (16, max(pbest, 0.80))):
                                ov = dict(mtp_seed); ov["mtp_draft"] = n; ov["mtp_p_min"] = pmin
                                if not measured_overrides(ov):
                                    measure(TuneCandidate("MTP Feinsuche %d / p=%.2f" % (n, pmin), ov), total_hint + 28)
                        else:
                            # Ältere Builds: n_max bis 6 wie in v1.3.0.
                            for n in range(max(4, best_n + 1), 7):
                                ov = dict(mtp_seed); ov["mtp_draft"] = n
                                if not measured_overrides(ov):
                                    measure(TuneCandidate("MTP Feinsuche %d" % n, ov), total_hint + 20)

                # Zweiter Feature-Sweep auf dem bisher globalen Gewinner. Der erste
                # Sweep findet z.B. MTP oder Flash einzeln; dieser Pass kombiniert
                # die Dimensionen erneut. So werden Synergien wie MTP + Flash AUS
                # oder MTP + KV-Typ nicht verpasst, nur weil keine Einzeländerung
                # den späteren gemeinsamen Sweetspot vorweggenommen hat.
                feature_good = [r for r in results if r.get("ok") and r.get("selectable", True)]
                if feature_good:
                    feature_best = max(feature_good, key=lambda r: (r["decode_tps"], r.get("prompt_tps", 0)))
                    feature_ov = dict(feature_best.get("overrides") or {})
                    feature_plan = apply_tuning_overrides(copy.deepcopy(base_plan), STATE.model, STATE.hardware,
                                                          feature_ov, key="") if feature_ov else copy.deepcopy(base_plan)
                    for cand in self._feature_candidates(feature_ov, feature_plan):
                        if not measured_overrides(cand.overrides):
                            cand.label = "Interaktion · " + cand.label.replace("Sockel + ", "")
                            measure(cand, total_hint + 32)

                # -----------------------------------------------------------------
                # Phase 3: Koordinatenabstieg auf dem *global* besten Kandidaten.
                # uBatch/Split/CPU-MoE werden nach MTP/Flash/KV noch einmal lokal
                # nachgezogen, da dein Fable-Test genau diese Interaktion gezeigt hat.
                # -----------------------------------------------------------------
                good_now = [r for r in results if r.get("ok") and r.get("selectable", True)]
                if good_now:
                    joint_best = max(good_now, key=lambda r: (r["decode_tps"], r.get("prompt_tps", 0)))
                    joint_ov = dict(joint_best.get("overrides") or {})
                    tuned_joint = apply_tuning_overrides(copy.deepcopy(base_plan), STATE.model, STATE.hardware,
                                                         joint_ov, key="") if joint_ov else copy.deepcopy(base_plan)
                    ub = int(tuned_joint.ubatch)
                    for nub in sorted({max(64, int(ub * 0.50)), max(64, int(ub * 0.75)),
                                       max(64, int(ub * 0.875)), min(2048, int(ub * 1.25)),
                                       min(2048, int(ub * 1.50))}):
                        if nub == ub:
                            continue
                        ov = dict(joint_ov); ov.update({"ubatch": nub, "batch": max(tuned_joint.batch, nub)})
                        if not measured_overrides(ov):
                            measure(TuneCandidate("Feinsuche uBatch %d" % nub, ov), total_hint + 34)

                    if len(STATE.hardware.gpus) == 2 and tuned_joint.tensor_split:
                        try:
                            a, b = [float(x) for x in tuned_joint.tensor_split.split(",")[:2]]
                            tot = a + b or 1.0; a /= tot
                            for delta in (-0.03, -0.015, 0.015, 0.03):
                                na = max(0.10, min(0.90, a + delta)); nb = 1.0 - na
                                ov = dict(joint_ov); ov["tensor_split"] = "%.3f,%.3f" % (na, nb)
                                if not measured_overrides(ov):
                                    measure(TuneCandidate("Feinsuche GPU-Split %.1f/%.1f" % (na * 100, nb * 100), ov), total_hint + 38)
                        except Exception:
                            pass

                    if STATE.model.is_moe and STATE.caps.get("n_cpu_moe") and tuned_joint.n_cpu_moe > 0:
                        for d in (-1, 1):
                            n = max(0, min(STATE.model.n_layer - 1, tuned_joint.n_cpu_moe + d))
                            ov = dict(joint_ov); ov["n_cpu_moe"] = n
                            if n != tuned_joint.n_cpu_moe and not measured_overrides(ov):
                                measure(TuneCandidate("Feinsuche CPU-MoE %d" % n, ov), total_hint + 40)

            # -----------------------------------------------------------------
            # Phase 4: Bestätigung gegen Messrauschen. Der beste gefundene Kandidat
            # wird mit längerer Serie erneut gemessen. Gespeichert wird die bestätigte
            # Messung, nicht ein glücklicher Einzel-Ausreißer.
            # -----------------------------------------------------------------
            good = [r for r in results if r.get("ok") and r.get("selectable", True)]
            best_seen = max(good, key=lambda r: (r["decode_tps"], r.get("prompt_tps", 0)))
            if deep and (best_seen.get("overrides") or {}) != (baseline.get("overrides") or {}):
                confirm = measure(TuneCandidate("Gewinner bestätigen: %s" % best_seen.get("label", "Sweetspot"),
                                                dict(best_seen.get("overrides") or {})),
                                  total_hint + 42, repeat_count=5)
                if confirm.get("ok") and confirm.get("selectable", True):
                    best = confirm
                else:
                    best = best_seen
            else:
                best = best_seen

            baseline_tps = float(baseline.get("decode_tps") or 0.0)
            best_tps = float(best.get("decode_tps") or 0.0)
            session_improvement = ((best_tps / baseline_tps - 1.0) * 100.0) if baseline_tps > 0 else 0.0

            # Robuste Mindestverbesserung: mindestens 2 %, bei schwankenden Runs
            # zusätzlich oberhalb des beobachteten Baseline-Rauschens.
            def mad_pct(res: Dict[str, Any]) -> float:
                vals = [float(x) for x in (res.get("decode_samples") or []) if float(x) > 0]
                if len(vals) < 2:
                    return 0.0
                med = statistics.median(vals)
                if med <= 0:
                    return 0.0
                mad = statistics.median([abs(x - med) for x in vals])
                return mad / med * 100.0

            noise_pct = max(mad_pct(baseline), mad_pct(best))
            required_gain_pct = max(2.0, noise_pct * 2.5)
            chosen = best if session_improvement >= required_gain_pct else baseline

            # Original-Baseline bleibt über Nachmessungen hinweg unverändert. Dadurch
            # kann die UI nicht mehr durch eine zufällig langsamere neue Baseline einen
            # größeren Gewinn suggerieren.
            if prior_profile:
                original_baseline_tps = float(prior_profile.get("original_baseline_tps") or
                                              prior_profile.get("baseline_tps") or baseline_tps)
            else:
                original_baseline_tps = baseline_tps
            chosen_tps = float(chosen.get("decode_tps") or 0.0)
            original_improvement = ((chosen_tps / original_baseline_tps - 1.0) * 100.0) if original_baseline_tps > 0 else 0.0

            key = (context_tuning_key(STATE.model, STATE.hardware, STATE.caps, profile_name, int(base_plan.ctx))
                   if target_ctx else tuning_key(STATE.model, STATE.hardware, STATE.caps, profile_name))
            entry = {
                "created_at": time.time(), "app_version": APP_VERSION, "tuning_schema": 4,
                "context_size": int(base_plan.ctx),
                "profile": profile_name, "overrides": dict(chosen.get("overrides") or {}),
                "decode_tps": chosen_tps, "prompt_tps": chosen.get("prompt_tps", 0),
                "baseline_tps": baseline_tps, "session_baseline_tps": baseline_tps,
                "original_baseline_tps": original_baseline_tps,
                "best_seen_tps": float(best_seen.get("decode_tps") or 0.0),
                "best_seen_label": best_seen.get("label", ""),
                "winner_label": chosen.get("label", "Baseline"),
                "winner_source": "confirmed" if str(chosen.get("label", "")).startswith("Gewinner bestätigen") else "measured",
                "improvement_pct": round(original_improvement, 2),
                "session_improvement_pct": round(session_improvement, 2),
                "noise_pct": round(noise_pct, 3),
                "required_gain_pct": round(required_gain_pct, 3),
                "original_plan_load_failed": original_plan_load_failed,
                "stable_seed": stable_seed,
                "results": results,
                "model_fingerprint": model_fingerprint(STATE.model),
                "hardware_fingerprint": hardware_fingerprint(STATE.hardware),
                "build_fingerprint": build_fingerprint(STATE.caps),
                "model_name": STATE.model.name, "model_path": STATE.model.path,
                "binary_path": STATE.caps.get("path", ""),
                "mtp_hint": bool(getattr(STATE.model, "mtp_hint", False)),
            }
            if target_ctx:
                entry["overrides"]["ctx"] = int(base_plan.ctx)
                # v1.3.2 keeps a lightweight default pointer for migration/UI, while
                # the authoritative profile remains context-keyed.
            TUNING_PROFILES.put(key, entry)
            auto_start = bool(self.auto_start_after and not context_curve)
            if not context_curve:
                self.auto_start_after = False
            self._set(state="done",
                      message=("Sweetspot gespeichert: %.2f tok/s (%+.1f%% zur festen Original-Baseline; "
                               "Messrauschen %.2f%%)." % (chosen_tps, original_improvement, noise_pct)),
                      progress=1.0, current="", best=entry)
            STATE.replan(reserve_extra_mb=0.0)
            if auto_start:
                self._set(message="Sweetspot gespeichert: %.2f tok/s. Inferenzserver wird automatisch gestartet …" % chosen_tps)
                started = start_server_flow(skip_auto_tune=True)
                if not started.get("ok"):
                    self.mark_auto_failure()
                    self._set(state="error",
                              message="Sweetspot gespeichert, automatischer Serverstart fehlgeschlagen: %s" %
                                      started.get("error", "unbekannter Fehler"),
                              progress=1.0, current="")
        except InterruptedError:
            self._set(state="cancelled", message="Auto-Tuning abgebrochen.", progress=1.0, current="")
        except Exception as exc:
            log_debug(traceback.format_exc())
            if self.auto_start_after:
                self.mark_auto_failure(); self.auto_start_after = False
            self._set(state="error", message="Auto-Tuning: %s" % exc, progress=1.0, current="")



TUNER = AdaptiveTuner()


def detect_nvidia_topology() -> Dict[str, Any]:
    """Liefert nvidia-smi topo -m roh zurück; keine Annahmen über NVLink/PCIe."""
    if not shutil.which("nvidia-smi"):
        return {"available": False, "text": ""}
    rc, out = run_cmd(["nvidia-smi", "topo", "-m"], timeout=12)
    return {"available": rc == 0 and bool(out.strip()), "text": out.strip() if rc == 0 else ""}

# ---------------------------------------------------------------------------
# Serverprozess
# ---------------------------------------------------------------------------

ARG_ERROR_PATTERNS = [
    re.compile(r"error while handling argument \"?(-{1,2}[a-zA-Z0-9-]+)", re.I),
    re.compile(r"invalid argument:?\s*\"?(-{1,2}[a-zA-Z0-9-]+)", re.I),
    re.compile(r"unknown argument:?\s*\"?(-{1,2}[a-zA-Z0-9-]+)", re.I),
    re.compile(r"unrecognized (?:argument|option):?\s*\"?(-{1,2}[a-zA-Z0-9-]+)", re.I),
    re.compile(r"error:\s*invalid parameter for argument:?\s*\"?(-{1,2}[a-zA-Z0-9-]+)", re.I),
]
OOM_PATTERNS = re.compile(
    r"(out of memory|cudaMalloc failed|failed to allocate|ggml_backend_cuda_buffer_type_alloc"
    r"|MTLBuffer|hipMalloc failed|unable to allocate backend buffer)", re.I)
TEMPLATE_ERROR = re.compile(r"(chat template|jinja|minja|failed to parse template)", re.I)
READY_PATTERNS = re.compile(r"(server is listening|HTTP server listening|starting the main loop)", re.I)

VALUE_FLAGS = {
    "-m", "-c", "-ngl", "-t", "-tb", "-b", "-ub", "--host", "--port", "-ctk", "-ctv",
    "--n-cpu-moe", "--tensor-split", "--main-gpu", "--parallel", "--alias",
    "--cache-type-k", "--cache-type-v", "--threads", "--threads-batch",
    "--batch-size", "--ubatch-size", "--n-gpu-layers", "--ctx-size", "--model",
    "--spec-type", "--spec-draft-n", "--spec-draft-n-max", "--split-mode", "--fit",
}
FLAG_ALIASES = {
    "--flash-attn": {"--flash-attn", "-fa"}, "-fa": {"--flash-attn", "-fa"},
    "--cache-type-k": {"-ctk", "--cache-type-k"}, "-ctk": {"-ctk", "--cache-type-k"},
    "--cache-type-v": {"-ctv", "--cache-type-v"}, "-ctv": {"-ctv", "--cache-type-v"},
    "--threads-batch": {"-tb", "--threads-batch"}, "-tb": {"-tb", "--threads-batch"},
    "--n-cpu-moe": {"--n-cpu-moe", "-ncmoe"}, "--jinja": {"--jinja"},
    "--tensor-split": {"-ts", "--tensor-split"}, "--main-gpu": {"-mg", "--main-gpu"},
    "--alias": {"-a", "--alias"}, "--parallel": {"-np", "--parallel"},
}


def strip_flag(args: List[str], flag: str) -> List[str]:
    """Entfernt ein Flag (samt Wert) aus der Argumentliste."""
    targets = FLAG_ALIASES.get(flag, {flag})
    out: List[str] = []
    skip = False
    for i, a in enumerate(args):
        if skip:
            skip = False
            continue
        if a in targets:
            if a in VALUE_FLAGS or a in ("--flash-attn", "-fa"):
                nxt = args[i + 1] if i + 1 < len(args) else ""
                if nxt and not nxt.startswith("-"):
                    skip = True
            continue
        out.append(a)
    return out


def set_flag_value(args: List[str], flag: str, value: str) -> List[str]:
    """Setzt ein CLI-Flag mit Wert genau einmal."""
    out = strip_flag(list(args), flag)
    out += [flag, value]
    return out


def _format_returncode(rc: int) -> str:
    if IS_WIN and rc:
        try:
            unsigned = rc & 0xFFFFFFFF
            if unsigned >= 0x80000000:
                return "%d / 0x%08X" % (rc, unsigned)
        except Exception:
            pass
    return str(rc)


FIT_STAGE_PATTERN = re.compile(r"fitting params to device memory", re.I)
MODEL_UNSUPPORTED_PATTERN = re.compile(
    r"(unknown model architecture|unsupported model architecture|unknown architecture|"
    r"model architecture .* not supported|unsupported model type)", re.I)


class ServerProcess:
    """Startet und überwacht llama-server. Repariert typische Startfehler selbst."""

    MAX_ATTEMPTS = 5

    def __init__(self) -> None:
        self.proc: Optional[subprocess.Popen] = None
        self.lines: deque = deque(maxlen=4000)
        self.seq = 0
        self.lock = threading.Lock()
        self.state = "idle"          # idle | starting | ready | error | stopped
        self.message = ""
        self.args: List[str] = []
        self.port = 0
        self.host = "127.0.0.1"
        self.started_at = 0.0
        self.plan: Optional[Plan] = None
        self.model: Optional[ModelInfo] = None
        self._attempt = 0
        self._retry_ctx: Dict[str, Any] = {}
        self.last_failure: Dict[str, Any] = {}
        self.log_path: str = ""
        self._launch_id = 0
        self._log_write_lock = threading.Lock()

    # -- Logpuffer ------------------------------------------------------
    def add_line(self, text: str, kind: str = "server") -> None:
        now = time.strftime("%H:%M:%S")
        clean = text.rstrip()
        with self.lock:
            self.seq += 1
            self.lines.append({"id": self.seq, "t": now, "text": clean, "kind": kind})
        if self.log_path:
            with self._log_write_lock:
                _append_text_durable(Path(self.log_path), "%s [%s] %s\n" % (now, kind, clean))

    def _begin_persistent_log(self) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = runtime_logs_dir() / ("server-%s.log" % stamp)
        self.log_path = str(path)
        _append_text_durable(path, "Llama Autopilot %s - persistentes Serverprotokoll\n" % APP_VERSION)

    def logs_since(self, since: int) -> List[Dict[str, Any]]:
        with self.lock:
            return [l for l in self.lines if l["id"] > since]

    def clear(self) -> None:
        with self.lock:
            self.lines.clear()

    # -- Steuerung ------------------------------------------------------
    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, args: List[str], port: int, host: str, plan: Plan,
              model: ModelInfo, retry_ctx: Optional[Dict[str, Any]] = None) -> None:
        if self.is_running():
            raise RuntimeError("Es läuft bereits ein Server. Erst stoppen.")
        self.args = list(args)
        self.port = port
        self.host = host
        self.plan = plan
        self.model = model
        self.state = "starting"
        self.message = "Server startet ..."
        self.started_at = time.time()
        self._retry_ctx = retry_ctx or self._retry_ctx or {}
        self._attempt = self._retry_ctx.get("attempt", 0)
        if self._attempt == 0:
            self.last_failure = {}
            self._begin_persistent_log()
        self._launch_id += 1
        launch_id = self._launch_id
        self.add_line(quote_for_shell(args), kind="cmd")
        env = dict(os.environ)
        env.setdefault("GGML_LOG_LEVEL", "info")
        try:
            self.proc = subprocess.Popen(
                args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=1, universal_newlines=True, errors="replace",
                env=env, creationflags=_CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW,
                cwd=str(Path(args[0]).parent) if Path(args[0]).parent.exists() else None,
            )
        except FileNotFoundError:
            self.state = "error"
            self.message = "llama-server nicht gefunden: %s" % args[0]
            self.add_line(self.message, kind="error")
            return
        except Exception as exc:  # noqa: BLE001
            self.state = "error"
            self.message = "Start fehlgeschlagen: %s" % exc
            self.add_line(self.message, kind="error")
            return

        proc = self.proc
        args_snapshot = list(args)
        threading.Thread(target=self._pump, args=(proc, launch_id, args_snapshot), daemon=True).start()
        threading.Thread(target=self._watch_health, args=(proc, launch_id, args_snapshot), daemon=True).start()

    def _remember_success_quirks(self, args_snapshot: List[str]) -> None:
        if "--fit" in args_snapshot:
            try:
                i = args_snapshot.index("--fit")
                if i + 1 < len(args_snapshot) and str(args_snapshot[i + 1]).lower() == "off":
                    path = args_snapshot[0] if args_snapshot else ""
                    if path:
                        STATE.mark_binary_quirk(path, "fit_off", True)
                        self.add_line("Autopilot merkt sich für diesen Build/Treiber: --fit off.", kind="ok")
            except Exception:
                pass

    def _pump(self, proc: subprocess.Popen, launch_id: int, args_snapshot: List[str]) -> None:
        if not proc or not proc.stdout:
            return
        collected: List[str] = []
        for raw in proc.stdout:
            line = raw.rstrip("\n")
            kind = "server"
            low = line.lower()
            if "error" in low or "failed" in low or "assert" in low:
                kind = "error"
            elif "warn" in low:
                kind = "warn"
            self.add_line(line, kind=kind)
            collected.append(line)
            if len(collected) > 400:
                collected = collected[-400:]
            if READY_PATTERNS.search(line) and self.state == "starting" and launch_id == self._launch_id:
                self.state = "ready"
                self.message = "Server läuft"
                self._remember_success_quirks(args_snapshot)
        rc = proc.wait()
        tail = "\n".join(collected)
        if launch_id != self._launch_id:
            return
        if self.state in ("stopping", "stopped"):
            self.state = "stopped"
            self.message = "Server gestoppt"
            return
        if rc != 0 or self.state != "ready":
            self._handle_failure(rc, tail)
        else:
            self.state = "stopped"
            self.message = "Server beendet (Code %d)" % rc

    def _handle_failure(self, rc: int, tail: str) -> None:
        """Selbstheilung: unbekannte Flags entfernen, bei OOM kleiner planen."""
        self.state = "error"
        self.message = "Server beendet mit Code %s" % _format_returncode(rc)

        if self._attempt >= self.MAX_ATTEMPTS:
            self.add_line("Automatische Korrektur aufgegeben nach %d Versuchen."
                          % self._attempt, kind="error")
            return

        # CUDA/PTX-Inkompatibilität ist kein Modell- oder Speicherfehler. Ein erneuter
        # Start desselben Binaries mit anderen llama.cpp-Flags kann sie nicht beheben.
        diagnosis = classify_runtime_failure(tail)
        if diagnosis.get("kind"):
            current_binary = self.args[0] if self.args else ""
            self.last_failure = dict(diagnosis)
            self.last_failure["binary"] = current_binary
            try:
                if current_binary:
                    STATE.mark_binary_failure(current_binary, diagnosis)
            except Exception as exc:  # noqa: BLE001
                log_debug("remember binary failure: %s" % exc)
            self.message = diagnosis.get("message") or "CUDA-Build inkompatibel"
            self.add_line(self.message, kind="error")
            cb = self._retry_ctx.get("binary_fallback")
            if callable(cb):
                self.add_line("Autopilot sucht jetzt einen anderen gefundenen GPU-Build. Kein CPU-Fallback.",
                              kind="fix")
                self._attempt += 1
                self.proc = None
                threading.Thread(target=cb, args=(self._attempt, diagnosis, current_binary),
                                 daemon=True).start()
                return
            self.add_line("Unter Feineinstellung einen anderen CUDA-llama-server wählen oder llama.cpp passend zur GPU neu bauen.",
                          kind="error")
            return

        # Ein älterer Build kann die GGUF-Architektur nicht kennen. Dann ist weiteres
        # Flag-Tuning sinnlos; direkt zum nächsten GPU-Build wechseln.
        if MODEL_UNSUPPORTED_PATTERN.search(tail or ""):
            current_binary = self.args[0] if self.args else ""
            diagnosis = {
                "kind": "model_architecture_unsupported",
                "message": "Dieser llama.cpp-Build unterstützt die Modellarchitektur nicht.",
            }
            self.last_failure = dict(diagnosis, binary=current_binary)
            if current_binary:
                try:
                    STATE.mark_binary_failure(current_binary, diagnosis)
                except Exception:
                    pass
            self.add_line(diagnosis["message"], kind="error")
            cb = self._retry_ctx.get("binary_fallback")
            if callable(cb):
                self._attempt += 1
                self.proc = None
                threading.Thread(target=cb, args=(self._attempt, diagnosis, current_binary), daemon=True).start()
                return

        # llama.cpp weist selbst darauf hin, bei Abstürzen während des automatischen
        # Device-Memory-Fittings mit --fit off zu reproduzieren. Genau das macht
        # Autopilot nun einmal automatisch, bevor der Build verworfen wird.
        if FIT_STAGE_PATTERN.search(tail or ""):
            flags = set(STATE.caps.get("flags") or [])
            already_fit_off = False
            if "--fit" in self.args:
                try:
                    i = self.args.index("--fit")
                    already_fit_off = i + 1 < len(self.args) and str(self.args[i + 1]).lower() == "off"
                except Exception:
                    already_fit_off = False
            if "--fit" in flags and not already_fit_off:
                self.add_line("Build ist während 'fitting params to device memory' beendet worden – einmaliger Neustart mit --fit off.", kind="fix")
                self._restart_with(set_flag_value(self.args, "--fit", "off"))
                return

            current_binary = self.args[0] if self.args else ""
            diagnosis = {
                "kind": "native_crash_during_fit",
                "message": "llama-server ist während des Device-Memory-Fittings abrupt beendet worden.",
            }
            self.last_failure = dict(diagnosis, binary=current_binary, returncode=_format_returncode(rc))
            if current_binary:
                try:
                    STATE.mark_binary_failure(current_binary, diagnosis)
                except Exception:
                    pass
            self.add_line(diagnosis["message"] + " Rückgabecode: " + _format_returncode(rc), kind="error")
            cb = self._retry_ctx.get("binary_fallback")
            if callable(cb):
                self._attempt += 1
                self.proc = None
                threading.Thread(target=cb, args=(self._attempt, diagnosis, current_binary), daemon=True).start()
                return

        for pattern in ARG_ERROR_PATTERNS:
            m = pattern.search(tail)
            if m:
                flag = m.group(1)
                new_args = strip_flag(self.args, flag)
                if new_args != self.args:
                    self.add_line(
                        "Dein llama.cpp-Build kennt '%s' nicht – Option entfernt, neuer Versuch."
                        % flag, kind="fix")
                    self._restart_with(new_args)
                    return

        if TEMPLATE_ERROR.search(tail) and "--jinja" in self.args:
            self.add_line("Chat-Template macht Probleme – starte ohne --jinja.", kind="fix")
            self._restart_with(strip_flag(self.args, "--jinja"))
            return

        if OOM_PATTERNS.search(tail):
            cb = self._retry_ctx.get("replan")
            if callable(cb):
                self.add_line("Zu wenig Speicher – Plan wird mit größerem Puffer neu berechnet.",
                              kind="fix")
                self._attempt += 1
                threading.Thread(target=cb, args=(self._attempt,), daemon=True).start()
                return

        self.add_line("Start fehlgeschlagen. Details stehen im persistenten Protokoll: %s" % (self.log_path or "nicht verfügbar"), kind="error")

    def _restart_with(self, args: List[str]) -> None:
        self._attempt += 1
        ctx = dict(self._retry_ctx)
        ctx["attempt"] = self._attempt
        self.proc = None
        time.sleep(0.4)
        try:
            self.start(args, self.port, self.host, self.plan, self.model, retry_ctx=ctx)
        except Exception as exc:  # noqa: BLE001
            self.add_line("Neustart fehlgeschlagen: %s" % exc, kind="error")

    def _watch_health(self, proc: subprocess.Popen, launch_id: int, args_snapshot: List[str]) -> None:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = "http://127.0.0.1:%d/health" % self.port
        deadline = time.time() + 1800
        while time.time() < deadline:
            if launch_id != self._launch_id:
                return
            if proc.poll() is not None:
                return
            if self.state == "ready":
                return
            try:
                with opener.open(url, timeout=2) as resp:
                    if resp.status == 200:
                        self.state = "ready"
                        self.message = "Server läuft"
                        self._remember_success_quirks(args_snapshot)
                        self.add_line("Bereit: http://127.0.0.1:%d" % self.port, kind="ok")
                        return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.0)

    def stop(self, timeout: float = 12.0) -> None:
        proc = self.proc
        if not proc or proc.poll() is not None:
            self.state = "stopped"
            return
        self.state = "stopping"
        self.add_line("Server wird gestoppt ...", kind="info")
        try:
            if IS_WIN:
                proc.terminate()
            else:
                proc.terminate()
            proc.wait(timeout=timeout)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
        self.state = "stopped"
        self.message = "Server gestoppt"


SERVER = ServerProcess()


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def free_port(start: int = 8080, host: str = "127.0.0.1") -> int:
    for port in range(start, start + 60):
        if port_is_free(port, host):
            return port
    return start


# ---------------------------------------------------------------------------
# Completion Guardian / stabiler API-Gateway
# ---------------------------------------------------------------------------

_COMPLETION_PATHS = {"/completion", "/v1/completions", "/v1/chat/completions", "/v1/responses"}


def _json_finish_reason(obj: Dict[str, Any]) -> str:
    if not isinstance(obj, dict):
        return ""
    if str(obj.get("stop_type") or "").lower() == "limit":
        return "length"
    choices = obj.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return str(choices[0].get("finish_reason") or choices[0].get("stop_reason") or "").lower()
    return str(obj.get("stop_reason") or "").lower()


def _json_is_truncated(obj: Dict[str, Any]) -> bool:
    return bool(isinstance(obj, dict) and (obj.get("truncated") is True or _json_finish_reason(obj) in ("length", "max_tokens")))


def _merge_chat_continuation(base: Dict[str, Any], nxt: Dict[str, Any]) -> Dict[str, Any]:
    """Führt nicht-streamende Chat-Fortsetzungen zu einer OAI-Antwort zusammen."""
    out = copy.deepcopy(base)
    try:
        c0 = out.get("choices", [])[0]
        c1 = nxt.get("choices", [])[0]
        m0 = c0.setdefault("message", {})
        m1 = c1.get("message") if isinstance(c1.get("message"), dict) else {}
        for key in ("content", "reasoning_content", "reasoning"):
            a = m0.get(key)
            b = m1.get(key)
            if isinstance(b, str) and b:
                m0[key] = (a if isinstance(a, str) else "") + b
        c0["finish_reason"] = c1.get("finish_reason")
        if "stop_reason" in c1:
            c0["stop_reason"] = c1.get("stop_reason")
        if isinstance(nxt.get("usage"), dict):
            u0 = out.setdefault("usage", {})
            u1 = nxt["usage"]
            for k in ("completion_tokens", "total_tokens"):
                try:
                    u0[k] = int(u0.get(k) or 0) + int(u1.get(k) or 0)
                except Exception:
                    pass
        if isinstance(nxt.get("timings"), dict):
            out["timings"] = copy.deepcopy(nxt["timings"])
        out["truncated"] = bool(nxt.get("truncated", False))
    except Exception:
        return out
    return out


def _assistant_prefill_from_response(obj: Dict[str, Any]) -> str:
    try:
        msg = obj.get("choices", [])[0].get("message", {})
        for key in ("content", "reasoning_content", "reasoning"):
            v = msg.get(key)
            if isinstance(v, str) and v:
                return v
    except Exception:
        pass
    return _response_output_text(obj)


class GuardianHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "llama-autopilot-guardian/%s" % APP_VERSION

    def log_message(self, fmt: str, *args: Any) -> None:
        log_debug("guardian %s" % (fmt % args))

    @property
    def guardian(self):
        return getattr(self.server, "guardian")

    def do_GET(self) -> None:  # noqa: N802
        self.guardian.handle(self, "GET")

    def do_POST(self) -> None:  # noqa: N802
        self.guardian.handle(self, "POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self.guardian.handle(self, "DELETE")


class ContextCapacityError(RuntimeError):
    pass


class CompletionGuardian:
    """Lokaler API-Gateway vor llama-server.

    Ziele v1.3.2:
    - öffentlicher Port bleibt stabil, auch wenn Autopilot intern Kontextprofile wechselt;
    - künstliche max_tokens/n_predict-Grenzen werden bei gewünschtem Unlimited-Modus entfernt;
    - Eingabetokens wählen live das kleinste ausreichend große, bereits gelernte Kontextprofil;
    - reale Timings fließen zurück in die Profilstatistik.
    """

    def __init__(self) -> None:
        self.httpd: Optional[ThreadingHTTPServer] = None
        self.thread: Optional[threading.Thread] = None
        self.public_port = 0
        self.backend_port = 0
        self.host = "127.0.0.1"
        self.state = "stopped"
        self.message = ""
        self.lock = threading.RLock()
        self.switch_lock = threading.Lock()
        self.active_requests = 0
        self.last_switch = 0.0
        self.last_required_ctx = 0
        self.last_input_tokens = 0
        self.last_output_reserve = int(CONFIG.get("context_output_reserve") or 8192)

    def is_running(self) -> bool:
        return bool(self.httpd and self.thread and self.thread.is_alive())

    def start(self, public_port: int, backend_port: int, host: str = "127.0.0.1") -> None:
        with self.lock:
            if self.is_running():
                self.backend_port = int(backend_port)
                return
            self.public_port = int(public_port)
            self.backend_port = int(backend_port)
            self.host = host
            httpd = ThreadingHTTPServer((host, int(public_port)), GuardianHTTPHandler)
            httpd.daemon_threads = True
            httpd.guardian = self
            self.httpd = httpd
            self.state = "running"
            self.message = "Completion Guardian aktiv"
            self.thread = threading.Thread(target=httpd.serve_forever, daemon=True, name="completion-guardian")
            self.thread.start()

    def stop(self) -> None:
        with self.lock:
            httpd = self.httpd
            self.httpd = None
            self.state = "stopped"
            self.message = ""
        if httpd:
            try:
                httpd.shutdown(); httpd.server_close()
            except Exception:
                pass

    def set_backend(self, port: int) -> None:
        with self.lock:
            self.backend_port = int(port)

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {"enabled": bool(CONFIG.get("guardian_enabled", True)), "state": self.state,
                    "running": self.is_running(), "public_port": self.public_port,
                    "backend_port": self.backend_port, "active_requests": self.active_requests,
                    "unlimited_output": bool(CONFIG.get("guardian_unlimited_output", True)),
                    "last_required_ctx": int(self.last_required_ctx or 0),
                    "last_input_tokens": int(self.last_input_tokens or 0),
                    "output_reserve": int(self.last_output_reserve or 0)}

    def _upstream_url(self, path: str) -> str:
        return "http://127.0.0.1:%d%s" % (int(self.backend_port), path)

    def _read_body(self, h: BaseHTTPRequestHandler) -> bytes:
        try:
            n = int(h.headers.get("Content-Length") or 0)
            return h.rfile.read(n) if n > 0 else b""
        except Exception:
            return b""

    def _send_raw(self, h: BaseHTTPRequestHandler, code: int, body: bytes,
                  headers: Optional[Dict[str, str]] = None) -> None:
        h.send_response(code)
        headers = headers or {}
        for k, v in headers.items():
            if k.lower() in ("content-length", "transfer-encoding", "connection", "server", "date"):
                continue
            h.send_header(k, v)
        h.send_header("Content-Length", str(len(body)))
        h.send_header("Connection", "close")
        h.end_headers()
        try:
            h.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _request_json(self, path: str, body: Dict[str, Any], timeout: float = 3600.0) -> Dict[str, Any]:
        return _post_json(self._upstream_url(path), body, timeout)

    def _count_chat_tokens(self, body: Dict[str, Any]) -> int:
        try:
            probe = copy.deepcopy(body)
            probe.pop("stream", None)
            obj = self._request_json("/v1/chat/completions/input_tokens", probe, 20.0)
            return int(obj.get("input_tokens") or 0)
        except Exception:
            return 0

    def _prepare_completion_body(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        out = copy.deepcopy(body)
        if bool(CONFIG.get("guardian_unlimited_output", True)) and path in _COMPLETION_PATHS:
            # llama.cpp akzeptiert -1 für n_predict/max_tokens: unbegrenzt bis EOS/Stop.
            for key in ("max_tokens", "max_completion_tokens", "n_predict"):
                if key in out or path != "/v1/responses":
                    out[key] = -1
            # Responses-API: kein künstliches Output-Limit weiterreichen. Ohne
            # max_output_tokens darf llama-server sein eigenes unbegrenztes Budget nutzen.
            if path == "/v1/responses":
                out.pop("max_output_tokens", None)
        return out

    def _maybe_switch_context(self, path: str, body: Dict[str, Any]) -> None:
        if path != "/v1/chat/completions" or not bool(CONFIG.get("runtime_optimizer", True)):
            return
        if not (STATE.model and STATE.hardware and STATE.caps.get("path") and STATE.plan):
            return
        tokens = self._count_chat_tokens(body)
        if tokens <= 0:
            return
        base_reserve = max(1024, int(CONFIG.get("context_output_reserve") or 8192))
        reserve = TUNING_PROFILES.adaptive_output_reserve(STATE.model, STATE.hardware, STATE.caps,
                                                         CONFIG.get("profile", "sweetspot"), base_reserve)
        self.last_output_reserve = reserve
        required = tokens + reserve
        self.last_input_tokens = tokens
        self.last_required_ctx = required
        current = int(STATE.plan.ctx or 0)
        profile_name = CONFIG.get("profile", "sweetspot")
        prof = TUNING_PROFILES.best_for_required_context(STATE.model, STATE.hardware, STATE.caps,
                                                        profile_name, required)
        if not prof:
            profiles = TUNING_PROFILES.context_profiles(STATE.model, STATE.hardware, STATE.caps, profile_name)
            if not profiles:
                return
            largest = max(profiles, key=lambda x: int(x.get("context_size") or 0))
            max_ctx = int(largest.get("context_size") or 0)
            if tokens >= max_ctx:
                raise ContextCapacityError(
                    "Die Eingabe benötigt %s Token, das größte vollständig eingemessene CUDA-Kontextprofil hat %s. "
                    "Autopilot startet keine still gekürzte Anfrage." % (de_num(tokens), de_num(max_ctx)))
            # Die Eingabe selbst passt noch, nur die gewünschte Antwortreserve nicht.
            # Nimm das Maximum statt ein kleineres Profil; Unlimited-Output/Context-
            # Shift kann dann weiterarbeiten, ohne einen künstlichen max_tokens-Cut.
            prof = largest
        target = int(prof.get("context_size") or 0)
        if target <= 0 or target == current:
            return
        # Größer sofort, kleiner nur mit Hysterese, damit wechselnde Chatgrößen nicht
        # ständig teure Modellneustarts auslösen.
        switch_down = target < current
        if switch_down and not (current >= int(target * 1.5) and time.time() - self.last_switch > 300):
            return
        # Startparameter dürfen nicht geändert werden, solange eine andere Anfrage
        # noch auf dem internen Server dekodiert. Der aktuelle Request zählt selbst
        # als 1; wir warten deshalb auf Exklusivität statt einen fremden Stream durch
        # einen Backend-Neustart abzuschneiden.
        deadline = time.time() + 3600.0
        while time.time() < deadline:
            with self.lock:
                if self.active_requests <= 1:
                    break
            time.sleep(0.10)
        else:
            raise RuntimeError("Kontextprofil-Wechsel wartete zu lange auf eine laufende Anfrage.")
        with self.switch_lock:
            if hot_switch_context_profile(target, backend_port=self.backend_port):
                self.last_switch = time.time()

    def _record_runtime(self, obj: Dict[str, Any], input_tokens: int = 0) -> None:
        if not bool(CONFIG.get("runtime_optimizer", True)):
            return
        if not (STATE.model and STATE.hardware and STATE.caps.get("path") and STATE.plan):
            return
        timings = obj.get("timings") if isinstance(obj, dict) and isinstance(obj.get("timings"), dict) else {}
        try:
            d = float(timings.get("predicted_per_second") or 0)
        except Exception:
            d = 0.0
        try:
            p = float(timings.get("prompt_per_second") or 0)
        except Exception:
            p = 0.0
        try:
            out_n = int(timings.get("predicted_n") or (obj.get("usage") or {}).get("completion_tokens") or 0)
        except Exception:
            out_n = 0
        if d > 0:
            TUNING_PROFILES.update_runtime_sample(STATE.model, STATE.hardware, STATE.caps,
                                                 CONFIG.get("profile", "sweetspot"), int(STATE.plan.ctx),
                                                 d, p, input_tokens, out_n)

    def _chat_with_guard(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        first = self._request_json(path, body, 24 * 3600.0)
        self._record_runtime(first, self.last_input_tokens)
        if not _json_is_truncated(first):
            first.setdefault("autopilot_guardian", {"complete": True, "continuations": 0})
            return first
        max_cont = max(1, int(CONFIG.get("guardian_max_continuations") or 16))
        merged = copy.deepcopy(first)
        messages = list(body.get("messages") or [])
        continuations = 0
        while _json_is_truncated(merged) and continuations < max_cont:
            prefill = _assistant_prefill_from_response(merged)
            if not prefill:
                break
            cont_body = copy.deepcopy(body)
            cont_body["messages"] = messages + [{"role": "assistant", "content": prefill}]
            cont_body["stream"] = False
            cont_body["max_tokens"] = -1
            cont_body["n_predict"] = -1
            nxt = self._request_json(path, cont_body, 24 * 3600.0)
            merged = _merge_chat_continuation(merged, nxt)
            continuations += 1
            self._record_runtime(nxt, self.last_input_tokens)
        complete = not _json_is_truncated(merged)
        merged["autopilot_guardian"] = {"complete": complete, "continuations": continuations,
                                         "reason": "natural_stop" if complete else "continuation_guard_exhausted"}
        if not complete:
            # Niemals still abschneiden: der Client sieht explizit, dass keine
            # vollständige natürliche Beendigung erreicht wurde.
            try:
                merged["choices"][0]["finish_reason"] = "autopilot_incomplete"
            except Exception:
                pass
        return merged

    def handle(self, h: BaseHTTPRequestHandler, method: str) -> None:
        with self.lock:
            self.active_requests += 1
        try:
            raw = self._read_body(h) if method in ("POST", "PUT", "PATCH") else b""
            path = h.path
            body_obj: Optional[Dict[str, Any]] = None
            if raw and "application/json" in (h.headers.get("Content-Type") or ""):
                try:
                    x = json.loads(raw.decode("utf-8"))
                    body_obj = x if isinstance(x, dict) else None
                except Exception:
                    body_obj = None
            if method == "POST" and body_obj is not None and path.split("?", 1)[0] in _COMPLETION_PATHS:
                clean_path = path.split("?", 1)[0]
                guarded = self._prepare_completion_body(clean_path, body_obj)
                try:
                    self._maybe_switch_context(clean_path, guarded)
                except ContextCapacityError as exc:
                    data = json.dumps({"error": {"message": str(exc), "type": "autopilot_context_capacity"}},
                                      ensure_ascii=False).encode("utf-8")
                    self._send_raw(h, 413, data, {"Content-Type": "application/json; charset=utf-8",
                                                  "X-Llama-Autopilot-Guardian": "1"})
                    return
                if clean_path == "/v1/chat/completions" and not bool(guarded.get("stream")):
                    try:
                        obj = self._chat_with_guard(clean_path, guarded)
                        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                        self._send_raw(h, 200, data, {"Content-Type": "application/json; charset=utf-8",
                                                     "X-Llama-Autopilot-Guardian": "1"})
                        return
                    except urllib.error.HTTPError as exc:
                        data = exc.read() if hasattr(exc, "read") else str(exc).encode()
                        self._send_raw(h, int(exc.code), data, {"Content-Type": "application/json"})
                        return
                    except Exception as exc:
                        self._send_raw(h, 502, json.dumps({"error": {"message": str(exc), "type": "autopilot_gateway_error"}}).encode(),
                                       {"Content-Type": "application/json"})
                        return
                raw = json.dumps(guarded, ensure_ascii=False).encode("utf-8")

            # Generischer Proxy. Streaming bleibt Streaming; da das Tokenlimit vorher
            # auf -1 gesetzt wurde, endet es nicht mehr wegen max_tokens.
            req = urllib.request.Request(self._upstream_url(path), data=(raw if method != "GET" else None), method=method)
            for k, v in h.headers.items():
                if k.lower() not in ("host", "content-length", "connection", "accept-encoding"):
                    req.add_header(k, v)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                with opener.open(req, timeout=24 * 3600.0) as resp:
                    ctype = resp.headers.get("Content-Type", "application/octet-stream")
                    if "text/event-stream" in ctype:
                        h.send_response(resp.status)
                        h.send_header("Content-Type", ctype)
                        h.send_header("Cache-Control", "no-cache")
                        h.send_header("Connection", "close")
                        h.send_header("X-Llama-Autopilot-Guardian", "1")
                        h.end_headers()
                        while True:
                            chunk = resp.readline()
                            if not chunk:
                                break
                            h.wfile.write(chunk); h.wfile.flush()
                        return
                    data = resp.read()
                    self._send_raw(h, resp.status, data, {"Content-Type": ctype,
                                                         "X-Llama-Autopilot-Guardian": "1"})
            except urllib.error.HTTPError as exc:
                data = exc.read() if hasattr(exc, "read") else str(exc).encode()
                self._send_raw(h, int(exc.code), data, {"Content-Type": exc.headers.get("Content-Type", "application/json")})
            except Exception as exc:
                self._send_raw(h, 503, json.dumps({"error": {"message": "llama-server intern nicht erreichbar: %s" % exc,
                                                               "type": "autopilot_backend_unavailable"}}).encode("utf-8"),
                               {"Content-Type": "application/json; charset=utf-8"})
        finally:
            with self.lock:
                self.active_requests = max(0, self.active_requests - 1)


GUARDIAN = CompletionGuardian()


# ---------------------------------------------------------------------------
# Anwendungszustand
# ---------------------------------------------------------------------------

class AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.hardware: Optional[Hardware] = None
        self.topology: Dict[str, Any] = {"available": False, "text": ""}
        self.nvidia_info: Dict[str, Any] = {"available": False, "driver": "", "cuda_api": "", "compute_caps": []}
        self.binaries: List[Dict[str, Any]] = []
        self.caps: Dict[str, Any] = {}
        self.models: List[Dict[str, Any]] = []
        self.model: Optional[ModelInfo] = None
        self.plan: Optional[Plan] = None
        self.model_error = ""
        self.scan = {"binary": "idle", "models": "idle"}
        self.notice = ""
        self.reserve_extra_mb = 0.0

    # -- Hardware -------------------------------------------------------
    def refresh_hardware(self) -> Hardware:
        self.hardware = detect_hardware()
        self.topology = detect_nvidia_topology()
        self.nvidia_info = nvidia_runtime_info(force=True) if self.hardware.backend == "cuda" else {
            "available": False, "driver": "", "cuda_api": "", "compute_caps": []}
        return self.hardware

    # -- Binary ---------------------------------------------------------
    def scan_binaries(self) -> None:
        self.scan["binary"] = "running"
        try:
            saved = CONFIG.get("llama_server_path") or ""
            found = []
            if saved and Path(saved).exists():
                found.append({"path": saved, "version": "", "score": 999})
            for entry in find_llama_server():
                if not any(e["path"].lower() == entry["path"].lower() for e in found):
                    found.append(entry)
            for entry in found:
                entry["failure"] = known_binary_failure(entry["path"], self.hardware)
            self.binaries = found
            if found:
                # Ein auf exakt diesem Treiber/Hardwarezustand bereits als inkompatibel
                # erkanntes Binary wird nicht wieder blind bevorzugt.
                preferred = next((e for e in found if not e.get("failure")), found[0])
                self.select_binary(preferred["path"], persist=(not saved or preferred["path"] != saved))
                if preferred.get("failure"):
                    self.notice = "Der gefundene llama-server ist für diesen CUDA-Treiber bereits als inkompatibel markiert."
            else:
                self.caps = {}
        except Exception as exc:  # noqa: BLE001
            log_debug("scan_binaries: %s\n%s" % (exc, traceback.format_exc()))
        finally:
            self.scan["binary"] = "done"

    def select_binary(self, path: str, persist: bool = True) -> Dict[str, Any]:
        caps = probe_binary(path)
        flags = set(caps.get("flags") or [])
        caps["flash_attn"] = ("--flash-attn" in flags) if flags else True
        caps["n_cpu_moe"] = "--n-cpu-moe" in flags
        caps["arch_compat"] = cuda_arch_compatibility(caps, self.nvidia_info) if self.hardware and self.hardware.backend == "cuda" else "unknown"
        caps["known_failure"] = known_binary_failure(path, self.hardware)
        caps["known_quirks"] = known_binary_quirks(path, self.hardware)
        self.caps = caps
        for entry in self.binaries:
            if entry["path"] == path:
                entry["version"] = caps.get("version", "")
                entry["failure"] = known_binary_failure(path, self.hardware)
                entry["gpu_backend_hint"] = caps.get("gpu_backend_hint", "unknown")
                entry["cuda_archs"] = caps.get("cuda_archs", [])
                entry["arch_compat"] = caps.get("arch_compat", "unknown")
        if persist:
            CONFIG.set("llama_server_path", path)
            CONFIG.save()
        return caps

    def mark_binary_failure(self, path: str, diagnosis: Dict[str, Any]) -> None:
        remember_binary_failure(path, self.hardware, diagnosis, self.caps if self.caps.get("path") == path else None)
        for entry in self.binaries:
            if entry["path"].lower() == path.lower():
                entry["failure"] = known_binary_failure(path, self.hardware)
        if self.caps.get("path", "").lower() == path.lower():
            self.caps["known_failure"] = known_binary_failure(path, self.hardware)

    def mark_binary_quirk(self, path: str, name: str, value: Any = True) -> None:
        remember_binary_quirk(path, self.hardware, name, value)
        if self.caps.get("path", "").lower() == path.lower():
            self.caps["known_quirks"] = known_binary_quirks(path, self.hardware)

    def next_binary_candidate(self, exclude: Iterable[str]) -> Optional[Dict[str, Any]]:
        """Nächstes nicht als inkompatibel bekanntes Binary.

        Auf CUDA-Systemen wird ein explizit als CPU-only erkanntes Binary nicht als
        automatischer Fallback verwendet. Es gibt bewusst keinen stillen CPU-Fallback.
        """
        blocked = {str(x).lower() for x in exclude}
        for entry in self.binaries:
            path = str(entry.get("path") or "")
            if not path or path.lower() in blocked:
                continue
            if known_binary_failure(path, self.hardware):
                continue
            caps = probe_binary(path)
            if not caps.get("ok"):
                continue
            if self.hardware and self.hardware.backend == "cuda":
                caps["arch_compat"] = cuda_arch_compatibility(caps, self.nvidia_info)
                if caps.get("gpu_backend_hint") == "no" or caps.get("arch_compat") == "mismatch":
                    continue
            return caps
        return None

    # -- Modelle --------------------------------------------------------
    def model_dirs(self) -> List[Path]:
        dirs = [Path(d) for d in (CONFIG.get("model_dirs") or [])]
        if not dirs:
            dirs = default_model_dirs()
        return dirs

    def scan_models(self) -> None:
        self.scan["models"] = "running"
        try:
            self.models = scan_models(self.model_dirs())
        except Exception as exc:  # noqa: BLE001
            log_debug("scan_models: %s" % exc)
        finally:
            self.scan["models"] = "done"

    def select_model(self, path: str) -> None:
        p = Path(path)
        self.model_error = ""
        self.plan = None
        if not p.exists():
            self.model = None
            self.model_error = "Datei nicht gefunden: %s" % path
            return
        try:
            self.model = read_model_cached(p)
        except GGUFError as exc:
            self.model = None
            self.model_error = "GGUF konnte nicht gelesen werden: %s" % exc
            return
        except Exception as exc:  # noqa: BLE001
            self.model = None
            self.model_error = "Fehler beim Lesen: %s" % exc
            return
        CONFIG.set("last_model", str(p))
        CONFIG.save()
        known = {m["path"].lower() for m in self.models}
        if str(p).lower() not in known:
            try:
                size = sum(sp.stat().st_size for sp in shard_files(p))
            except OSError:
                size = 0
            self.models.insert(0, {"path": str(p), "name": p.stem, "dir": str(p.parent),
                                   "size_bytes": size, "shards": len(shard_files(p))})
        self.replan()

    def replan(self, reserve_extra_mb: Optional[float] = None) -> Optional[Plan]:
        if reserve_extra_mb is not None:
            self.reserve_extra_mb = reserve_extra_mb
        if not self.model:
            self.plan = None
            return None
        if not self.hardware:
            self.refresh_hardware()
        profile_name = CONFIG.get("profile", "sweetspot")
        plan = build_plan(
            self.model, self.hardware,
            profile=profile_name,
            reserve_extra_mb=self.reserve_extra_mb + float(CONFIG.get("reserve_override_mb") or 0),
            caps=self.caps,
        )
        if CONFIG.get("autotune_apply", True):
            # v1.3.2.1: Ohne manuell gesetzte Kontextgröße startet Autopilot mit dem
            # größten BEREITS GEMESSENEN Kontextprofil. Es findet KEINE erneute
            # Einmessung statt. Der gespeicherte Sweetspot genau dieser Kontextgröße
            # (uBatch/MTP/Flash/KV/Split/...) wird vollständig wiederhergestellt.
            manual_ctx_raw = (CONFIG.get("manual") or {}).get("ctx")
            profiles = TUNING_PROFILES.context_profiles(self.model, self.hardware, self.caps, profile_name)
            learned = None
            requested_ctx = int(plan.ctx)
            if manual_ctx_raw not in (None, ""):
                try:
                    requested_ctx = int(manual_ctx_raw)
                except Exception:
                    requested_ctx = int(plan.ctx)
                learned = TUNING_PROFILES.best_for_required_context(
                    self.model, self.hardware, self.caps, profile_name, requested_ctx)
            elif str(CONFIG.get("start_context_policy") or "max_confirmed") == "max_confirmed" and profiles:
                max_ctx = max(int(p.get("context_size") or 0) for p in profiles)
                same = [p for p in profiles if int(p.get("context_size") or 0) == max_ctx]
                # Falls durch Migration/alte Pointer mehrere Einträge derselben Größe
                # existieren, nimm den schnellsten tatsächlich gemessenen Datensatz.
                learned = max(same, key=lambda x: float(x.get("runtime_decode_tps") or x.get("decode_tps") or 0.0))
                requested_ctx = max_ctx
            else:
                learned = TUNING_PROFILES.best_for_required_context(
                    self.model, self.hardware, self.caps, profile_name, requested_ctx)

            if learned and isinstance(learned.get("overrides"), dict):
                learned_ctx = int(learned.get("context_size") or requested_ctx)
                key = context_tuning_key(self.model, self.hardware, self.caps, profile_name, learned_ctx)
                plan = apply_tuning_overrides(plan, self.model, self.hardware, learned["overrides"], key=key)
                # Kontext ist Teil der Profilidentität und wird deshalb explizit
                # gesetzt, auch wenn ein älterer gespeicherter Override kein ctx-Feld hatte.
                plan.ctx = learned_ctx
            else:
                key = tuning_key(self.model, self.hardware, self.caps, profile_name)
                learned = TUNING_PROFILES.get_current(self.model, self.hardware, self.caps, profile_name)
                if learned and isinstance(learned.get("overrides"), dict):
                    plan = apply_tuning_overrides(plan, self.model, self.hardware, learned["overrides"], key=key)
        manual = CONFIG.get("manual") or {}
        applied = []

        def as_int(key, lo, hi):
            raw = manual.get(key)
            if raw in (None, ""):
                return None
            try:
                return max(lo, min(hi, int(str(raw).strip())))
            except (TypeError, ValueError):
                plan.warnings.append("'%s' ist keine gültige Zahl – Wert wird ignoriert." % raw)
                return None

        val = as_int("ctx", 256, 4_000_000)
        if val is not None:
            plan.ctx = val
            applied.append("Kontext")
        val = as_int("ngl", 0, 9999)
        if val is not None:
            plan.ngl = val
            applied.append("GPU-Layer")
        val = as_int("threads", 1, 512)
        if val is not None:
            plan.threads = val
            applied.append("Threads")
        if manual.get("kv_type") in KV_BYTES:
            plan.kv_type = str(manual["kv_type"])
            applied.append("KV-Typ")
        if applied:
            plan.warnings.append("Manuell gesetzt: %s - der Speicherplan stimmt "
                                 "dann eventuell nicht mehr." % ", ".join(applied))
        self.plan = plan
        return plan

    def command(self, port: int) -> List[str]:
        if not (self.model and self.plan and self.caps.get("path")):
            return []
        host = "0.0.0.0" if CONFIG.get("expose_lan") else "127.0.0.1"
        args = build_command(self.caps["path"], self.model, self.plan, port,
                             self.caps, host=host,
                             jinja=bool(CONFIG.get("jinja", True)),
                             extra=str(CONFIG.get("extra_args") or ""))
        quirks = self.caps.get("known_quirks") or {}
        if quirks.get("fit_off") and "--fit" in set(self.caps.get("flags") or []):
            args = set_flag_value(args, "--fit", "off")
        return args

    def snapshot(self) -> Dict[str, Any]:
        hw = self.hardware.to_dict() if self.hardware else None
        port = int(CONFIG.get("port") or 8080)
        return {
            "version": APP_VERSION,
            "platform": platform.system(),
            "hardware": hw,
            "binaries": self.binaries,
            "binary": self.caps.get("path", ""),
            "binary_version": self.caps.get("version", ""),
            "caps": {"flash_attn": self.caps.get("flash_attn", False),
                     "n_cpu_moe": self.caps.get("n_cpu_moe", False),
                     "no_kv_offload": self.caps.get("no_kv_offload", False),
                     "mtp": self.caps.get("mtp", False),
                     "gpu_backend_hint": self.caps.get("gpu_backend_hint", "unknown"),
                     "cuda_archs": self.caps.get("cuda_archs", []),
                     "arch_compat": self.caps.get("arch_compat", "unknown"),
                     "known_failure": self.caps.get("known_failure"),
                     "known_quirks": self.caps.get("known_quirks") or {},
                     "known_flags": len(self.caps.get("flags") or [])},
            "topology": self.topology,
            "nvidia": self.nvidia_info,
            "models": self.models,
            "model": self.model.to_dict() if self.model else None,
            "model_error": self.model_error,
            "plan": self.plan.to_dict() if self.plan else None,
            "command": self.command(SERVER.port or port),
            "command_text": quote_for_shell(self.command(SERVER.port or port)),
            "scan": dict(self.scan),
            "model_dirs": [str(d) for d in self.model_dirs()],
            "config": {
                "port": port,
                "profile": CONFIG.get("profile", "sweetspot"),
                "expose_lan": bool(CONFIG.get("expose_lan")),
                "jinja": bool(CONFIG.get("jinja", True)),
                "extra_args": CONFIG.get("extra_args", ""),
                "autotune_apply": bool(CONFIG.get("autotune_apply", True)),
                "autotune_first_use": bool(CONFIG.get("autotune_first_use", True)),
                "context_autotune": bool(CONFIG.get("context_autotune", True)),
                "context_cuda_only": bool(CONFIG.get("context_cuda_only", True)),
                "context_output_reserve": int(CONFIG.get("context_output_reserve") or 8192),
                "runtime_optimizer": bool(CONFIG.get("runtime_optimizer", True)),
                "guardian_enabled": bool(CONFIG.get("guardian_enabled", True)),
                "guardian_unlimited_output": bool(CONFIG.get("guardian_unlimited_output", True)),
                "manual": CONFIG.get("manual") or {},
                "last_model": CONFIG.get("last_model", ""),
            },
            "profiles": {k: {"label": v["label"], "desc": v["desc"]} for k, v in PROFILES.items()},
            "server": {
                "state": SERVER.state,
                "message": SERVER.message,
                "running": SERVER.is_running(),
                "port": (GUARDIAN.public_port if GUARDIAN.is_running() else SERVER.port),
                "backend_port": SERVER.port,
                "url": ("http://127.0.0.1:%d" % GUARDIAN.public_port if GUARDIAN.is_running()
                        else ("http://127.0.0.1:%d" % SERVER.port if SERVER.port else "")),
                "uptime": int(time.time() - SERVER.started_at) if SERVER.is_running() else 0,
                "last_failure": copy.deepcopy(SERVER.last_failure),
                "log_path": SERVER.log_path,
            },
            "guardian": GUARDIAN.snapshot(),
            "tuner": TUNER.snapshot(),
            "context_profiles": (TUNING_PROFILES.context_profiles(self.model, self.hardware, self.caps, CONFIG.get("profile", "sweetspot"))
                                 if self.model and self.hardware and self.caps.get("path") else []),
            "learned_profile": ((TUNING_PROFILES.best_for_required_context(self.model, self.hardware, self.caps,
                                                                         CONFIG.get("profile", "sweetspot"),
                                                                         int(self.plan.ctx if self.plan else 1))
                                 or TUNING_PROFILES.get_current(self.model, self.hardware, self.caps, CONFIG.get("profile", "sweetspot")))
                                if self.model and self.hardware and self.caps.get("path") else None),
            "auto_tune_required": (bool(CONFIG.get("autotune_first_use", True)) and
                                   bool(CONFIG.get("autotune_apply", True)) and
                                   bool(self.model and self.hardware and self.caps.get("path")) and
                                   (
                                     (bool(CONFIG.get("context_autotune", True)) and
                                      not bool(TUNING_PROFILES.context_profiles(self.model, self.hardware, self.caps, CONFIG.get("profile", "sweetspot"))))
                                     or
                                     (not bool(CONFIG.get("context_autotune", True)) and
                                      not bool(TUNING_PROFILES.get_current(self.model, self.hardware, self.caps, CONFIG.get("profile", "sweetspot"))))
                                   ) and
                                   not any(v not in (None, "") for v in (CONFIG.get("manual") or {}).values()) and
                                   not TUNER.auto_failed_for_current()),
            "notice": self.notice,
        }


STATE = AppState()


def start_server_flow(reserve_extra_mb: float = 0.0, skip_auto_tune: bool = False) -> Dict[str, Any]:
    """Plan bauen und Server starten.

    v1.3.2: Ist ein vollständig CUDA-residentes Modell auf dieser Hardware und
    diesem llama.cpp-Build noch nicht gelernt, misst der erste Start einmalig
    mehrere Kontextgrößen. Jede Kontextgröße erhält ihren eigenen Sweetspot.
    Der Completion Guardian hält anschließend den öffentlichen API-Port stabil,
    wählt zur Laufzeit ein passendes Kontextprofil und verhindert stille
    max_tokens-Abschneidegrenzen.
    """
    if not STATE.model:
        return {"ok": False, "error": "Kein Modell gewählt."}
    if not STATE.caps.get("path"):
        return {"ok": False, "error": "llama-server wurde nicht gefunden. Pfad unter "
                                      "Feineinstellung eintragen."}
    STATE.refresh_hardware()
    # Ein bereits unter exakt dieser Hardware+Treiber+Binary-Kombination beobachteter
    # CUDA-Buildfehler wird nicht erneut durch ein komplettes Modell-Laden reproduziert.
    if STATE.caps.get("known_failure"):
        current = str(STATE.caps.get("path") or "")
        alt = STATE.next_binary_candidate({current.lower()})
        if alt:
            STATE.notice = "Bekannt inkompatibler llama-server übersprungen; alternativer GPU-Build wurde gewählt."
            STATE.select_binary(str(alt.get("path")), persist=True)
        else:
            msg = STATE.caps.get("known_failure", {}).get("message") or "Dieser llama-server ist für den aktuellen CUDA-Treiber als inkompatibel bekannt."
            return {"ok": False, "error": msg + " Kein alternativer GPU-Build gefunden; kein CPU-Fallback."}
    # Falls der Build seine CUDA-Architekturen offenlegt, kann ein klarer Mismatch
    # bereits vor dem teuren Modell-Ladevorgang vermieden werden.
    if STATE.caps.get("arch_compat") == "mismatch":
        current = str(STATE.caps.get("path") or "")
        alt = STATE.next_binary_candidate({current.lower()})
        if alt:
            STATE.notice = "CUDA-Architektur des bisherigen llama-server passt nicht; alternativer GPU-Build wurde gewählt."
            STATE.select_binary(str(alt.get("path")), persist=True)
        else:
            archs = ",".join(str(x) for x in (STATE.caps.get("cuda_archs") or [])) or "unbekannt"
            caps = ",".join(STATE.nvidia_info.get("compute_caps") or []) or "unbekannt"
            return {"ok": False, "error": ("Der gewählte llama-server wurde für CUDA-Architekturen [%s] gebaut, "
                                             "die erkannte GPU meldet Compute Capability [%s]. "
                                             "Kein passender alternativer GPU-Build gefunden; kein CPU-Fallback." % (archs, caps))}
    STATE.replan(reserve_extra_mb=reserve_extra_mb)

    # First-use Auto-Learning v1.3.2: Für vollständig CUDA-residente Modelle wird
    # einmalig nicht nur ein Punkt, sondern eine Kontext->Sweetspot-Kurve gemessen.
    if (not skip_auto_tune and bool(CONFIG.get("autotune_first_use", True)) and
            bool(CONFIG.get("autotune_apply", True)) and not TUNER.auto_failed_for_current()):
        profile_name = CONFIG.get("profile", "sweetspot")
        context_profiles = TUNING_PROFILES.context_profiles(STATE.model, STATE.hardware, STATE.caps, profile_name)
        learned = TUNING_PROFILES.get_current(STATE.model, STATE.hardware, STATE.caps, profile_name)
        manual = CONFIG.get("manual") or {}
        has_manual = any(v not in (None, "") for v in manual.values())
        if not has_manual and bool(CONFIG.get("context_autotune", True)) and not context_profiles:
            ok, msg = TUNER.start_context_curve(auto_start_after=True)
            if ok:
                STATE.notice = ("Neues CUDA-residentes Modell: Autopilot misst einmalig die Kontext-Kurve "
                                "und speichert je Kontextgröße einen eigenen Sweetspot.")
                return {"ok": True, "auto_tuning": True, "context_curve": True, "message": STATE.notice}
            # Falls das Modell nicht vollständig auf CUDA passt, bleibt der bewährte
            # Einzel-Sweetspot als Fallback erhalten.
            STATE.notice = "Kontext-Kurve nicht gestartet: %s" % msg
        if not learned and not has_manual and not context_profiles:
            ok, msg = TUNER.start(deep=True, auto_start_after=True)
            if ok:
                STATE.notice = ("Neues Modell erkannt: Autopilot misst einmalig den tiefen Sweetspot "
                                "und startet danach den Inferenzserver automatisch.")
                return {"ok": True, "auto_tuning": True, "message": STATE.notice}
            STATE.notice = "Automatische Einmessung übersprungen: %s" % msg

    public_port = int(CONFIG.get("port") or 8080)
    public_host = "0.0.0.0" if CONFIG.get("expose_lan") else "127.0.0.1"
    use_guardian = bool(CONFIG.get("guardian_enabled", True))
    if use_guardian:
        if GUARDIAN.is_running() and GUARDIAN.public_port != public_port:
            GUARDIAN.stop()
        if not GUARDIAN.is_running() and not port_is_free(public_port, "127.0.0.1"):
            alt = free_port(public_port + 1)
            return {"ok": False, "error": "API-Port %d ist belegt. Frei wäre zum Beispiel %d."
                                          % (public_port, alt), "suggest_port": alt}
        backend_port = (GUARDIAN.backend_port if GUARDIAN.is_running() and
                        port_is_free(GUARDIAN.backend_port, "127.0.0.1") else free_port(public_port + 100))
        host = "127.0.0.1"
        if not GUARDIAN.is_running():
            try:
                GUARDIAN.start(public_port, backend_port, public_host)
            except OSError as exc:
                return {"ok": False, "error": "Completion Guardian konnte Port %d nicht binden: %s" % (public_port, exc)}
        else:
            GUARDIAN.set_backend(backend_port)
    else:
        backend_port = public_port
        host = public_host
        if not port_is_free(backend_port, "127.0.0.1"):
            alt = free_port(backend_port + 1)
            return {"ok": False, "error": "Port %d ist belegt. Frei wäre zum Beispiel %d."
                                          % (backend_port, alt), "suggest_port": alt}
    args = STATE.command(backend_port)
    if not args:
        return {"ok": False, "error": "Kommando konnte nicht gebaut werden."}

    attempted_binaries = {str(STATE.caps.get("path") or "").lower()}

    def retry_context(attempt: int) -> Dict[str, Any]:
        return {"attempt": attempt, "replan": replan_and_retry,
                "binary_fallback": binary_fallback}

    def replan_and_retry(attempt: int) -> None:
        extra = 1536.0 * attempt
        SERVER.add_line("Neuer Versuch mit %.1f GB zusätzlichem Puffer." % (extra / 1024),
                        kind="fix")
        time.sleep(1.0)
        STATE.refresh_hardware()
        STATE.replan(reserve_extra_mb=extra)
        new_args = STATE.command(backend_port)
        SERVER.proc = None
        SERVER.start(new_args, backend_port, host, STATE.plan, STATE.model,
                     retry_ctx=retry_context(attempt))

    def binary_fallback(attempt: int, diagnosis: Dict[str, Any], failed_path: str) -> None:
        if failed_path:
            attempted_binaries.add(failed_path.lower())
        alt = STATE.next_binary_candidate(attempted_binaries)
        if not alt:
            info = STATE.nvidia_info or {}
            details = []
            if info.get("driver"):
                details.append("Treiber %s" % info["driver"])
            if info.get("cuda_api"):
                details.append("CUDA-API %s" % info["cuda_api"])
            suffix = (" (" + ", ".join(details) + ")") if details else ""
            SERVER.state = "error"
            SERVER.message = "Kein kompatibler CUDA-llama-server gefunden"
            SERVER.add_line(
                "Kein weiterer kompatibler GPU-Build gefunden%s. Das Modell/der VRAM-Plan ist nicht die Ursache." % suffix,
                kind="error")
            SERVER.add_line(
                "Bitte unter Feineinstellung einen anderen CUDA-Build wählen oder llama.cpp für deine NVIDIA-GPU neu bauen. "
                "Autopilot fällt absichtlich nicht still auf CPU zurück.", kind="error")
            return

        path = str(alt.get("path") or "")
        attempted_binaries.add(path.lower())
        SERVER.add_line("Alternativer llama-server: %s" % path, kind="fix")
        try:
            STATE.select_binary(path, persist=True)
            STATE.replan(reserve_extra_mb=0.0)
            new_args = STATE.command(backend_port)
            if not new_args:
                raise RuntimeError("Kommando für alternativen Build konnte nicht erzeugt werden")
            SERVER.proc = None
            SERVER.start(new_args, backend_port, host, STATE.plan, STATE.model,
                         retry_ctx=retry_context(attempt))
        except Exception as exc:  # noqa: BLE001
            SERVER.state = "error"
            SERVER.message = "Alternativer llama-server konnte nicht gestartet werden"
            SERVER.add_line("Fallback-Start fehlgeschlagen: %s" % exc, kind="error")

    SERVER.clear()
    SERVER.start(args, backend_port, host, STATE.plan, STATE.model,
                 retry_ctx=retry_context(0))
    if use_guardian:
        GUARDIAN.set_backend(backend_port)
    return {"ok": True, "public_port": public_port, "backend_port": backend_port,
            "guardian": use_guardian}


def hot_switch_context_profile(target_ctx: int, backend_port: Optional[int] = None,
                               timeout: float = 900.0) -> bool:
    """Wechselt zwischen bereits eingemessenen Kontext-Sweetspots.

    Der öffentliche Guardian-Port bleibt dabei bestehen; nur der interne
    llama-server wird an einem Slot-Grenzpunkt neu geladen. Statische llama.cpp-
    Parameter lassen sich nicht mitten in einem Decode sicher ändern, daher ist
    dies bewusst ein Hot-Switch zwischen Anfragen statt ein Token-für-Token-Umbau.
    """
    if not (STATE.model and STATE.hardware and STATE.caps.get("path")):
        return False
    profile_name = CONFIG.get("profile", "sweetspot")
    prof = TUNING_PROFILES.get_context_current(STATE.model, STATE.hardware, STATE.caps,
                                               profile_name, int(target_ctx))
    if not prof or not isinstance(prof.get("overrides"), dict):
        return False
    try:
        plan = build_plan(STATE.model, STATE.hardware, profile=profile_name,
                          reserve_extra_mb=STATE.reserve_extra_mb + float(CONFIG.get("reserve_override_mb") or 0),
                          caps=STATE.caps)
        plan.ctx = int(target_ctx)
        plan = apply_tuning_overrides(plan, STATE.model, STATE.hardware, prof["overrides"],
                                      key=context_tuning_key(STATE.model, STATE.hardware, STATE.caps,
                                                             profile_name, int(target_ctx)))
        plan.ctx = int(target_ctx)
        port = int(backend_port or GUARDIAN.backend_port or SERVER.port or free_port(int(CONFIG.get("port") or 8080) + 100))
        host = "127.0.0.1"
        SERVER.add_line("Runtime-Optimierung: wechsle auf Kontextprofil %s Token." % de_num(target_ctx), kind="fix")
        if SERVER.is_running():
            SERVER.stop()
        deadline = time.time() + 30.0
        while time.time() < deadline and not port_is_free(port, "127.0.0.1"):
            time.sleep(0.2)
        STATE.plan = plan
        args = STATE.command(port)
        if not args:
            return False
        GUARDIAN.set_backend(port)
        SERVER.start(args, port, host, plan, STATE.model, retry_ctx={"attempt": 0})
        deadline = time.time() + timeout
        while time.time() < deadline:
            if SERVER.state == "ready" and SERVER.is_running():
                STATE.notice = "Runtime-Profil aktiv: %s Token Kontext." % de_num(target_ctx)
                return True
            if SERVER.state == "error" or (SERVER.proc and SERVER.proc.poll() is not None):
                return False
            time.sleep(0.5)
    except Exception as exc:
        log_debug("hot_switch_context_profile: %s" % exc)
    return False


# ---------------------------------------------------------------------------
# Dateibrowser (serverseitig - der Browser kennt keine echten Pfade)
# ---------------------------------------------------------------------------

def list_drives() -> List[Dict[str, str]]:
    out = []
    if IS_WIN:
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            root = "%s:\\" % letter
            try:
                if os.path.exists(root):
                    out.append({"name": root, "path": root})
            except OSError:
                continue
    else:
        out.append({"name": "/", "path": "/"})
        out.append({"name": "~", "path": str(Path.home())})
    return out


def browse(path: str) -> Dict[str, Any]:
    target = Path(path).expanduser() if path else Path.home()
    if not target.exists():
        target = Path.home()
    dirs, files = [], []
    try:
        for entry in sorted(os.scandir(target), key=lambda e: e.name.lower()):
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name.startswith("."):
                        continue
                    dirs.append({"name": entry.name, "path": entry.path})
                elif entry.name.lower().endswith(".gguf"):
                    p = Path(entry.path)
                    if not is_first_shard(p):
                        continue
                    files.append({"name": entry.name, "path": entry.path,
                                  "size_bytes": entry.stat().st_size})
            except OSError:
                continue
    except PermissionError:
        return {"path": str(target), "error": "Kein Zugriff auf diesen Ordner.",
                "dirs": [], "files": [], "drives": list_drives(), "parent": str(target.parent)}
    except OSError as exc:
        return {"path": str(target), "error": str(exc), "dirs": [], "files": [],
                "drives": list_drives(), "parent": str(target.parent)}
    parent = str(target.parent) if target.parent != target else ""
    return {"path": str(target), "parent": parent, "dirs": dirs[:500],
            "files": files[:500], "drives": list_drives(), "error": ""}


def native_pick(kind: str = "file") -> str:
    """Systemdialog in einem Unterprozess – fällt still aus, wenn tkinter fehlt."""
    code = (
        "import sys\n"
        "try:\n"
        "    import tkinter as tk\n"
        "    from tkinter import filedialog\n"
        "except Exception:\n"
        "    sys.exit(0)\n"
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)\n"
        "kind = sys.argv[1]\n"
        "if kind == 'dir':\n"
        "    res = filedialog.askdirectory(title='Ordner mit GGUF-Modellen wählen')\n"
        "else:\n"
        "    res = filedialog.askopenfilename(title='GGUF-Modell wählen',\n"
        "        filetypes=[('GGUF', '*.gguf'), ('Alle Dateien', '*.*')])\n"
        "sys.stdout.write(res or '')\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", code, kind],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              timeout=300, creationflags=_CREATE_NO_WINDOW)
        return proc.stdout.decode("utf-8", errors="replace").strip()
    except Exception as exc:  # noqa: BLE001
        log_debug("native_pick: %s" % exc)
        return ""


# ---------------------------------------------------------------------------
# HTTP-Schicht
# ---------------------------------------------------------------------------

SESSION_TOKEN = ""


class Handler(BaseHTTPRequestHandler):
    server_version = "%s/%s" % (APP_NAME, APP_VERSION)
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        log_debug("http %s" % (fmt % args))

    # -- Hilfen ---------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, data: Any, code: int = 200) -> None:
        self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _authorized(self) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost", "[::1]", "::1"):
            return False
        origin = self.headers.get("Origin")
        if origin and not re.match(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$", origin):
            return False
        return self.headers.get("X-Autopilot-Token") == SESSION_TOKEN

    def _body(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not length:
                return {}
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    # -- Routen ---------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path, _, query = self.path.partition("?")
        params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)

        if path in ("/", "/index.html"):
            html = UI_HTML.replace("__TOKEN__", SESSION_TOKEN)
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        if not path.startswith("/api/"):
            self._send(404, b"not found", "text/plain")
            return
        if not self._authorized():
            self._json({"error": "nicht autorisiert"}, 403)
            return

        try:
            if path == "/api/state":
                self._json(STATE.snapshot())
            elif path == "/api/logs":
                since = int(params.get("since", "0") or 0)
                self._json({"lines": SERVER.logs_since(since), "seq": SERVER.seq,
                            "server": {"state": SERVER.state, "running": SERVER.is_running(),
                                       "port": SERVER.port, "message": SERVER.message,
                                       "log_path": SERVER.log_path}})
            elif path == "/api/browse":
                raw = urllib.parse.unquote(params.get("path", ""))
                self._json(browse(raw))
            else:
                self._json({"error": "unbekannter Endpunkt"}, 404)
        except Exception as exc:  # noqa: BLE001
            log_debug(traceback.format_exc())
            self._json({"error": str(exc)}, 500)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if not self._authorized():
            self._json({"error": "nicht autorisiert"}, 403)
            return
        body = self._body()
        try:
            self._json(self._dispatch(path, body))
        except Exception as exc:  # noqa: BLE001
            log_debug(traceback.format_exc())
            self._json({"ok": False, "error": str(exc)}, 500)

    def _dispatch(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        if path == "/api/select_model":
            if TUNER.is_busy():
                return {"ok": False, "error": "Während Auto-Tuning kann das Modell nicht gewechselt werden.",
                        "state": STATE.snapshot()}
            STATE.select_model(str(body.get("path", "")))
            return {"ok": not STATE.model_error, "error": STATE.model_error,
                    "state": STATE.snapshot()}

        if path == "/api/settings":
            if TUNER.is_busy():
                return {"ok": False, "error": "Einstellungen sind während Auto-Tuning gesperrt.",
                        "state": STATE.snapshot()}
            for key in ("profile", "extra_args"):
                if key in body:
                    CONFIG.set(key, str(body[key]))
            if "port" in body:
                try:
                    CONFIG.set("port", max(1, min(65535, int(body["port"]))))
                except (TypeError, ValueError):
                    pass
            for key in ("expose_lan", "jinja", "autotune_apply", "autotune_first_use",
                        "context_autotune", "context_cuda_only", "runtime_optimizer",
                        "guardian_enabled", "guardian_unlimited_output"):
                if key in body:
                    CONFIG.set(key, bool(body[key]))
            if "context_output_reserve" in body:
                try:
                    CONFIG.set("context_output_reserve", max(1024, min(262144, int(body["context_output_reserve"]))))
                except (TypeError, ValueError):
                    pass
            if "manual" in body and isinstance(body["manual"], dict):
                cleaned = {k: v for k, v in body["manual"].items() if v not in ("", None)}
                CONFIG.set("manual", cleaned)
            if "binary" in body and body["binary"]:
                STATE.select_binary(str(body["binary"]))
            CONFIG.save()
            STATE.replan(reserve_extra_mb=0.0)
            return {"ok": True, "state": STATE.snapshot()}

        if path == "/api/rescan":
            if TUNER.is_busy():
                return {"ok": False, "error": "Neu suchen ist während Auto-Tuning gesperrt."}
            what = str(body.get("what", "all"))
            if what in ("all", "hardware"):
                STATE.refresh_hardware()
            if what in ("all", "binary"):
                threading.Thread(target=STATE.scan_binaries, daemon=True).start()
            if what in ("all", "models"):
                threading.Thread(target=STATE.scan_models, daemon=True).start()
            STATE.replan()
            return {"ok": True}

        if path == "/api/add_dir":
            raw = str(body.get("path", "")).strip()
            if not raw or not Path(raw).exists():
                return {"ok": False, "error": "Ordner existiert nicht."}
            dirs = list(CONFIG.get("model_dirs") or [])
            if not dirs:
                dirs = [str(d) for d in default_model_dirs()]
            if raw not in dirs:
                dirs.append(raw)
            CONFIG.set("model_dirs", dirs)
            CONFIG.save()
            threading.Thread(target=STATE.scan_models, daemon=True).start()
            return {"ok": True}

        if path == "/api/remove_dir":
            raw = str(body.get("path", ""))
            dirs = [d for d in (CONFIG.get("model_dirs") or
                                [str(x) for x in default_model_dirs()]) if d != raw]
            CONFIG.set("model_dirs", dirs)
            CONFIG.save()
            threading.Thread(target=STATE.scan_models, daemon=True).start()
            return {"ok": True}

        if path == "/api/pick":
            kind = "dir" if body.get("kind") == "dir" else "file"
            result = native_pick(kind)
            return {"ok": bool(result), "path": result}

        if path == "/api/tune":
            target_ctx = body.get("ctx")
            try:
                target_ctx = int(target_ctx) if target_ctx not in (None, "") else None
            except Exception:
                target_ctx = None
            ok, msg = TUNER.start(deep=bool(body.get("deep")), target_ctx=target_ctx)
            return {"ok": ok, "error": "" if ok else msg, "message": msg, "state": STATE.snapshot()}

        if path == "/api/context_tune":
            ok, msg = TUNER.start_context_curve(auto_start_after=bool(body.get("auto_start", True)))
            return {"ok": ok, "error": "" if ok else msg, "message": msg, "state": STATE.snapshot()}

        if path == "/api/context_switch":
            try:
                ctx = int(body.get("ctx") or 0)
            except Exception:
                ctx = 0
            if ctx <= 0:
                return {"ok": False, "error": "Ungültige Kontextgröße."}
            ok = hot_switch_context_profile(ctx, backend_port=(GUARDIAN.backend_port or SERVER.port))
            return {"ok": ok, "error": "" if ok else "Kein gespeichertes/stabiles Kontextprofil oder Wechsel fehlgeschlagen.",
                    "state": STATE.snapshot()}

        if path == "/api/tune_cancel":
            TUNER.cancel()
            return {"ok": True, "state": STATE.snapshot()}

        if path == "/api/tune_reset":
            if not (STATE.model and STATE.hardware and STATE.caps.get("path")):
                return {"ok": False, "error": "Kein aktives Modellprofil."}
            n = TUNING_PROFILES.delete_model_profiles(STATE.model, STATE.hardware, STATE.caps,
                                                      CONFIG.get("profile", "sweetspot"))
            STATE.replan(reserve_extra_mb=0.0)
            return {"ok": True, "deleted": n, "state": STATE.snapshot()}

        if path == "/api/start":
            if TUNER.is_busy():
                return {"ok": False, "error": "Auto-Tuning läuft noch."}
            return start_server_flow()

        if path == "/api/stop":
            SERVER.stop()
            GUARDIAN.stop()
            return {"ok": True}

        if path == "/api/open":
            url = str(body.get("url", ""))
            if re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?", url):
                webbrowser.open(url)
                return {"ok": True}
            return {"ok": False, "error": "Nur lokale Adressen."}

        return {"ok": False, "error": "unbekannter Endpunkt"}


# ---------------------------------------------------------------------------
# Oberflaeche
# ---------------------------------------------------------------------------

UI_HTML = r"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>llama-autopilot</title>
<style>
:root{
  --bg:#0a1316; --panel:#0f1f26; --panel2:#142a33; --line:#22414c; --line-soft:#193440;
  --text:#ece6d8; --dim:#82a0a9; --dimmer:#5b7780;
  --amber:#f0a63c; --cyan:#4fbdd0; --violet:#9d8ada;
  --ok:#6fd08c; --warn:#e8b84b; --err:#e2685f;
  --empty:#16323a;
  --mono:ui-monospace,"SF Mono","Cascadia Mono","JetBrains Mono",Menlo,Consolas,"Liberation Mono",monospace;
  --sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",sans-serif;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{
  background:var(--bg); color:var(--text); font-family:var(--mono);
  font-size:14px; line-height:1.5; -webkit-font-smoothing:antialiased;
  padding:0 20px 80px;
}
.wrap{max-width:1000px;margin:0 auto}
a{color:var(--cyan)}
button,input,select,textarea{font-family:inherit;font-size:inherit;color:inherit}
:focus-visible{outline:2px solid var(--amber);outline-offset:2px}

/* ---- Kopfzeile ---- */
header{
  display:flex;align-items:baseline;gap:16px;flex-wrap:wrap;
  padding:26px 0 14px;border-bottom:1px solid var(--line);margin-bottom:28px;
}
h1{
  margin:0;font-size:15px;font-weight:600;letter-spacing:.34em;text-transform:uppercase;
}
h1 .dot{color:var(--amber)}
.tagline{font-family:var(--sans);color:var(--dim);font-size:13px;letter-spacing:0}
.statusrail{margin-left:auto;display:flex;align-items:center;gap:10px;font-size:12px;
  letter-spacing:.1em;text-transform:uppercase;color:var(--dim)}
.led{width:9px;height:9px;border-radius:50%;background:var(--dimmer);flex:none}
.led.starting{background:var(--amber);animation:pulse 1.1s ease-in-out infinite}
.led.ready{background:var(--ok);box-shadow:0 0 0 3px rgba(111,208,140,.15)}
.led.error{background:var(--err)}
@keyframes pulse{0%,100%{opacity:.35}50%{opacity:1}}

/* ---- Bausteine ---- */
section{margin-bottom:26px;animation:rise .45s cubic-bezier(.2,.7,.2,1) both}
section:nth-of-type(2){animation-delay:.05s}
section:nth-of-type(3){animation-delay:.1s}
section:nth-of-type(4){animation-delay:.15s}
@keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.label{font-size:11px;letter-spacing:.2em;text-transform:uppercase;color:var(--dim);
  margin:0 0 10px;display:flex;align-items:center;gap:10px}
.label::after{content:"";flex:1;height:1px;background:var(--line-soft)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:3px;padding:16px 18px}

/* ---- Modellauswahl ---- */
.picker{display:flex;gap:10px;align-items:stretch;flex-wrap:wrap}
.pickbtn{
  flex:1;min-width:260px;text-align:left;background:var(--panel);border:1px solid var(--line);
  border-radius:3px;padding:13px 16px;cursor:pointer;transition:border-color .15s,background .15s;
}
.pickbtn:hover{border-color:var(--cyan);background:var(--panel2)}
.pickbtn .name{font-size:15px;color:var(--text);word-break:break-all}
.pickbtn .name.none{color:var(--dimmer)}
.pickbtn .meta{font-size:12px;color:var(--dim);margin-top:5px}
.ghost{background:transparent;border:1px solid var(--line);border-radius:3px;padding:0 16px;
  color:var(--dim);cursor:pointer;transition:.15s;white-space:nowrap}
.ghost:hover{border-color:var(--cyan);color:var(--text)}
.specs{display:flex;flex-wrap:wrap;gap:0 22px;margin-top:12px;font-size:12px;color:var(--dim)}
.specs b{color:var(--text);font-weight:600}

/* ---- Startzeile ---- */
.runrow{display:flex;gap:14px;align-items:flex-end;flex-wrap:wrap}
.field{display:flex;flex-direction:column;gap:6px}
.field span{font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--dim)}
input[type=text],input[type=number],select,textarea{
  background:var(--bg);border:1px solid var(--line);border-radius:3px;padding:10px 12px;
}
input[type=number]{width:110px}
.go{
  background:var(--amber);color:#12212a;border:none;border-radius:3px;font-weight:700;
  padding:12px 30px;cursor:pointer;letter-spacing:.1em;text-transform:uppercase;font-size:13px;
  transition:filter .15s,transform .05s;
}
.go:hover{filter:brightness(1.08)}
.go:active{transform:translateY(1px)}
.go[disabled]{opacity:.4;cursor:not-allowed}
.go.stop{background:transparent;border:1px solid var(--err);color:var(--err)}
.hint{font-size:12px;color:var(--dim);font-family:var(--sans)}
.hint.err{color:var(--err)}

/* ---- Speicherplan (Kernstueck) ---- */
.device{margin-bottom:22px}
.device:last-child{margin-bottom:0}
.devhead{display:flex;justify-content:space-between;align-items:baseline;gap:12px;
  font-size:13px;margin-bottom:14px;flex-wrap:wrap}
.devhead .amt{color:var(--dim);font-size:12px}
.ruler{position:relative;height:15px;margin-bottom:3px}
.tick{position:absolute;top:0;transform:translateX(-50%);font-size:10px;color:var(--dimmer);
  letter-spacing:.04em;white-space:nowrap}
.tick i{display:block;width:1px;height:5px;background:var(--line);margin:2px auto 0}
.tick.edge-l{transform:none}
.tick.edge-l i{margin-left:0}
.tick.edge-r{transform:translateX(-100%)}
.tick.edge-r i{margin-right:0;margin-left:auto}
.bar{display:flex;height:26px;background:var(--empty);border:1px solid var(--line);
  border-radius:2px;overflow:hidden}
.seg{transition:width .55s cubic-bezier(.2,.7,.2,1);min-width:0}
.seg.w{background:var(--amber)}
.seg.kv{background:var(--cyan)}
.seg.res{background:var(--violet);opacity:.5}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;margin-top:11px;font-size:12px;color:var(--dim)}
.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:7px;
  vertical-align:baseline}
.legend b{color:var(--text);font-weight:600}
.why{font-family:var(--sans);font-size:13.5px;line-height:1.65;color:var(--text);
  border-left:2px solid var(--amber);padding:2px 0 2px 14px;margin-top:20px}
.why p{margin:0 0 7px}
.why p:last-child{margin:0}
.why .warn{color:var(--warn)}
.settings{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
.chip{border:1px solid var(--line-soft);border-radius:2px;padding:4px 10px;font-size:11.5px;
  color:var(--dim)}
.chip b{color:var(--text);font-weight:600}

/* ---- Feineinstellung ---- */
details{border:1px solid var(--line);border-radius:3px;background:var(--panel)}
summary{padding:12px 16px;cursor:pointer;font-size:11px;letter-spacing:.2em;
  text-transform:uppercase;color:var(--dim);list-style:none}
summary::-webkit-details-marker{display:none}
summary::before{content:"+ ";color:var(--amber)}
details[open] summary::before{content:"- "}
summary:hover{color:var(--text)}
.adv{padding:4px 16px 18px;border-top:1px solid var(--line-soft)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:14px 0}
.grid .field span{margin-bottom:0}
.grid input,.grid select{width:100%}
.cmd{background:var(--bg);border:1px solid var(--line-soft);border-radius:3px;padding:12px;
  font-size:12px;color:var(--dim);word-break:break-all;white-space:pre-wrap;line-height:1.7}
.togglerow{display:flex;gap:22px;flex-wrap:wrap;margin:12px 0;font-size:13px;color:var(--dim)}
label.tg{display:flex;align-items:center;gap:8px;cursor:pointer}
.dirlist{display:flex;flex-wrap:wrap;gap:7px;margin-top:8px}
.dirchip{border:1px solid var(--line-soft);border-radius:2px;padding:4px 8px;font-size:11.5px;
  color:var(--dim);display:flex;gap:8px;align-items:center}
.dirchip button{background:none;border:none;color:var(--dimmer);cursor:pointer;padding:0}
.dirchip button:hover{color:var(--err)}

/* ---- Protokoll ---- */
.log{background:#070f12;border:1px solid var(--line);border-radius:3px;height:250px;
  overflow-y:auto;padding:10px 12px;font-size:12px;line-height:1.65;resize:vertical}
.log div{white-space:pre-wrap;word-break:break-word}
.log .t{color:var(--dimmer);margin-right:9px}
.log .server{color:#a9c2c9}
.log .error{color:var(--err)}
.log .warn{color:var(--warn)}
.log .cmd{color:var(--amber);background:none;border:none;padding:0}
.log .fix{color:var(--cyan)}
.log .ok{color:var(--ok)}
.log .info{color:var(--dim)}
.log .empty{color:var(--dimmer)}

/* ---- Modal ---- */
.mask{position:fixed;inset:0;background:rgba(4,10,12,.78);display:none;z-index:50;
  padding:5vh 16px;overflow-y:auto}
.mask.on{display:block}
.modal{max-width:760px;margin:0 auto;background:var(--panel);border:1px solid var(--line);
  border-radius:4px}
.modal h2{margin:0;padding:16px 18px;font-size:11px;letter-spacing:.2em;text-transform:uppercase;
  color:var(--dim);border-bottom:1px solid var(--line-soft);display:flex;gap:12px;align-items:center}
.modal h2 button{margin-left:auto}
.modalbody{padding:16px 18px}
.search{width:100%;margin-bottom:12px}
.list{max-height:46vh;overflow-y:auto;border:1px solid var(--line-soft);border-radius:3px}
.row{display:block;width:100%;text-align:left;background:none;border:none;
  border-bottom:1px solid var(--line-soft);padding:10px 13px;cursor:pointer}
.row:last-child{border-bottom:none}
.row:hover,.row:focus{background:var(--panel2)}
.row .n{color:var(--text);word-break:break-all}
.row .d{color:var(--dimmer);font-size:11.5px;margin-top:3px;word-break:break-all}
.row .s{color:var(--cyan);font-size:11.5px}
.crumbs{font-size:12px;color:var(--dim);margin-bottom:10px;word-break:break-all}
.empty{color:var(--dimmer);padding:18px 13px;font-family:var(--sans)}
.spin{display:inline-block;width:9px;color:var(--amber)}

@media (max-width:620px){
  body{padding:0 14px 60px}
  h1{letter-spacing:.2em}
  .statusrail{margin-left:0;width:100%}
}
@media (prefers-reduced-motion:reduce){
  *{animation:none!important;transition:none!important}
}
</style>
</head>
<body>
<div class="wrap">

<header>
  <h1>llama<span class="dot">·</span>autopilot</h1>
  <span class="tagline">Hardware verstehen · Sweetspot messen · llama.cpp starten.</span>
  <div class="statusrail">
    <span class="led" id="led"></span>
    <span id="statusText">bereit</span>
  </div>
</header>

<section>
  <p class="label">Modell</p>
  <div class="picker">
    <button class="pickbtn" id="pickBtn">
      <div class="name none" id="modelName">Kein Modell gewählt</div>
      <div class="meta" id="modelPath">Klicken zum Auswählen<span class="spin" id="scanSpin"></span></div>
    </button>
    <button class="ghost" id="browseBtn">Datei suchen …</button>
  </div>
  <div class="specs" id="modelSpecs"></div>
  <div class="hint err" id="modelError" style="display:none"></div>
</section>

<section>
  <p class="label">Start</p>
  <div class="runrow">
    <label class="field">
      <span>Port</span>
      <input type="number" id="port" min="1" max="65535" value="8080">
    </label>
    <button class="go" id="startBtn" disabled>Server starten</button>
    <div class="hint" id="runHint"></div>
  </div>
</section>

<section>
  <p class="label">Auto-Tuning</p>
  <div class="card" id="tuneCard">
    <div class="empty" style="padding:6px 0">Modell wählen. Danach kann Autopilot reale Konfigurationen messen und den schnellsten stabilen Sweetspot speichern.</div>
  </div>
  <div class="runrow" style="margin-top:12px">
    <button class="ghost" id="tuneQuickBtn">Schnell messen</button>
    <button class="ghost" id="tuneDeepBtn">Tiefer tunen</button>
    <button class="ghost" id="contextTuneBtn">Kontext-Kurve einmessen</button>
    <button class="ghost" id="tuneCancelBtn" style="display:none">Abbrechen</button>
    <button class="ghost" id="tuneResetBtn">Gelerntes Profil löschen</button>
  </div>
</section>

<section>
  <p class="label">Speicherplan</p>
  <div class="card" id="planCard">
    <div class="empty" style="padding:6px 0">Sobald ein Modell gewählt ist, steht hier, was wohin geladen wird.</div>
  </div>
</section>

<section>
  <details id="advanced">
    <summary>Feineinstellung</summary>
    <div class="adv">
      <div class="grid">
        <label class="field"><span>Profil</span>
          <select id="profile"></select></label>
        <label class="field"><span>llama-server</span>
          <select id="binary"></select></label>
        <label class="field"><span>Kontext (leer = automatisch)</span>
          <input type="text" id="mCtx" placeholder="auto"></label>
        <label class="field"><span>GPU-Layer (leer = automatisch)</span>
          <input type="text" id="mNgl" placeholder="auto"></label>
        <label class="field"><span>Threads (leer = automatisch)</span>
          <input type="text" id="mThreads" placeholder="auto"></label>
        <label class="field"><span>KV-Cache</span>
          <select id="mKv">
            <option value="">automatisch</option>
            <option value="f16">f16</option>
            <option value="q8_0">q8_0</option>
            <option value="q4_0">q4_0</option>
          </select></label>
      </div>
      <label class="field"><span>Zusätzliche Argumente</span>
        <input type="text" id="extraArgs" placeholder="z. B. --no-mmap"></label>
      <div class="togglerow">
        <label class="tg"><input type="checkbox" id="jinja"> Chat-Template des Modells verwenden (--jinja)</label>
        <label class="tg"><input type="checkbox" id="lan"> Im lokalen Netzwerk erreichbar</label>
        <label class="tg"><input type="checkbox" id="autoApply"> Gemessenes Profil automatisch anwenden</label>
        <label class="tg"><input type="checkbox" id="autoFirstUse"> Neue Modelle beim ersten Start automatisch einmessen</label>
        <label class="tg"><input type="checkbox" id="contextAuto"> Sweetspot je Kontextgröße lernen</label>
        <label class="tg"><input type="checkbox" id="runtimeOpt"> Im Betrieb passendes Kontextprofil wählen und reale Leistung lernen</label>
        <label class="tg"><input type="checkbox" id="guardianEnabled"> Completion Guardian auf dem öffentlichen API-Port</label>
        <label class="tg"><input type="checkbox" id="guardianUnlimited"> Lange Antworten nicht durch max_tokens abschneiden</label>
      </div>
      <label class="field" style="margin-top:12px;max-width:330px"><span>Antwortreserve pro Anfrage (Token)</span>
        <input type="number" id="contextReserve" min="1024" max="262144" step="1024" value="8192"></label>
      <p class="label" style="margin-top:20px">CUDA-Diagnose</p>
      <div class="cmd" id="cudaDoctor">wird erkannt …</div>
      <p class="label" style="margin-top:20px">GPU-Topologie</p>
      <div class="cmd" id="topologyText">wird erkannt …</div>
      <p class="label" style="margin-top:20px">Suchordner für Modelle</p>
      <div class="dirlist" id="dirList"></div>
      <button class="ghost" id="addDirBtn" style="margin-top:10px;padding:7px 14px">Ordner hinzufügen</button>
      <button class="ghost" id="rescanBtn" style="margin-top:10px;padding:7px 14px">Neu suchen</button>
      <p class="label" style="margin-top:20px">Kommando</p>
      <div class="cmd" id="cmdText">—</div>
      <button class="ghost" id="copyBtn" style="margin-top:10px;padding:7px 14px">Kommando kopieren</button>
    </div>
  </details>
</section>

<section>
  <p class="label">Protokoll</p>
  <div class="log" id="log"><div class="empty">Noch nichts passiert.</div></div>
</section>

</div>

<div class="mask" id="mask">
  <div class="modal">
    <h2 id="modalTitle">Modell wählen<button class="ghost" id="closeModal" style="padding:5px 12px">Schließen</button></h2>
    <div class="modalbody">
      <div id="crumbs" class="crumbs"></div>
      <input type="text" class="search" id="search" placeholder="Filtern …">
      <div class="list" id="list"></div>
    </div>
  </div>
</div>

<script>
const TOKEN = "__TOKEN__";
let S = null, logSeq = 0, mode = "models", browsePath = "", pickTarget = "model";

const $ = (id) => document.getElementById(id);

async function api(path, body) {
  const opt = { headers: { "X-Autopilot-Token": TOKEN, "Content-Type": "application/json" } };
  if (body !== undefined) { opt.method = "POST"; opt.body = JSON.stringify(body); }
  const res = await fetch(path, opt);
  if (!res.ok) { let msg = res.status; try { msg = (await res.json()).error || msg; } catch (e) {} throw new Error(msg); }
  return res.json();
}

const gb = (mb) => (mb / 1024).toFixed(mb / 1024 >= 10 ? 1 : 2) + " GB";
const gbBytes = (b) => (b / 1073741824).toFixed(b / 1073741824 >= 10 ? 1 : 2) + " GB";
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ---------- Zustand rendern ---------- */
function render(s) {
  S = s;
  const sv = s.server;
  const led = $("led");
  led.className = "led " + (sv.state === "ready" ? "ready" : sv.state === "starting" ? "starting" : sv.state === "error" ? "error" : "");
  $("statusText").textContent =
    sv.state === "ready" ? "läuft auf Port " + sv.port :
    sv.state === "starting" ? "startet …" :
    sv.state === "error" ? "Start fehlgeschlagen" :
    sv.state === "stopped" ? "gestoppt" : "bereit";

  // Modell
  const m = s.model;
  $("modelName").textContent = m ? m.name : "Kein Modell gewählt";
  $("modelName").className = "name" + (m ? "" : " none");
  const scanning = s.scan.models === "running";
  $("scanSpin").textContent = scanning ? " ·suche·" : "";
  $("modelPath").firstChild.nodeValue = m ? m.path : (s.models.length ? s.models.length + " Modelle gefunden – klicken zum Auswählen" : "Klicken zum Auswählen");

  const specs = $("modelSpecs");
  if (m) {
    const bits = [
      ["Größe", gbBytes(m.size_bytes) + (m.shards > 1 ? " · " + m.shards + " Teile" : "")],
      ["Quant", m.quant], ["Layer", m.n_layer], ["Architektur", m.arch],
      ["Trainingskontext", m.n_ctx_train ? m.n_ctx_train.toLocaleString("de-DE") : "?"],
    ];
    if (m.is_moe) bits.push(["Experten", m.n_expert + " (" + m.n_expert_used + " aktiv)"]);
    if (m.mtp_hint) bits.push(["MTP", m.mtp_layers ? (m.mtp_layers + " Predict-Layer") : "erkannt"]);
    specs.innerHTML = bits.map(b => "<span>" + b[0] + " <b>" + esc(b[1]) + "</b></span>").join("");
  } else specs.innerHTML = "";
  $("modelError").style.display = s.model_error ? "block" : "none";
  $("modelError").textContent = s.model_error || "";

  // Start
  if (document.activeElement !== $("port")) $("port").value = s.config.port;
  const btn = $("startBtn");
  const running = sv.running;
  btn.textContent = running ? "Server stoppen" : (s.auto_tune_required ? "Einmessen & starten" : "Server starten");
  btn.className = "go" + (running ? " stop" : "");
  const tuneBusy = s.tuner && (s.tuner.state === "starting" || s.tuner.state === "running");
  btn.disabled = tuneBusy || (!running && (!m || !s.binary));
  let hint = "";
  if (!s.binary) hint = s.scan.binary === "running" ? "llama-server wird gesucht …" : "llama-server nicht gefunden – Pfad unter Feineinstellung wählen.";
  else if (sv.state === "ready") hint = '<a href="#" id="openUi">Weboberfläche öffnen</a> · ' + esc(sv.url);
  else if (sv.state === "error" && sv.last_failure && sv.last_failure.message) {
    hint = esc(sv.last_failure.message);
    if (sv.log_path) hint += '<br><span class="muted">Persistentes Log: ' + esc(sv.log_path) + '</span>';
  }
  else if (m && s.auto_tune_required) hint = s.config.context_autotune
    ? "Neues CUDA-Modell: Beim ersten Start misst Autopilot einmalig mehrere Kontextgrößen, speichert je Größe den Sweetspot und startet danach den Server."
    : "Neues Modell: Beim ersten Start misst Autopilot automatisch den tiefen Sweetspot, speichert ihn und startet danach den Server.";
  else if (m && s.plan) hint = "Startet mit " + s.plan.ctx.toLocaleString("de-DE") + " Token Kontext" + (s.learned_profile ? " · gemessener Sweetspot wird automatisch verwendet." : ".");
  $("runHint").innerHTML = hint;
  $("runHint").className = "hint" + (!s.binary && s.scan.binary !== "running" ? " err" : "");
  const openUi = $("openUi");
  if (openUi) openUi.onclick = (e) => { e.preventDefault(); api("/api/open", { url: sv.url }); };

  renderPlan(s);
  renderTuner(s);

  // Feineinstellung
  const prof = $("profile");
  if (prof.options.length !== Object.keys(s.profiles).length) {
    prof.innerHTML = Object.entries(s.profiles).map(([k, v]) => '<option value="' + k + '">' + esc(v.label) + "</option>").join("");
  }
  prof.value = s.config.profile;
  const bin = $("binary");
  const binKey = s.binaries.map(b => b.path).join("|");
  if (bin.dataset.key !== binKey) {
    bin.dataset.key = binKey;
    bin.innerHTML = s.binaries.map(b => {
      const bad = b.failure ? "⚠ inkompatibel · " : "";
      return '<option value="' + esc(b.path) + '">' + esc(bad + b.path) + "</option>";
    }).join("") || '<option value="">nichts gefunden</option>';
  }
  if (s.binary) bin.value = s.binary;
  if (document.activeElement !== $("extraArgs")) $("extraArgs").value = s.config.extra_args || "";
  $("jinja").checked = !!s.config.jinja;
  $("lan").checked = !!s.config.expose_lan;
  $("autoApply").checked = !!s.config.autotune_apply;
  $("autoFirstUse").checked = !!s.config.autotune_first_use;
  $("contextAuto").checked = !!s.config.context_autotune;
  $("runtimeOpt").checked = !!s.config.runtime_optimizer;
  $("guardianEnabled").checked = !!s.config.guardian_enabled;
  $("guardianUnlimited").checked = !!s.config.guardian_unlimited_output;
  if (document.activeElement !== $("contextReserve")) $("contextReserve").value = s.config.context_output_reserve || 8192;
  const ni = s.nvidia || {};
  const cap = s.caps || {};
  const doctor = [];
  if (ni.available) {
    if (ni.driver) doctor.push("NVIDIA-Treiber " + ni.driver);
    if (ni.cuda_api) doctor.push("Treiber meldet CUDA-API " + ni.cuda_api);
    if (ni.compute_caps && ni.compute_caps.length) doctor.push("Compute Capability " + ni.compute_caps.join(", "));
  } else doctor.push("Keine NVIDIA-CUDA-Laufzeit erkannt");
  if (cap.gpu_backend_hint) doctor.push("llama-server GPU-Hinweis: " + cap.gpu_backend_hint);
  if (cap.cuda_archs && cap.cuda_archs.length) doctor.push("Build CUDA-ARCHS " + cap.cuda_archs.join(","));
  if (cap.arch_compat === "likely") doctor.push("Architektur-Abgleich: passend");
  if (cap.arch_compat === "mismatch") doctor.push("ARCHITEKTUR-MISMATCH");
  if (cap.known_failure) doctor.push("ACHTUNG: dieser llama-server ist für den aktuellen Treiber als inkompatibel bekannt: " + (cap.known_failure.message || cap.known_failure.reason));
  $("cudaDoctor").textContent = doctor.join(" · ");
  $("topologyText").textContent = s.topology && s.topology.available ? s.topology.text : "Keine NVIDIA-Topologie verfügbar.";
  const man = s.config.manual || {};
  [["mCtx", "ctx"], ["mNgl", "ngl"], ["mThreads", "threads"]].forEach(([id, key]) => {
    if (document.activeElement !== $(id)) $(id).value = man[key] != null ? man[key] : "";
  });
  $("mKv").value = man.kv_type || "";
  $("dirList").innerHTML = s.model_dirs.map(d =>
    '<span class="dirchip">' + esc(d) + '<button data-dir="' + esc(d) + '" title="Entfernen">×</button></span>').join("");
  $("dirList").querySelectorAll("button").forEach(b => {
    b.onclick = () => api("/api/remove_dir", { path: b.dataset.dir }).then(refresh);
  });
  $("cmdText").textContent = s.command_text || "—";
}

/* ---------- Auto-Tuning ---------- */
function renderTuner(s) {
  const card = $("tuneCard"), t = s.tuner || {}, lp = s.learned_profile;
  const busy = t.state === "starting" || t.state === "running";
  $("tuneQuickBtn").disabled = !s.model || !s.binary || busy;
  $("tuneDeepBtn").disabled = !s.model || !s.binary || busy;
  $("contextTuneBtn").disabled = !s.model || !s.binary || busy;
  $("tuneCancelBtn").style.display = busy ? "inline-block" : "none";
  $("tuneResetBtn").disabled = (!(lp || (s.context_profiles || []).length)) || busy;
  if (!s.model) {
    card.innerHTML = '<div class="empty" style="padding:6px 0">Modell wählen. Danach misst Autopilot den realen Sweetspot.</div>';
    return;
  }
  let html = "";
  if (!busy && s.server.running) {
    html += '<div class="hint" style="margin-bottom:10px">Der Inferenzserver läuft. Beim Start des Tunings stoppt Autopilot ihn automatisch und verwendet temporäre lokale Ports.</div>';
  }
  if (busy) {
    const pct = Math.round((t.progress || 0) * 100);
    html += '<div class="reason"><span class="ico">↻</span><span><b>' + esc(t.message || "Tuning …") + '</b><br>'
      + esc(t.current || "") + ' · ' + pct + '%</span></div>';
  } else if (t.state === "error") {
    html += '<div class="warn"><span class="ico">!</span><span>' + esc(t.message) + '</span></div>';
  } else if (lp) {
    const imp = Number(lp.improvement_pct || 0);
    const originalBase = Number(lp.original_baseline_tps || lp.baseline_tps || 0);
    const sessionBase = Number(lp.session_baseline_tps || lp.baseline_tps || 0);
    html += '<div class="reason"><span class="ico">✓</span><span><b>Gemessenes Profil aktiv</b><br>'
      + Number(lp.decode_tps || 0).toFixed(2) + ' tok/s · Original-Baseline '
      + originalBase.toFixed(2) + ' tok/s · '
      + (imp >= 0 ? "+" : "") + imp.toFixed(1) + '%</span></div>';
    if (lp.winner_label) html += '<div class="hint" style="margin-top:8px"><b>Gewinner:</b> ' + esc(lp.winner_label)
      + (lp.winner_source === "confirmed" ? ' · bestätigt' : '')
      + (Number(lp.noise_pct || 0) > 0 ? ' · Messrauschen ' + Number(lp.noise_pct).toFixed(2) + '%' : '') + '</div>';
    if (Math.abs(sessionBase - originalBase) > 0.01) html += '<div class="hint" style="margin-top:5px">Aktuelle Sitzungs-Baseline: '
      + sessionBase.toFixed(2) + ' tok/s · Original bleibt für faire Langzeitvergleiche unverändert.</div>';
    const ov = lp.overrides || {};
    const pairs = Object.entries(ov).map(([k,v]) => k + '=' + v).join(' · ');
    if (pairs) html += '<div class="hint" style="margin-top:8px">' + esc(pairs) + '</div>';
  } else {
    html += '<div class="reason"><span class="ico">→</span><span><b>Noch nicht gemessen.</b><br>'
      + (s.config.autotune_first_use ? 'Beim ersten Serverstart wird dieses Modell automatisch tief eingemessen und der Gewinner gespeichert.' : 'Schnell messen testet wenige Nachbarwerte. Tiefer tunen prüft zusätzlich KV, Flash Attention und MTP, sofern dein Build sie anbietet.') + '</span></div>';
  }
  const cps = s.context_profiles || [];
  if (cps.length && !busy) {
    html += '<div class="hint" style="margin-top:12px"><b>Gespeicherte Kontext-Sweetspots:</b><br>'
      + cps.map(p => {
          const ctx = Number(p.context_size || 0).toLocaleString("de-DE");
          const bench = Number(p.decode_tps || 0);
          const rt = Number(p.runtime_decode_tps || 0);
          return ctx + ' → ' + (rt > 0 ? rt : bench).toFixed(1) + ' t/s' + (rt > 0 ? ' live' : ' gemessen');
        }).join(' · ') + '</div>';
  }
  if (t.mode === "context-curve" && t.context_summary && t.context_summary.length) {
    html += '<div class="hint" style="margin-top:8px">Kontext-Kurve: ' + t.context_summary.map(x =>
      Number(x.context_size || 0).toLocaleString("de-DE") + (x.ok ? ' ✓ ' + Number(x.decode_tps || 0).toFixed(1) + ' t/s' : ' ✗')).join(' · ') + '</div>';
  }
  const g = s.guardian || {};
  if (g.running) {
    html += '<div class="hint" style="margin-top:10px"><b>Completion Guardian aktiv:</b> API ' + g.public_port
      + ' → llama-server intern ' + g.backend_port
      + (g.unlimited_output ? ' · Antwortlimit-Schutz aktiv' : '')
      + (g.output_reserve ? ' · gelernte Antwortreserve ' + Number(g.output_reserve).toLocaleString("de-DE") : '')
      + (g.last_required_ctx ? ' · zuletzt benötigt ≥ ' + Number(g.last_required_ctx).toLocaleString("de-DE") + ' Token' : '') + '</div>';
  }
  if (t.results && t.results.length && !busy) {
    const good = t.results.filter(r => r.ok).slice(-6);
    const bad = t.results.filter(r => !r.ok).slice(-3);
    if (good.length) html += '<div class="hint" style="margin-top:10px">Letzte Messungen: ' + good.map(r => esc(r.label) + ' ' + Number(r.decode_tps || 0).toFixed(1) + ' t/s' + (r.selectable === false ? ' (verworfen: Ausgabe abweichend)' : '')).join(' · ') + '</div>';
    if (bad.length) html += '<div class="hint" style="margin-top:8px">Fehlgeschlagen: ' + bad.map(r => esc(r.label) + ' → ' + esc(r.error || 'unbekannter Fehler')).join(' · ') + '</div>';
  }
  card.innerHTML = html;
}

/* ---------- Speicherplan ---------- */
function renderPlan(s) {
  const card = $("planCard");
  const p = s.plan, m = s.model;
  if (!p || !m) {
    card.innerHTML = '<div class="empty" style="padding:6px 0">Sobald ein Modell gewählt ist, steht hier, was wohin geladen wird.</div>';
    return;
  }
  let html = "";
  if (p.devices && p.devices.length) {
    p.devices.forEach(d => {
      const total = d.total_mb || 1;
      const used = (d.total_mb - d.free_mb);
      const seg = (v) => Math.max(0, Math.min(100, v / total * 100));
      html += '<div class="device">'
        + '<div class="devhead"><span><b>' + esc(d.name) + "</b></span>"
        + '<span class="amt">' + gb(d.weights_mb + d.kv_mb) + " geplant · "
        + gb(d.free_mb) + " frei · " + gb(total) + " gesamt</span></div>"
        + ruler(total)
        + '<div class="bar">'
        + '<div class="seg w" style="width:' + seg(d.weights_mb) + '%"></div>'
        + '<div class="seg kv" style="width:' + seg(d.kv_mb) + '%"></div>'
        + '<div class="seg res" style="width:' + seg(d.reserve_mb + used) + '%"></div>'
        + "</div>"
        + '<div class="legend">'
        + item("var(--amber)", "Gewichte", gb(d.weights_mb))
        + item("var(--cyan)", "KV-Cache", gb(d.kv_mb))
        + item("var(--violet)", "Puffer + belegt", gb(d.reserve_mb + used))
        + item("var(--empty)", "frei", gb(Math.max(0, total - used - d.reserve_mb - d.weights_mb - d.kv_mb)))
        + "</div></div>";
    });
  }
  if (p.weights_cpu_mb > 1 || p.mode === "cpu") {
    const ram = s.hardware ? s.hardware.ram_total_mb : 0;
    html += '<div class="device"><div class="devhead"><span><b>Arbeitsspeicher (CPU)</b></span>'
      + '<span class="amt">' + gb(p.weights_cpu_mb + p.kv_cpu_mb) + " von " + gb(ram) + "</span></div>"
      + ruler(ram)
      + '<div class="bar"><div class="seg w" style="width:' + (p.weights_cpu_mb / (ram || 1) * 100) + '%"></div>'
      + '<div class="seg kv" style="width:' + (p.kv_cpu_mb / (ram || 1) * 100) + '%"></div></div>'
      + '<div class="legend">' + item("var(--amber)", "Gewichte", gb(p.weights_cpu_mb))
      + item("var(--cyan)", "KV-Cache", gb(p.kv_cpu_mb)) + "</div></div>";
  }

  html += '<div class="why">' + p.reasons.map(r => "<p>" + esc(r) + "</p>").join("")
    + p.warnings.map(w => '<p class="warn">' + esc(w) + "</p>").join("")
    + (m.notes || []).map(n => '<p class="warn">' + esc(n) + "</p>").join("") + "</div>";

  const chips = [
    ["Kontext", p.ctx.toLocaleString("de-DE")],
    ["GPU-Layer", p.ngl > m.n_layer ? "alle " + m.n_layer : p.ngl + " / " + m.n_layer],
    ["KV-Cache", p.kv_type],
    ["Threads", p.threads],
    ["Batch", p.batch + " / " + p.ubatch],
  ];
  if (p.flash_attn_explicit) chips.push(["Flash Attention", p.flash_attn ? "an" : "aus"]);
  else if (p.flash_attn) chips.push(["Flash Attention", "an"]);
  if (p.mtp_draft) chips.push(["MTP", p.mtp_draft + (p.mtp_p_min ? " · p≥" + Number(p.mtp_p_min).toFixed(2) : "")]);
  if (p.n_cpu_moe) chips.push(["Experten auf CPU", p.n_cpu_moe + " Layer"]);
  if (p.split_mode) chips.push(["Split-Modus", p.split_mode + (p.split_mode === "row" ? " · Main GPU " + p.main_gpu : "")]);
  if (p.tensor_split) chips.push(["Verteilung", p.tensor_split]);
  if (p.numa_mode) chips.push(["NUMA", p.numa_mode]);
  if (p.mmap_mode) chips.push(["mmap", p.mmap_mode]);
  if (p.repack_mode) chips.push(["Repack", p.repack_mode]);
  if (p.auto_fit) chips.push(["llama.cpp Fit", (p.fit_target_mb || 1024) + " MiB Reserve"]);
  html += '<div class="settings">' + chips.map(c => '<span class="chip">' + c[0] + " <b>" + esc(c[1]) + "</b></span>").join("") + "</div>";
  card.innerHTML = html;
}

function item(color, name, value) {
  return '<span><i style="background:' + color + '"></i>' + name + " <b>" + value + "</b></span>";
}

function ruler(totalMb) {
  const totalGb = totalMb / 1024;
  if (!totalGb || totalGb < 1) return '<div class="ruler"></div>';
  let step = 4;
  if (totalGb > 100) step = 32; else if (totalGb > 48) step = 16; else if (totalGb > 20) step = 8;
  let out = '<div class="ruler"><span class="tick edge-l" style="left:0">0<i></i></span>';
  for (let g = step; g < totalGb - step * 0.4; g += step) {
    out += '<span class="tick" style="left:' + (g / totalGb * 100) + '%">' + g + "<i></i></span>";
  }
  out += '<span class="tick edge-r" style="left:100%">' + Math.round(totalGb * 10) / 10
       + ' GB<i></i></span></div>';
  return out;
}

/* ---------- Protokoll ---------- */
async function pollLogs() {
  try {
    const r = await api("/api/logs?since=" + logSeq);
    if (r.lines && r.lines.length) {
      const box = $("log");
      if (box.querySelector(".empty")) box.innerHTML = "";
      const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
      r.lines.forEach(l => {
        logSeq = Math.max(logSeq, l.id);
        const d = document.createElement("div");
        d.className = l.kind;
        d.innerHTML = '<span class="t">' + l.t + "</span>" + esc(l.text);
        box.appendChild(d);
      });
      while (box.childNodes.length > 1200) box.removeChild(box.firstChild);
      if (atBottom) box.scrollTop = box.scrollHeight;
    }
    if (S && r.server && r.server.state !== S.server.state) refresh();
  } catch (e) { /* still weiter */ }
}

/* ---------- Auswahl-Dialog ---------- */
function openModal(kind) {
  mode = kind;
  $("mask").classList.add("on");
  $("search").value = "";
  $("modalTitle").firstChild.nodeValue = kind === "models" ? "Modell wählen" :
    (pickTarget === "dir" ? "Ordner wählen" : "GGUF-Datei suchen");
  if (kind === "models") { $("crumbs").textContent = ""; renderModels(""); $("search").focus(); }
  else loadBrowse(browsePath || (S && S.model ? S.model.path.replace(/[\\\/][^\\\/]*$/, "") : ""));
}

function closeModal() { $("mask").classList.remove("on"); }

function renderModels(filter) {
  const f = filter.toLowerCase();
  const items = (S.models || []).filter(m => m.name.toLowerCase().includes(f) || m.path.toLowerCase().includes(f));
  const list = $("list");
  if (!items.length) {
    list.innerHTML = '<div class="empty">' + (S.scan.models === "running"
      ? "Es wird noch gesucht …"
      : "Keine GGUF-Dateien gefunden. Über „Datei suchen …“ einen Ordner öffnen oder unter Feineinstellung einen Suchordner ergänzen.") + "</div>";
    return;
  }
  list.innerHTML = items.slice(0, 400).map(m =>
    '<button class="row" data-path="' + esc(m.path) + '"><div class="n">' + esc(m.name)
    + ' <span class="s">' + gbBytes(m.size_bytes) + "</span></div>"
    + '<div class="d">' + esc(m.dir) + "</div></button>").join("");
  list.querySelectorAll(".row").forEach(r => r.onclick = () => choose(r.dataset.path));
}

async function loadBrowse(path) {
  const r = await api("/api/browse?path=" + encodeURIComponent(path || ""));
  browsePath = r.path;
  $("crumbs").textContent = r.path + (r.error ? "  —  " + r.error : "");
  const list = $("list");
  let html = "";
  if (pickTarget === "dir") {
    html += '<button class="row" data-use="' + esc(r.path) + '"><div class="n" style="color:var(--amber)">Diesen Ordner verwenden</div><div class="d">' + esc(r.path) + "</div></button>";
  }
  (r.drives || []).forEach(d => { html += '<button class="row" data-dir="' + esc(d.path) + '"><div class="n">' + esc(d.name) + "</div></button>"; });
  if (r.parent) html += '<button class="row" data-dir="' + esc(r.parent) + '"><div class="n">.. übergeordneter Ordner</div></button>';
  (r.dirs || []).forEach(d => { html += '<button class="row" data-dir="' + esc(d.path) + '"><div class="n">' + esc(d.name) + "/</div></button>"; });
  if (pickTarget !== "dir") (r.files || []).forEach(f => {
    html += '<button class="row" data-path="' + esc(f.path) + '"><div class="n">' + esc(f.name)
      + ' <span class="s">' + gbBytes(f.size_bytes) + "</span></div></button>";
  });
  list.innerHTML = html || '<div class="empty">Leerer Ordner.</div>';
  list.querySelectorAll("[data-dir]").forEach(b => b.onclick = () => loadBrowse(b.dataset.dir));
  list.querySelectorAll("[data-path]").forEach(b => b.onclick = () => choose(b.dataset.path));
  list.querySelectorAll("[data-use]").forEach(b => b.onclick = async () => {
    await api("/api/add_dir", { path: b.dataset.use }); closeModal(); refresh();
  });
}

async function choose(path) {
  closeModal();
  $("modelName").textContent = "wird gelesen …";
  const r = await api("/api/select_model", { path });
  render(r.state);
}

/* ---------- Einstellungen speichern ---------- */
let saveTimer = null;
function saveSettings(extra) {
  clearTimeout(saveTimer);
  const payload = Object.assign({
    port: parseInt($("port").value || "8080", 10),
    profile: $("profile").value,
    extra_args: $("extraArgs").value,
    jinja: $("jinja").checked,
    expose_lan: $("lan").checked,
    autotune_apply: $("autoApply").checked,
    autotune_first_use: $("autoFirstUse").checked,
    context_autotune: $("contextAuto").checked,
    runtime_optimizer: $("runtimeOpt").checked,
    guardian_enabled: $("guardianEnabled").checked,
    guardian_unlimited_output: $("guardianUnlimited").checked,
    context_output_reserve: parseInt($("contextReserve").value || "8192", 10),
    manual: {
      ctx: $("mCtx").value.trim(), ngl: $("mNgl").value.trim(),
      threads: $("mThreads").value.trim(), kv_type: $("mKv").value,
    },
  }, extra || {});
  saveTimer = setTimeout(() => api("/api/settings", payload).then(r => render(r.state)).catch(() => {}), 250);
}

async function refresh() {
  try { render(await api("/api/state")); } catch (e) {}
}

/* ---------- Ereignisse ---------- */
$("pickBtn").onclick = () => openModal("models");
$("browseBtn").onclick = async () => {
  pickTarget = "model";
  try {
    const r = await api("/api/pick", { kind: "file" });
    if (r.ok && r.path) { choose(r.path); return; }
  } catch (e) {}
  openModal("browse");
};
$("addDirBtn").onclick = async () => {
  pickTarget = "dir";
  try {
    const r = await api("/api/pick", { kind: "dir" });
    if (r.ok && r.path) { await api("/api/add_dir", { path: r.path }); refresh(); return; }
  } catch (e) {}
  openModal("browse");
};
$("rescanBtn").onclick = () => api("/api/rescan", { what: "all" }).then(() => setTimeout(refresh, 400));
$("closeModal").onclick = closeModal;
$("mask").onclick = (e) => { if (e.target === $("mask")) closeModal(); };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });
$("search").oninput = (e) => { if (mode === "models") renderModels(e.target.value); };
$("copyBtn").onclick = () => {
  const t = $("cmdText").textContent;
  navigator.clipboard ? navigator.clipboard.writeText(t) : null;
  $("copyBtn").textContent = "kopiert";
  setTimeout(() => $("copyBtn").textContent = "Kommando kopieren", 1400);
};
["port", "extraArgs", "mCtx", "mNgl", "mThreads", "contextReserve"].forEach(id => $(id).oninput = () => saveSettings());
["profile", "mKv", "jinja", "lan", "autoApply", "autoFirstUse", "contextAuto", "runtimeOpt", "guardianEnabled", "guardianUnlimited"].forEach(id => $(id).onchange = () => saveSettings());
$("binary").onchange = () => saveSettings({ binary: $("binary").value });
$("tuneQuickBtn").onclick = async () => { const r = await api("/api/tune", {deep:false}); if (!r.ok) alert(r.error || "Tuning konnte nicht starten"); refresh(); };
$("tuneDeepBtn").onclick = async () => { const r = await api("/api/tune", {deep:true}); if (!r.ok) alert(r.error || "Tuning konnte nicht starten"); refresh(); };
$("contextTuneBtn").onclick = async () => { const r = await api("/api/context_tune", {auto_start:true}); if (!r.ok) alert(r.error || "Kontext-Kurve konnte nicht starten"); refresh(); };
$("tuneCancelBtn").onclick = () => api("/api/tune_cancel", {}).then(refresh);
$("tuneResetBtn").onclick = () => api("/api/tune_reset", {}).then(r => r.state && render(r.state));

$("startBtn").onclick = async () => {
  const btn = $("startBtn");
  btn.disabled = true;
  try {
    if (S && S.server.running) { await api("/api/stop", {}); }
    else {
      const r = await api("/api/start", {});
      if (!r.ok) {
        $("runHint").className = "hint err";
        $("runHint").textContent = r.error || "Start fehlgeschlagen.";
        if (r.suggest_port) $("port").value = r.suggest_port;
      }
    }
  } catch (e) {
    $("runHint").className = "hint err";
    $("runHint").textContent = String(e.message || e);
  }
  btn.disabled = false;
  refresh();
};

function tick() {
  const busy = S && (S.server.running || S.server.state === "starting" || (S.tuner && (S.tuner.state === "running" || S.tuner.state === "starting")));
  pollLogs();
  setTimeout(tick, busy ? 900 : 3000);
}
refresh();
setInterval(refresh, 3000);
tick();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Start
# ---------------------------------------------------------------------------

BANNER = r"""
  llama-autopilot %s
  --------------------------------------------------
"""


def bootstrap() -> None:
    """Hardware, Binary und Modelle im Hintergrund einsammeln."""
    STATE.refresh_hardware()

    def work() -> None:
        STATE.scan_binaries()
        STATE.scan_models()
        last = CONFIG.get("last_model") or ""
        if last and Path(last).exists() and not STATE.model:
            STATE.select_model(last)
        elif STATE.model:
            STATE.replan()

    threading.Thread(target=work, daemon=True).start()


def parse_args(argv: List[str]) -> Dict[str, Any]:
    opts: Dict[str, Any] = {"ui_port": 8777, "browser": True, "model": "", "port": 0}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--ui-port", "-u") and i + 1 < len(argv):
            opts["ui_port"] = int(argv[i + 1]); i += 1
        elif a in ("--port", "-p") and i + 1 < len(argv):
            opts["port"] = int(argv[i + 1]); i += 1
        elif a in ("--model", "-m") and i + 1 < len(argv):
            opts["model"] = argv[i + 1]; i += 1
        elif a in ("--no-browser", "-n"):
            opts["browser"] = False
        elif a in ("--help", "-h"):
            print(__doc__)
            print("Optionen:")
            print("  -m, --model PFAD     GGUF-Datei direkt vorauswählen")
            print("  -p, --port N         Öffentlicher API-Port / Guardian (Standard 8080)")
            print("  -u, --ui-port N      Port für diese Oberfläche (Standard 8777)")
            print("  -n, --no-browser     Browser nicht automatisch öffnen")
            sys.exit(0)
        i += 1
    return opts


def main() -> int:
    global SESSION_TOKEN
    opts = parse_args(sys.argv[1:])
    SESSION_TOKEN = os.urandom(24).hex()

    if opts["port"]:
        CONFIG.set("port", opts["port"])
        CONFIG.save()

    sys.stdout.write(BANNER % APP_VERSION)
    bootstrap()

    if opts["model"]:
        threading.Thread(target=STATE.select_model, args=(opts["model"],), daemon=True).start()

    ui_port = opts["ui_port"]
    if not port_is_free(ui_port):
        ui_port = free_port(ui_port + 1)

    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", ui_port), Handler)
    except OSError as exc:
        sys.stderr.write("  Oberfläche konnte nicht starten: %s\n" % exc)
        return 1
    httpd.daemon_threads = True

    url = "http://127.0.0.1:%d/?t=%s" % (ui_port, SESSION_TOKEN[:8])
    sys.stdout.write("  Oberfläche:  http://127.0.0.1:%d\n" % ui_port)
    sys.stdout.write("  Konfiguration: %s\n" % (config_dir() / "config.json"))
    sys.stdout.write("  Beenden mit Strg+C\n\n")
    sys.stdout.flush()

    if opts["browser"]:
        threading.Timer(0.6, lambda: webbrowser.open("http://127.0.0.1:%d" % ui_port)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        sys.stdout.write("\n  Beende ...\n")
    finally:
        if SERVER.is_running():
            SERVER.stop()
        if GUARDIAN.is_running():
            GUARDIAN.stop()
        httpd.server_close()
    return 0


def _install_exception_logging() -> None:
    old_hook = sys.excepthook

    def hook(exc_type, exc_value, exc_tb):
        detail = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        path = write_crash_record("UNBEHANDELTER AUTOPILOT-FEHLER", detail)
        try:
            sys.stderr.write("\nCrash-Log: %s\n" % path)
        except Exception:
            pass
        old_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = hook
    if hasattr(threading, "excepthook"):
        def thread_hook(args):
            detail = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
            write_crash_record("THREAD-FEHLER: %s" % getattr(args.thread, "name", "thread"), detail)
        threading.excepthook = thread_hook


if __name__ == "__main__":
    _install_exception_logging()
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        detail = traceback.format_exc()
        path = write_crash_record("FATALER AUTOPILOT-FEHLER", detail)
        sys.stderr.write(detail)
        sys.stderr.write("\nCrash-Log: %s\n" % path)
        sys.exit(1)
