"""ドラムだけの音 → 打点（ADT_STR）。"""
import json, sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from .device import free

ROOT = Path(__file__).resolve().parent.parent
RATE = 24000
WINDOW = 61440  # 2.56秒
TIME, NOTE, VEL = 4, 300, 400  # 出力の番号の始まり（時刻は 0.01秒単位）
MAX_TOKENS = 420  # 1区切りで約140打。配布元の既定（64＝約21打）では、速い曲が途中で切れる
VARIANTS = ("tau-0.8", "tau-0.6", "tau-0.4")
# モデルの楽器番号は独自（配布元 utils/mapping_utils.py）。普通のMIDI（GM）の番号へ直す。キックとスネアの2種は1つにまとめる。
TO_GM = {35: 36, 36: 36, 37: 37, 38: 38, 39: 39, 40: 38, 41: 43, 42: 42, 43: 44, 44: 46, 45: 47, 46: 49, 47: 50, 48: 51, 49: 52, 50: 54, 51: 55, 52: 56,
         53: 58, 54: 62, 55: 70, 56: 72, 57: 74, 58: 75, 59: 79, 60: 81}

@dataclass(frozen=True)
class Hit:
    sec: float
    note: int
    velocity: int

def load(variant: str, device: torch.device):
    path = str(ROOT / "vendor" / "adt_str")
    if path not in sys.path:
        sys.path.insert(0, path)
    from config import ADTModelConfig
    from model import ADTModel
    from safetensors.torch import load_file
    d = ROOT / "models" / "adt" / variant
    m = ADTModel(ADTModelConfig(**json.loads((d / "config.json").read_text())))
    m.load_state_dict(load_file(str(d / "model.safetensors")))
    return m.eval().to(device)

def parse(tokens) -> list[tuple[float, int, int]]:
    """(時刻, 楽器, 強さ) の3つ組を読む。並びが崩れた所は飛ばす。"""
    out, i, t = [], 0, [int(x) for x in tokens]
    while i + 2 < len(t):
        a, b, c = t[i : i + 3]
        if TIME <= a < NOTE and NOTE <= b < VEL and VEL <= c < VEL + 128:
            if (b - NOTE) in TO_GM:
                out.append(((a - TIME) / 100, TO_GM[b - NOTE], max(1, c - VEL)))
            i += 3
        else:
            i += 1
    return out

@torch.inference_mode()
def transcribe(model, mono: np.ndarray, device: torch.device, shift: float = 0.0, batch: int = 16, progress=lambda _: None) -> list[Hit]:
    """shift 秒だけ区切りをずらして採譜する。mono は 24kHz。"""
    pad = int(round(shift * RATE))
    x = np.concatenate([np.zeros(pad, np.float32), mono])
    peak = float(np.abs(x).max()) or 1.0
    x = x / peak  # 学習と同じく、いちばん大きい所を1にする
    k = -(-len(x) // WINDOW)
    x = np.pad(x, (0, k * WINDOW - len(x))).reshape(k, WINDOW)
    hits = []
    for i in range(0, k, batch):
        part = torch.from_numpy(x[i : i + batch].astype(np.float32)).to(device)
        for j, tokens in enumerate(model.sample(src=part, src_mask=None, tgt_mask=None, max_length=MAX_TOKENS).cpu().numpy()):
            end = np.flatnonzero(tokens == 3)
            for sec, note, vel in parse(tokens[: end[0]] if len(end) else tokens):
                at = (i + j) * WINDOW / RATE + sec - pad / RATE
                if at >= -0.02:
                    hits.append(Hit(max(0.0, at), note, vel))
        free()
        progress(min(1, (i + batch) / k))
    return merge(hits)

def brighten(x: np.ndarray, db: float = 9, f0: float = 4000) -> np.ndarray:
    """f0 より上を db だけ強める。小さく混ざったハットを拾うため（測定は eval/bright.py）。"""
    F = np.fft.rfft(x)
    g = 1 / (1 + (f0 / np.maximum(np.fft.rfftfreq(len(x), 1 / RATE), 1)) ** 4)
    return np.fft.irfft(F * (1 + g * (10 ** (db / 20) - 1)), len(x)).astype(np.float32)

def transcribe_all(models: dict, mono: np.ndarray, device: torch.device, progress=lambda _: None) -> dict[str, list[Hit]]:
    """重みと区切りの位置を変えて8回採譜する。名前が bright の2回は、ハットの判断にだけ使う。"""
    bright = brighten(mono)
    jobs = [(f"{v}+{s}", models[v], mono, s) for v in VARIANTS for s in (0.0, 1.28)] + [(f"bright+{s}", models["tau-0.8"], bright, s) for s in (0.0, 1.28)]
    out = {}
    for i, (name, m, x, s) in enumerate(jobs):
        out[name] = transcribe(m, x, device, s, progress=lambda p, i=i: progress((i + p) / len(jobs)))
    return out

def merge(hits: list[Hit], gap: float = 0.03) -> list[Hit]:
    """同じ楽器が gap 秒以内に重なったら、強いほうを残す。"""
    out: list[Hit] = []
    last: dict[int, int] = {}
    for h in sorted(hits, key=lambda h: (h.sec, h.note)):
        i = last.get(h.note)
        if i is not None and h.sec - out[i].sec < gap:
            if h.velocity > out[i].velocity:
                out[i] = Hit(out[i].sec, h.note, h.velocity)
            continue
        last[h.note] = len(out)
        out.append(h)
    return out
