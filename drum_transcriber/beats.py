"""曲の拍と小節の頭（beat_this）。"""
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent

def track(mix: np.ndarray, rate: int, device: torch.device) -> tuple[list[float], list[float]]:
    from beat_this.inference import Audio2Beats
    beats, downs = Audio2Beats(checkpoint_path=str(ROOT / "models" / "beat_this_final0.ckpt"), device=str(device), dbn=False)(mix.T, rate)
    return [float(x) for x in beats], [float(x) for x in downs]

def grid(beats: list[float], downs: list[float]) -> tuple[list[float], int, int, float]:
    """(拍の時刻, 1小節の拍数, 最初の小節の頭になる拍の番号, 小節の頭が一致した割合)。
    抜けた拍は等間隔で補い、近すぎる拍は捨てる。小節の頭は、いちばん多く合う並びにそろえる。"""
    if len(beats) < 4:
        raise ValueError("拍を見つけられません")
    gaps = np.diff(beats)
    # 前後32拍の中央値を、その辺りの正しい間隔とみなす。静かな所などで倍に数えた拍は、この間隔に合わないので捨てて補う
    local = [float(np.median(gaps[max(0, i - 32) : i + 33])) for i in range(len(gaps))]
    good = [abs(g / m - 1) < 0.2 for g, m in zip(gaps, local)]
    solid = [i for i in range(len(beats)) if (i > 0 and good[i - 1]) or (i < len(good) and good[i])]
    out = [beats[solid[0]]]
    for i in solid[1:]:
        k = round((beats[i] - out[-1]) / local[min(i, len(local) - 1)])
        if k < 1:
            continue
        last = out[-1]
        out += [last + (beats[i] - last) * (j + 1) / k for j in range(k)]
    a = np.array(out)
    at = [int(np.argmin(np.abs(a - d))) for d in downs]
    best = max(((sum(1 for x in at if x % n == p) / max(1, len(at)) - (0.05 if n != 4 else 0), n, p) for n in (4, 3) for p in range(n)), default=(0, 4, 0))
    n, p = best[1], best[2]
    return out, n, p, sum(1 for x in at if x % n == p) / max(1, len(at))

def bars(grid_beats: list[float], per_bar: int, first: int) -> list[float]:
    return grid_beats[first % per_bar :: per_bar]

def adjust(g: list[float], per_bar: int, first: int, tempo: float = 1, meter: int | None = None, shift: int = 0) -> tuple[list[float], int, int]:
    """手での直し。tempo は 2（倍）・0.5（半分）、meter は1小節の拍数、shift は小節の頭を後ろへずらす拍数。"""
    if tempo == 2:
        g = [x for a, b in zip(g, g[1:]) for x in (a, (a + b) / 2)] + [g[-1]]
        first *= 2
    elif tempo == 0.5:
        g, first = g[first % 2 :: 2], first // 2
    n = meter or per_bar
    return g, n, (first + shift) % n
