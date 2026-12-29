"""抜けの確認。ドラムだけの音の立ち上がりと、前後の小節の並びから、使う音・足す音・候補を決める。"""
import numpy as np
from .combine import FAMILY, combine
RATE = 44100
HOP = 441  # 10ms
# 自動で足してよい種類と、前後2小節（4か所）のうち同じ位置に要る数。試験曲4つで、足した49音のうち44音が正しかった条件。
# キックとシンバルは、足した音の多くが間違いだったので候補にとどめる
ADD = {"スネア": 2, "ハット": 2, "タム": 1}
BANDS = {"キック": (35, 110), "スネア": (180, 4000), "タム": (70, 300), "ハット": (7000, 16000), "シンバル": (5000, 16000)}

def envelopes(mono: np.ndarray) -> dict[str, np.ndarray]:
    """種類ごとの帯域の、音の立ち上がりの強さ（10msごと、その辺りの大きさに対する dB の増え方）。"""
    n = 1024
    k = max(1, (len(mono) - n) // HOP + 1)
    x = np.pad(mono, (n // 2, n))
    f = np.fft.rfftfreq(n, 1 / RATE)
    win = np.hanning(n).astype(np.float32)
    power = np.empty((k, len(f)), np.float32)
    for i in range(0, k, 4096):
        idx = np.arange(i, min(k, i + 4096))[:, None] * HOP + np.arange(n)
        power[i : i + 4096] = np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2
    out = {}
    for name, (lo, hi) in BANDS.items():
        e = power[:, (f >= lo) & (f < hi)].sum(1)
        floor = np.percentile(e, 60) * 0.02 + 1e-9
        db = 10 * np.log10(e + floor)
        rise = np.zeros_like(db)
        rise[3:] = np.maximum(0, db[3:] - np.minimum(np.minimum(db[2:-1], db[1:-2]), db[:-3]))
        out[name] = rise
    return out

def rise_at(env: np.ndarray, sec: float, reach: int = 3) -> float:
    i = int(round(sec * RATE / HOP))
    a = env[max(0, i - reach) : i + reach + 1]
    return float(a.max()) if len(a) else 0.0

def neighbours(hits: list[dict], bars: list[float]) -> dict[tuple[int, int, str], dict]:
    """(小節, 16分の位置, 種類) → 打点。"""
    out = {}
    for h in hits:
        b = int(np.searchsorted(bars, h["sec"] + 0.03, "right")) - 1
        if 0 <= b < len(bars) - 1:
            s = round((h["sec"] - bars[b]) / (bars[b + 1] - bars[b]) * 16)
            if s == 16:
                b, s = b + 1, 0
            out.setdefault((b, s, FAMILY.get(h["note"], "ほか")), h)
    return out

def review(results: dict[str, list], mono: np.ndarray, bars: list[float], limits=None) -> list[dict]:
    """status は sure（使う）・added（証拠があるので足した）・maybe（候補。使わない）。why は理由。"""
    lim = {"rise": 6.0, "votes": 2, "same": 3} | (limits or {})  # same は、どの採譜も拾っていない所を候補に出す条件
    env = envelopes(mono)
    hits = combine(results)
    for h in hits:
        fam = FAMILY.get(h["note"])
        h["rise"] = rise_at(env[fam], h["sec"]) if fam else 0.0
        h["status"], h["why"] = ("sure", "") if h.pop("use") else ("maybe", "一部の採譜だけが拾いました")
    base = neighbours([h for h in hits if h["status"] == "sure"], bars)
    others = neighbours([h for h in hits if h["status"] == "maybe"], bars)
    def around(b, s, fam):
        return [base[(b + d, s, fam)] for d in (-2, -1, 1, 2) if (b + d, s, fam) in base]
    for (b, s, fam), h in others.items():
        near = around(b, s, fam)
        if fam in ADD and h["rise"] >= lim["rise"] and h["votes"] >= lim["votes"] and len(near) >= ADD[fam]:
            h["status"], h["why"] = "added", "音の立ち上がりがあり、前後の小節にもあります"
            h["note"] = max(set(x := [n["note"] for n in near]), key=x.count)
    # どの採譜も拾っていないが、前後の小節には同じ位置にある
    seen = set(base) | set(others)
    for b in range(len(bars) - 1):
        for s in range(16):
            for fam in BANDS:
                if (b, s, fam) in seen:
                    continue
                near = around(b, s, fam)
                if len(near) < lim["same"]:
                    continue
                sec = bars[b] + (bars[b + 1] - bars[b]) * s / 16
                if rise_at(env[fam], sec) < lim["rise"]:
                    continue
                notes, vel = [n["note"] for n in near], sorted(n["velocity"] for n in near)
                hits.append({"sec": float(sec), "note": max(set(notes), key=notes.count), "velocity": vel[len(vel) // 2], "votes": 0, "rise": rise_at(env[fam], sec), "status": "maybe", "why": "前後の小節にはありますが、この小節では拾えていません"})
    return sorted(hits, key=lambda h: (h["sec"], h["note"]))
