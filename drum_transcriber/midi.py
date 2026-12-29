"""打点と拍から MIDI を作る。音の時刻は動かさず、テンポの変化で小節の線だけを合わせる。"""
from pathlib import Path
import mido
PPQ = 480

def tempo_map(beats: list[float], per_bar: int, first: int) -> tuple[list[tuple[int, float]], int]:
    """(tick, 秒) の折れ線。曲の頭（0秒）が tick 0。小節ごとに1つのテンポ。
    2つ目の値は、最初の小節の頭より前の長さ（16分音符の数）。端数は短い小節（弱起）にして、出だしのテンポを曲のテンポに近づける。"""
    bar = per_bar * PPQ
    downs = [(i, t) for i, t in enumerate(beats) if (i - first) % per_bar == 0]
    if len(downs) < 2:
        raise ValueError("小節を作れません")
    sec_bar = (downs[-1][1] - downs[0][1]) / (len(downs) - 1)
    lead = downs[0][1]
    if lead < 0.02:  # 曲の頭がちょうど小節の頭
        points = [(0, 0.0)]
        lead16 = 0
        start = 0
    else:
        lead16 = max(1, round(lead / (sec_bar / per_bar) * 4))
        start = lead16 * PPQ // 4
        points = [(0, 0.0), (start, lead)]
    for k, (_, t) in enumerate(downs[1:], 1):
        points.append((start + k * bar, t))
    return points, lead16

def to_tick(points, sec: float) -> int:
    lo, hi = 0, len(points) - 1
    while lo + 1 < hi:
        m = (lo + hi) // 2
        if points[m][1] <= sec: lo = m
        else: hi = m
    (a, s), (b, e) = points[lo], points[lo + 1]
    return max(0, round(a + (sec - s) * (b - a) / (e - s)))

def write(path: Path, hits, points, per_bar: int, lead16: int = 0, name: str = "drums", duration: float = 0) -> None:
    """hits は (秒, ノート, 強さ) の列。duration は曲の長さ（最後の音の後も、曲の終わりまで続くように）。"""
    ev = [(0, 0, mido.MetaMessage("track_name", name=name.encode("latin-1", "ignore").decode("latin-1") or "drums"))]
    part = lead16 % (per_bar * 4)
    if part:
        ev.append((0, 0, mido.MetaMessage("time_signature", numerator=part, denominator=16)))
    ev.append((part * PPQ // 4, 0, mido.MetaMessage("time_signature", numerator=per_bar, denominator=4)))
    for (a, s), (b, e) in zip(points, points[1:]):
        ev.append((a, 1, mido.MetaMessage("set_tempo", tempo=min(16777215, max(1, round((e - s) / (b - a) * PPQ * 1e6))))))
    for sec, note, vel in hits:
        t = to_tick(points, sec)
        ev += [(t, 3, mido.Message("note_on", channel=9, note=note, velocity=vel)), (t + 60, 2, mido.Message("note_off", channel=9, note=note, velocity=0))]
    ev.sort(key=lambda x: (x[0], x[1]))
    track, last = mido.MidiTrack(), 0
    for t, _, m in ev:
        track.append(m.copy(time=t - last)); last = t
    track.append(mido.MetaMessage("end_of_track", time=max(0, to_tick(points, duration) - last)))
    f = mido.MidiFile(type=0, ticks_per_beat=PPQ); f.tracks.append(track); f.save(path)
