"""複数の採譜を突き合わせ、使う音と候補に分ける。"""
from .score import GROUPS
FAMILY = {n: g for g, s in GROUPS.items() for n in s}

def clusters(results: dict[str, list], window: float = 0.04) -> list[dict]:
    """results は 採譜の名前 → (秒, ノート, 強さ) の列。同じ種類の楽器で window 秒以内の音を、1つの打点にまとめる。"""
    items = sorted((t, FAMILY.get(n, "ほか"), n, v, k) for k, hits in results.items() for t, n, v in hits)
    out, current = [], {}
    for t, fam, n, v, k in items:
        if k.startswith("bright") and fam != "ハット":
            continue
        c = current.get(fam)
        if c and t - c["items"][0][0] < window and all(k != x[3] for x in c["items"]):
            c["items"].append((t, n, v, k))
        else:
            c = {"family": fam, "items": [(t, n, v, k)]}
            current[fam] = c
            out.append(c)
    return out

def decide(c: dict) -> dict:
    """ハット以外は6回中3回以上が拾っていれば使う。ハットは、合成の段が最も良かった tau-0.8 が拾うか、
    高い音を強めた2回がどちらも拾えば使う（測定は eval/vote.py・eval/bright.py。シンバルは MDB の23曲、DECISIONS 80節）。"""
    it = c["items"]
    names = {x[3] for x in it if not x[3].startswith("bright")}
    bright = {x[3] for x in it if x[3].startswith("bright")}
    best = [x for x in it if x[3].startswith("tau-0.8")]
    keep = bool(best) or len(bright) == 2 if c["family"] == "ハット" else len(names) >= 3
    pick = best or it
    notes = [x[1] for x in pick]
    note = max(sorted(set(notes)), key=notes.count)
    mid = lambda a: sorted(a)[len(a) // 2]
    return {"sec": mid([x[0] for x in it]), "note": note, "velocity": mid([x[2] for x in pick]), "votes": len(names) + len(bright), "use": keep}

def combine(results: dict[str, list]) -> list[dict]:
    return sorted((decide(c) for c in clusters(results)), key=lambda h: (h["sec"], h["note"]))
