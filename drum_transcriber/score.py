"""採譜の正確さを測る。±50ms で1対1に対応させる。"""
GROUPS = {"キック": {35, 36}, "スネア": {37, 38, 39, 40}, "タム": {41, 43, 45, 47, 48, 50}, "ハット": {42, 44, 46}, "シンバル": {49, 51, 52, 53, 55, 57, 59}}

def match(truth: list[float], got: list[float], tol: float = 0.05):
    truth, got = sorted(truth), sorted(got)
    i = j = 0
    pairs = []
    while i < len(truth) and j < len(got):
        d = got[j] - truth[i]
        if abs(d) <= tol:
            pairs.append((truth[i], got[j])); i += 1; j += 1
        elif d < 0:
            j += 1
        else:
            i += 1
    return pairs

def report(truth, got) -> dict:
    """truth・got は (秒, GMの番号) の列。"""
    out, tp_all, n_all, m_all, off = {}, 0, 0, 0, []
    for name, notes in GROUPS.items():
        a, b = [t for t, n in truth if n in notes], [t for t, n in got if n in notes]
        p = match(a, b)
        off += [y - x for x, y in p]
        tp_all += len(p); n_all += len(a); m_all += len(b)
        out[name] = dict(正解=len(a), 当たり=len(p), 抜け=len(a) - len(p), 余計=len(b) - len(p), F=round(2 * len(p) / (len(a) + len(b)), 3) if a or b else None)
    out["全体F"] = round(2 * tp_all / max(1, n_all + m_all), 3)
    off.sort()
    out["ずれms"] = round(1000 * off[len(off) // 2], 1) if off else None
    return out
