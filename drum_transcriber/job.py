"""1曲の処理。python -m drum_transcriber.job <作業フォルダ>
途中の結果はファイルに残し、あるものは作り直さない。進み具合は status.json に書く。"""
import json, os, sys, time, traceback
from pathlib import Path

MAX_SECONDS = float(os.environ.get("DRUM_MAX_SECONDS", 900))

def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), "utf8")
    tmp.replace(path)  # Windows の rename は、あるものを置き換えられない

def main(d: Path) -> None:
    last = [0.0]
    def status(stage: str, p: float, state: str = "running", **more) -> None:
        if state == "running" and 0 < p < 1 and time.time() - last[0] < 0.3:
            return
        last[0] = time.time()
        write_json(d / "status.json", {"state": state, "stage": stage, "progress": round(p, 3), **more})
    from .audio import AudioError, decode, encode, probe
    meta = json.loads((d / "meta.json").read_text("utf8"))
    started = time.time()
    times = {}
    try:
        status("曲を読み込んでいます", 0)
        src = d / "source"
        seconds = probe(src)
        if seconds > MAX_SECONDS:
            raise AudioError(f"曲が長すぎます（{seconds / 60:.0f}分）。{MAX_SECONDS / 60:.0f}分までの曲に対応しています")
        import numpy as np
        if not (d / "mix.flac").exists():
            encode(decode(src), d / "mix.part.flac")
            (d / "mix.part.flac").replace(d / "mix.flac")
        mix = decode(d / "mix.flac")
        if mix.shape[1] < 44100 * 2 or float(np.abs(mix).max()) < 1e-3:
            raise AudioError("音が短すぎるか、無音です")
        from . import beats, check, device, drums, separate
        dev = device.pick()
        low = device.small(dev)
        device.limit(6 if low else 10)
        t = time.time()
        if not (d / "backing.flac").exists():
            status("ドラムの音を取り出しています", 0.03)
            only = separate.drums(separate.load(dev), mix, dev, chunk=separate.CHUNK // 2 if low else separate.CHUNK, progress=lambda p: status("ドラムの音を取り出しています", 0.03 + 0.5 * p))
            # 足すと元の曲に戻るように、伴奏は引き算で作る。頭が割れないよう両方を同じだけ下げる
            back = mix - only
            k = 0.98 / max(0.98, float(np.abs(only).max()), float(np.abs(back).max()))
            encode(only * k, d / "drums.flac")
            encode(back * k, d / "backing.part.flac")
            (d / "backing.part.flac").replace(d / "backing.flac")
        times["分離"] = round(time.time() - t, 1)
        t = time.time()
        if not (d / "raw.json").exists():
            status("ドラムの音を聴き取っています", 0.55)
            mono = decode(d / "drums.flac", drums.RATE, 1)[0]
            models = {v: drums.load(v, dev) for v in drums.VARIANTS}
            raw = drums.transcribe_all(models, mono, dev, lambda p: status("ドラムの音を聴き取っています", 0.55 + 0.37 * p))
            write_json(d / "raw.json", {k: [[h.sec, h.note, h.velocity] for h in v] for k, v in raw.items()})
        raw = json.loads((d / "raw.json").read_text())
        times["採譜"] = round(time.time() - t, 1)
        models = None
        device.free()
        status("拍と小節を調べています", 0.93)
        t = time.time()
        if not (d / "beats.json").exists():  # GPU では9GBを超えるので、CPU で行う（数秒で済み、答えは同じ）
            import torch
            write_json(d / "beats.json", dict(zip(("beats", "downs"), beats.track(mix, 44100, torch.device("cpu")))))
        b = json.loads((d / "beats.json").read_text())
        try:
            g, per, first, agree = beats.grid(b["beats"], b["downs"])
        except ValueError:  # 拍が分からない曲は、120 BPM の 4/4 とみなす
            g, per, first, agree = [i * 0.5 for i in range(int(mix.shape[1] / 44100 * 2) + 8)], 4, 0, 0.0
        times["拍"] = round(time.time() - t, 1)
        status("抜けを確かめています", 0.97)
        hits = check.review(raw, decode(d / "drums.flac", 44100, 1)[0], beats.bars(g, per, first))
        if not any(h["status"] != "maybe" for h in hits):
            raise AudioError("ドラムの音が見つかりませんでした")
        for i, h in enumerate(hits):
            h.update(id=i, sec=round(h["sec"], 4), rise=round(h["rise"], 1))
        info = json.loads((Path(__file__).resolve().parent.parent / "models.json").read_text("utf8"))
        write_json(d / "result.json", {"version": 1, "id": d.name, "name": meta["name"], "duration": mix.shape[1] / 44100, "beats": g, "perBar": per, "first": first, "barsAgree": round(agree, 3),
                                       "hits": hits, "models": [{k: m[k] for k in ("name", "license", "source")} for m in info.values()], "device": str(dev), "lowMemory": low, "times": times})
        status("できました", 1, "done", seconds=round(time.time() - started, 1))
    except AudioError as e:
        status("", 0, "error", error=str(e))
    except Exception as e:
        traceback.print_exc()
        if "out of memory" in str(e).lower():
            return status("", 0, "error", error="GPU のメモリが足りません。ほかのアプリを閉じるか、環境変数 DRUM_DEVICE=cpu を付けてツールを起動し直してください（時間がかかります）")
        status("", 0, "error", error=f"処理に失敗しました：{type(e).__name__} {e}"[:300])

if __name__ == "__main__":
    main(Path(sys.argv[1]))
