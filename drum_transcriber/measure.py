"""画面を使わずに1曲を採譜し、時間と GPU のメモリを出す。曲を渡さなければ、使う装置だけを出す。
uv run --no-dev -m drum_transcriber.measure [曲のファイル]
MIDI は、今のフォルダに「曲名.drums.mid」で書く。"""
import json, platform, shutil, sys, tempfile, time
from pathlib import Path

def main() -> None:
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(errors="replace")
    import torch
    from . import device
    dev = device.pick()
    name = f"{torch.cuda.get_device_name(dev)}（{torch.cuda.get_device_properties(dev).total_memory / 1e9:.1f}GB）" if dev.type == "cuda" else "Mac の GPU" if dev.type == "mps" else "CPU（GPU は使えません）"
    print(f"マシン：{platform.system()} {platform.release()} {platform.machine()}　torch {torch.__version__}")
    print(f"計算に使う装置：{name}　{'省メモリ' if device.small(dev) else '標準'}")
    if len(sys.argv) < 2 or not sys.argv[1]:
        return
    song = Path(sys.argv[1])
    if not song.is_file():
        sys.exit(f"ファイルがありません：{song}")
    from . import fetch, job, server
    if not fetch.ready():
        sys.exit("AIのモデルがまだありません。先に準備をしてください")
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        shutil.copyfile(song, d / "source")
        job.write_json(d / "meta.json", {"name": song.name})
        print("採譜しています。GPU では数分、CPU では数十分かかることがあります…", flush=True)
        start = time.time()
        job.main(d)
        state = json.loads((d / "status.json").read_text("utf8"))
        if state["state"] != "done":
            sys.exit(state.get("error", "処理に失敗しました"))
        r = json.loads((d / "result.json").read_text("utf8"))
        server.build(d, {"hits": r["hits"]})
        out, n = Path(f"{song.stem}.drums.mid"), 2
        while out.exists():  # 前に作ったものは消さない
            out, n = Path(f"{song.stem}.drums-{n}.mid"), n + 1
        shutil.copyfile(d / "drums.mid", out)
    print(f"曲の長さ：{r['duration']:.0f}秒　処理：{time.time() - start:.0f}秒　内訳：{'、'.join(f'{k} {v}秒' for k, v in r['times'].items())}")
    if dev.type == "cuda":
        print(f"GPU メモリの最大：{torch.cuda.max_memory_reserved(dev) / 1e9:.1f}GB")
    print(f"使う音：{sum(h['status'] != 'maybe' for h in r['hits'])}個　MIDI：{out.resolve()}")

if __name__ == "__main__":
    main()
