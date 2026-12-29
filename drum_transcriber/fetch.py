"""モデルと、採譜モデルのプログラムを取得する。版を固定し、ハッシュを確かめる。
python -m drum_transcriber.fetch [ほかの一覧.json…]"""
import hashlib, json, subprocess, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
INFO = json.loads((ROOT / "models.json").read_text("utf8"))

def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()

def ready() -> bool:
    """取得が済んでいるか（ハッシュは取得したときに確かめてある）。"""
    return all((MODELS / f["path"]).exists() for part in INFO.values() for f in part["files"]) and (ROOT / "vendor" / "adt_str" / "model.py").exists()

def progress(name: str):
    last = [-1]
    def show(blocks: int, size: int, total: int) -> None:
        p = min(100, blocks * size * 100 // total) if total > 0 else 0
        if p // 10 > last[0]:
            last[0] = p // 10
            print(f"取得：{name} {p}%", flush=True)
    return show

def main(info=INFO) -> None:
    for part in info.values():
        for f in part["files"]:
            to = MODELS / f["path"]
            if not to.exists():
                to.parent.mkdir(parents=True, exist_ok=True)
                tmp = to.with_suffix(to.suffix + ".part")
                try:
                    urllib.request.urlretrieve(f["url"], tmp, progress(f["path"]))
                except OSError as e:
                    sys.exit(f"取得できませんでした。通信を確かめて、もう一度起動してください：{f['path']}（{e}）")
            else:
                tmp = to
            got = digest(tmp)
            if got != f["sha256"]:
                tmp.unlink()
                sys.exit(f"ハッシュが違うため消しました：{f['path']}")
            tmp.replace(to)  # 確かめてから、正しい名前にする
            print("確認：", f["path"], got[:12], f"{to.stat().st_size / 1e6:.0f}MB", flush=True)
        if code := part.get("code"):
            to = ROOT / "vendor" / "adt_str"
            if not (to / "model.py").exists():
                subprocess.run(["git", "init", "-q", str(to)], check=True)
                subprocess.run(["git", "-C", str(to), "fetch", "-q", "--depth", "1", code["repo"], code["commit"]], check=True)
                subprocess.run(["git", "-C", str(to), "checkout", "-q", "FETCH_HEAD"], check=True)
            head = subprocess.run(["git", "-C", str(to), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
            if head != code["commit"]:
                sys.exit("採譜モデルのプログラムの版が違います：" + head)

if __name__ == "__main__":
    main()
    for extra in sys.argv[1:]:
        main(json.loads(Path(extra).read_text("utf8")))
