"""準備から起動までをまとめて行う。uv run --no-dev -m drum_transcriber [ポート]"""
import shutil, sys

HOW = {"darwin": "brew install ffmpeg git", "win32": "winget install Gyan.FFmpeg Git.Git（入れた後は、画面を開き直してください）"}

def main() -> None:
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(errors="replace")  # 日本語を出せない画面でも止まらない
    if missing := [x for x in ("ffmpeg", "ffprobe", "git") if not shutil.which(x)]:
        sys.exit(f"{'・'.join(missing)} が見つかりません。先に入れてください：{HOW.get(sys.platform, 'sudo apt install ffmpeg git など')}")
    from . import fetch
    if not fetch.ready():
        print("初回の準備をします。AIのモデル（約1.1GB）を取得します。", flush=True)
        fetch.main()
    from . import device, server
    d = device.pick().type
    print("計算に使う装置：" + {"cuda": "NVIDIA の GPU", "mps": "Mac の GPU", "cpu": "CPU（GPU が使えないため、時間がかかります）"}.get(d, d), flush=True)
    server.main()

if __name__ == "__main__":
    main()
