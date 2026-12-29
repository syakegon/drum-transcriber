"""採譜サーバー。python -m drum_transcriber.server [ポート]
手元のアプリ（開発サーバー）と、合言葉を持つ公開サイトの画面からだけ使う。曲は jobs/ に置き、外へは送らない。1曲ずつ順番に処理する。"""
import base64, hashlib, hmac, json, os, queue, re, secrets, shutil, signal, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from . import beats, fetch, midi
from .job import write_json

ROOT = Path(__file__).resolve().parent.parent
JOBS = Path(os.environ.get("DRUM_JOBS", ROOT / "jobs"))
MAX_BYTES = 500 * 1024 * 1024
ID = re.compile(r"[0-9a-f]{32}")
LOCAL = re.compile(r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?")
HOST = re.compile(r"(localhost|127\.0\.0\.1|\[::1\])(:\d+)?")
SITE = "https://drum.musicubicle.com"  # 合言葉があれば使わせる、ただ1つの外のページ
API = 1  # 画面との約束ごとの版。src/core/pair.ts の PAIR_API と一緒に上げる
CODE = secrets.token_urlsafe(32)  # 起動のたびに替わる
AUDIO = {"mix", "drums", "backing"}
waiting: "queue.Queue[str]" = queue.Queue()
running: dict[str, subprocess.Popen] = {}
lock = threading.Lock()

def read(d: Path, name: str):
    try:
        return json.loads((d / name).read_text("utf8"))
    except (OSError, ValueError):
        return None

def worker() -> None:
    while True:
        job = waiting.get()
        d = JOBS / job
        with lock:
            if (read(d, "status.json") or {}).get("state") != "queued":
                continue  # 待っている間に中止・削除された
            log = (d / "log.txt").open("w")
            p = running[job] = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "drum_transcriber.job", str(d)], cwd=ROOT, stdout=log, stderr=log)
        p.wait()
        log.close()
        with lock:
            running.pop(job, None)
            if d.exists() and (read(d, "status.json") or {}).get("state") in ("queued", "running"):
                write_json(d / "status.json", {"state": "error", "stage": "", "progress": 0, "error": "処理が途中で止まりました（メモリ不足の可能性があります）"})

def enqueue(d: Path) -> None:
    write_json(d / "status.json", {"state": "queued", "stage": "順番を待っています", "progress": 0})
    waiting.put(d.name)

def cancel(d: Path) -> None:
    with lock:
        p = running.get(d.name)
        if (read(d, "status.json") or {}).get("state") in ("queued", "running"):
            write_json(d / "status.json", {"state": "canceled", "stage": "", "progress": 0})
    if p:
        p.terminate()
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        if (read(d, "status.json") or {}).get("state") != "done":
            write_json(d / "status.json", {"state": "canceled", "stage": "", "progress": 0})

def clean_hits(raw) -> list[dict]:
    if not isinstance(raw, list) or len(raw) > 50000:
        raise ValueError("hits")
    out = []
    for h in raw:
        sec, note, vel = float(h["sec"]), int(h["note"]), int(h["velocity"])
        play = int(h.get("play", vel))  # 演奏するときの強さ（画面で4段階にそろえたもの）
        if not (0 <= sec < 7200 and 0 <= note <= 127 and 1 <= vel <= 127 and 1 <= play <= 127) or h.get("status") not in ("sure", "added", "maybe", "off", "user"):
            raise ValueError("hits")
        out.append({"id": int(h["id"]), "sec": sec, "note": note, "velocity": vel, "play": play, "status": h["status"], "votes": int(h.get("votes", 0)), "rise": float(h.get("rise", 0)), "why": str(h.get("why", ""))[:100]})
    return out

def build(d: Path, body: dict) -> dict:
    """直した打点から MIDI を作る。直した内容は edited.json に残す。"""
    r = read(d, "result.json")
    hits = clean_hits(body["hits"])
    g = body.get("grid") or {}
    grid = {"tempo": {0.5: 0.5, 2: 2}.get(g.get("tempo"), 1), "meter": int(g.get("meter") or r["perBar"]), "shift": int(g.get("shift") or 0)}
    if not 2 <= grid["meter"] <= 12:
        raise ValueError("meter")
    b, per, first = beats.adjust(r["beats"], r["perBar"], r["first"], **grid)
    points, lead = midi.tempo_map(b, per, first)
    use = [(h["sec"], h["note"], h["play"]) for h in hits if h["status"] in ("sure", "added", "user")]
    if not use:
        raise ValueError("使う音がありません")
    midi.write(d / "drums.mid", use, points, per, lead, Path(r["name"]).stem, r["duration"])
    write_json(d / "edited.json", {"hits": hits, "grid": grid, **({"dynamics": body["dynamics"]} if body.get("dynamics") in ("four", "raw") else {})})
    return {"midi": base64.b64encode((d / "drums.mid").read_bytes()).decode(), "bars": beats.bars(b, per, first), "perBar": per}

class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"  # Windows では、使用中の番号も開けてしまい、二重に起動できる

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    unread = 0  # まだ読んでいない本文の大きさ
    def parse_request(self) -> bool:
        ok = super().parse_request()
        n = self.headers.get("Content-Length", "") if ok else ""
        self.unread = int(n) if n.isascii() and n.isdigit() else 0
        return ok
    def log_message(self, *_): pass
    def reply(self, code: int, value=None, kind="application/json", data: bytes | None = None) -> None:
        body = data if data is not None else json.dumps(value, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.cors()
        self.end_headers()
        self.wfile.write(body)
    def fail(self, code: int, text: str) -> None:
        self.close_connection = True  # 読み残した本文を、次の要求と取り違えない
        self.reply(code, {"error": text})
        self.drain()
    def drain(self, seconds: float = 10) -> None:
        """読み残した本文を捨てる。残したまま閉じると、Windows では接続が切られ、断った理由が届かない。"""
        end = time.monotonic() + seconds
        try:
            self.connection.settimeout(2)
            while self.unread > 0 and time.monotonic() < end and (b := self.rfile.read1(min(self.unread, 1 << 20))):
                self.unread -= len(b)
        except OSError:
            pass  # 相手が先に閉じたか、送ってこない
    def from_site(self) -> bool:
        return self.headers.get("Origin") == SITE and bool(HOST.fullmatch(self.headers.get("Host", "")))
    def cors(self) -> None:
        """答えを読んでよいのは公開サイトだけ。合言葉が違うときも、理由は読めるようにする。"""
        self.send_header("Vary", "Origin")
        if self.from_site():
            self.send_header("Access-Control-Allow-Origin", SITE)
    def do_OPTIONS(self) -> None:
        """ブラウザの事前の確認。ここでは何も実行しない（合言葉は本番の要求で確かめる）。"""
        if not self.from_site():
            return self.fail(403, "このページからは使えません")
        self.send_response(204)
        self.cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Max-Age", "600")
        self.end_headers()
    def allowed(self) -> bool:
        """公開サイトと手元の画面のほかから呼ばせない。"""
        o = self.headers.get("Origin")
        return self.from_site() or bool(HOST.fullmatch(self.headers.get("Host", ""))) and (o is None or bool(LOCAL.fullmatch(o))) and self.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none")
    def body(self, limit: int) -> bytes:
        n = int(self.headers.get("Content-Length") or -1)
        if not 0 <= n <= limit:
            raise ValueError("本文の大きさ")
        b = self.rfile.read(n)
        self.unread -= len(b)
        return b
    def route(self) -> None:
        if not self.allowed():
            return self.fail(403, "このページからは使えません")
        if self.from_site() and not hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {CODE}".encode()):
            return self.fail(401, "合言葉が違います")
        u = urlparse(self.path)
        part = [x for x in u.path.split("/") if x]
        m = self.command
        if part == ["health"] and m == "GET":
            return self.reply(200, {"ok": True, "app": "drum-transcriber", "api": API, "ready": fetch.ready()})
        if part == ["jobs"] and m == "GET":
            out = [{"id": d.name, **(read(d, "meta.json") or {}), **(read(d, "status.json") or {}), "edited": (d / "edited.json").exists()} for d in JOBS.iterdir() if ID.fullmatch(d.name)]
            return self.reply(200, sorted(out, key=lambda x: -x.get("at", 0)))
        if part == ["jobs"] and m == "POST":
            return self.upload(unquote(parse_qs(u.query).get("name", ["曲"])[0]))
        if len(part) < 2 or part[0] != "jobs" or not ID.fullmatch(part[1]) or not (JOBS / part[1]).is_dir():
            return self.fail(404, "ありません")
        d, rest = JOBS / part[1], part[2:]
        if not rest and m == "GET":
            return self.reply(200, {"id": d.name, **(read(d, "meta.json") or {}), **(read(d, "status.json") or {})})
        if not rest and m == "DELETE":
            cancel(d)
            shutil.rmtree(d)
            return self.reply(200, {"ok": True})
        if rest == ["cancel"] and m == "POST":
            cancel(d)
            return self.reply(200, {"ok": True})
        if rest == ["result"] and m == "GET" and (d / "result.json").exists():
            return self.reply(200, {**read(d, "result.json"), "edited": read(d, "edited.json")})
        if rest == ["midi"] and m == "POST" and (d / "result.json").exists():
            return self.reply(200, build(d, json.loads(self.body(20 * 1024 * 1024))))
        if len(rest) == 2 and rest[0] == "audio" and rest[1] in AUDIO and m == "GET" and (d / f"{rest[1]}.flac").exists():
            return self.reply(200, kind="audio/flac", data=(d / f"{rest[1]}.flac").read_bytes())
        self.fail(404, "ありません")
    def upload(self, name: str) -> None:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return self.fail(411, "ファイルが空です")
        if n > MAX_BYTES:
            return self.fail(413, f"ファイルが大きすぎます（{MAX_BYTES // 1024 // 1024}MBまで）")
        h, left = hashlib.sha256(), n
        tmp = JOBS / f"upload-{os.getpid()}-{threading.get_ident()}"
        try:
            with tmp.open("wb") as f:
                while left:
                    b = self.rfile.read(min(left, 1 << 20))
                    if not b:
                        return self.fail(400, "途中で切れました")
                    f.write(b); h.update(b); left -= len(b); self.unread -= len(b)
            d = JOBS / h.hexdigest()[:32]
            with lock:
                state = (read(d, "status.json") or {}).get("state")
                if state not in ("done", "queued", "running"):  # 同じ曲は作り直さない
                    d.mkdir(exist_ok=True)
                    tmp.replace(d / "source")
                    write_json(d / "meta.json", {"name": Path(name).name[:200] or "曲", "bytes": n, "at": time.time()})
                    enqueue(d)
        finally:
            tmp.unlink(missing_ok=True)
        self.reply(200, {"id": d.name})
    def handle_any(self) -> None:
        try:
            self.route()
        except (KeyError, TypeError, ValueError) as e:
            self.fail(400, f"内容が正しくありません：{e}")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
    do_GET = do_POST = do_DELETE = handle_any

def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    # Docker の中だけは外側の受け口（127.0.0.1 に限定して公開する）から届くように 0.0.0.0 で待つ
    try:
        s = Server((os.environ.get("DRUM_BIND", "127.0.0.1"), port), Handler)
    except OSError as e:
        sys.exit(f"{port}番を開けません（{e}）。ツールがすでに動いていないか確かめるか、別の番号を付けて起動してください：uv run --no-dev -m drum_transcriber {port + 1}")
    # 番号を確保してから片付ける（先に行うと、すでに動いているツールの処理を邪魔する）
    JOBS.mkdir(parents=True, exist_ok=True)
    for f in JOBS.glob("upload-*"):
        f.unlink()
    for d in JOBS.iterdir():  # 前回の途中で終わったものは、続きから
        if ID.fullmatch(d.name) and (read(d, "status.json") or {}).get("state") in ("queued", "running"):
            enqueue(d)
    threading.Thread(target=worker, daemon=True).start()
    s.daemon_threads = True
    print(f"採譜サーバー：http://127.0.0.1:{port}\n公開サイトとつなぐリンク（ほかの人に見せないでください。起動のたびに替わります）：\n{SITE}/#transcriber={port}.{CODE}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))  # 止められたら、処理中の計算も止める
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for p in list(running.values()):
            p.terminate()

if __name__ == "__main__":
    main()
