import json, sys, threading, http.client
from pathlib import Path
import mido, numpy as np, pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from drum_transcriber import beats, combine, drums, midi, score, server

def test_token_decoding_maps_custom_classes_to_gm():
    # 時刻0.10秒・独自番号44（オープンハット）・強さ90、崩れた並び、時刻0.50秒・46（クラッシュ）・強さ127
    t = [4 + 10, 300 + 44, 400 + 90, 300 + 38, 4 + 50, 300 + 46, 400 + 127]
    assert drums.parse(t) == [(0.10, 46, 90), (0.50, 49, 127)]

def test_grid_repairs_double_counted_beats():
    b = [i * 0.5 for i in range(40)] + [20 + i * 0.25 for i in range(8)] + [22 + i * 0.5 for i in range(40)]
    g, per, first, agree = beats.grid(b, [i * 2.0 for i in range(20)])
    assert per == 4 and first == 0 and agree == 1
    assert np.allclose(np.diff(g), 0.5, atol=0.01)

@pytest.mark.parametrize("lead", [0.0, 0.54, 1.9, 7.3])
def test_midi_keeps_seconds(tmp_path, lead):
    """テンポが揺れる曲でも、音の時刻が 1ms 以上動かない。"""
    rng = np.random.default_rng(1)
    b = [lead]
    for _ in range(400): b.append(b[-1] + 0.44 + rng.uniform(-0.02, 0.02))
    points, lb = midi.tempo_map(b, 4, 0)
    hits = [(float(t), 38, 100) for t in np.sort(rng.uniform(0, b[-1], 800))]
    midi.write(tmp_path / "a.mid", hits, points, 4, lb, "曲", b[-1] + 3)
    t, got = 0.0, []
    m = mido.MidiFile(tmp_path / "a.mid")
    for x in m:
        t += x.time
        if x.type == "note_on": got.append(t)
    assert np.abs(np.array(got) - [h[0] for h in hits]).max() < 0.001
    assert abs(t - (b[-1] + 3)) < 0.01
    if lead > 0.1:  # 出だしのテンポも、曲のテンポ（約136）に近い
        assert abs(60e6 / next(x.tempo for x in m if x.type == "set_tempo") / 136.4 - 1) < 0.15

def test_grid_adjust():
    g = [i * 0.5 for i in range(16)]
    assert beats.adjust(g, 4, 2, tempo=2)[0][:3] == [0, 0.25, 0.5]
    h, n, f = beats.adjust(g, 4, 2, tempo=0.5)
    assert h[f] == 1.0 and h[1] - h[0] == 1.0
    assert beats.adjust(g, 4, 3, shift=1)[2] == 0

def test_bright_pass_only_adds_hats():
    r = {f"tau-0.8+{s}": [] for s in (0, 1)} | {"bright+0": [(1.0, 42, 80), (2.0, 38, 80)], "bright+1": [(1.0, 42, 90), (2.0, 38, 80)]}
    assert [(h["note"], h["use"]) for h in combine.combine(r)] == [(42, True)]

def test_cymbals_need_three_of_six():
    six = [f"{v}+{s}" for v in ("tau-0.8", "b", "c") for s in (0, 1)]
    def used(note, names): return combine.combine({k: [(1.0, note, 80)] if k in names else [] for k in six})[0]["use"]
    assert not used(49, six[:2]) and used(49, six[:3]) and used(49, six[3:])  # tau-0.8 だけでは使わず、なくても3回で使う
    assert used(42, six[:1]) and not used(42, six[2:])  # ハットは今までどおり

def test_small_machines_save_memory(monkeypatch):
    import torch
    from types import SimpleNamespace
    from drum_transcriber import device
    monkeypatch.delenv("DRUM_LOW_MEMORY", raising=False)
    gb = [8]
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=gb[0] * 1e9))
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: gb[0] * 1e9)
    for kind in ("cuda", "mps"):
        for gb[0], low in ((8, True), (12, True), (16, False)):
            assert device.small(torch.device(kind)) is low
    assert device.small(torch.device("cpu"))
    monkeypatch.setenv("DRUM_LOW_MEMORY", "1"); assert device.small(torch.device("cuda"))
    monkeypatch.setenv("DRUM_LOW_MEMORY", "0"); assert not device.small(torch.device("cpu"))

def test_split_batches_keep_the_answer():
    import torch
    from drum_transcriber import separate
    sys.path.insert(0, str(separate.ROOT / "vendor"))
    from scnet import SCNet
    torch.manual_seed(0)
    m = SCNet(**{**separate.CONFIG, "dims": [4, 8, 8, 16], "num_dplayer": 2}).eval()
    x = torch.randn(1, 2, 44100)
    with torch.inference_mode():
        a = m(x)
        separate.split_batches(m, 7, 5)
        assert torch.allclose(a, m(x), atol=1e-5) and float(a.abs().max()) > 1e-3

def test_score_counts():
    r = score.report([(0, 36), (1, 38)], [(0.01, 36), (3, 38)])
    assert r["キック"]["F"] == 1 and r["スネア"]["抜け"] == 1 and r["スネア"]["余計"] == 1

@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "JOBS", tmp_path)
    s = server.Server(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    def call(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", s.server_port, timeout=10)
        c.request(method, path, body, headers)
        r = c.getresponse()
        return r.status, r.read()
    yield call, tmp_path
    s.shutdown()

def test_server_refuses_other_sites(api):
    call, _ = api
    assert call("GET", "/health")[0] == 200
    assert call("GET", "/health", Origin="http://localhost:5174")[0] == 200
    assert call("GET", "/health", Origin="https://example.com")[0] == 403
    assert call("GET", "/health", Origin="http://localhost.example.com")[0] == 403
    assert call("GET", "/health", Host="evil.example:8765")[0] == 403
    assert call("GET", "/jobs", **{"Sec-Fetch-Site": "cross-site"})[0] == 403
    assert call("GET", "/jobs", **{"Sec-Fetch-Site": "same-site"})[0] == 403

def test_public_site_needs_the_code(api):
    call, root = api
    site = {"Origin": server.SITE, "Sec-Fetch-Site": "cross-site"}; code = {"Authorization": "Bearer " + server.CODE}
    assert len(server.CODE) == 43  # 画面側（src/core/pair.ts）が受け取る形
    assert call("GET", "/health", **site, **code)[0] == 200
    d = root / ("c" * 32); d.mkdir()
    for bad in ({}, {"Authorization": "Bearer "}, {"Authorization": "Bearer " + server.CODE[:-1]}, {"Authorization": server.CODE}, {"Authorization": "Bearer あ".encode()}):
        assert call("GET", "/jobs", **site, **bad)[0] == 401
        assert call("POST", "/jobs?name=a", b"x", **site, **bad)[0] == 401
        assert call("DELETE", "/jobs/" + d.name, **site, **bad)[0] == 401
    assert d.exists() and [p.name for p in root.iterdir()] == [d.name]
    # 合言葉を持っていても、ほかのサイト・似た名前・別のホスト名では使えない
    for o in ("https://example.com", "http://drum.musicubicle.com", "https://drum.musicubicle.com.example.com", "https://musicubicle.com", "null"):
        assert call("GET", "/jobs", Origin=o, **{"Sec-Fetch-Site": "cross-site"}, **code)[0] == 403
        assert call("OPTIONS", "/jobs", Origin=o)[0] == 403
    assert call("GET", "/jobs", Host="evil.example:8765", **site, **code)[0] == 403
    assert call("GET", "/jobs", **{"Sec-Fetch-Site": "cross-site"}, **code)[0] == 403  # Origin の無い、ほかのサイトからの要求

def test_refusal_reaches_the_sender(api):
    """本文を読まずに断っても、理由が届く（Windows では接続が切れていた）。"""
    call, root = api
    for size in (1, 5_000_000):
        for _ in range(10):
            code, body = call("POST", "/jobs?name=a", b"x" * size, Origin=server.SITE)
            assert code == 401 and json.loads(body)["error"] == "合言葉が違います"
    assert not list(root.iterdir())

def test_only_public_site_can_read_answers(api):
    _, root = api
    s = server.Server(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    def heads(method, path, **headers):
        c = http.client.HTTPConnection("127.0.0.1", s.server_port, timeout=10); c.request(method, path, None, headers); r = c.getresponse(); r.read()
        return r.status, r.headers
    code, h = heads("OPTIONS", "/jobs", Origin=server.SITE)
    assert code == 204 and h["Access-Control-Allow-Origin"] == server.SITE and "Authorization" in h["Access-Control-Allow-Headers"]
    code, h = heads("GET", "/jobs", Origin=server.SITE)
    assert code == 401 and h["Access-Control-Allow-Origin"] == server.SITE  # 理由を画面に出せる
    for o in ("https://example.com", "http://localhost:5174"):
        assert heads("GET", "/health", Origin=o)[1]["Access-Control-Allow-Origin"] is None
    s.shutdown()

def test_second_server_leaves_running_jobs_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "JOBS", tmp_path)
    d = tmp_path / ("e" * 32); d.mkdir()
    (d / "status.json").write_text('{"state": "running"}'); (tmp_path / "upload-1").write_text("x")
    s = server.Server(("127.0.0.1", 0), server.Handler)
    monkeypatch.setattr(sys, "argv", ["server", str(s.server_port)])
    with pytest.raises(SystemExit, match="開けません"):
        server.main()
    s.server_close()
    assert json.loads((d / "status.json").read_text())["state"] == "running" and (tmp_path / "upload-1").exists()

def test_server_paths_and_sizes(api):
    call, root = api
    (root.parent / "secret.json").write_text("{}")
    for p in ("/jobs/../secret.json", "/jobs/%2e%2e", "/jobs/" + "a" * 32, "/jobs/" + "a" * 32 + "/audio/../../x"):
        assert call("GET", p)[0] == 404
    assert call("POST", "/jobs?name=a", b"")[0] == 411
    c = {"Content-Length": str(server.MAX_BYTES + 1)}
    assert call("POST", "/jobs?name=a", None, **c)[0] == 413

def test_server_builds_midi_and_remembers_edits(api):
    call, root = api
    d = root / ("b" * 32)
    d.mkdir()
    (d / "result.json").write_text(json.dumps({"name": "../曲.mp3", "duration": 20, "beats": [i * 0.5 for i in range(40)], "perBar": 4, "first": 0, "hits": []}))
    hit = {"id": 0, "sec": 1.0, "note": 38, "velocity": 90, "status": "sure"}
    code, body = call("POST", f"/jobs/{d.name}/midi", json.dumps({"hits": [hit, {**hit, "id": 1, "sec": 2, "status": "off"}]}))
    assert code == 200 and json.loads(body)["bars"][:2] == [0, 2.0]
    assert len(json.loads((d / "edited.json").read_text())["hits"]) == 2
    assert sum(m.type == "note_on" for m in mido.MidiFile(d / "drums.mid")) == 1
    assert call("POST", f"/jobs/{d.name}/midi", json.dumps({"hits": [{**hit, "velocity": 3, "play": 65}], "dynamics": "four"}))[0] == 200
    assert [m.velocity for m in mido.MidiFile(d / "drums.mid") if m.type == "note_on"] == [65]
    e = json.loads((d / "edited.json").read_text())
    assert e["hits"][0]["velocity"] == 3 and e["dynamics"] == "four"  # 聴き取った強さは残す
    for bad in ({"hits": [{**hit, "note": 200}]}, {"hits": [{**hit, "sec": "nan"}]}, {"hits": []}, {}, {"hits": [hit], "grid": {"meter": 99}}):
        assert call("POST", f"/jobs/{d.name}/midi", json.dumps(bad))[0] == 400

def test_windows_files_keep_their_form():
    """PowerShell 5.1 は BOM が無いと日本語を読み違え、cmd は CRLF でないと正しく動かないことがある。"""
    root = Path(__file__).resolve().parent.parent
    files = [*root.glob("windows-*.cmd"), *root.glob("windows-*.ps1")]
    assert len(files) == 4
    for f in files:
        b = f.read_bytes()
        assert b.count(b"\n") == b.count(b"\r\n") > 0, f.name
        assert b.startswith(b"\xef\xbb\xbf") if f.suffix == ".ps1" else b.isascii(), f.name
