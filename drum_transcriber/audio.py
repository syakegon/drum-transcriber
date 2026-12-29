"""音の読み書き。ffmpeg で何でも読み、float32 の配列（チャンネル, サンプル）にする。"""
import json, subprocess
from pathlib import Path
import numpy as np

class AudioError(Exception):
    """利用者に見せてよい、読み込みの失敗。"""

def probe(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type:format=duration", "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
    try:
        d = json.loads(r.stdout or "{}")
        if not d.get("streams"):
            raise AudioError("音が入っていないファイルです")
        return float(d["format"]["duration"])
    except (KeyError, ValueError) as e:
        raise AudioError("音のファイルとして読めません") from e

def decode(path: Path, rate: int = 44100, channels: int = 2) -> np.ndarray:
    # -protocol_whitelist file：細工したファイルから、ほかの場所を読みに行かせない
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe", "-i", str(path), "-map", "0:a:0", "-ac", str(channels), "-ar", str(rate), "-f", "f32le", "-"], capture_output=True, timeout=600)
    if r.returncode or not r.stdout:
        raise AudioError("音を読み込めません：" + r.stderr.decode("utf8", "replace")[-200:])
    return np.frombuffer(r.stdout, np.float32).reshape(-1, channels).T.copy()

def encode(audio: np.ndarray, path: Path, rate: int = 44100) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "f32le", "-ar", str(rate), "-ac", str(audio.shape[0]), "-i", "-", str(path)], input=audio.T.astype("<f4").tobytes(), check=True)
