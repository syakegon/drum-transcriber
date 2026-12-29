import os
import torch
def pick() -> torch.device:
    want = os.environ.get("DRUM_DEVICE")
    if want:
        return torch.device(want)
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

def small(dev: torch.device) -> bool:
    """省メモリで動かすか。分離を5.5秒ずつにして、GPU のメモリを 7.6GB から 5.1GB に減らす。
    採譜を含む全体は3割ほど遅くなる。MDB 23曲の F 値は 0.761 → 0.759（eval/README.md）。DRUM_LOW_MEMORY=1 か 0 で選べる。"""
    want = os.environ.get("DRUM_LOW_MEMORY")
    if want in ("0", "1"):
        return want == "1"
    if dev.type == "cuda":
        return torch.cuda.get_device_properties(dev).total_memory < 14e9
    if dev.type == "mps":
        return torch.mps.recommended_max_memory() < 14e9  # メモリ16GBの Mac で約12GB
    return True  # CPU では本体のメモリを使うので、いつも減らす

def limit(gb: float = 10) -> None:
    """Mac の GPU は、空きがあるだけメモリをため込む（4分の曲で約22GB）。要るのは8GBほどなので、上限を決める。
    区切りごとに free で返さないと、この上限では足りなくなる。速さと答えは変わらない。"""
    if torch.backends.mps.is_available() and (most := torch.mps.recommended_max_memory()) > gb * 1e9:
        torch.mps.set_per_process_memory_fraction(gb * 1e9 / most)

def free() -> None:
    """使い終わった GPU のメモリを返す。"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
