import os
import torch
def pick() -> torch.device:
    want = os.environ.get("DRUM_DEVICE")
    if want:
        return torch.device(want)
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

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
