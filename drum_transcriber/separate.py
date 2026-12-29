"""曲から、ドラムの音だけを取り出す（SCNet XL IHF）。"""
import sys
from pathlib import Path
import numpy as np
import torch
from .device import free

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor"))
RATE = 44100
CHUNK = 485100  # 11秒（配布元の設定）
# 配布元の設定ファイル（config_musdb18_scnet_xl_more_wide_v5.yaml）の model の値
CONFIG = dict(sources=["drums", "bass", "other", "vocals"], audio_channels=2, dims=[4, 64, 128, 256], nfft=4096, hop_size=1024, win_size=4096, normalized=True,
              band_SR=[0.230, 0.370, 0.400], band_stride=[1, 4, 4], band_kernel=[3, 4, 4], conv_depths=[3, 3, 3], compress=4, conv_kernel=3, num_dplayer=8, expand=1)

def split_batches(model, lstm: int = 32, conv: int = 64) -> None:
    """大きな束を小分けにして計算し、メモリを減らす。束の中の1本ずつは独立なので、答えは変わらない。
    M5 Pro の GPU で 1区切り 19.7GB → 7.6GB、時間は約2割増し（2026-12-29）。"""
    for m in model.modules():
        if isinstance(m, torch.nn.LSTM):
            m.forward = lambda x, run=m.forward: (torch.cat([run(p)[0] for p in x.split(lstm)]), None)
        elif type(m).__name__ == "ConvolutionModule":
            m.forward = lambda x, run=m.forward: torch.cat([run(p) for p in x.split(conv)])

def load(device: torch.device):
    from scnet import SCNet
    m = SCNet(**CONFIG)
    m.load_state_dict(torch.load(ROOT / "models" / "scnet_xl_ihf.ckpt", map_location="cpu", weights_only=True))
    if device.type != "cpu":  # CPU では1GBしか減らず、3割遅くなる
        split_batches(m)
    return m.eval().to(device)

@torch.inference_mode()
def drums(model, mix: np.ndarray, device: torch.device, overlap: int = 2, chunk: int = CHUNK, progress=lambda _: None) -> np.ndarray:
    """(2, n) の曲から (2, n) のドラムの音。伴奏は 曲 − ドラム で作れる。"""
    n = mix.shape[1]
    step = chunk // overlap
    edge = chunk - step
    x = torch.from_numpy(np.pad(mix, ((0, 0), (edge, edge + chunk))))
    ramp = chunk // 10
    win = torch.ones(chunk)
    win[:ramp] = torch.linspace(0, 1, ramp + 1)[1:]
    win[-ramp:] = torch.linspace(1, 0, ramp + 1)[:-1]
    out = torch.zeros(2, x.shape[1])
    weight = torch.zeros(x.shape[1])
    starts = list(range(0, n + edge, step))
    for i, s in enumerate(starts):
        y = model(x[None, :, s : s + chunk].to(device))[0, 0].float().cpu()
        out[:, s : s + chunk] += y * win
        weight[s : s + chunk] += win
        free()
        progress((i + 1) / len(starts))
    return (out / weight.clamp(min=1e-6))[:, edge : edge + n].numpy()
