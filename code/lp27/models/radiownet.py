"""包裝官方 RadioWNet（third_party/official_baseline），不重寫模型。

- 官方程式位置：``<third_party>/official_baseline/``；``<third_party>`` 預設為專案根目錄下的
  ``third_party/``，可用環境變數 ``LP27_THIRD_PARTY`` 覆寫（打包到 Kaggle 時用）。
- 初始化：官方 ``train.py`` 沒有任何自訂初始化，直接用 PyTorch 預設，所以這裡也不做任何初始化。
- 兩階段：``phase="firstU"`` 訓練第一個 U-Net、輸出取 ``out[0]``；``phase="secondU"`` 凍結第一個、
  訓練 W 開頭的 refinement，輸出取 ``out[1]``。凍結方式與官方相同：``requires_grad`` 照
  官方的 ``trains_in_phase`` 設定（官方的 forward 本來就會對另一半 ``.detach()``）。
- 官方模型的 ``inputs`` 參數就是輸入通道數（任意值皆可，``inputs > 3`` 時第一層用 10 個隱藏
  通道、``<= 3`` 時用 6 個），所以不需要在包裝層另外處理第一層。
- 官方 ``RadioUNet/modules.py`` 有 ``from torchvision import models``（沒有用到）。本機環境沒有
  torchvision 時，只在載入官方檔案的那一刻放一個空的替身模組，載入完立刻移除。
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

THIRD_PARTY_ENV = "LP27_THIRD_PARTY"
_OFFICIAL_MODULE = None


def third_party_dir() -> Path:
    env = os.environ.get(THIRD_PARTY_ENV)
    if env:
        return Path(env)
    # src/lp27/models/radiownet.py -> 專案根目錄（打包後 src/ 與 third_party/ 保持同一層）
    return Path(__file__).resolve().parents[3] / "third_party"


def official_dir() -> Path:
    return third_party_dir() / "official_baseline"


@contextlib.contextmanager
def _torchvision_stub():
    """若沒有 torchvision，載入官方檔案期間暫時放一個空替身，離開後移除。"""
    try:
        import torchvision  # noqa: F401
        yield
        return
    except ImportError:
        pass
    added = []
    for name in ("torchvision", "torchvision.models"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            added.append(name)
    sys.modules["torchvision"].models = sys.modules["torchvision.models"]  # type: ignore[attr-defined]
    try:
        yield
    finally:
        for name in added:
            sys.modules.pop(name, None)


def load_official():
    """載入並快取官方的 ``radiounet.py``（內含 RadioWNet 與 trains_in_phase）。"""
    global _OFFICIAL_MODULE
    if _OFFICIAL_MODULE is not None:
        return _OFFICIAL_MODULE
    path = official_dir() / "radiounet.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到官方 baseline：{path}。請確認 third_party/official_baseline/ 存在，"
            f"或用環境變數 {THIRD_PARTY_ENV} 指到含 official_baseline/ 的資料夾。")
    spec = importlib.util.spec_from_file_location("lp27_official_radiounet", path)
    module = importlib.util.module_from_spec(spec)
    with _torchvision_stub():
        spec.loader.exec_module(module)
        module.load_module()          # 官方是惰性載入 RadioUNet/modules.py，這裡一併在替身存在時載入
    _OFFICIAL_MODULE = module
    return module


class RadioWNetModel(nn.Module):
    """官方 RadioWNet 的包裝：forward 只回傳該 phase 要訓練的那個輸出（B,1,H,W）。"""

    def __init__(self, in_channels: int = 2, phase: str = "firstU"):
        super().__init__()
        if phase not in ("firstU", "secondU"):
            raise ValueError(f"phase 只能是 firstU/secondU：{phase!r}")
        off = load_official()
        self.in_channels = int(in_channels)
        self.phase = phase
        self.out_idx = 0 if phase == "firstU" else 1
        self.net = off.RadioWNet(inputs=self.in_channels, phase=phase)   # 預設初始化，與官方相同
        for name, p in self.net.named_parameters():
            p.requires_grad_(off.trains_in_phase(name, phase))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x)[self.out_idx]

    def forward_all(self, x: torch.Tensor):
        """回傳官方的 ``[out1, out2]``（secondU 時 out1 是凍結的第一個 U-Net 輸出，可當 base）。"""
        if x.shape[1] != self.in_channels:
            raise ValueError(f"RadioWNet 需要 {self.in_channels} 個輸入通道，拿到 {x.shape[1]}")
        return self.net(x)
