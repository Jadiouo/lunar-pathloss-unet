"""S20 遠環第三環（feature ``covis_far3``）：在 ``covis_far``（48–96、96–192 px）外再加 192–384 px 一環，共 3 個通道。

演算法和 ``covis.covis_reach`` 完全相同（同一個 ``covis._scan`` 核心、同樣的目標點定義與容差）：每個接收像素周圍「被發射器照到（features.los）、
而且從接收點看得到」的地表比例，0/1 共同可見度，各環在自己的環內正規化。不加權重、距離衰減、入射角或反射係數；只讀高度圖與發射器位置（經 los）。
只有取樣排程多了一段：d = 208..384 步長 16（面積權重 d·Δd 的規則不變）。環邊界 [48, 96)、[96, 192)、[192, 384)；d = 192 在新一環（步長沿用上一段的 8，
和 d = 96、d = 48 屬於新一環的慣例相同），d = 384 只當擋板。前 48 個取樣點與 ``covis_far`` 完全一樣，所以前兩個通道應與 ``covis_far`` 一致
（測試 tests/test_covis_far3.py 檢查）。

不改 covis.py：``covis_far`` 的特徵簽章是 covis.py 的內容雜湊，這個檔是新增的，既有特徵的快取鍵不受影響（featcache.feature_code_sig 對 covis_far3 另算）。

地圖外：第三環只有離地圖中心較遠的像素（到最遠角落 ≥ 192 px）才有圖內取樣點；沒有圖內取樣點的像素值 = 0（和既有環同一個規則，無法和「全暗」區分）。
256×256 的圖上這個範圍約占一半像素，見 開發筆記（未公開）。
"""
from __future__ import annotations

import torch

from .covis import COVIS_REACH_EDGES, COVIS_REACH_SCHEDULE, COVIS_REACH_TGT_H, COVIS_REACH_TOL, COVIS_N_DIR, _scan, covis_reach_distances

COVIS3_EDGES = COVIS_REACH_EDGES + (384.0,)                     # (48, 96, 192, 384)
COVIS3_SCHEDULE = COVIS_REACH_SCHEDULE + ((384.0, 16.0),)       # 多一段：d = 208..384 步長 16


@torch.no_grad()
def covis_reach3(hm: torch.Tensor, los: torch.Tensor, rx_h: float, px: float, n_dir: int = COVIS_N_DIR,
                 chunk: int = 1024) -> torch.Tensor:
    """hm (B,H,W) 公尺；los (B,H,W) 0/1。回傳 float32 (B,3,H,W)：[48–96, 96–192, 192–384 px] 三環的比例，0–1。"""
    d, step, groups = covis_reach_distances(COVIS3_EDGES, COVIS3_SCHEDULE)
    return _scan(hm, los, rx_h, px, n_dir, d, step, groups, chunk, tgt_h=COVIS_REACH_TGT_H, tol=COVIS_REACH_TOL)
