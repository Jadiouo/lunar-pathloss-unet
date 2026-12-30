"""需要沿「發射器到像素」線段積分的 head（放在獨立檔案，套件匯入時註冊；不改 ``heads.py``）。

``transmittance``（backlog 072）：可學的衰減場加射線積分。
    骨幹多輸出 n_att 個通道當成「衰減密度圖」σ ≥ 0（softplus）。對每個像素，沿發射器到它的線段取 K 個點，
    把 σ 用雙線性內插取樣後做梯形積分（Σ w_k σ_k Δs，Δs = 水平距離 / (K-1)），除以固定尺度 ``len_scale``（公尺），
    得到「累積穿透損耗」L（dB，≥ 0）。最終預測（dB）= 骨幹的一般輸出（照 plain 還原成 dB）+ L。
    - ``mode: below``（預設）：只積分直線位於地形之下的取樣點（高度圖判斷；直線高度 < 地形高度，和 ``los`` 同一個判定）；
      ``mode: all``：整條線都積。
    - ``saturate: true``：L 再經過 a·(1 − exp(−L/a))，a 是每個頻段一個可學的正數（exp(log_a)，初始 ``sat_init_db`` = 30 dB）。
    - 初始化：σ = softplus(raw + shift)，shift 預設 −5（骨幹輸出層初始接近 0 → σ ≈ 0.0067，一條 100 公尺的陰影路徑
      只累積約 0.17 dB），所以訓練初期 L ≈ 0，行為接近一般的 plain head。
    - 記憶體：對目標點分塊、訓練時每塊做梯度檢查點（``rays.run_chunked``）；``stride`` 先在較粗的格點上積分再雙線性放大。
    這是學出來的模型（σ 由骨幹輸出），不含任何材料參數或傳播公式。提交的模型沒有用到這個輸出頭。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import features as _bf
from .heads import Head, register_head
from .rays import coarse_points, run_chunked, upsample_to


@register_head("transmittance")
class TransmittanceHead(Head):
    """backlog 072：骨幹多輸出衰減密度 σ，沿發射器到像素的線段積分得穿透損耗 L（dB），預測 = 一般輸出 + L。"""

    defaults = {"mode": "below", "saturate": False, "n_att": 0, "n_samples": 128, "stride": 2,
                "shift": -5.0, "len_scale": 4.0, "sat_init_db": 30.0, "max_elems": 4194304, "checkpoint": True}
    needs_geo = True            # 引擎會在 aux 放 "hm"（(B,1,H,W) 公尺）、"tx_rc"（(B,2)）與 "pixel_size"（公尺／像素）

    def __init__(self, bands, **params):
        super().__init__(bands, **params)
        p = self.params
        if p["mode"] not in ("below", "all"):
            raise ValueError(f"transmittance: mode 只能是 below/all：{p['mode']!r}")
        nb = len(self.bands)
        n_att = int(p["n_att"]) or nb
        if n_att not in (1, nb):
            raise ValueError(f"transmittance: n_att 只能是 1（所有頻段共用）或頻段數 {nb}（0 = 頻段數）：{p['n_att']}")
        if int(p["n_samples"]) < 2 or int(p["stride"]) < 1:
            raise ValueError("transmittance: n_samples >= 2、stride >= 1")
        if float(p["len_scale"]) <= 0 or float(p["sat_init_db"]) <= 0:
            raise ValueError("transmittance: len_scale、sat_init_db 要 > 0")
        self.n_att = n_att
        self.px = float(_bf.PIXEL_SIZE)
        self.tx_height, self.rx_height = float(_bf.TX_HEIGHT), float(_bf.RX_HEIGHT)
        if bool(p["saturate"]):
            self.log_a = nn.Parameter(torch.full((1, nb, 1, 1), math.log(float(p["sat_init_db"]))))
        else:
            self.log_a = None
        K = int(p["n_samples"])
        w = torch.ones(K)
        w[0] = w[-1] = 0.5
        self.register_buffer("t", torch.linspace(0.0, 1.0, K), persistent=False)
        self.register_buffer("w_trap", w, persistent=False)

    def n_raw(self, n_bands: int) -> int:
        return n_bands + self.n_att

    # ---- 沿線積分：sigma (B,A,H,W) >= 0 -> L (B,A,H,W)，dB，未飽和
    def integrate(self, sigma: torch.Tensor, hm: torch.Tensor, tx_rc: torch.Tensor,
                  pixel_size: float | None = None, tx_height: float | None = None,
                  rx_height: float | None = None) -> torch.Tensor:
        p = self.params
        px = self.px if pixel_size is None else float(pixel_size)
        tx_h = self.tx_height if tx_height is None else float(tx_height)   # 設定檔 feature_params.tx_height 覆寫
        rx_h = self.rx_height if rx_height is None else float(rx_height)
        B, A, H, W = sigma.shape
        K = int(p["n_samples"])
        hm4 = hm.float().reshape(B, 1, H, W)
        tx = tx_rc.to(sigma.device).long().reshape(B, 2)
        r0f, c0f = tx[:, 0].float(), tx[:, 1].float()
        z_tx = hm4[torch.arange(B, device=sigma.device), 0, tx[:, 0], tx[:, 1]] + tx_h
        below = p["mode"] == "below"
        inv_len = 1.0 / float(p["len_scale"])
        t, w_trap = self.t, self.w_trap
        sigma = sigma.float()

        def fn(pr, pc):
            _dr, _dc, D, grid = _bf.ray_grid(r0f, c0f, pr, pc, t, H, W)             # D: (B,n) 像素
            s = F.grid_sample(sigma, grid, mode="bilinear", padding_mode="border", align_corners=True)  # (B,A,n,K)
            wk = w_trap.expand(D.shape[0], D.shape[1], K)                           # (B,n,K)
            if below:
                with torch.no_grad():
                    ht = F.grid_sample(hm4, grid, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]
                    zr = ht[..., -1] + rx_h
                    zt = z_tx[:, None]
                    line = zt[..., None] + t * (zr - zt)[..., None]
                    wk = wk * (line < ht).float()
            return (s * wk[:, None]).sum(-1) / (K - 1)                               # (B,A,n) 線上 σ 的（梯形）平均

        # 在粗網格上算的是「線上平均的 σ」（平滑、有界），放大回原解析度後再乘上各像素精確的水平距離：
        # 這樣 stride > 1 時，常數 σ 的結果仍與距離精確成正比，發射器所在像素的 L 精確為 0（直接內插 L 本身
        # 會把距離這個圓錐面的尖端抹平）。stride = 1 時與直接積分相同。
        pr, pc, (Hc, Wc) = coarse_points(H, W, int(p["stride"]), sigma.device)
        chunk = max(64, int(p["max_elems"]) // max(B * K, 1))
        use_ckpt = bool(p["checkpoint"]) and sigma.requires_grad
        mean_sig = upsample_to(run_chunked(fn, pr, pc, chunk, use_ckpt).reshape(B, A, Hc, Wc), H, W)
        rr = torch.arange(H, device=sigma.device, dtype=torch.float32)[None, :, None]
        cc = torch.arange(W, device=sigma.device, dtype=torch.float32)[None, None, :]
        dist = torch.sqrt((rr - r0f[:, None, None]) ** 2 + (cc - c0f[:, None, None]) ** 2) * px      # (B,H,W) 公尺
        return mean_sig * (dist * inv_len)[:, None]

    def forward(self, raw, aux, tn):
        nb = len(self.bands)
        p = self.params
        sigma = F.softplus(raw[:, nb:nb + self.n_att] + float(p["shift"]))           # (B,n_att,H,W) >= 0
        L = self.integrate(sigma, aux["hm"], aux["tx_rc"], aux.get("pixel_size"),
                           aux.get("tx_height"), aux.get("rx_height"))                      # (B,n_att,H,W) dB >= 0
        if self.n_att == 1 and nb > 1:
            L = L.expand(-1, nb, -1, -1)
        if self.log_a is not None:
            a = self.log_a.exp()
            L = a * (1.0 - torch.exp(-L / a))
        return raw[:, :nb] + L / tn.scale_db                                         # 一般輸出（正規化空間）+ L（dB 換算過去）
