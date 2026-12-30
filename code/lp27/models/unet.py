"""可設定的 U-Net（不依賴外部套件）。

結構：L = len(widths) - 1 次下採樣。每個編碼層是 ``blocks[i]`` 個 Conv3x3-Norm-Act，之後 MaxPool2d(2)；
最底層（bottleneck）每個 ``bottleneck_dilations`` 的值對應一個 dilated Conv3x3 block；
解碼層先上採樣（bilinear 雙線性＋1x1 conv，或 transposed conv）、與 skip 串接、再接 ``blocks[i]`` 個 block；
輸出層是 1x1 conv，權重用小的 std、bias 用 ``out_bias_init`` 初始化，讓初始輸出接近該 bias（預設 0）。

輸入的高、寬必須能被 ``2**L`` 整除（預設 widths 5 層 → 16，256／128／64 都可以；widths 6 層 → 32，
256 降到 8x8，輸入要能被 32 整除）。

選項（預設值都等於沒有這個選項，且不建立任何多餘的模組）：
- ``bottleneck_attn = N``：在最底層（空間最小那層）的 bottleneck 卷積之後加 N 個 ``AttnBlock``
  （pre-norm 的多頭自注意力＋MLP，殘差）。位置編碼是可學的二維位置編碼（基準 ``attn_pos_size``² 格，
  token 格數不同時雙線性內插），所以 256 與 128 的輸入都能用。
- ``out_act``：最後輸出的激活 none | relu | sigmoid（``head_act`` 是舊名，只認 none | sigmoid）。
- ``deep_sup``：052 多尺度監督。解碼器除了最細的一層以外，每個尺度多一個 1x1 輸出層（``side_heads``，由粗到細）；
  ``forward`` 照舊只回傳最細的輸出（評估與推論用），``forward_with_aux`` 另回傳各尺度的低解析度輸出（訓練時算 loss 用）。
- ``dual_head``：雙分支輸出頭（5.8 GHz 陰影邊界實驗）。最細的特徵圖接三個 1x1 頭：``head``（原本的輸出層，當作
  y_los）、``dual.shadow``（y_shadow）、``dual.logit``（混合權重的 logit），輸出 = g·y_los + (1−g)·y_shadow，
  g = sigmoid(logit)；有 ``dual_los_channel`` 時 logit 另加可學的 los 先驗 a·(2·los−1)（每個輸出通道一個 a，初值 ``dual_a_init``）。
  輸出仍是 ``out_channels`` 個通道，其後的 head（plain／pixel_prior）完全不用改。預設不建立任何模組。
- ``circ_w``：031 極座標骨幹用。所有 3x3 卷積在寬度（角度）方向做循環填補、高度（半徑）方向補 0。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_OUT_ACTS = {"none": nn.Identity, "relu": nn.ReLU, "sigmoid": nn.Sigmoid}

_ACTS = {
    "relu": lambda: nn.ReLU(inplace=True),
    "gelu": lambda: nn.GELU(),
    "silu": lambda: nn.SiLU(inplace=True),
    "leaky_relu": lambda: nn.LeakyReLU(0.1, inplace=True),
}


def _make_norm(kind: str, ch: int, groups: int) -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm2d(ch)
    if kind == "group":
        g = max(d for d in range(1, min(groups, ch) + 1) if ch % d == 0)
        return nn.GroupNorm(g, ch)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"未知的 norm：{kind!r}")


class CircWConv2d(nn.Conv2d):
    """3x3 卷積：寬度方向（極座標的角度）循環填補，高度方向（半徑）補 0。參數與 ``nn.Conv2d`` 完全相同（state_dict 的鍵一樣）。"""

    def __init__(self, cin: int, cout: int, dilation: int = 1, bias: bool = True):
        super().__init__(cin, cout, 3, padding=0, dilation=dilation, bias=bias)
        self._pad = int(dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self._pad
        x = F.pad(x, (p, p, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, p, p))
        return super().forward(x)


class ConvBlock(nn.Sequential):
    def __init__(self, cin: int, cout: int, norm: str, groups: int, act: str, dilation: int = 1,
                 circ_w: bool = False):
        conv = (CircWConv2d(cin, cout, dilation, bias=(norm == "none")) if circ_w else
                nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=(norm == "none")))
        super().__init__(conv, _make_norm(norm, cout, groups), _ACTS[act]())


def _stage(cin: int, cout: int, n: int, norm: str, groups: int, act: str, circ_w: bool = False) -> nn.Sequential:
    return nn.Sequential(*[ConvBlock(cin if i == 0 else cout, cout, norm, groups, act, circ_w=circ_w)
                           for i in range(n)])


class AttnBlock(nn.Module):
    """pre-norm 的 Transformer block，作用在 (B, C, h, w) 的特徵圖上（展平成 h*w 個 token）。

    ``x = x + 位置編碼`` 只在 block 的輸入加一次（可學、``pos_size``² 的基準格，大小不同時雙線性內插），
    然後 ``x = x + MHA(LN(x))``、``x = x + MLP(LN(x))``。"""

    def __init__(self, dim: int, heads: int = 4, mlp_ratio: float = 2.0, pos_size: int = 16):
        super().__init__()
        if dim % heads:
            raise ValueError(f"attn_heads={heads} 要能整除寬度 {dim}")
        self.pos = nn.Parameter(torch.zeros(1, dim, pos_size, pos_size))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hid = max(1, int(round(dim * mlp_ratio)))
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, h, w = x.shape
        pos = self.pos if self.pos.shape[-2:] == (h, w) else F.interpolate(
            self.pos, size=(h, w), mode="bilinear", align_corners=False)
        t = (x + pos).flatten(2).transpose(1, 2)                      # (B, h*w, C)
        q = self.norm1(t)
        t = t + self.attn(q, q, q, need_weights=False)[0]
        t = t + self.mlp(self.norm2(t))
        return t.transpose(1, 2).reshape(B, C, h, w)


class DualOutput(nn.Module):
    """雙分支輸出頭（``UNet(dual_head=True)`` 用）：y_los 由 UNet 原本的 ``head`` 提供，這裡只有 y_shadow 與 g 兩個 1x1 頭。

    ``forward(feat, y_los, los) -> (y, g)``：``y = g·y_los + (1−g)·y_shadow``，``g = sigmoid(logit(feat) + a·(2·los−1))``。
    los 為 None（輸入沒有 los 通道）時沒有先驗項，也不建立 ``a``。全部逐像素運算（1x1 卷積加逐點函數），
    所以對 D4 轉換等變。g 與混合在 fp32 算（autocast 下也一樣）。
    """

    def __init__(self, in_ch: int, out_channels: int, use_los_prior: bool, a_init: float = 2.0,
                 out_bias_init: float = 0.0, out_init_std: float = 0.01):
        super().__init__()
        self.shadow = nn.Conv2d(in_ch, out_channels, 1)
        self.logit = nn.Conv2d(in_ch, out_channels, 1)
        nn.init.normal_(self.shadow.weight, mean=0.0, std=out_init_std)
        nn.init.constant_(self.shadow.bias, out_bias_init)
        nn.init.normal_(self.logit.weight, mean=0.0, std=out_init_std)
        nn.init.zeros_(self.logit.bias)
        self.a = nn.Parameter(torch.full((out_channels,), float(a_init))) if use_los_prior else None

    def forward(self, feat: torch.Tensor, y_los: torch.Tensor, los=None):
        logit = self.logit(feat).float()
        if self.a is not None and los is not None:
            logit = logit + self.a.float().view(1, -1, 1, 1) * (2.0 * los.float() - 1.0)
        g = torch.sigmoid(logit)
        return g * y_los.float() + (1.0 - g) * self.shadow(feat).float(), g


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        widths=(32, 64, 128, 256, 512),
        blocks=2,
        norm: str = "batch",
        groups: int = 8,
        act: str = "relu",
        bottleneck_dilations=(1,),
        upsample: str = "bilinear",
        head_act: str = "none",
        out_bias_init: float = 0.0,
        out_init_std: float = 0.01,
        out_act: str = "none",
        bottleneck_attn: int = 0,
        attn_heads: int = 4,
        attn_mlp_ratio: float = 2.0,
        attn_pos_size: int = 16,
        deep_sup: bool = False,
        circ_w: bool = False,
        dual_head: bool = False,
        dual_los_channel=None,
        dual_a_init: float = 2.0,
    ):
        super().__init__()
        widths = [int(w) for w in widths]
        if len(widths) < 2:
            raise ValueError("widths 至少要 2 層")
        n_lvl = len(widths) - 1
        if isinstance(blocks, int):
            blocks = [blocks] * n_lvl
        else:
            blocks = [int(b) for b in blocks]
            if len(blocks) == 1:
                blocks = blocks * n_lvl
        if len(blocks) != n_lvl:
            raise ValueError(f"blocks 的長度要是 {n_lvl}（len(widths)-1）或 1，拿到 {len(blocks)}")
        if upsample not in ("bilinear", "transposed"):
            raise ValueError(f"未知的 upsample：{upsample!r}")
        if act not in _ACTS:
            raise ValueError(f"未知的 act：{act!r}")
        if head_act not in ("none", "sigmoid"):
            raise ValueError(f"未知的 head_act：{head_act!r}")
        if out_act not in _OUT_ACTS:
            raise ValueError(f"未知的 out_act：{out_act!r}（可用 {list(_OUT_ACTS)}）")
        if head_act != "none" and out_act not in ("none", head_act):
            raise ValueError(f"head_act={head_act!r}（舊名）與 out_act={out_act!r} 衝突")
        out_act = out_act if out_act != "none" else head_act
        if bottleneck_attn < 0:
            raise ValueError("bottleneck_attn 要 >= 0")
        if dual_head and deep_sup:
            raise ValueError("dual_head 不能和 deep_sup 並用")

        self.in_channels, self.out_channels = in_channels, out_channels
        self.n_lvl = n_lvl
        self.divisor = 2 ** n_lvl

        self.enc = nn.ModuleList(
            [_stage(in_channels if i == 0 else widths[i - 1], widths[i], blocks[i], norm, groups, act, circ_w)
             for i in range(n_lvl)])
        self.pool = nn.MaxPool2d(2)

        bott = []
        cin = widths[n_lvl - 1]
        for d in bottleneck_dilations:
            bott.append(ConvBlock(cin, widths[n_lvl], norm, groups, act, dilation=int(d), circ_w=circ_w))
            cin = widths[n_lvl]
        self.bottleneck = nn.Sequential(*bott)
        if bottleneck_attn > 0:                       # 預設不建立（不吃亂數、不佔 state_dict 的鍵）
            self.bottleneck_attn = nn.Sequential(*[
                AttnBlock(widths[n_lvl], attn_heads, attn_mlp_ratio, attn_pos_size) for _ in range(bottleneck_attn)])
        else:
            self.bottleneck_attn = None

        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in reversed(range(n_lvl)):
            if upsample == "bilinear":
                self.up.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(widths[i + 1], widths[i], 1)))
            else:
                self.up.append(nn.ConvTranspose2d(widths[i + 1], widths[i], 2, stride=2))
            self.dec.append(_stage(2 * widths[i], widths[i], blocks[i], norm, groups, act, circ_w))

        self.head = nn.Conv2d(widths[0], out_channels, 1)
        self.head_act = _OUT_ACTS[out_act]()
        self.side_heads = None
        self.dual = None
        self.dual_los_channel = None
        self._init_weights(out_bias_init, out_init_std)
        if deep_sup:                                   # 預設不建立（不吃亂數、不佔 state_dict 的鍵）；由粗到細，不含最細那層
            # 在其他權重都初始化完之後才建立與初始化：同一個種子下，其餘權重（與最終輸出）和沒開 deep_sup 時逐位元相同
            self.side_heads = nn.ModuleList([nn.Conv2d(widths[n_lvl - 1 - j], out_channels, 1)
                                             for j in range(n_lvl - 1)])
            for sh in self.side_heads:
                nn.init.normal_(sh.weight, mean=0.0, std=out_init_std)
                nn.init.constant_(sh.bias, out_bias_init)
        if dual_head:                                  # 同 deep_sup：最後才建立，其餘權重在同一個種子下與沒開時逐位元相同
            self.dual_los_channel = None if dual_los_channel is None else int(dual_los_channel)
            if self.dual_los_channel is not None and not 0 <= self.dual_los_channel < in_channels:
                raise ValueError(f"dual_los_channel={dual_los_channel} 超出 in_channels={in_channels}")
            self.dual = DualOutput(widths[0], out_channels, self.dual_los_channel is not None, dual_a_init,
                                   out_bias_init, out_init_std)

    def _init_weights(self, out_bias_init: float, out_init_std: float) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=out_init_std)
        nn.init.constant_(self.head.bias, out_bias_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._run(x, False)[0]

    def forward_with_aux(self, x: torch.Tensor):
        """(最細的輸出, [各尺度的低解析度輸出，由粗到細])；沒開 deep_sup 時第二項是空清單。"""
        return self._run(x, True)

    def _run(self, x: torch.Tensor, collect: bool):
        h, w = x.shape[-2:]
        if h % self.divisor or w % self.divisor:
            raise ValueError(f"輸入大小 {h}x{w} 必須能被 {self.divisor}（2^{self.n_lvl}）整除")
        los = x[:, self.dual_los_channel:self.dual_los_channel + 1] if (
            self.dual is not None and self.dual_los_channel is not None) else None
        skips = []
        for stage in self.enc:
            x = stage(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        if self.bottleneck_attn is not None:
            x = self.bottleneck_attn(x)
        sides = []
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], dim=1))
            if collect and self.side_heads is not None and j < len(self.dec) - 1:
                sides.append(self.head_act(self.side_heads[j](x)))
        if self.dual is not None:
            return self.head_act(self.dual(x, self.head(x), los)[0]), sides
        return self.head_act(self.head(x)), sides
