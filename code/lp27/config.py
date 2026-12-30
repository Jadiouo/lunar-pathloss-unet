"""設定系統：巢狀 dataclass ＋ yaml 讀取 ＋ ``--set a.b=c`` 覆寫。

用法::

    cfg = load_config("configs/base/b1_unet_geo.yaml", ["epochs=5", "model.widths=[16,32,64]"])
    cfg.save("runs/E001/config.yaml")

規則：
- 未知欄位一律報錯（打錯字不會默默失效），錯誤訊息會列出最接近的欄位名。
- yaml 可用 ``base: <相對路徑>``（或路徑清單）繼承另一個檔再覆寫；dict 逐層合併，list 整個取代。
- ``--set`` 的值用 yaml 語法解析（``1e-3``、``[a,b]``、``true``、``{mu: 1, sigma: 2}`` 都可以）。
- 欄位型別會做寬鬆轉換：``1e-3``（yaml 會當成字串）轉 float、``[415, 58]`` 轉成字串清單。

頻段與通道順序固定為 ``BANDS = ("415", "58")``。
"""
from __future__ import annotations

import copy
import dataclasses
import difflib
import math
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import yaml

BANDS = ("415", "58")
TX_Z_MODES = ("const", "floor_next3", "floor_next3_reg")   # FeatureParams.tx_z_mode（features.py 的 TX_Z_MODES 要和這裡一致，有測試守住）

LOSS_NAMES = ("masked_mse", "masked_huber", "masked_l1")

# 最終提交用的合成訓練集：官方 train 全部（scr_train + scr_holdout）加官方驗證集（official_val）。沒有留出集可評，
# 所以一定要搭配 data.eval_subsets=[]。official_val 是「昂貴的尺」（開發筆記（未公開））：這個名字絕不能出現在任何設定檔預設
# （tests/test_train_plus_val.py 會掃 configs/ 擋住）。每個名字對應的部分（依序接起來）在 engine.COMPOSITE_TRAIN。
FINAL_TRAIN_SUBSETS = ("train_plus_val",)


# --------------------------------------------------------------------------- #
# 設定欄位
# --------------------------------------------------------------------------- #

MODEL_NAMES = ("radiownet", "unet", "polar_unet", "cascade")
UNET_FAMILY = ("unet", "polar_unet", "cascade")      # 用到 UNet 類的骨幹（可用 out_act、bottleneck_attn 等選項）


@dataclass
class ModelCfg:
    name: str = "radiownet"          # radiownet | unet | polar_unet（031）| cascade（066）
    # --- radiownet ---
    phase: str = "firstU"            # firstU | secondU（照官方 train.py）
    # --- unet ---
    widths: list[int] = field(default_factory=lambda: [32, 64, 128, 256, 512])
    blocks: Union[int, list[int]] = 2      # 每層 conv block 數；int 或長度 len(widths)-1 的清單
    norm: str = "batch"              # batch | group | none
    groups: int = 8                  # GroupNorm 的組數上限（會取能整除通道數的最大值）
    act: str = "relu"                # relu | gelu | silu | leaky_relu
    bottleneck_dilations: list[int] = field(default_factory=lambda: [1])  # 每個值一個 bottleneck block
    upsample: str = "bilinear"       # bilinear（雙線性＋1x1 conv）| transposed
    head_act: str = "none"           # 舊名，等同 out_act 的 none | sigmoid；新設定請用 out_act
    out_act: str = "none"            # 最後輸出的激活：none | relu | sigmoid（只在 head.name=plain 時有意義）
    out_bias_init: float = 0.0       # 輸出層 bias 初值（正規化後的目標空間；0 = 初始輸出接近 0）
    out_init_std: float = 0.01       # 輸出層權重初值的標準差（小 → 初始輸出 ≈ bias）
    bottleneck_attn: int = 0         # 0 = 沒有；N > 0 = 在最底層加 N 個 pre-norm 的「多頭自注意力＋MLP」block
    attn_heads: int = 4              # 注意力頭數（要能整除最底層的寬度）
    attn_mlp_ratio: float = 2.0      # MLP 隱藏層寬度 = 最底層寬度 × 這個值
    attn_pos_size: int = 16          # 可學的二維位置編碼的基準格數；輸入的 token 格數不同時雙線性內插（256、128 都能用）
    deep_sup: bool = False           # 052 多尺度監督：解碼器每個尺度多輸出一張低解析度預測（只在訓練時用；model.name=unet、head=plain）
    deep_sup_weights: list[float] = field(default_factory=list)   # 由粗到細，長度 len(widths)-2（解碼器除了最細一層之外的層數）；空 = [2^-(n), …, 2^-1]（最細的一張 0.5）
    dual_head: bool = False          # 雙分支輸出頭：y_los／y_shadow 兩個 1x1 頭＋混合權重 g（sigmoid，含可學的 los 先驗）；輸出 = g·y_los + (1−g)·y_shadow（model.name=unet、head=plain|pixel_prior）
    dual_a_init: float = 2.0         # 雙分支：logit = head(x) + a·(2·los−1) 的 a 初值（features 裡沒有 los 時沒有這一項）
    # --- polar_unet（031 極座標骨幹）
    polar_n_r: int = 192             # 極座標格的半徑格數（要能被 2^(len(widths)-1) 整除）
    polar_n_theta: int = 384         # 角度格數（同上）
    polar_log: bool = False          # 半徑方向用對數間距（log1p）而不是線性間距
    polar_fuse: bool = False         # 把極座標分支的結果和一個很小的直角座標卷積分支（2 層）相加
    # --- cascade（066 頻段串接）
    cascade_width_mult: float = 0.7071  # 兩個骨幹的寬度 = widths × 這個值（取 8 的倍數；1/√2 使總參數量與 B1 相近，0.5 只有 B1 的一半）
    cascade_detach: bool = True      # 第二個骨幹的輸入是否 detach 第一個骨幹的 415 預測


@dataclass
class HeadCfg:
    """輸出頭（見 lp27/heads.py）。plain = 骨幹輸出直接當正規化空間的預測（預設，與加入 head 之前相同）。"""
    name: str = "plain"
    params: dict = field(default_factory=dict)   # 只能用該 head 的 defaults 列的鍵


@dataclass
class LossCfg:
    name: str = "masked_mse"         # masked_mse | masked_huber | masked_l1（也接受省略 masked_ 前綴）
    huber_delta_db: float = 3.0      # Huber 的 delta，單位 dB（內部換算到正規化空間）
    band_weights: list[float] = field(default_factory=lambda: [1.0, 1.0])  # 順序 [415, 58]
    l1_weight: float = 0.0           # 073：主 loss 之外再加 l1_weight × masked L1（正規化空間；0 = 關閉）
    grad_weight: float = 0.0         # 075：梯度 loss 的權重（0 = 關閉）；加到主 loss 上
    grad_kind: str = "sobel"         # sobel（3x3 Sobel，除以 8 = 每像素的梯度）| diff（前向差分）
    grad_norm: str = "l1"            # 梯度差的範數：l1 | l2
    grad_bands: list[str] = field(default_factory=lambda: ["415", "58"])   # 哪些頻段算梯度 loss
    # 區域加權（邊界加權 loss）：作用在 ``region_bands`` 的頻段，每個像素的權重 =
    #   (region_boundary_weight 若在 LOS 邊界帶內，否則 1) × (region_nlos_weight 若是非 LOS，否則 1)；重疊（邊界帶內的非 LOS 像素）取乘積。
    # 區域的定義與評估分組（engine.eval_loop 的 los_boundary／nlos）完全相同。兩個權重都是 1.0 = 關閉（不算 los、不建權重圖）。
    region_boundary_weight: float = 1.0
    region_nlos_weight: float = 1.0
    region_bands: list[str] = field(default_factory=lambda: ["58"])


@dataclass
class OptimizerCfg:
    name: str = "adamw"              # adam | adamw
    lr: float = 1e-3
    weight_decay: float = 1e-4
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    grad_clip: float = 0.0           # 0 = 不裁切（官方預設）


@dataclass
class ScheduleCfg:
    name: str = "onecycle"           # cosine | onecycle | constant
    warmup_epochs: float = 0.0       # cosine / constant 用；onecycle 用 pct_start
    lr_min: float = 1e-6             # cosine 的下限
    pct_start: float = 0.3           # onecycle 升溫比例
    div_factor: float = 25.0         # onecycle：初始 lr = lr / div_factor
    final_div_factor: float = 1e4    # onecycle：最終 lr = 初始 lr / final_div_factor
    step_on: str = "iter"            # epoch（官方 train.py 每個 epoch 才 step）| iter


@dataclass
class EMACfg:
    enabled: bool = False
    decay: float = 0.999


@dataclass
class AugmentCfg:
    d4: bool = True                  # 8 種 D4 變換（官方 augment 也是 D4）


@dataclass
class DataCfg:
    resolution: int = 256            # 256，或 128（代理模式：先縮小）
    train_subset: str = "scr_train"  # splits_v1.json 的子集名稱；train_plus_val = 官方 train 全部 + official_val（只給最終提交用，見 FINAL_TRAIN_SUBSETS）
    eval_subsets: list[str] = field(default_factory=lambda: ["scr_holdout"])
    preload: str = "auto"            # auto（資料小就整份搬上 GPU）| gpu | ram | mmap（背景執行緒從 mmap 組批次；off 是 mmap 的舊名）
    cache_features: Any = "auto"     # auto | true | false：預載（gpu/ram）時快取特徵（評估子集一律可快取；訓練子集只有全部特徵都是 D4 純量場才行）
    # 特徵快取放哪裡（data.cache_features=false 時一律不快取）：
    #   auto：整份預載在 GPU 且放得下 -> GPU 快取（全部特徵，行為不變）；放不下的部分、ram／mmap 預載 -> 磁碟快取；
    #         CPU 裝置維持舊行為（ram 預載才快取、放在記憶體，不碰磁碟）。
    #   gpu：舊行為（快取放在資料所在的 GPU／記憶體，只在整份預載時）；disk：只快取「貴」的特徵到磁碟（跨程序共用）；off：不快取
    cache_features_where: Any = "auto"      # Any：YAML 會把沒加引號的 off 讀成 False，validate 時換回 "off"
    cache_dir: str = ""              # 磁碟快取資料夾；空 = 環境變數 LP27_CACHE_DIR，否則 /kaggle/temp/lp27_featcache（沒有 /kaggle/temp 時用專案的 .scratch/featcache）
    # 磁碟快取的量化：none = 非二值特徵存 float16（預設，行為與加這個欄位之前逐位元相同）；uint8 = 每個通道仿射量化成 uint8（約一半大小，
    # 讀出時還原成 float16；有誤差，見 featcache.QUANT_SPECS）。量化設定進快取簽章，兩種快取檔共存、不會互相誤讀。
    # uint8_sel：只對白名單（featcache.QUANT_SELECT：covis_ring3bin、covis_ds3r）做 uint8，其他特徵與 none 逐位元相同（不改檔名與簽章，既有快取照用）。
    cache_quant: str = "none"
    cache_prewarm: bool = False      # 磁碟快取建好／打開後先循序讀一遍檔案進 page cache（放不進記憶體時自動跳過；兩個程序共用時只有先到的讀）
    # 訓練順序的區塊洗牌（讓磁碟特徵快取／mmap 的讀取接近循序；輸入的值完全不變，只改樣本被看到的順序）：
    #   0 = 逐樣本洗牌（預設，與加這個欄位之前逐位元相同）；K > 0 = 每個 epoch 把訓練子集的位置切成連續 K 個一塊，
    #   洗塊的順序，再把洗過後連續的 shuffle_window 塊組成一個視窗，視窗內的樣本洗牌後切 batch。順序只由 (seed, epoch, n, K, W) 決定。
    shuffle_block: int = 0
    shuffle_window: int = 8
    # 讀檔的預讀與並行（不改變批次的內容與順序）：cache_prefetch = 0 關；N > 0：背景讀檔提前 N 個 batch，對接下來 N 個 batch 的樣本位置
    # 在磁碟特徵快取檔與 mmap 資料（高度圖、目標、遮罩）下 posix_fadvise(WILLNEED)。cache_readers = 同時讀檔的執行緒數（預設 1 = 舊行為，
    # 一條背景執行緒依序讀；>1 時用執行緒池並行讀、依序交出，讓磁碟佇列深度 > 1）。
    cache_prefetch: int = 0
    cache_readers: int = 1
    eval_batch_size: int = 0         # 0 = 與訓練 batch 相同
    train_limit: int = 0             # >0：訓練子集只取前 N 筆（煙霧測試與資料檢查用）
    eval_limit: int = 0              # >0：每個評估子集只取前 N 筆
    # 下面兩個通常由訓練程式從 metadata.json 填入；也可以直接寫在 yaml
    pathloss_range_db: Optional[list[float]] = None   # [lo, hi]，target_norm=official 與 huber 用


@dataclass
class FeatureParams:
    """幾何特徵的可調參數。欄位名與 ``features.compute_features(..., cfg)`` 讀的鍵一致
    （直接把 ``cfg.feature_params`` 當 cfg 傳進去即可）；預設值與 features.py 的模組預設相同。"""
    gauss_sigma: float = 8.0         # tx_gauss 的 σ（像素）
    n_samples: int = 256             # 射線類特徵的取樣點數 K
    chunk: Optional[int] = None      # 射線核心每塊的像素數（控制記憶體）；None = features.py 依裝置選（CPU 1024、CUDA 8192）
    hm_range: Optional[list[float]] = None   # [lo, hi]，hm_minmax 必須有；取自 metadata.json 的 heightmap_range_m
    # 以下 None = 用 features.py 的模組預設（TX_HEIGHT=3.0、RX_HEIGHT=1.0、尺度見 features_extra.py）
    tx_height: Optional[float] = None        # 公尺，發射端高出地面；所有用到它的特徵與磁碟快取簽章都吃這個值
    rx_height: Optional[float] = None        # 公尺，接收端高出地面
    clearance_fine_scale: Optional[float] = None   # clearance_fine 的尺度（公尺；預設 0.5）
    clearance_mid_scale: Optional[float] = None    # clearance_mid 的尺度（公尺；預設 3.0）
    covis_n_dir: Optional[int] = None        # covis（二階可見度）的方位數，8 的倍數（預設 16）
    covis_near_r: Optional[float] = None     # covis 近環外緣（像素；預設 16，步長 1）
    covis_far_r: Optional[float] = None      # covis 中環外緣（像素；預設 64，步長 4）
    fresnel_nu_scale: Optional[float] = None # fresnel_nu 的尺度（ν / 尺度後截到 [-2, 2]；預設 2.0）
    # 射線類特徵的發射端高度規則（命名照上面的慣例：tx_／rx_ 開頭 = 收發兩端的幾何參數；mode 用字串）：
    #   "const"（預設）= 地面 + tx_height（現行行為；此時 tx_z_const 不參與任何計算，也不進快取鍵）；
    #   "floor_next3"  = 規則 1：z_tx = floor(hm[tx_row+1, tx_col]) + tx_z_const（等於官方公布的 tx_z_m，原始陣列方向）；
    #   "floor_next3_reg" = 規則 1 + 規則 2（發射器次像素偏移、標籤接收點映射；見 features.tx_origin）。
    # 非 const 時只作用在射線類特徵（cost=ray；便宜特徵 logdist3d／elev_angle／incidence_cos 預設仍用 tx_height，因為它們
    # 在 D4 增強之後才算，「下一列」的方向會錯；要連它們一起改用下面的 tx_z_cheap）；與 learned_feats、transmittance head、irradiance 不相容（驗證時報錯）。
    tx_z_mode: str = "const"
    tx_z_const: float = 3.0                  # 公尺；規則 1 的常數（官方說的發射器高 3 m）；tx_z_mode=const 時忽略
    # True = 便宜特徵 logdist3d／elev_angle／incidence_cos 也用規則 1 的 z_tx（不套規則 2 的次像素偏移），而不是 hm[tx] + tx_height。
    # z_tx 在原始方向算好、當成每樣本純量（``Batch.tx_zfloor``）跟著樣本過 D4，所以旋轉後現算的便宜特徵與未旋轉時的 z_tx 一致。
    # 只有 tx_z_mode ≠ const 時才能開（validate 擋）；預設 False = 逐位元不變。
    tx_z_cheap: bool = False


@dataclass
class ResidualPriorCfg:
    """先驗 = Σ coefs[o][j] * x[:, channels[j]] + bias[o]（在正規化後的目標空間），模型只學殘差。

    channels：輸入通道的索引（int）或特徵名（需要 build_model 傳入 channel_index）。
    coefs：長度 len(channels) 的清單（所有輸出通道共用），或 n_out × len(channels) 的巢狀清單。
    """
    enabled: bool = False
    channels: list[Union[int, str]] = field(default_factory=list)
    coefs: list[Any] = field(default_factory=list)
    bias: list[float] = field(default_factory=lambda: [0.0])   # 長度 1（共用）或 n_out


@dataclass
class Config:
    seed: int = 0
    bands: list[str] = field(default_factory=lambda: ["415", "58"])
    band_cond: bool = False          # True：條件式（多一個 0/1 輸入通道、輸出 1 通道、一個樣本展開成兩筆）
    features: list[str] = field(default_factory=lambda: ["hm_minmax", "tx_onehot"])
    target_norm: Any = "official"    # "official" 或 {"mu": …, "sigma": …}
    residual_prior: ResidualPriorCfg = field(default_factory=ResidualPriorCfg)
    head: HeadCfg = field(default_factory=HeadCfg)
    # 可學的特徵模組（lp27/learned_feats.py）：[{name: ray_profile, params: {…}}]；預設空 = 沒有，行為與沒有這個擴充點時相同
    learned_feats: list = field(default_factory=list)

    epochs: int = 50
    batch_size: int = 16
    amp: bool = True
    eval_every: int = 1              # 每幾個 epoch 評估一次；0 = 只在訓練結束時評一次（訓練結束一定會評）
    eval_at: list[float] = field(default_factory=list)   # 0–1 之間的比例；例如 [0.5] = 訓練到一半（第 ceil(0.5×epochs) 個 epoch 後）多評一次
    save_ckpt: bool = True
    max_minutes: float = 0.0         # >0：訓練時間上限（分鐘）；與命令列 --max-minutes 並存時取較小者。job 檔可用 set 給每個 run 不同上限

    model: ModelCfg = field(default_factory=ModelCfg)
    loss: LossCfg = field(default_factory=LossCfg)
    optimizer: OptimizerCfg = field(default_factory=OptimizerCfg)
    schedule: ScheduleCfg = field(default_factory=ScheduleCfg)
    ema: EMACfg = field(default_factory=EMACfg)
    augment: AugmentCfg = field(default_factory=AugmentCfg)
    data: DataCfg = field(default_factory=DataCfg)
    feature_params: FeatureParams = field(default_factory=FeatureParams)

    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        def need(cond: bool, msg: str) -> None:
            if not cond:
                raise ValueError(f"設定錯誤：{msg}")

        need(len(self.bands) >= 1 and len(set(self.bands)) == len(self.bands),
             f"bands 不可空、不可重複：{self.bands}")
        need(all(b in BANDS for b in self.bands), f"bands 只能是 {BANDS}：{self.bands}")
        need(list(self.bands) == [b for b in BANDS if b in self.bands],
             f"bands 的順序要照 {list(BANDS)}：{self.bands}")
        need(not self.band_cond or len(self.bands) == 2, "band_cond=true 需要 bands 有兩個頻段")
        need(self.model.name in MODEL_NAMES, f"model.name 只能是 {'/'.join(MODEL_NAMES)}：{self.model.name}")
        need(self.model.phase in ("firstU", "secondU"), f"model.phase 只能是 firstU/secondU：{self.model.phase}")
        need(self.model.norm in ("batch", "group", "none"), f"model.norm：{self.model.norm}")
        need(self.model.act in ("relu", "gelu", "silu", "leaky_relu"), f"model.act：{self.model.act}")
        need(self.model.upsample in ("bilinear", "transposed"), f"model.upsample：{self.model.upsample}")
        need(self.model.head_act in ("none", "sigmoid"), f"model.head_act：{self.model.head_act}")
        need(self.model.out_act in ("none", "relu", "sigmoid"), f"model.out_act 只能是 none/relu/sigmoid：{self.model.out_act}")
        need(self.model.head_act == "none" or self.model.out_act in ("none", self.model.head_act),
             f"model.head_act（舊名）與 model.out_act 衝突：{self.model.head_act} vs {self.model.out_act}")
        need(self.model.name in UNET_FAMILY or (self.model.out_act == "none" and self.model.bottleneck_attn == 0),
             "model.out_act 與 model.bottleneck_attn 只用於 model.name=unet（含 polar_unet、cascade）")
        self._validate_model_extras(need)
        self._validate_tx_z(need)
        need(self.model.bottleneck_attn >= 0 and self.model.attn_heads >= 1 and self.model.attn_mlp_ratio > 0
             and self.model.attn_pos_size >= 1, "model.bottleneck_attn/attn_heads/attn_mlp_ratio/attn_pos_size 數值不合理")
        need(self.model.bottleneck_attn == 0 or self.model.widths[-1] % self.model.attn_heads == 0,
             f"model.attn_heads={self.model.attn_heads} 要能整除最底層寬度 widths[-1]={self.model.widths[-1]}")
        need(len(self.model.widths) >= 2 and all(w > 0 for w in self.model.widths),
             f"model.widths 至少 2 層且為正整數：{self.model.widths}")
        need(len(self.model.bottleneck_dilations) >= 1 and all(d >= 1 for d in self.model.bottleneck_dilations),
             f"model.bottleneck_dilations 至少一個、且 >= 1：{self.model.bottleneck_dilations}")
        blocks = self.model.blocks
        need(isinstance(blocks, int) and blocks >= 1
             or isinstance(blocks, list) and len(blocks) in (1, len(self.model.widths) - 1)
             and all(b >= 1 for b in blocks),
             f"model.blocks 要是正整數，或長度 1 / len(widths)-1 的清單：{blocks}")
        canon = self.loss.name if self.loss.name.startswith("masked_") else "masked_" + self.loss.name
        need(canon in LOSS_NAMES, f"loss.name 只能是 {LOSS_NAMES}：{self.loss.name}")
        self.loss.name = canon
        need(len(self.loss.band_weights) == 2, f"loss.band_weights 要有兩個值（順序 [415, 58]）：{self.loss.band_weights}")
        need(self.loss.huber_delta_db > 0, "loss.huber_delta_db 必須 > 0")
        need(self.loss.l1_weight >= 0 and self.loss.grad_weight >= 0, "loss.l1_weight/grad_weight 要 >= 0")
        need(self.loss.grad_kind in ("sobel", "diff"), f"loss.grad_kind 只能是 sobel/diff：{self.loss.grad_kind}")
        need(self.loss.grad_norm in ("l1", "l2"), f"loss.grad_norm 只能是 l1/l2：{self.loss.grad_norm}")
        need(all(b in BANDS for b in self.loss.grad_bands), f"loss.grad_bands 只能是 {BANDS} 的子集：{self.loss.grad_bands}")
        lo = self.loss
        need(all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 < v <= 100
                 for v in (lo.region_boundary_weight, lo.region_nlos_weight)),
             f"loss.region_boundary_weight/region_nlos_weight 要是 (0, 100] 的有限數：{lo.region_boundary_weight}, {lo.region_nlos_weight}")
        need(isinstance(lo.region_bands, list) and all(b in BANDS for b in lo.region_bands)
             and len(set(lo.region_bands)) == len(lo.region_bands),
             f"loss.region_bands 只能是 {BANDS} 的子集、不可重複：{lo.region_bands}")
        if lo.region_boundary_weight != 1.0 or lo.region_nlos_weight != 1.0:         # 區域加權有開時才檢查頻段與相容性
            need(len(lo.region_bands) >= 1 and all(b in self.bands for b in lo.region_bands),
                 f"loss.region_bands 必須是 bands 的非空子集：region_bands={lo.region_bands}，bands={self.bands}")
            need(not self.model.deep_sup, "loss.region_*_weight != 1 不能和 model.deep_sup 並用（側輸出的 loss 沒有區域權重）")
            from .heads import HEADS
            need(not getattr(HEADS.get(self.head.name), "replaces_main_loss", False),
                 f"loss.region_*_weight != 1 不能和 head={self.head.name}（replaces_main_loss，取代主 loss）並用")
        need(self.optimizer.name in ("adam", "adamw"), f"optimizer.name：{self.optimizer.name}")
        need(self.schedule.name in ("cosine", "onecycle", "constant"), f"schedule.name：{self.schedule.name}")
        need(self.schedule.step_on in ("epoch", "iter"), f"schedule.step_on：{self.schedule.step_on}")
        need(self.data.preload in ("auto", "gpu", "ram", "mmap", "off"), f"data.preload：{self.data.preload}")
        need(self.data.train_limit >= 0 and self.data.eval_limit >= 0, "data.train_limit/eval_limit 要 >= 0")
        need(self.data.train_subset not in FINAL_TRAIN_SUBSETS or not self.data.eval_subsets,
             f"data.train_subset={self.data.train_subset} 把驗證集也拿去訓練，沒有留出集可評：請同時設 data.eval_subsets=[]"
             f"（目前 {self.data.eval_subsets}）")
        need(self.data.resolution >= 8, f"data.resolution 要 >= 8（正式用 256 或 128）：{self.data.resolution}")
        need(self.epochs >= 1 and self.batch_size >= 1, "epochs/batch_size 要 >= 1")
        need(self.eval_every >= 0, f"eval_every 要 >= 0（0 = 只在訓練結束時評）：{self.eval_every}")
        need(all(0.0 < float(f) <= 1.0 for f in self.eval_at), f"eval_at 每個值要在 (0, 1] 之間：{self.eval_at}")
        cf = self.data.cache_features
        cf = str(cf).lower() if isinstance(cf, (bool, str)) else cf
        need(cf in ("auto", "true", "false"), f"data.cache_features 只能是 auto/true/false：{self.data.cache_features!r}")
        self.data.cache_features = cf
        cw = self.data.cache_features_where
        cw = "off" if cw is False else (str(cw).lower() if not isinstance(cw, bool) else cw)
        need(cw in ("auto", "gpu", "disk", "off"), f"data.cache_features_where 只能是 auto/gpu/disk/off：{self.data.cache_features_where!r}")
        self.data.cache_features_where = cw
        need(self.data.cache_quant in ("none", "uint8", "uint8_sel"), f"data.cache_quant 只能是 none/uint8/uint8_sel：{self.data.cache_quant!r}")
        need(int(self.data.shuffle_block) >= 0 and int(self.data.shuffle_window) >= 1,
             f"data.shuffle_block 要 >= 0、data.shuffle_window 要 >= 1：{self.data.shuffle_block}、{self.data.shuffle_window}")
        need(int(self.data.cache_prefetch) >= 0 and int(self.data.cache_readers) >= 1,
             f"data.cache_prefetch 要 >= 0、data.cache_readers 要 >= 1：{self.data.cache_prefetch}、{self.data.cache_readers}")
        need(isinstance(self.data.cache_prewarm, bool), f"data.cache_prewarm 要是 true/false：{self.data.cache_prewarm!r}")
        tn = self.target_norm
        need(tn == "official" or (isinstance(tn, dict) and set(tn) == {"mu", "sigma"} and float(tn["sigma"]) > 0),
             f'target_norm 要是 "official" 或 {{mu:…, sigma:…}}：{tn!r}')
        if isinstance(tn, dict):
            self.target_norm = {"mu": float(tn["mu"]), "sigma": float(tn["sigma"])}
        for label, r in (("data.pathloss_range_db", self.data.pathloss_range_db),
                         ("feature_params.hm_range", self.feature_params.hm_range)):
            need(r is None or (len(r) == 2 and r[1] > r[0]), f"{label} 要是 [lo, hi] 且 hi > lo：{r}")
        if self.residual_prior.enabled:
            need(len(self.residual_prior.channels) >= 1, "residual_prior.enabled=true 但 channels 是空的")
        # 特徵名稱（既有與新增都可以）與 head：延遲匯入，避免循環
        from .featureset import feature_spec
        for n in self.features:
            try:
                feature_spec(n)
            except KeyError as e:
                raise ValueError(f"設定錯誤：features 的 {e.args[0]}") from None
        from .heads import validate_head_cfg
        try:
            validate_head_cfg(self)
        except (ValueError, KeyError) as e:
            raise ValueError(f"設定錯誤：head：{e.args[0] if e.args else e}") from None
        from .learned_feats import validate_learned_cfg
        try:
            validate_learned_cfg(self)
        except (ValueError, KeyError) as e:
            raise ValueError(f"設定錯誤：learned_feats：{e.args[0] if e.args else e}") from None

    def _validate_tx_z(self, need) -> None:
        fp = self.feature_params
        need(fp.tx_z_mode in TX_Z_MODES, f"feature_params.tx_z_mode 只能是 {'/'.join(TX_Z_MODES)}：{fp.tx_z_mode!r}")
        need(isinstance(fp.tx_z_const, (int, float)) and not isinstance(fp.tx_z_const, bool)
             and math.isfinite(float(fp.tx_z_const)), f"feature_params.tx_z_const 要是有限的數：{fp.tx_z_const!r}")
        need(isinstance(fp.tx_z_cheap, bool), f"feature_params.tx_z_cheap 只能是 true/false：{fp.tx_z_cheap!r}")
        need(not (fp.tx_z_cheap is True and fp.tx_z_mode == "const"),
             "feature_params.tx_z_cheap 只有在 tx_z_mode 不是 const 時才能開（便宜特徵要用規則 1 的 z_tx）")
        if fp.tx_z_mode == "const":
            return
        need(not self.learned_feats, "feature_params.tx_z_mode 不是 const 時不能用 learned_feats（它在 D4 增強後用旋轉的高度圖算射線，"
             "規則 1 的「下一列」方向會錯）")
        need(self.head.name != "transmittance", "feature_params.tx_z_mode 不是 const 時不能用 transmittance head（同上）")
        need("irradiance" not in self.features, "feature_params.tx_z_mode 不是 const 時不支援 irradiance 特徵"
             "（它混用射線與便宜特徵的發射端高度）")

    def _validate_model_extras(self, need) -> None:
        m = self.model
        n_div = 2 ** (len(m.widths) - 1)
        need(not m.deep_sup or (m.name == "unet" and self.head.name == "plain"),
             "model.deep_sup 只用於 model.name=unet 且 head.name=plain")
        need(not m.deep_sup_weights or (m.deep_sup and len(m.deep_sup_weights) == len(m.widths) - 2
                                        and all(float(w) >= 0 for w in m.deep_sup_weights)),
             f"model.deep_sup_weights 要在 deep_sup=true 時給，長度 len(widths)-2={len(m.widths) - 2}、每個 >= 0：{m.deep_sup_weights}")
        need(not m.dual_head or (m.name == "unet" and self.head.name in ("plain", "pixel_prior") and not m.deep_sup),
             "model.dual_head 只用於 model.name=unet、head.name=plain 或 pixel_prior、且不開 deep_sup")
        if m.name == "polar_unet":
            need(m.polar_n_r >= n_div and m.polar_n_theta >= n_div and m.polar_n_r % n_div == 0
                 and m.polar_n_theta % n_div == 0,
                 f"model.polar_n_r、polar_n_theta 要是 {n_div}（2^(len(widths)-1)）的倍數：{m.polar_n_r}, {m.polar_n_theta}")
            need(m.out_act == "none" and m.head_act == "none", "polar_unet 只支援 model.out_act=none")
            need(not self.residual_prior.enabled and not self.band_cond, "polar_unet 不支援 residual_prior 與 band_cond")
        else:
            need(not (m.polar_log or m.polar_fuse), "model.polar_log / polar_fuse 只用於 model.name=polar_unet")
        if m.name == "cascade":
            need(list(self.bands) == ["415", "58"] and not self.band_cond and self.head.name == "plain"
                 and not self.residual_prior.enabled,
                 "cascade 需要 bands=[415, 58]、band_cond=false、head=plain、不用 residual_prior")
            need(m.cascade_width_mult > 0 and all(w * m.cascade_width_mult >= 1 for w in m.widths),
                 f"model.cascade_width_mult 不合理：{m.cascade_width_mult}")

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        return to_dict(self)

    def save(self, path: Union[str, Path]) -> None:
        save(self, path)

    def copy(self) -> "Config":
        return copy.deepcopy(self)


# --------------------------------------------------------------------------- #
# dict <-> dataclass（嚴格、含型別轉換）
# --------------------------------------------------------------------------- #
def to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def save(cfg: Config, path: Union[str, Path]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False, allow_unicode=True), encoding="utf-8")


def from_dict(d: dict) -> Config:
    return _from_dict(Config, d, "")


def _from_dict(cls: type, d: Any, path: str) -> Any:
    if d is None:
        return cls()
    if not isinstance(d, dict):
        raise ValueError(f"設定錯誤：'{path or 'root'}' 應該是 mapping，拿到 {type(d).__name__}：{d!r}")
    hints = typing.get_type_hints(cls)
    names = [f.name for f in dataclasses.fields(cls)]
    kwargs = {}
    for k, v in d.items():
        full = f"{path}.{k}" if path else str(k)
        if k not in names:
            close = difflib.get_close_matches(str(k), names, n=3)
            hint = f"；你是不是想寫 {close}？" if close else f"；可用欄位：{names}"
            raise ValueError(f"設定錯誤：未知欄位 '{full}'{hint}")
        kwargs[k] = _coerce(v, hints[k], full)
    return cls(**kwargs)


def _coerce(v: Any, tp: Any, path: str) -> Any:
    if tp is Any:
        return v
    if dataclasses.is_dataclass(tp):
        return _from_dict(tp, v, path)
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin in (Union, types.UnionType):
        if v is None and type(None) in args:
            return None
        errs = []
        for a in args:
            if a is type(None):
                continue
            try:
                return _coerce(v, a, path)
            except ValueError as e:  # 換下一個型別試試
                errs.append(str(e))
        raise ValueError(f"設定錯誤：'{path}' 的值 {v!r} 不符合 {tp}")
    if origin is list:
        if isinstance(v, str):                       # --set features=a,b 的便利寫法
            v = [s.strip() for s in v.split(",") if s.strip()]
        if not isinstance(v, (list, tuple)):
            raise ValueError(f"設定錯誤：'{path}' 應該是清單，拿到 {v!r}")
        return [_coerce(x, args[0] if args else Any, f"{path}[{i}]") for i, x in enumerate(v)]
    if origin is dict:
        if not isinstance(v, dict):
            raise ValueError(f"設定錯誤：'{path}' 應該是 mapping，拿到 {v!r}")
        return v
    if tp is bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str) and v.lower() in ("true", "false"):
            return v.lower() == "true"
        raise ValueError(f"設定錯誤：'{path}' 應該是 true/false，拿到 {v!r}")
    if tp is int:
        if isinstance(v, bool):
            raise ValueError(f"設定錯誤：'{path}' 應該是整數，拿到 {v!r}")
        if isinstance(v, int):
            return v
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"設定錯誤：'{path}' 應該是整數，拿到 {v!r}") from None
        if f != int(f):
            raise ValueError(f"設定錯誤：'{path}' 應該是整數，拿到 {v!r}")
        return int(f)
    if tp is float:
        if isinstance(v, bool):
            raise ValueError(f"設定錯誤：'{path}' 應該是數字，拿到 {v!r}")
        try:
            return float(v)
        except (TypeError, ValueError):
            raise ValueError(f"設定錯誤：'{path}' 應該是數字，拿到 {v!r}") from None
    if tp is str:
        if isinstance(v, bool) or v is None or isinstance(v, (list, dict)):
            raise ValueError(f"設定錯誤：'{path}' 應該是字串，拿到 {v!r}")
        return str(v)                                # bands: [415, 58] 的數字轉成 "415"、"58"
    return v


# --------------------------------------------------------------------------- #
# yaml 讀取、base 繼承、--set 覆寫
# --------------------------------------------------------------------------- #
def _deep_merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: Path, _stack: tuple = ()) -> dict:
    path = path.resolve()
    if path in _stack:
        raise ValueError(f"設定錯誤：base 繼承出現循環：{' -> '.join(map(str, _stack + (path,)))}")
    if not path.is_file():
        raise FileNotFoundError(f"找不到設定檔：{path}")
    d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(d, dict):
        raise ValueError(f"設定錯誤：{path} 的最上層必須是 mapping")
    bases = d.pop("base", None)
    merged: dict = {}
    if bases is not None:
        for b in ([bases] if isinstance(bases, str) else list(bases)):
            bp = Path(b)
            bp = bp if bp.is_absolute() else path.parent / bp
            merged = _deep_merge(merged, _read_yaml(bp, _stack + (path,)))
    return _deep_merge(merged, d)


def _parse_override(item: str) -> tuple[list[str], Any]:
    if "=" not in item:
        raise ValueError(f"覆寫格式錯誤（要寫 a.b=c）：{item!r}")
    key, _, raw = item.partition("=")
    key = key.strip()
    if not key or any(not part for part in key.split(".")):
        raise ValueError(f"覆寫格式錯誤（空的欄位名）：{item!r}")
    try:
        val = yaml.safe_load(raw)
    except yaml.YAMLError:
        val = raw
    return key.split("."), val


def apply_overrides(d: dict, overrides: Optional[list[str]]) -> dict:
    d = copy.deepcopy(d)
    for item in overrides or []:
        parts, val = _parse_override(item)
        cur = d
        for i, p in enumerate(parts[:-1]):
            nxt = cur.get(p)
            if nxt is None:
                nxt = cur[p] = {}
            if not isinstance(nxt, dict):
                raise ValueError(f"覆寫 {item!r} 失敗：'{'.'.join(parts[:i + 1])}' 不是 mapping（值是 {nxt!r}）")
            cur = nxt
        cur[parts[-1]] = val
    return d


def load_config(path: Union[str, Path], overrides: Optional[list[str]] = None) -> Config:
    """讀 yaml（含 base 繼承），套用 ``a.b=c`` 覆寫，回傳驗證過的 Config。"""
    d = _read_yaml(Path(path))
    d = apply_overrides(d, overrides)
    return from_dict(d)
