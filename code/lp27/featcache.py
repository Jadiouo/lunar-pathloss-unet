"""磁碟特徵快取：把「貴」的特徵（射線取樣核心、skyview；登錄表 ``cost="ray"``）對每個樣本只算一次，存成 memmap 檔，
之後每步從檔案取用。解決的問題：全量訓練集放不進 GPU，特徵快取只好關掉，射線特徵每步重算（T4 上佔 step 的 75%）。

檔案配置（一個 Kaggle kernel 裡的兩個訓練程序共用同一個資料夾）::

    <cache_dir>/<key>/<feature>.<sig>.npy      形狀 (N, C, H, W)；二值特徵（los）uint8，其他 float16
    <cache_dir>/<key>/<feature>.<sig>.json     旁邊的紀錄（參數、形狀、資料指紋），開檔時核對，不符就重建
    <cache_dir>/<key>/<feature>.<sig>.lock     建立時的鎖檔（flock），內容是進度

- ``key`` = 雜湊(split 名稱, 列號陣列, 解析度)。列號不同就是不同的資料夾。
- ``sig`` = 雜湊(該特徵會用到的參數, 特徵程式碼簽章, 資料指紋, 形狀, 版本)。參數改了（例如 n_samples）就是不同的檔，
  不會誤用舊的；兩個程序用不同參數跑時也不會互相覆蓋。
- 建立：缺哪個檔就算哪個。同一個程序一次把「搶到鎖的缺檔」放在同一趟算完（射線核心共用）。寫到 ``.tmp.<pid>``、flush、
  再 ``os.replace`` 成正式檔名，所以讀得到正式檔名就一定是完整的。另一個程序要同一個檔時用 ``fcntl.flock`` 等：
  每 30 秒印一行，對方死掉（鎖自動釋放）就換自己建；對方沒有進度超過 30 分鐘就報錯。

量化（``data.cache_quant=uint8``，預設 none）：非二值的特徵每個通道用仿射量化存成 uint8（x ≈ (q - zero) * scale，零點取整數所以 0 可以精確表示），
範圍是寫死在 ``QUANT_SPECS`` 的固定表（挑過範圍，超出的值截斷；建檔時會記錄被截斷的比例）。量化設定進 meta（也就進簽章與檔名），
沒量化的特徵 meta 與舊版逐位元相同，所以舊快取不會被誤讀成新格式、預設行為不變。讀出時用查表還原成 float16。

這個模組不 import engine（避免循環）；真正算特徵與迭代批次的部分由 engine 傳進來。
"""
from __future__ import annotations

import ctypes
import fcntl
import glob
import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from .features import CHEAP_Z_FEATURES
from .featureset import ALL_FEATURES, feature_offsets

CACHE_VERSION = 1
DISK_BUFFER_BYTES = 5 * 2 ** 30          # 磁碟剩餘空間要比需要量多至少這麼多，否則不快取
WAIT_REPORT_S = 30.0                     # 等另一個程序建檔時，每隔這麼久印一行
WAIT_TIMEOUT_S = 30 * 60.0               # 對方這麼久沒有任何進度就報錯（可用環境變數 LP27_CACHE_WAIT_TIMEOUT_S 覆寫，測試用）
BUILD_MEM_BUDGET = 2.5e9                 # 建檔時射線核心的暫存記憶體預算（位元組）；決定每批的樣本數（最多 32）
BUILD_BATCH_MAX = 32

QUANT_NONE = "none"
QUANT_UINT8 = "uint8"
QUANT_UINT8_SEL = "uint8_sel"            # 只對 QUANT_SELECT 白名單內的特徵做 uint8；其他特徵（含 QUANT_SPECS 裡的）一律照 none（meta／簽章與 none 逐位元相同）
QUANT_MODES = (QUANT_NONE, QUANT_UINT8, QUANT_UINT8_SEL)
CLIP_WARN_FRAC = 1e-4                    # 量化時被截斷的值超過這個比例就在建檔 log 加警告

PROJECT_ROOT = Path(__file__).resolve().parents[2]


try:
    _LIBC = ctypes.CDLL(None, use_errno=True)
    _LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    _LIBC.mincore.restype = ctypes.c_int
    _PAGE = int(os.sysconf("SC_PAGE_SIZE"))
except Exception:      # noqa: BLE001
    _LIBC, _PAGE = None, 4096


class CacheError(RuntimeError):
    pass


# ============================================================================ 路徑、鍵、簽章
def resolve_cache_dir(cfg_dir: str = "") -> str:
    """data.cache_dir > 環境變數 LP27_CACHE_DIR > /kaggle/temp/lp27_featcache > 專案的 .scratch/featcache。"""
    if cfg_dir:
        return os.fspath(cfg_dir)
    env = os.environ.get("LP27_CACHE_DIR")
    if env:
        return env
    if os.path.isdir("/kaggle/temp"):
        return "/kaggle/temp/lp27_featcache"
    return str(PROJECT_ROOT / ".scratch" / "featcache")


def subset_key(split: str, rows, res: int) -> str:
    """(split 名稱, 列號陣列, 解析度) 的雜湊。列號順序也算（快取檔的第 i 筆就是 rows[i]）。"""
    rows = np.ascontiguousarray(np.asarray(rows, dtype="<i8"))
    h = hashlib.sha1(f"lp27-featcache-v{CACHE_VERSION}|{split}|res={int(res)}|n={rows.size}|".encode())
    h.update(rows.tobytes())
    return h.hexdigest()[:20]


_CODE_SIG: Optional[str] = None


def code_sig() -> str:
    """特徵程式碼的簽章（features.py 與 features_extra.py 的內容）：改了常數或公式，舊快取就不能用。"""
    global _CODE_SIG
    if _CODE_SIG is None:
        h = hashlib.sha1()
        for fn in ("features.py", "features_extra.py"):
            h.update((Path(__file__).parent / fn).read_bytes())
        _CODE_SIG = h.hexdigest()[:10]
    return _CODE_SIG


_FEATURE_FILES = {"covis": "covis.py", "covis_far": "covis.py", "covis_far3": ("covis.py", "covis3.py"), "covis_bin": ("covis.py", "covisbin.py"), "covis_bin2": ("covis.py", "covisbin.py"), "fresnel_nu": "fresnel.py",
                   "covis_ring3bin": ("covis.py", "covis3.py", "covisbin.py", "covisbin3.py"), "covis_ds3r": ("covis.py", "covis3.py", "covisbin.py", "covisbin3.py")}   # 特徵邏輯在 code_sig 以外的檔案：該檔內容進這個特徵自己的簽章（其他特徵的快取不受影響）
_FEATURE_SIG: dict = {}


def feature_code_sig(name: str) -> Optional[str]:
    fn = _FEATURE_FILES.get(name)
    if fn is None:
        return None
    if fn not in _FEATURE_SIG:
        if isinstance(fn, tuple):      # 邏輯分在多個檔（covis_far3：核心在 covis.py、排程在 covis3.py）：依序把各檔內容餵進同一個雜湊；單檔特徵的簽章不變
            h = hashlib.sha1()
            for f in fn:
                h.update((Path(__file__).parent / f).read_bytes())
            _FEATURE_SIG[fn] = h.hexdigest()[:10]
        else:
            _FEATURE_SIG[fn] = hashlib.sha1((Path(__file__).parent / fn).read_bytes()).hexdigest()[:10]
    return _FEATURE_SIG[fn]


def data_fingerprint(hm: np.ndarray, tx_rc: np.ndarray) -> str:
    """資料指紋：子集頭、中、尾三個樣本的高度圖與發射器位置。抓得到「同樣列號但資料版本不同」。"""
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(hm, dtype="<f4").tobytes())
    h.update(np.ascontiguousarray(tx_rc, dtype="<i8").tobytes())
    return h.hexdigest()[:12]


def uses_txz(name: str, fparams: dict) -> bool:
    """這個特徵的數值會受 tx_z_mode 影響嗎：非 const，而且是用發射端高度的射線核心特徵（登錄表 params 有 tx_height）。
    這種特徵只能對「未旋轉」的輸入算（規則 1 的「下一列」綁原始陣列方向），之後才能做 D4。"""
    return ((fparams.get("tx_z_mode") or "const") != "const" and "tx_height" in ALL_FEATURES[name].params)


def uses_txz_cheap(name: str, fparams: dict) -> bool:
    """這個特徵的數值會受 tx_z_cheap 影響嗎：tx_z_cheap 開啟（此時 tx_z_mode 一定不是 const），而且是用 z_tx 的便宜特徵
    （``features.CHEAP_Z_FEATURES``）。這種特徵在 D4 增強之後現算時，要用 ``Batch.tx_zfloor``（原始方向的純量）而不是旋轉後的鄰居。"""
    return bool(fparams.get("tx_z_cheap")) and name in CHEAP_Z_FEATURES


def feature_params(name: str, fparams: dict) -> dict:
    """這個特徵會用到的參數值（登錄表 ``params``）。值取自 ctx.fparams；沒設的是 None（= 程式裡的預設，已含在 code_sig）。"""
    spec = ALL_FEATURES[name]
    if spec.cost == "ray" and not spec.params:
        raise CacheError(f"特徵 {name} 標成 cost=ray 卻沒有列 params（會讓快取檔名漏掉參數）")
    out = {}
    for k in sorted(spec.params):
        v = fparams.get(k)
        out[k] = list(v) if isinstance(v, (list, tuple)) else v
    # 發射端高度規則：只有非預設（tx_z_mode != const）且這個特徵用得到發射端高度（params 有 tx_height，即所有射線核心特徵）時才進鍵；
    # 預設時 params（也就是 meta 與簽章）和加入這個欄位之前逐位元相同，舊的快取檔名不變。
    if uses_txz(name, fparams):
        out["tx_z_mode"] = fparams["tx_z_mode"]
        z = fparams.get("tx_z_const")
        out["tx_z_const"] = 3.0 if z is None else float(z)
    # tx_z_cheap：只有開啟且這個特徵是用 z_tx 的便宜特徵才進鍵（便宜特徵目前不進磁碟快取，這裡是防禦；sharedfeat 的鍵對便宜特徵用完整
    # feature_params，本來就含 tx_z_cheap）。射線核心特徵的鍵不受它影響：開關 tx_z_cheap 不會讓既有的磁碟快取失效。
    if uses_txz_cheap(name, fparams):
        out["tx_z_cheap"] = True
        out["tx_z_mode"] = fparams["tx_z_mode"]
        z = fparams.get("tx_z_const")
        out["tx_z_const"] = 3.0 if z is None else float(z)
    return out


# ----------------------------------------------------------------------------- 量化
# 每個通道的量化範圍 (lo, hi) 或 (lo, hi, step)：有 step 時用該步長（零點取整數），範圍 = [lo, lo + 255 * step]。
# 範圍依據：特徵程式裡的截斷範圍（features.py／features_extra.py），再參考官方驗證集 400 筆的實際分布
# （開發筆記（未公開））把「截斷範圍遠大於實際值」的通道收窄，避免 8 位元的步長相對通道標準差太粗；
# 超出範圍的值截斷到邊界。二值特徵（los）本來就是 uint8，不在表裡。沒列在表裡的非二值特徵一律不量化（維持 float16）。
QUANT_SPECS = {
    "clearance": [(-1.0, 1.0)],                                         # 程式截斷 [-1, 1]
    "horizon_margin": [(-1.0, 1.0)],                                    # 程式截斷 [-1, 1]
    "profile_gap": [(-1.0, 1.5), (0.0, 1.0), (0.0, 1.0)],               # 截斷 [-2,2]、位置 [0,1]（k/255，n_samples=256 時剛好是格點）、[0,2]
    "eff_height": [(-1.0, 1.5), (-1.5, 1.5), (0.0, 1.0), (-1.0, 0.5), (0.0, 1.5)],   # 截斷 [-2,2]、[-2,2]、[0,1]、[-1,?]、[0,2]
    "obst_count_raw": [(0.0, 4.0, 1.0 / 64)],                           # 值是 k/4（k=0..8），步長 1/64 時每個值都精確
    "cross_angle": [(0.0, 1.0)] * 6,                                    # 沒穿越 = 0（精確）；有穿越 1 + 0.3·log10(sin) ∈ [0.1, 1]，步長 1/255 ≈ sin 的 3%
    "rx_facet": [(-1.0, 1.0), (-1.0, 1.0)],                             # 程式截斷 [-1, 1]
    "covis_far": [(0.0, 1.0), (0.0, 1.0)],                              # 比例 0–1
    "covis_far3": [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],                 # 比例 0–1
    "covis_bin": [(0.0, 1.0)] * 6,                                      # 比例 0–1
    "covis_bin2": [(0.0, 1.0)] * 12,                                    # 比例 0–1
    # S22／S23：每個通道 = 整環面積的比例，各環各距離箱的兩個朝向（鏡面）箱加總 <= 1，所以 (0, 1) 是硬上限（不是從資料挑的）：
    # 步長 1/255，最大捨入誤差 1/510 = 0.00196（和 S22 事後檢驗的 _q8 同一個量化）。0 精確落在格點上（沒有取樣點／全暗的像素還原後仍是 0）。
    "covis_ring3bin": [(0.0, 1.0)] * 18,
    "covis_ds3r": [(0.0, 1.0)] * 18,                                    # 鏡面箱（半向量門檻計數）
}
# cache_quant=uint8_sel 時才量化的特徵（逐特徵白名單）。目的：只讓新的三環 covis 特徵用 uint8，其他特徵（clearance、clearance_fine、covis_far、
# covis_bin2、cross_angle……）維持 float16——它們的快取檔名與簽章和 cache_quant=none 逐位元相同（不會觸發重建）；
# 全域 uint8 會量化所有 QUANT_SPECS 裡的特徵（clearance.0 的值集中在 0.04、範圍卻是 [-1, 1]，誤差過大，開發筆記（未公開））。
# 白名單裡的特徵必須在 QUANT_SPECS 裡有自己的範圍（模組載入時檢查）。
QUANT_SELECT = ("covis_ring3bin", "covis_ds3r")
assert all(n in QUANT_SPECS for n in QUANT_SELECT), "QUANT_SELECT 的特徵要有 QUANT_SPECS"


def affine_params(spec: tuple) -> tuple:
    """(lo, hi[, step]) -> (scale, zero)：x ≈ (q - zero) * scale，q 為 0..255，zero 是整數（x=0 精確落在格點上）。
    沒給 step 時 scale 取剛好蓋住 [lo, hi] 的最小值。"""
    lo, hi = float(spec[0]), float(spec[1])
    if len(spec) > 2:
        scale = float(spec[2])
        zero = int(round(-lo / scale))
    else:
        s0 = (hi - lo) / 255.0
        zero = int(min(255, max(0, round(-lo / s0))))
        cand = []
        if zero > 0 and lo < 0:
            cand.append(-lo / zero)
        if zero < 255 and hi > 0:
            cand.append(hi / (255 - zero))
        scale = max(cand) if cand else s0
    return float(scale), int(zero)


def quant_mode_for(name: str, quant: str) -> str:
    """這個特徵實際用的量化模式：只有「quant=uint8、非二值、在 QUANT_SPECS 裡」或「quant=uint8_sel 且在 QUANT_SELECT 白名單裡」才量化，其餘照舊。
    uint8_sel 量化的特徵，meta 與 uint8 時逐位元相同（mode 都記 uint8），所以兩種設定下這個特徵共用同一個快取檔。"""
    if quant == QUANT_UINT8 and not ALL_FEATURES[name].binary and name in QUANT_SPECS:
        return QUANT_UINT8
    if quant == QUANT_UINT8_SEL and name in QUANT_SELECT and not ALL_FEATURES[name].binary and name in QUANT_SPECS:
        return QUANT_UINT8
    return QUANT_NONE


def quant_table(name: str) -> tuple:
    """(scale (C,), zero (C,)) float64／int64。QUANT_SPECS 的通道數必須和登錄表一致。"""
    specs = QUANT_SPECS[name]
    if len(specs) != ALL_FEATURES[name].channels:
        raise CacheError(f"QUANT_SPECS[{name}] 有 {len(specs)} 個通道，登錄表是 {ALL_FEATURES[name].channels}")
    ps = [affine_params(sp) for sp in specs]
    return np.array([p[0] for p in ps], dtype=np.float64), np.array([p[1] for p in ps], dtype=np.int64)


def quantize(x: torch.Tensor, name: str) -> torch.Tensor:
    """(B, C, H, W) 浮點 -> uint8（截斷到可表示範圍、四捨五入）。"""
    scale, zero = quant_table(name)
    sc = torch.tensor(scale, dtype=torch.float32, device=x.device)[None, :, None, None]
    zr = torch.tensor(zero, dtype=torch.float32, device=x.device)[None, :, None, None]
    return torch.round(x.float() / sc + zr).clamp_(0, 255).to(torch.uint8)


def dequant_lut(name: str) -> np.ndarray:
    """(C, 256) float16：q -> 還原值（用 float32 算 (q - zero) * scale 再轉 float16）。"""
    scale, zero = quant_table(name)
    q = np.arange(256, dtype=np.float32)[None, :]
    return ((q - zero[:, None].astype(np.float32)) * scale[:, None].astype(np.float32)).astype(np.float16)


def quant_clip_count(x: torch.Tensor, name: str) -> int:
    """x 裡超出可表示範圍（超過半個步長）而被截斷的值個數（建檔 log 用）。"""
    scale, zero = quant_table(name)
    sc = torch.tensor(scale, dtype=torch.float32, device=x.device)[None, :, None, None]
    zr = torch.tensor(zero, dtype=torch.float32, device=x.device)[None, :, None, None]
    r = x.float() / sc + zr
    return int(((r < -0.5) | (r > 255.5)).sum().item())


_LUT_T: dict = {}


def dequant_torch(q: torch.Tensor, name: str) -> torch.Tensor:
    """uint8 (B, C, H, W) -> float32：和 ``DiskFeatures.read`` 同一張查表（float16 的值再轉 float32），逐位元相同。"""
    key = (name, q.device)
    if key not in _LUT_T:
        _LUT_T[key] = torch.from_numpy(dequant_lut(name)).to(q.device).reshape(-1)       # (C*256,) float16
    c = q.shape[1]
    base = (torch.arange(c, device=q.device, dtype=torch.long) * 256).view(1, c, 1, 1)
    return _LUT_T[key][q.long() + base].float()


def roundtrip(x: torch.Tensor, names, quant: str) -> torch.Tensor:
    """現算特徵版的「量化 -> 查表還原」：x 是 (B, sum(channels), H, W) float32，通道依 names 串接；回傳新的 float32 張量。
    quant=none（或沒有可量化的特徵）時原樣回傳同一個物件（不複製、逐位元不變）。
    cache_quant=uint8 時，所有不經磁碟快取的特徵路徑（訓練／評估沒建快取、GPU／記憶體快取、evaluate、infer）都走這裡，
    讓模型在每條路徑看到的輸入與快取路徑讀出的值相同（同一個 quantize 與同一張查表）。"""
    names = list(names)
    todo = [nm for nm in names if quant_mode_for(nm, quant) == QUANT_UINT8]
    if not todo:
        return x
    offs = feature_offsets(names)
    out = x.clone()
    for nm in todo:
        o, c = offs[nm], ALL_FEATURES[nm].channels
        out[:, o:o + c] = dequant_torch(quantize(x[:, o:o + c], nm), nm)
    return out


def disk_dtype(name: str, quant: str = QUANT_NONE) -> np.dtype:
    if ALL_FEATURES[name].binary or quant_mode_for(name, quant) == QUANT_UINT8:
        return np.dtype(np.uint8)
    return np.dtype(np.float16)


def feature_meta(name: str, fparams: dict, n: int, hw: tuple, fingerprint: str, quant: str = QUANT_NONE) -> dict:
    c = ALL_FEATURES[name].channels
    meta = {"version": CACHE_VERSION, "feature": name, "shape": [int(n), int(c), int(hw[0]), int(hw[1])],
            "dtype": disk_dtype(name, quant).name, "params": feature_params(name, fparams), "code_sig": code_sig(),
            "fingerprint": fingerprint}
    if feature_code_sig(name) is not None:               # 其他特徵不加這一欄：meta 與簽章和舊版逐位元相同
        meta["feature_sig"] = feature_code_sig(name)
    if quant_mode_for(name, quant) == QUANT_UINT8:       # 沒量化的特徵不加這一欄：meta 與簽章和舊版逐位元相同
        scale, zero = quant_table(name)
        meta["quant"] = {"mode": QUANT_UINT8, "scale": [float(v) for v in scale], "zero": [int(v) for v in zero]}
    return meta


def meta_sig(meta: dict) -> str:
    return hashlib.sha1(json.dumps(meta, sort_keys=True, default=float).encode()).hexdigest()[:10]


def expensive(name: str) -> bool:
    return ALL_FEATURES[name].cost == "ray"


def cacheable_names(features, train: bool, with_los: bool = False) -> list:
    """features 裡要放進磁碟快取的特徵（去重、依出現順序）。train=True 時只有 D4 純量場可以（快取後要做 D4）；
    評估子集不增強，所有貴的都可以。with_los：評估要用 LOS 圖做分組，沒在清單裡就另外加 ``los``。"""
    out = [n for n in dict.fromkeys(features)
           if expensive(n) and (ALL_FEATURES[n].d4_scalar or not train)]
    if with_los and "los" not in out:
        out.append("los")
    return out


def disk_bytes(names, n: int, hw: tuple, quant: str = QUANT_NONE) -> int:
    return sum(int(n) * ALL_FEATURES[nm].channels * int(hw[0]) * int(hw[1]) * disk_dtype(nm, quant).itemsize for nm in names)


def file_matches_quant(npy_path, quant: str) -> bool:
    """旁邊的 json 紀錄的量化模式是不是和 quant 對得上（算「已存在、不必再佔空間」的檔案時用；讀不到就當不符）。"""
    try:
        meta = json.loads(Path(npy_path).with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return meta.get("quant", {}).get("mode", QUANT_NONE) == quant_mode_for(meta.get("feature", ""), quant) \
        if meta.get("feature") in ALL_FEATURES else False


def free_bytes(path) -> int:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


# ============================================================================ 一個子集的快取
class DiskFeatures:
    """一個子集（固定的列號陣列）的磁碟特徵快取。``read(pos)``：依子集內的位置取出 (B, C, H, W) float16。
    C = ``names`` 各特徵通道數的總和（依 names 的順序）。quant=uint8 時，量化過的特徵讀出後用查表還原成 float16。
    ``stats``：累計的讀取次數、秒數、檔案位元組數（讀取執行緒用，訓練迴圈每個 epoch 取差值印 log）。"""

    kind = "disk"

    def __init__(self, directory, names, paths: dict, n: int, hw: tuple, quant: str = QUANT_NONE):
        self.dir = Path(directory)
        self.names = list(names)
        self.paths = dict(paths)
        self.n, self.hw = int(n), tuple(hw)
        self.quant = quant
        self.offsets = feature_offsets(self.names)
        self.channels = sum(ALL_FEATURES[nm].channels for nm in self.names)
        self._mm = {nm: np.load(self.paths[nm], mmap_mode="r") for nm in self.names}
        self._lut = {nm: dequant_lut(nm) for nm in self.names if quant_mode_for(nm, quant) == QUANT_UINT8}
        self.sample_bytes = disk_bytes(self.names, 1, self.hw, quant)
        self._fd: dict = {}
        self._lock = threading.Lock()                      # stats 與 fd 字典可能被多條讀檔執行緒同時更新
        self._probe_ok = _LIBC is not None
        self._probe_name = max(self.names, key=lambda nm: ALL_FEATURES[nm].channels * self._mm[nm].dtype.itemsize)
        self.stats = {"calls": 0, "seconds": 0.0, "bytes": 0, "samples": 0, "probe_n": 0, "probe_hit": 0}

    @property
    def nbytes(self) -> int:
        return disk_bytes(self.names, self.n, self.hw, self.quant)

    def file_bytes(self) -> int:
        """實際檔案大小的總和（位元組）。"""
        return sum(os.path.getsize(p) for p in self.paths.values())

    def read(self, pos) -> torch.Tensor:
        """依位置取樣本。先排序索引再取（檔案內讀取順序遞增），取完還原成呼叫端的順序。"""
        t0 = time.perf_counter()
        pos = np.asarray(pos, dtype=np.int64)
        order = np.argsort(pos, kind="stable")
        sp = pos[order]
        hit, probed = self._probe(sp)
        out = np.empty((pos.size, self.channels, *self.hw), dtype=np.float16)
        for nm in self.names:
            o = self.offsets[nm]
            c = ALL_FEATURES[nm].channels
            if nm in self._lut:                                  # uint8 量化：逐通道查表還原成 float16
                q = self._mm[nm][sp]
                tmp = np.empty(q.shape, dtype=np.float16)
                lut = self._lut[nm]
                for ci in range(c):
                    np.take(lut[ci], q[:, ci], out=tmp[:, ci])
                out[order, o:o + c] = tmp
            else:
                out[order, o:o + c] = self._mm[nm][sp]          # uint8 的 los 在這裡轉成 float16（0／1 可精確表示）
        dt = time.perf_counter() - t0
        with self._lock:
            st = self.stats
            st["calls"] += 1
            st["samples"] += int(pos.size)
            st["bytes"] += int(pos.size) * self.sample_bytes
            st["seconds"] += dt
            st["probe_n"] += probed
            st["probe_hit"] += hit
        return torch.from_numpy(out)

    def _probe(self, sp) -> tuple:
        """讀之前量「預讀命中率」：對最大的那個快取檔，每個樣本的第一頁與最後一頁用 ``mincore`` 查有沒有已經在 page cache
        （不會觸發磁碟 I/O、不會把頁面讀進來）；兩頁都在才算命中。回傳 (命中數, 探測數)；平台不支援就 (0, 0) 並永久關掉。"""
        if not self._probe_ok:
            return 0, 0
        try:
            nm = self._probe_name
            mm = self._mm[nm]
            rec = int(np.prod(mm.shape[1:])) * mm.dtype.itemsize
            base = int(mm.ctypes.data)
            vec = (ctypes.c_ubyte * 1)()
            hit = 0
            for p in sp:
                ok = True
                for off in (int(p) * rec, int(p) * rec + rec - 1):
                    page = (base + off) & ~(_PAGE - 1)
                    if _LIBC.mincore(ctypes.c_void_p(page), ctypes.c_size_t(_PAGE), vec) != 0 or not (vec[0] & 1):
                        ok = False
                        break
                hit += int(ok)
            return hit, int(len(sp))
        except Exception:      # noqa: BLE001 - 沒有 libc／不支援：關掉探測，不影響讀檔
            self._probe_ok = False
            return 0, 0

    def advise(self, pos) -> int:
        """對 pos 這些樣本在每個快取檔裡的區段下 ``posix_fadvise(WILLNEED)``（連續的位置合併成一段），讓核心非同步預讀。
        回傳下了幾次提示（沒有 posix_fadvise 的平台回 0）。只影響讀檔時機，不影響讀到的值。"""
        if not hasattr(os, "posix_fadvise"):
            return 0
        u = np.unique(np.asarray(pos, dtype=np.int64))
        if u.size == 0:
            return 0
        brk = np.nonzero(np.diff(u) > 1)[0] + 1
        starts, ends = np.concatenate([[0], brk]), np.concatenate([brk, [u.size]])
        runs = [(int(u[a]), int(u[b - 1]) + 1) for a, b in zip(starts, ends)]
        n_calls = 0
        for nm in self.names:
            mm = self._mm[nm]
            rec = int(np.prod(mm.shape[1:])) * mm.dtype.itemsize
            with self._lock:
                fd = self._fd.get(nm)
                if fd is None:
                    fd = self._fd[nm] = os.open(self.paths[nm], os.O_RDONLY)
            for a, b in runs:
                try:
                    os.posix_fadvise(fd, int(mm.offset) + a * rec, (b - a) * rec, os.POSIX_FADV_WILLNEED)
                    n_calls += 1
                except OSError:
                    return n_calls
        return n_calls

    def close(self) -> None:
        self._mm.clear()
        for fd in self._fd.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fd.clear()


class ConcatDiskFeatures(DiskFeatures):
    """幾個 ``DiskFeatures`` 依序接成一個（對應 ``engine.ConcatData`` 的位置：part 0 的 n 個、接著 part 1 的 …）。
    繼承 ``DiskFeatures`` 只是為了讓 ``isinstance(cache, DiskFeatures)`` 的地方（引擎、訓練迴圈）照常走磁碟快取的路；
    不呼叫父類別的 ``__init__``（沒有自己的檔案）。各部分的特徵清單、解析度、量化方式必須相同。
    ``read`` 與 ``advise`` 依位置分給各部分再還原成呼叫端的順序；``stats`` 是各部分的加總。"""

    def __init__(self, parts):
        parts = list(parts)
        if not parts:
            raise ValueError("ConcatDiskFeatures 至少要一個部分")
        p0 = parts[0]
        for p in parts[1:]:
            if p.names != p0.names or p.hw != p0.hw or p.quant != p0.quant:
                raise CacheError("ConcatDiskFeatures 的各部分特徵清單／解析度／量化方式不同")
        self.parts = parts
        self.dir, self.paths = p0.dir, dict(p0.paths)         # prewarm 等用單一子集的地方請改對 parts 逐一做
        self.names, self.hw, self.quant = list(p0.names), p0.hw, p0.quant
        self.offsets, self.channels, self.sample_bytes = p0.offsets, p0.channels, p0.sample_bytes
        self.bounds = np.concatenate([[0], np.cumsum([p.n for p in parts])]).astype(np.int64)
        self.n = int(self.bounds[-1])
        self._fd, self._lock, self._probe_ok = {}, threading.Lock(), False

    @property
    def stats(self) -> dict:
        tot: dict = {}
        for p in self.parts:
            with p._lock:
                for k, v in p.stats.items():
                    tot[k] = tot.get(k, 0) + v
        return tot

    @property
    def nbytes(self) -> int:
        return sum(p.nbytes for p in self.parts)

    def file_bytes(self) -> int:
        return sum(p.file_bytes() for p in self.parts)

    def _split(self, pos):
        pos = np.asarray(pos, dtype=np.int64).reshape(-1)
        if pos.size and (pos.min() < 0 or pos.max() >= self.n):
            raise IndexError("位置超出範圍")
        which = np.searchsorted(self.bounds, pos, side="right") - 1
        for i in range(len(self.parts)):
            sel = np.nonzero(which == i)[0]
            if sel.size:
                yield i, pos[sel] - self.bounds[i], sel

    def read(self, pos) -> torch.Tensor:
        pos = np.asarray(pos, dtype=np.int64).reshape(-1)
        out = torch.empty((pos.size, self.channels, *self.hw), dtype=torch.float16)
        for i, local, sel in self._split(pos):
            out[torch.as_tensor(sel)] = self.parts[i].read(local)
        return out

    def advise(self, pos) -> int:
        return sum(self.parts[i].advise(local) for i, local, _ in self._split(pos))

    def close(self) -> None:
        for p in self.parts:
            p.close()


# ============================================================================ 記憶體與預熱（量測用）
def meminfo() -> dict:
    """/proc/meminfo 的欄位（位元組）。讀不到回空 dict。"""
    out = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                k, _, v = line.partition(":")
                parts = v.split()
                if parts:
                    out[k.strip()] = int(parts[0]) * (1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1)
    except OSError:
        pass
    return out


def cgroup_memory() -> dict:
    """容器的記憶體上限與目前用量（cgroup v2 的 memory.max／memory.current／memory.stat 的 file，或 v1 的對應檔）。找不到回空 dict。"""
    out = {}
    for lim, cur, stat in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat"),
                           ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes",
                            "/sys/fs/cgroup/memory/memory.stat")):
        try:
            v = Path(lim).read_text().strip()
            out["limit"] = None if v == "max" else int(v)
            out["current"] = int(Path(cur).read_text().strip())
            for line in Path(stat).read_text().splitlines():
                k, _, val = line.partition(" ")
                if k in ("file", "cache", "total_cache"):
                    out["file"] = int(val)
                    break
            return out
        except (OSError, ValueError):
            continue
    return out


def mem_line(tag: str = "") -> str:
    """一行記憶體狀態（給 log）：/proc/meminfo 的 MemTotal／MemAvailable／Cached，加 cgroup 上限與用量（有的話）。"""
    m = meminfo()
    g = lambda k: f"{m[k] / 2 ** 30:.2f} GiB" if k in m else "找不到"       # noqa: E731
    s = f"[mem]{(' ' + tag) if tag else ''} MemTotal {g('MemTotal')}｜MemAvailable {g('MemAvailable')}｜Cached {g('Cached')}"
    c = cgroup_memory()
    if c:
        lim = "無上限" if c.get("limit") is None or c["limit"] > 2 ** 60 else f"{c['limit'] / 2 ** 30:.2f} GiB"
        s += f"｜cgroup 上限 {lim}、用量 {c['current'] / 2 ** 30:.2f} GiB" + (
            f"（其中檔案快取 {c['file'] / 2 ** 30:.2f} GiB）" if "file" in c else "")
    return s


PREWARM_CHUNK = 16 * 2 ** 20            # 循序讀的區塊大小
PREWARM_MEM_FRAC = 0.6                  # 快取檔總大小超過（記憶體上限 × 這個比例）就不預熱：放不進 page cache 讀了也會被擠掉
PREWARM_MARK_MAX_AGE_S = 6 * 3600.0     # 預熱標記檔多久內有效


def _boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return "unknown"


def prewarm(cache: "DiskFeatures", log: Callable = print, label: str = "") -> dict:
    """把快取檔循序讀一遍，帶進 page cache（循序讀比訓練時的隨機讀快很多）。回傳 {"skipped": 原因 或 None, "bytes", "seconds"}。

    - 檔案總大小超過（MemTotal 與 cgroup 上限取小）× ``PREWARM_MEM_FRAC`` 就跳過（放不進，白讀）。
    - 同一個資料夾用 flock 排隊：兩個程序共用同一份檔時，先搶到的讀，後到的等它讀完，看到標記檔（同一次開機、6 小時內）就不再讀。
    """
    paths = [cache.paths[nm] for nm in cache.names]
    total = sum(os.path.getsize(p) for p in paths)
    m, c = meminfo(), cgroup_memory()
    caps = [v for v in (m.get("MemTotal"), c.get("limit") if c.get("limit") and c["limit"] < 2 ** 60 else None) if v]
    cap = min(caps) if caps else None
    tag = f"[prewarm]{(' ' + label) if label else ''}"
    if cap is not None and total > cap * PREWARM_MEM_FRAC:
        why = (f"檔案 {_fmt_gb(total)} > 記憶體上限 {_fmt_gb(cap)} × {PREWARM_MEM_FRAC}，放不進 page cache，不預熱")
        log(f"{tag} 跳過：{why}")
        return {"skipped": why, "bytes": 0, "seconds": 0.0}
    h = hashlib.sha1("|".join(f"{p.name}:{os.path.getsize(p)}" for p in paths).encode()).hexdigest()[:10]
    mark = cache.dir / f"prewarm.{h}.done"
    lock_fd = os.open(cache.dir / f"prewarm.{h}.lock", os.O_CREAT | os.O_RDWR, 0o644)
    try:
        t_lock = time.time()
        fcntl.flock(lock_fd, fcntl.LOCK_EX)                      # 有別的程序在讀就等它
        if time.time() - t_lock > 1.0:
            log(f"{tag} 等另一個程序預熱，等了 {time.time() - t_lock:.1f} 秒")
        try:
            if mark.read_text().strip() == _boot_id() and time.time() - mark.stat().st_mtime < PREWARM_MARK_MAX_AGE_S:
                log(f"{tag} 跳過：另一個程序已預熱過同一份檔案（標記檔 {mark.name}）")
                return {"skipped": "已由另一個程序預熱", "bytes": 0, "seconds": 0.0}
        except OSError:
            pass
        buf = bytearray(PREWARM_CHUNK)
        mv = memoryview(buf)
        t0, done, last = time.time(), 0, time.time()
        log(f"{tag} 開始循序讀 {len(paths)} 個檔，共 {_fmt_gb(total)}；{mem_line()}")
        for p in paths:
            with open(p, "rb", buffering=0) as f:
                try:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
                except (AttributeError, OSError):
                    pass
                while True:
                    k = f.readinto(mv)
                    if not k:
                        break
                    done += k
                    now = time.time()
                    if now - last >= 30:
                        last = now
                        log(f"{tag} {_fmt_gb(done)}/{_fmt_gb(total)}（{done / 2 ** 20 / max(now - t0, 1e-9):.0f} MiB/s）")
        dt = time.time() - t0
        try:
            mark.write_text(_boot_id())
        except OSError:
            pass
        log(f"{tag} 完成：讀了 {_fmt_gb(done)}，花 {dt:.1f} 秒，{done / 2 ** 20 / max(dt, 1e-9):.0f} MiB/s；{mem_line()}")
        return {"skipped": None, "bytes": done, "seconds": dt}
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


# ============================================================================ 驗證、鎖、建立
def _valid(path: Path, meta: dict) -> bool:
    jp = path.with_suffix(".json")
    try:
        if not path.exists() or not jp.exists():
            return False
        if json.loads(jp.read_text(encoding="utf-8")) != json.loads(json.dumps(meta, default=float)):
            return False
        a = np.load(path, mmap_mode="r")
        ok = list(a.shape) == meta["shape"] and a.dtype.name == meta["dtype"]
        del a
        return ok
    except Exception:      # noqa: BLE001 - 壞檔、讀到一半的 json 都當成無效，重建
        return False


def _try_lock(lock_path: Path) -> Optional[int]:
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        return None


def _unlock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _write_progress(fd: int, text: str) -> None:
    os.ftruncate(fd, 0)
    os.pwrite(fd, text.encode(), 0)            # 也會更新鎖檔的 mtime（等待者用它判斷對方還活著）


def _read_progress(lock_path: Path) -> tuple:
    try:
        st = lock_path.stat()
        return lock_path.read_text(encoding="utf-8").strip(), st.st_mtime
    except OSError:
        return "", 0.0


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _clean_stale_tmp(path: Path) -> None:
    for t in glob.glob(f"{path}.tmp.*"):
        try:
            pid = int(t.rsplit(".", 1)[1])
        except ValueError:
            continue
        if pid != os.getpid() and not _pid_alive(pid):
            try:
                os.remove(t)
            except OSError:
                pass


def _fmt_gb(b: float) -> str:
    return f"{b / 2 ** 30:.2f} GB"


def ensure_features(cache_dir, key: str, names, fparams: dict, n: int, hw: tuple, fingerprint: str,
                    batches: Callable, compute: Callable, bs: int, label: str = "", log: Callable = print,
                    timeout_s: Optional[float] = None, quant: str = QUANT_NONE) -> DiskFeatures:
    """確保 names 的每個特徵檔都存在且有效（缺的就建），回傳可讀取的 ``DiskFeatures``。

    batches(bs) -> 依序產生整個子集的批次（每批 <= bs 個樣本，順序 = 子集內位置 0..n-1）的迭代器。
    compute(batch, names) -> (B, C_total, H, W) float32，通道依 names 串接。
    """
    names = list(dict.fromkeys(names))
    timeout_s = float(os.environ.get("LP27_CACHE_WAIT_TIMEOUT_S", WAIT_TIMEOUT_S)) if timeout_s is None else timeout_s
    report_s = float(os.environ.get("LP27_CACHE_WAIT_REPORT_S", WAIT_REPORT_S))
    d = Path(cache_dir) / key
    d.mkdir(parents=True, exist_ok=True)
    metas = {nm: feature_meta(nm, fparams, n, hw, fingerprint, quant) for nm in names}
    paths = {nm: d / f"{nm}.{meta_sig(metas[nm])}.npy" for nm in names}
    pending = [nm for nm in names if not _valid(paths[nm], metas[nm])]
    t_wait0 = time.time()
    last_report = t_wait0
    while pending:
        got: dict = {}                                            # 這一輪搶到鎖、要自己建的特徵 -> fd
        for nm in list(pending):
            fd = _try_lock(paths[nm].with_suffix(".lock"))
            if fd is None:
                continue
            if _valid(paths[nm], metas[nm]):                      # 搶到鎖時發現別人剛建好
                _unlock(fd)
                pending.remove(nm)
            else:
                got[nm] = fd
        if got:
            try:
                _build_group(list(got), got, paths, metas, n, hw, batches, compute, bs, label, log, quant)
            finally:
                for fd in got.values():
                    _unlock(fd)
            pending = [nm for nm in pending if nm not in got]
            t_wait0 = last_report = time.time()
            continue
        if not pending:
            break
        # 全部都被另一個程序鎖著：等。對方死掉的話鎖會自動釋放，下一輪就換自己建。
        time.sleep(0.5)
        now = time.time()
        progress = [_read_progress(paths[nm].with_suffix(".lock")) for nm in pending]
        newest = max([t_wait0] + [mt for _, mt in progress])
        if now - newest > timeout_s:
            raise CacheError(f"[cache] 等 {pending}（{label}）超過 {timeout_s / 60:.0f} 分鐘，對方一直沒有進度；"
                             f"鎖檔 {paths[pending[0]].with_suffix('.lock')}。確認另一個程序還活著，或刪掉 {d} 後重跑")
        if now - last_report >= report_s:
            last_report = now
            txt = "；".join(f"{nm} {p[0] or '（對方還沒回報進度）'}" for nm, p in zip(pending, progress))
            log(f"[cache] {label}：等另一個程序建立 {pending}（已等 {(now - t_wait0) / 60:.1f} 分鐘）{txt}")
    return DiskFeatures(d, names, paths, n, hw, quant)


def _build_group(names, locks: dict, paths: dict, metas: dict, n: int, hw: tuple, batches: Callable,
                 compute: Callable, bs: int, label: str, log: Callable, quant: str = QUANT_NONE) -> None:
    """一趟算完 names（射線核心共用）、分別寫成各自的 memmap。已持有每個檔的鎖。"""
    pid = os.getpid()
    tmps = {nm: Path(f"{paths[nm]}.tmp.{pid}") for nm in names}
    for nm in names:
        _clean_stale_tmp(paths[nm])
    offs = feature_offsets(names)
    mms = {}
    t0 = time.time()
    try:
        for nm in names:
            mms[nm] = np.lib.format.open_memmap(tmps[nm], mode="w+", dtype=disk_dtype(nm, quant), shape=tuple(metas[nm]["shape"]))
        total_b = disk_bytes(names, n, hw, quant)
        clipped = {nm: 0 for nm in names}
        log(f"[cache] {label}：建立 {names}（{n} 個樣本，cache_quant={quant}，預計 {_fmt_gb(total_b)}）…")
        s, last = 0, t0
        for batch in batches(bs):
            x = compute(batch, names)
            e = s + x.shape[0]
            if e > n:
                raise CacheError("批次數超過子集大小（批次迭代器和 n 對不上）")
            for nm in names:
                o, c = offs[nm], ALL_FEATURES[nm].channels
                xs = x[:, o:o + c]
                if ALL_FEATURES[nm].binary:
                    if bool(((xs != 0) & (xs != 1)).any()):
                        raise CacheError(f"特徵 {nm} 標成 binary 但出現非 0／1 的值")
                    arr = xs.to(torch.uint8)
                elif quant_mode_for(nm, quant) == QUANT_UINT8:
                    if not bool(torch.isfinite(xs).all()):
                        raise CacheError(f"特徵 {nm} 量化前有 NaN/Inf")
                    clipped[nm] += quant_clip_count(xs, nm)
                    arr = quantize(xs, nm)
                else:
                    arr = xs.to(torch.float16)
                    if not bool(torch.isfinite(arr).all()):
                        raise CacheError(f"特徵 {nm} 轉成 float16 後有 NaN/Inf（原值超出 float16 範圍或本來就是 NaN）")
                mms[nm][s:e] = arr.cpu().numpy()
            s = e
            now = time.time()
            for fd in locks.values():
                _write_progress(fd, f"{s}/{n}")
            if now - last >= 60:
                last = now
                log(f"[cache] {label}：{s}/{n}（{now - t0:.0f} 秒）")
        if s != n:
            raise CacheError(f"建立 {names} 只算了 {s}/{n} 個樣本")
        for nm in names:
            mms[nm].flush()
        mms.clear()
        for nm in names:                                           # 先寫旁邊的紀錄，最後才改名：正式檔名出現 = 完整
            jp = paths[nm].with_suffix(".json")
            jt = Path(f"{jp}.tmp.{pid}")
            jt.write_text(json.dumps(metas[nm], default=float), encoding="utf-8")
            os.replace(jt, jp)
            os.replace(tmps[nm], paths[nm])
        for nm in names:
            if clipped[nm]:
                frac = clipped[nm] / (n * ALL_FEATURES[nm].channels * hw[0] * hw[1])
                log(f"[cache] {label}：量化截斷 {nm}：{clipped[nm]} 個值（{frac:.2e}）超出量化範圍被截斷"
                    + ("（超過警戒線，檢查 QUANT_SPECS）" if frac > CLIP_WARN_FRAC else ""))
        sizes = {nm: paths[nm].stat().st_size for nm in names}
        log(f"[cache] {label}：建好 {names}，花了 {time.time() - t0:.1f} 秒；檔案 "
            + "、".join(f"{nm} {_fmt_gb(sz)}" for nm, sz in sizes.items()) + f"（共 {_fmt_gb(sum(sizes.values()))}）")
    except BaseException:
        mms.clear()
        for t in tmps.values():
            try:
                os.remove(t)
            except OSError:
                pass
        raise


def build_batch_size(fparams: dict, device_type: str) -> int:
    """建檔每批樣本數：射線核心的暫存記憶體 ≈ 批次 × chunk × 取樣點數 × 4 位元組 × 約 10 個暫存張量；
    預算 ``BUILD_MEM_BUDGET``，最多 32。chunk 用特徵程式的預設（CUDA 8192、CPU 1024），不調大。"""
    chunk = fparams.get("chunk") or (8192 if device_type == "cuda" else 1024)
    k = int(fparams.get("n_samples") or 256)
    per_sample = int(chunk) * k * 4 * 10
    return int(max(1, min(BUILD_BATCH_MAX, BUILD_MEM_BUDGET // per_sample)))
