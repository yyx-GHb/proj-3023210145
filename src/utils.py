"""公共工具：数据加载、距离计算、街道网络采样与绘图风格。

坐标说明：HistData 文档给出 (x, y) 坐标单位为 100 米（原图比例约 1:2000），
本模块统一换算为米。
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
for _d in (FIG, TAB):
    _d.mkdir(parents=True, exist_ok=True)

UNIT_M = 100.0  # 1 个坐标单位 = 100 米

plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

PALETTE = {
    "death": "#b2182b",
    "street": "#bdbdbd",
    "pump": "#2166ac",
    "broad": "#d6604d",
    "accent": "#4393c3",
    "gray": "#7f7f7f",
}


def load_data():
    """读取预处理后的 CSV。"""
    deaths = pd.read_csv(PROCESSED / "deaths.csv")
    deaths2 = pd.read_csv(PROCESSED / "deaths2.csv")
    pumps = pd.read_csv(PROCESSED / "pumps.csv")
    streets = pd.read_csv(PROCESSED / "streets.csv")
    dates = pd.read_csv(PROCESSED / "dates.csv", parse_dates=["date"])
    return deaths, deaths2, pumps, streets, dates


def euclid_m(x1, y1, x2, y2):
    """两点间距离（米）。"""
    return np.hypot(x1 - x2, y1 - y2) * UNIT_M


def distance_to_pumps(deaths: pd.DataFrame, pumps: pd.DataFrame) -> pd.DataFrame:
    """计算每例死亡到各水泵的距离（米），并给出最近水泵。"""
    out = deaths[["case", "x", "y"]].copy()
    for _, p in pumps.iterrows():
        out[f"d_{p['label']}"] = euclid_m(out["x"], out["y"], p["x"], p["y"])
    dist_cols = [c for c in out.columns if c.startswith("d_")]
    out["nearest_pump"] = out[dist_cols].idxmin(axis=1).str.slice(2)
    out["nearest_dist_m"] = out[dist_cols].min(axis=1)
    return out


def broad_street_pump(pumps: pd.DataFrame) -> pd.Series:
    """返回 Broad St 水泵记录。"""
    m = pumps[pumps["label"].str.replace(".", "", regex=False).str.strip() == "Broad St"]
    if m.empty:
        raise ValueError("未找到 Broad St 水泵")
    return m.iloc[0]


def street_polylines(streets: pd.DataFrame):
    """按 street 分段返回折线坐标列表。"""
    streets = streets.reset_index(drop=True)
    lines = []
    for sid, g in streets.groupby("street", sort=True):
        lines.append(g[["x", "y"]].to_numpy())
    return lines


def street_length_m(streets: pd.DataFrame) -> float:
    """街道网络总长度（米）。"""
    total = 0.0
    for pts in street_polylines(streets):
        total += np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum()
    return total * UNIT_M


def sample_points_on_streets(streets: pd.DataFrame, n: int, seed: int = 42) -> np.ndarray:
    """沿街道网络按长度均匀抽取 n 个点（用作无差别的零假设暴露样本）。"""
    rng = np.random.default_rng(seed)
    lines = street_polylines(streets)
    seg_info = []
    for pts in lines:
        seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        if cum[-1] > 0:
            seg_info.append((pts, cum))
    lengths = np.array([c[-1] for _, c in seg_info])
    probs = lengths / lengths.sum()
    chosen = rng.choice(len(seg_info), size=n, p=probs)
    pts_out = []
    for idx in chosen:
        pts, cum = seg_info[idx]
        t = rng.uniform(0, cum[-1])
        k = np.searchsorted(cum, t) - 1
        k = min(max(k, 0), len(pts) - 2)
        frac = (t - cum[k]) / max(cum[k + 1] - cum[k], 1e-12)
        p0, p1 = pts[k], pts[k + 1]
        pts_out.append(p0 + frac * (p1 - p0))
    return np.array(pts_out)


def street_length_by_band(streets: pd.DataFrame, center, edges_m, step_m: float = 2.0) -> np.ndarray:
    """按与中心点的距离分箱，估算各距离带内的街道长度（米）。

    沿每条折线以 step_m 步长取微元，把微元长度分配到所属距离带。
    edges_m 为米制分箱边界，返回长度数组（len(edges)-1）。
    """
    cx, cy = center
    lengths = np.zeros(len(edges_m) - 1)
    for pts in street_polylines(streets):
        seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])) * UNIT_M
        for k in range(len(seg)):
            p0, p1 = pts[k], pts[k + 1]
            seg_len = seg[k]
            if seg_len <= 0:
                continue
            n_sub = max(int(np.ceil(seg_len / step_m)), 1)
            for j in range(n_sub):
                frac = (j + 0.5) / n_sub
                px = (p0[0] + frac * (p1[0] - p0[0])) * UNIT_M
                py = (p0[1] + frac * (p1[1] - p0[1])) * UNIT_M
                d = np.hypot(px - cx, py - cy)
                b = np.searchsorted(edges_m, d, side="right") - 1
                if 0 <= b < len(lengths):
                    lengths[b] += seg_len / n_sub
    return lengths


def street_microelements(streets: pd.DataFrame, center_m, step_m: float = 2.0):
    """把街道网络切成微元，返回 (到中心的距离, 微元长度)，单位均为米。"""
    cx, cy = center_m
    dists, lens = [], []
    for pts in street_polylines(streets):
        seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])) * UNIT_M
        for k in range(len(seg)):
            seg_len = seg[k]
            if seg_len <= 0:
                continue
            n_sub = max(int(np.ceil(seg_len / step_m)), 1)
            for j in range(n_sub):
                frac = (j + 0.5) / n_sub
                px = (pts[k, 0] + frac * (pts[k + 1, 0] - pts[k, 0])) * UNIT_M
                py = (pts[k, 1] + frac * (pts[k + 1, 1] - pts[k, 1])) * UNIT_M
                dists.append(np.hypot(px - cx, py - cy))
                lens.append(seg_len / n_sub)
    return np.array(dists), np.array(lens)


def draw_base_map(ax, streets: pd.DataFrame, alpha: float = 0.8):
    """绘制街道底图。"""
    for pts in street_polylines(streets):
        ax.plot(pts[:, 0], pts[:, 1], color=PALETTE["street"], lw=0.7, alpha=alpha, zorder=1)


def save_fig(fig, name: str):
    path = FIG / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"[figure] {path}")
    return path
