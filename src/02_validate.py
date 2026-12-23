"""02 验证：空间聚集的统计检验（蒙特卡洛、圆形扫描）与泊松回归。

输出：
  outputs/figures/fig3_distance.png          距离带内"每公里街道死亡数"及拟合
  outputs/tables/table_scan.csv              不同半径下的圆形扫描结果
  outputs/tables/table_regression.csv        泊松回归（暴露=街道长度）
  outputs/tables/table_sensitivity.csv       敏感性分析
  outputs/tables/summary_validate.json       报告引用的关键数字
"""
import json

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tools.numdiff import approx_hess

from utils import (
    TAB,
    UNIT_M,
    PALETTE,
    broad_street_pump,
    distance_to_pumps,
    load_data,
    sample_points_on_streets,
    save_fig,
    street_length_by_band,
    street_microelements,
)
import matplotlib.pyplot as plt

N_REP = 9999
SEED = 20241221


def monte_carlo_test(d_pool: np.ndarray, observed: np.ndarray, radius: float, n: int, rng) -> dict:
    """零假设：死亡点沿街道网络均匀分布。返回观测值、期望值与蒙特卡洛 p 值。"""
    p_null = float((d_pool <= radius).mean())
    obs = int((observed <= radius).sum())
    exp = n * p_null
    idx = rng.integers(0, len(d_pool), size=(N_REP, n))
    null_counts = (d_pool[idx] <= radius).sum(axis=1)
    p_value = (1 + int((null_counts >= obs).sum())) / (N_REP + 1)
    return {"radius_m": radius, "observed": obs, "expected": exp, "p_value": p_value}


def poisson_ci(count: int, exposure: float, alpha: float = 0.05):
    """泊松率的精确置信区间（Garwood 法）。"""
    if count == 0:
        return 0.0, stats.chi2.ppf(1 - alpha / 2, 2) / (2 * exposure)
    lo = stats.chi2.ppf(alpha / 2, 2 * count) / (2 * exposure)
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * (count + 1)) / (2 * exposure)
    return lo, hi


def fit_poisson(band_counts, mid_m, exposure, label):
    """拟合 Poisson GLM：counts ~ 距离，offset=log(街道长度)。

    采用准泊松（Pearson 卡方）尺度校正过度离散，IRR 点估计不变、置信区间更保守。
    """
    df = pd.DataFrame({"counts": band_counts, "dist_mid": mid_m, "exposure": exposure})
    model = smf.glm("counts ~ dist_mid", data=df, family=sm.families.Poisson(),
                    offset=np.log(df["exposure"])).fit(scale="X2")
    beta = model.params["dist_mid"]
    ci = model.conf_int().loc["dist_mid"]
    irr_per_100 = float(np.exp(beta * 100))
    irr_lo = float(np.exp(ci[0] * 100))
    irr_hi = float(np.exp(ci[1] * 100))
    disp = float(model.pearson_chi2 / model.df_resid)
    return model, {
        "model": label,
        "irr_per_100m": irr_per_100,
        "irr_ci_low": irr_lo,
        "irr_ci_high": irr_hi,
        "p_value": float(model.pvalues["dist_mid"]),
        "dispersion": disp,
    }


def fit_point_process(d_obs: np.ndarray, d_micro: np.ndarray, L_micro: np.ndarray):
    """连续距离的点过程泊松模型：λ(d) = exp(a + b·d)，暴露为街道长度。

    对数似然：Σ_i (a + b·d_i) − ∫ exp(a + b·d(s)) ds，
    积分用街道微元求和近似。相比分箱 GLM，可避免陡峭衰减下的分箱偏倚。
    """
    n = len(d_obs)

    def nll(theta):
        a, b = theta
        integral = np.sum(L_micro * np.exp(a + b * d_micro))
        return -(np.sum(a + b * d_obs) - integral)

    def grad(theta):
        a, b = theta
        lam_micro = L_micro * np.exp(a + b * d_micro)
        g_a = -(n - lam_micro.sum())
        g_b = -(d_obs.sum() - (lam_micro * d_micro).sum())
        return np.array([g_a, g_b])

    res = minimize(nll, x0=[np.log(n / L_micro.sum()), -0.002], jac=grad,
                   method="L-BFGS-B", bounds=[(-20, 0), (-0.05, 0)],
                   options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8})
    a, b = res.x
    hess = approx_hess(res.x, nll)
    se_b = float(np.sqrt(np.linalg.inv(hess)[1, 1]))
    return {
        "model": "点过程泊松模型（连续距离）",
        "a": float(a),
        "beta_per_m": float(b),
        "se_beta_per_m": se_b,
        "irr_per_100m": float(np.exp(b * 100)),
        "irr_ci_low": float(np.exp((b - 1.96 * se_b) * 100)),
        "irr_ci_high": float(np.exp((b + 1.96 * se_b) * 100)),
        "nll": float(res.fun),
        "converged": bool(res.success),
    }


def main():
    deaths, deaths2, pumps, streets, dates = load_data()
    broad = broad_street_pump(pumps)
    bpatial = (broad["x"] * UNIT_M, broad["y"] * UNIT_M)
    rng = np.random.default_rng(SEED)

    pool = sample_points_on_streets(streets, n=30000, seed=SEED)
    d_pool = np.hypot(pool[:, 0] - broad["x"], pool[:, 1] - broad["y"]) * UNIT_M

    dist = distance_to_pumps(deaths, pumps)
    d_broad = dist["d_Broad St"].to_numpy()
    n = len(dist)

    # ---------- 1. 蒙特卡洛：不同半径下的聚集检验 ----------
    scan_rows = [monte_carlo_test(d_pool, d_broad, r, n, rng) for r in (50, 100, 150, 200, 300, 400)]
    scan = pd.DataFrame(scan_rows)
    scan["excess_ratio"] = scan["observed"] / scan["expected"]
    scan.to_csv(TAB / "table_scan.csv", index=False, encoding="utf-8-sig")

    # ---------- 2. 泊松回归：距离梯度（暴露=街道长度） ----------
    edges = np.array([0, 100, 200, 300, 400, 500, 800], dtype=float)
    counts, _ = np.histogram(d_broad, bins=edges)
    exposure = street_length_by_band(streets, bpatial, edges)
    mids = (edges[:-1] + edges[1:]) / 2

    model, reg = fit_poisson(counts, mids, exposure, "全部距离带（0–800 米）")
    bands = pd.DataFrame({
        "distance_band_m": [f"{int(edges[i])}–{int(edges[i+1])}" for i in range(len(edges) - 1)],
        "deaths": counts,
        "street_km": exposure / 1000,
        "deaths_per_km": counts / (exposure / 1000),
    })
    lo_hi = [(lo * 1000, hi * 1000) for lo, hi in (poisson_ci(c, e) for c, e in zip(counts, exposure))]
    bands["rate_ci_low"] = [x[0] for x in lo_hi]
    bands["rate_ci_high"] = [x[1] for x in lo_hi]
    bands["rate_ci_low"] = bands[["rate_ci_low", "deaths_per_km"]].min(axis=1)
    bands["rate_ci_high"] = bands[["rate_ci_high", "deaths_per_km"]].max(axis=1)
    bands.to_csv(TAB / "table_regression.csv", index=False, encoding="utf-8-sig")

    # ---------- 2b. 连续距离的点过程模型与模型比较 ----------
    d_micro, L_micro = street_microelements(streets, bpatial)
    pp = fit_point_process(d_broad, d_micro, L_micro)

    df_aic = pd.DataFrame({"counts": counts, "mid": mids, "band": np.arange(len(counts)),
                           "exposure": exposure})
    trend_ml = smf.glm("counts ~ mid", data=df_aic, family=sm.families.Poisson(),
                       offset=np.log(df_aic["exposure"])).fit()
    cat_ml = smf.glm("counts ~ C(band)", data=df_aic, family=sm.families.Poisson(),
                     offset=np.log(df_aic["exposure"])).fit()
    aic = {"trend_aic": float(trend_ml.aic), "categorical_aic": float(cat_ml.aic)}

    # ---------- 3. 敏感性分析 ----------
    sens_rows = [reg]

    # 3a. 去重版本 Snow.deaths2
    dist2 = distance_to_pumps(deaths2, pumps)
    d2 = dist2["d_Broad St"].to_numpy()
    c2, _ = np.histogram(d2, bins=edges)
    _, r2 = fit_poisson(c2, mids, exposure, "Snow.deaths2（去重数据）")
    sens_rows.append(r2)

    # 3b. 更细的距离分箱
    edges_fine = np.array([0, 50, 100, 150, 200, 300, 400, 500, 800], dtype=float)
    cf, _ = np.histogram(d_broad, bins=edges_fine)
    exp_f = street_length_by_band(streets, bpatial, edges_fine)
    mid_f = (edges_fine[:-1] + edges_fine[1:]) / 2
    _, rf = fit_poisson(cf, mid_f, exp_f, "50 米分箱")
    sens_rows.append(rf)

    # 3c. 限制在 500 米范围内
    mask500 = d_broad <= 500
    edges_500 = np.array([0, 100, 200, 300, 400, 500], dtype=float)
    c500, _ = np.histogram(d_broad[mask500], bins=edges_500)
    exp500 = street_length_by_band(streets, bpatial, edges_500)
    mid500 = (edges_500[:-1] + edges_500[1:]) / 2
    _, r500 = fit_poisson(c500, mid500, exp500, "仅 0–500 米")
    sens_rows.append(r500)

    sens_rows.append({
        "model": pp["model"],
        "irr_per_100m": pp["irr_per_100m"],
        "irr_ci_low": pp["irr_ci_low"],
        "irr_ci_high": pp["irr_ci_high"],
        "p_value": np.nan,
        "dispersion": np.nan,
    })

    sens = pd.DataFrame(sens_rows)
    sens.to_csv(TAB / "table_sensitivity.csv", index=False, encoding="utf-8-sig")

    # ---------- 图 3：距离带死亡率与拟合 ----------
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    x = np.arange(len(bands))
    ax.bar(x, bands["deaths_per_km"], color=PALETTE["death"], alpha=0.75, width=0.6,
           label="观测：每公里街道死亡数")
    ax.errorbar(x, bands["deaths_per_km"],
                yerr=[bands["deaths_per_km"] - bands["rate_ci_low"],
                      bands["rate_ci_high"] - bands["deaths_per_km"]],
                fmt="none", ecolor="#444444", capsize=3, lw=1)
    # 点过程模型拟合曲线（每公里街道的预测死亡数）
    grid = np.linspace(0, 800, 300)
    rate_pp = np.exp(pp["a"] + pp["beta_per_m"] * grid) * 1000.0
    ax.plot(np.linspace(-0.4, len(bands) - 0.6, len(grid)), rate_pp,
            color=PALETTE["pump"], lw=1.2, alpha=0.55,
            label="点过程模型：瞬时强度（IRR=%.3f/100 米）" % pp["irr_per_100m"])
    # 各距离带内的模型平均预测（与柱状口径一致）
    band_pred = []
    for i in range(len(edges) - 1):
        m = (d_micro >= edges[i]) & (d_micro < edges[i + 1])
        pred_counts = np.sum(L_micro[m] * np.exp(pp["a"] + pp["beta_per_m"] * d_micro[m]))
        band_pred.append(pred_counts / (L_micro[m].sum() / 1000))
    ax.plot(x, band_pred, "o", ms=8, mfc="white", mec=PALETTE["pump"], mew=1.6, zorder=5,
            label="模型在各距离带的平均预测")
    ax.set_xticks(x)
    ax.set_xticklabels(bands["distance_band_m"], rotation=0, fontsize=8)
    ax.set_xlabel("与宽街水泵的距离（米）")
    ax.set_ylabel("每公里街道死亡数（人）")
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, "fig4_distance")

    summary = {
        "scan": scan.to_dict(orient="records"),
        "regression": reg,
        "pp_model": pp,
        "aic": aic,
        "bands": bands.to_dict(orient="records"),
        "sensitivity": sens.to_dict(orient="records"),
        "street_total_km": round(float(street_length_by_band(streets, bpatial, np.array([0, 1e6]))[0] / 1000), 2),
    }
    with open(TAB / "summary_validate.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
