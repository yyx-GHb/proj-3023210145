"""将 HistData 包中的 Snow 相关 RData 文件转换为 CSV。

数据来源：R 包 HistData 1.1.1（https://cran.r-project.org/package=HistData），
其中 Snow 系列数据由 Friendly 根据 John Snow (1855) 原书地图数字化整理
（原始数字化工作由 Dodson & Tobler 于 1992 年完成）。

坐标单位为 100 米（见 HistData::Snow 文档），本项目在分析时统一换算为米。
"""
from pathlib import Path

import pandas as pd
import rdata

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "HistData" / "data"
OUT = ROOT / "data" / "processed"
POLY_OUT = OUT / "polygons"
OUT.mkdir(parents=True, exist_ok=True)
POLY_OUT.mkdir(parents=True, exist_ok=True)

MAPPING = {
    "Snow.deaths": "deaths",
    "Snow.deaths2": "deaths2",
    "Snow.pumps": "pumps",
    "Snow.streets": "streets",
    "Snow.dates": "dates",
}


def convert(name: str) -> None:
    data = rdata.read_rda(RAW / f"{name}.RData")
    for key, obj in data.items():
        print(f"[{name}] 对象 {key}: 类型={type(obj).__name__}")
        if isinstance(obj, pd.DataFrame):
            print("  列:", list(obj.columns), "形状:", obj.shape)
            if key == "Snow.dates":
                # R 的 Date 类型底层为"自 1970-01-01 起的天数"，在此还原为日期
                obj = obj.copy()
                obj["date"] = pd.to_datetime(obj["date"], unit="D", origin="1970-01-01")
            if key in MAPPING:
                obj.to_csv(OUT / f"{MAPPING[key]}.csv", index=False, encoding="utf-8-sig")
        elif isinstance(obj, dict):
            for sub_key, sub in obj.items():
                if isinstance(sub, pd.DataFrame):
                    print(f"  子对象 {sub_key}: 列={list(sub.columns)} 形状={sub.shape}")
                    if key == "Snow.polygons":
                        sub.to_csv(POLY_OUT / f"poly_{int(sub_key):02d}.csv", index=False, encoding="utf-8-sig")
        elif isinstance(obj, list):
            print(f"  列表对象，共 {len(obj)} 个元素")
            for i, sub in enumerate(obj, start=1):
                if isinstance(sub, pd.DataFrame):
                    sub.to_csv(POLY_OUT / f"poly_{i:02d}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    for f in ["Snow.deaths", "Snow.deaths2", "Snow.pumps", "Snow.streets", "Snow.dates", "Snow.polygons"]:
        convert(f)
    print("\n已输出到:", OUT)
