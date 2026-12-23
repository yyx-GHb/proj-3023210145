# Snow 霍乱调查的复现、验证与拓展

以 John Snow（1855）宽街霍乱调查为案例，复现其死亡点地图与两水厂对比，并用空间统计与回归方法检验"霍乱经水传播"的结论。

- 项目简介：[docs/项目简介.md](docs/项目简介.md)
- 可执行版本：[notebook/snow_cholera_reproducible.ipynb](notebook/snow_cholera_reproducible.ipynb)

## 环境

- Python 3.12
- 依赖：`pandas numpy scipy statsmodels matplotlib rdata markdown pypdf pymupdf nbclient ipykernel nbformat`
- 导出 PDF 需要本机安装 Chrome（脚本中路径为 `C:\Program Files\Google\Chrome\Application\chrome.exe`，如不同请修改 `src/04_build_report.py` 中的 `CHROME`）

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy scipy statsmodels matplotlib rdata markdown pypdf pymupdf nbclient ipykernel nbformat
```

## 目录

```
src/           分析脚本（00–06）
data/raw/      HistData 原始包
data/processed/转换后的 CSV
outputs/figures/  报告用图
outputs/tables/   表格与 summary JSON
notebook/      可复现 Notebook
```

## 运行顺序

### 1. 数据（可直接跳过）

`data/processed/` 已包含转换好的 CSV，无需重复执行。只有在更换数据源时：

1. 从 CRAN 下载 `HistData_1.1.1.tar.gz`（<https://cran.r-project.org/package=HistData>），解压后确保存在 `data/raw/HistData/data/*.RData`；
2. 运行转换：

```powershell
python src/00_convert_data.py
```

输出：`data/processed/{deaths,deaths2,pumps,streets,dates}.csv` 与 `polygons/poly_01..13.csv`。

### 2. 分析与图表

```powershell
python src/01_reproduce.py   # 复现：图 1、图 2、表 1–3
python src/02_validate.py    # 验证：表 4、图 4、表 5、表 6
python src/03_crosscheck.py  # 交叉验证：图 3、图 5、图 6、表 7
```

输出：

- `outputs/figures/fig1–fig6.png`（300 dpi）
- `outputs/tables/*.csv`、`summary_*.json`


```

打开 `notebook/snow_cholera_reproducible.ipynb` 即可查看全部执行结果。

## 复现要点

- 随机种子固定为 `20241221`；脚本版蒙特卡洛 9,999 次，Notebook 为 2,000 次以加快交互，结论一致。
- 坐标单位统一为"1 单位 = 100 米"，脚本内经 `UNIT_M` 换算。
- 主要数字：62.1% 死亡以宽街水泵为最近水源；100 米内 77 例（期望 6.0）；IRR = 0.422/100 米，半衰距离约 80 米；两水厂 RR = 8.40（6.84–10.31）。

## 数据来源与致谢

数据来自 R 包 HistData 1.1.1，其 Snow 系列由 Michael Friendly 整理，原始地图数字化工作由 Dodson & Tobler（1992）完成；原书扫描件来自 Wellcome Collection（公有领域）。
