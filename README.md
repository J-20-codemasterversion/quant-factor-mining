# 量价×基本面 因子挖掘框架(复现中信建投"逐鹿三十")

按报告《逐鹿 Alpha 专题(三十):量价×基本面因子挖掘统一框架》搭的可运行实现。
数据来自 **cjpy**,挖掘/评估用 **gplearn + alphalens + 自研算子库**。

## 环境(两套,刻意分开)
| 环境 | 路径 | 用途 |
|---|---|---|
| cjpy(取数)| `~/.cjpy/venv` | 跑 `fetch_cjpy.py`,只负责取数落盘 |
| 研究(挖掘)| `~/quant-factor-mining/venv` (py3.12) | qlib/gplearn/alphalens,跑其余所有脚本 |

> 分开是因为 cjpy 用 pandas3.0/numpy2.5(最新),与 qlib 生态冲突。
> 数据通过 `data/*.parquet` 解耦传递。Jupyter kernel: `Quant Factor Mining (3.12)`。

## 对应报告的五层结构
| 报告层 | 文件 | 说明 |
|---|---|---|
| 数据层 | `src/fetch_cjpy.py` | cjpy 取量价/基本面/三大报表 → parquet |
| | `src/dataset.py` | 长表 → date×code 宽表面板 + 未来收益标签 |
| 算子层 | `src/operators.py` | 报告表1-2全套算子(基础/截面/时序/基本面衍生)|
| 搜索层 | `src/gp_search.py` | gplearn GP 自动挖因子,fitness=RankIC |
| | `src/llm_seeds.py` | LLM 按经济逻辑生成种子因子(报告 3.4.3 热启动)|
| 评估层 | `src/evaluate.py` | IC/ICIR/分组收益/覆盖度 + alphalens |
| 资产化层 | `src/factor_store.py` | 多目标筛选 + 相关性去冗余 + Pareto + 因子库落盘 |

## 快速跑
```bash
# 1) 取数(cjpy 环境)
~/.cjpy/venv/bin/python src/fetch_cjpy.py

# 2) 以下都用研究环境
V=~/quant-factor-mining/venv/bin/python
$V src/milestone_single_factor.py   # 手工融合因子 IC(里程碑)
$V src/llm_seeds.py                 # LLM 种子因子评估
$V src/gp_search.py                 # GP 自动挖因子
$V src/factor_store.py              # 筛选 + 入库 → factor_lib/
```

## 当前状态与局限(重要)
- **demo 规模**:全市场抽样 60 只(非中证500),2024-2025,基本面周频。
- **t 统计量虚高**:未来5日收益按日滚动→样本重叠自相关,t 值不可当真。
- **股票池缺口**:cjpy 无指数成分股;待接入(老师 Wind / 同花顺)后替换 `build_universe()`。
- 这套代码证明**方法与管道成立**,不是可交易业绩。

## 已验证的核心结论
- 融合因子 ICIR(0.35)> 单边因子(0.17),印证报告"量价×基本面融合优于单因子"。
- LLM 种子"量价背离·价升量缩" ICIR 0.55,跑赢手工组合 —— LLM 经济先验有效。

## 下一步(放大到真实研究)
1. 接入中证500/沪深300 历史成分股(PIT)
2. 股票池放大到全市场、时间拉到 2016+
3. 用真实 5 日不重叠采样修正 t 统计
4. GP × LLM 闭环:GP 跑出的因子喂回 LLM 做变异/解释,迭代沉淀
5. 接 Qlib 做组合回测(分年度绩效)
