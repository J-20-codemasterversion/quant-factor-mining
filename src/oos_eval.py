"""
样本外评估(out-of-sample):回应"为什么不用 test"。

核心:按时间切分
  训练集 train : <= TRAIN_END   用来"造/搜"因子(GP 只在这里搜)
  测试集 test  : >  TRAIN_END   因子没见过,只用来"检验" → 真实预测力

对每个因子同时报样本内(train)IC 和样本外(test)IC。
GP 因子的样本内会很高、样本外大概率大幅回落 —— 这就是过拟合的证据。

跑:
  ~/quant-factor-mining/venv/bin/python src/oos_eval.py
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from dataset import load_panels, forward_return
from evaluate import rank_ic, ic_summary
from milestone_single_factor import build_factors
from llm_seeds import seed_factors
import gp_search as G
from gplearn.genetic import SymbolicTransformer

TRAIN_END = pd.Timestamp("2025-06-30")


def split_ic(factor: pd.DataFrame, fwd: pd.DataFrame) -> dict:
    """同一因子,分别算训练段 / 测试段的 IC 概要。"""
    ic = rank_ic(factor, fwd)
    tr = ic[ic.index <= TRAIN_END]
    te = ic[ic.index > TRAIN_END]
    a, b = ic_summary(tr), ic_summary(te)
    return {
        "IC_train": a["IC均值"], "ICIR_train": a["ICIR"],
        "IC_test": b["IC均值"], "ICIR_test": b["ICIR"],
        "样本外保留率": round(b["IC均值"] / a["IC均值"], 2) if a["IC均值"] else np.nan,
    }


def gp_factors_oos(P, fwd) -> dict[str, pd.DataFrame]:
    """GP 只在训练集上搜,返回最优表达式在全样本上算出的因子(供分段评估)。"""
    feats = G.build_base_features(P)
    label = fwd
    X, y, idx, names = G.assemble_matrix(feats, label)
    train_mask = idx.get_level_values("date") <= TRAIN_END
    print(f"[gp-oos] 训练样本 {train_mask.sum()}, 测试样本 {(~train_mask).sum()}")

    metric = G._make_rank_ic_metric(idx[train_mask])   # fitness 只看训练段
    st = SymbolicTransformer(
        generations=8, population_size=1000, hall_of_fame=30, n_components=5,
        function_set=["add", "sub", "mul", G.safe_div_fn, G.safe_log_fn,
                      "abs", "neg", "sqrt", "max", "min"],
        metric=metric, feature_names=names, parsimony_coefficient=0.002,
        max_samples=1.0, random_state=42, n_jobs=1, verbose=0,
    )
    st.fit(X[train_mask], y[train_mask])              # 只用训练集 fit

    comps = st.transform(X)                            # 全样本上算因子值
    out = {}
    for i in range(comps.shape[1]):
        s = pd.Series(comps[:, i], index=idx)
        out[f"GP因子{i+1}"] = s.unstack()              # → date×code 宽表
    return out


def main():
    P = load_panels()
    fwd = forward_return(P, horizon=5)

    factors: dict[str, pd.DataFrame] = {}
    factors.update(build_factors(P))                          # 手工融合
    factors.update({n: d["expr"] for n, d in seed_factors(P).items()})  # LLM 种子
    factors.update(gp_factors_oos(P, fwd))                   # GP(训练集搜出)

    rows = []
    for name, fac in factors.items():
        r = split_ic(fac, fwd)
        r["因子"] = name
        rows.append(r)

    df = pd.DataFrame(rows).set_index("因子")
    df = df.reindex(df["ICIR_test"].abs().sort_values(ascending=False).index)
    print("\n========== 样本内 vs 样本外(按测试集 |ICIR| 排序)==========")
    print(df.to_string())
    print(f"\n切分点 TRAIN_END = {TRAIN_END.date()}  (训练≤此, 测试>此)")


if __name__ == "__main__":
    main()
