"""
第3层 · 搜索层:gplearn 遗传规划自动挖因子(对应报告 3.4 因子进化)。

设计要点(GP 挖时序因子的标准做法):
  gplearn 逐元素运算、不理解面板/时序结构,所以分两步:
  (1) 时序算子先把原始量价 → "基础特征库"(ts_mean/ts_std/ts_corr/ts_pct ...)
  (2) gplearn 用基础四则 + 保护算子去"组合"这些基础特征,搜索表达式
  fitness = 平均横截面 RankIC(在自定义 metric 里 reshape 回面板算)

LLM 热启动:llm_seeds 里的种子表达式可作为 init_program 注入(报告 3.4.3)。

跑:
  ~/quant-factor-mining/venv/bin/python src/gp_search.py
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from gplearn.genetic import SymbolicTransformer
from gplearn.functions import make_function

from dataset import load_panels, forward_return
import operators as op


# ---------- 基础特征库:时序算子 × 原始字段 × 多窗口 ----------
def build_base_features(P) -> dict[str, pd.DataFrame]:
    close, vol, amount = P["close"], P["vol"], P["amount"]
    ret1 = op.ts_pct(close, 1)
    feats = {
        "close": close, "vol": vol, "amount": amount,
        "ret1": ret1,
        "PBMRQ": P["PBMRQ"], "PETTM": P["PETTM"], "换手率": P["换手率"],
        "流通市值对数": op.log_(P["流通市值"]),
    }
    for w in (5, 10, 20):
        feats[f"动量_{w}"] = op.ts_pct(close, w)
        feats[f"波动_{w}"] = op.ts_std(ret1, w)
        feats[f"量均_{w}"] = op.ts_mean(vol, w)
        feats[f"量价相关_{w}"] = op.ts_corr(close, vol, w)
        feats[f"换手均_{w}"] = op.ts_mean(P["换手率"], w)
    return feats


# ---------- 把面板特征堆叠成 gplearn 的样本矩阵 ----------
def assemble_matrix(feats: dict[str, pd.DataFrame], label: pd.DataFrame):
    names = list(feats.keys())
    # 统一对齐
    idx = label.index
    cols = label.columns
    stacked = {n: feats[n].reindex(index=idx, columns=cols).stack(future_stack=True) for n in names}
    y = label.stack(future_stack=True)
    X = pd.DataFrame(stacked)
    X.index = y.index
    df = X.copy()
    df["__y__"] = y
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    # 截面标准化每个特征(消除量纲,GP 更稳)
    feat_mat = df[names]
    feat_mat = (feat_mat - feat_mat.mean()) / (feat_mat.std() + 1e-12)
    return feat_mat.values, df["__y__"].values, df.index, names


# ---------- 自定义 fitness:平均横截面 RankIC ----------
def _make_rank_ic_metric(sample_index: pd.MultiIndex):
    """平均横截面 RankIC,全向量化(groupby 聚合,不用 python apply)。"""
    date_codes = pd.factorize(sample_index.get_level_values("date").values)[0]
    n = len(date_codes)

    def _rank_ic(y, y_pred, w):
        if len(y_pred) != n:            # gplearn 用短数组探测函数时跳过
            return 0.0
        df = pd.DataFrame({"c": date_codes, "f": y_pred, "r": y})
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        if len(df) < 50:
            return 0.0
        c = df["c"]
        g = df.groupby("c")
        # 组内排名 → rank 的 Pearson 相关 = Spearman
        fr = g["f"].rank()
        rr = g["r"].rank()
        xf = fr - fr.groupby(c).transform("mean")   # 去组均值
        xr = rr - rr.groupby(c).transform("mean")
        agg = pd.DataFrame({"c": c, "xfxr": xf * xr, "xf2": xf**2, "xr2": xr**2})
        agg["sz"] = g["f"].transform("size").values
        agg = agg.groupby("c").agg(xfxr=("xfxr", "sum"), xf2=("xf2", "sum"),
                                   xr2=("xr2", "sum"), sz=("sz", "first"))
        agg = agg[agg["sz"] >= 5]
        denom = np.sqrt(agg["xf2"] * agg["xr2"])
        ic = (agg["xfxr"] / denom.where(denom > 0)).dropna()
        m = ic.mean()
        return abs(m) if np.isfinite(m) else 0.0

    from gplearn.fitness import make_fitness
    return make_fitness(function=_rank_ic, greater_is_better=True, wrap=False)


# ---------- 保护型算子(gplearn 自定义函数) ----------
def _safe_div(x1, x2):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(x2) > 1e-6, x1 / x2, 0.0)

def _safe_log(x1):
    return np.sign(x1) * np.log1p(np.abs(x1))

safe_div_fn = make_function(function=_safe_div, name="safe_div", arity=2)
safe_log_fn = make_function(function=_safe_log, name="safe_log", arity=1)


def run_gp(n_components=10, generations=8, population=1000, seed=42):
    P = load_panels()
    label = forward_return(P, horizon=5)
    feats = build_base_features(P)
    X, y, idx, names = assemble_matrix(feats, label)
    print(f"[gp] 样本矩阵 {X.shape}, 特征 {len(names)} 个")

    metric = _make_rank_ic_metric(idx)
    st = SymbolicTransformer(
        generations=generations,
        population_size=population,
        hall_of_fame=50,
        n_components=n_components,
        function_set=["add", "sub", "mul", safe_div_fn, safe_log_fn, "abs", "neg", "sqrt", "max", "min"],
        metric=metric,
        feature_names=names,
        parsimony_coefficient=0.001,   # 惩罚复杂度(报告:形式去冗余)
        max_samples=1.0,               # 全样本:保证 fitness 里 dates 对齐
        random_state=seed,
        n_jobs=1,
        verbose=1,
    )
    st.fit(X, y)

    print("\n========== GP 挖出的 Top 因子表达式 ==========")
    for i, prog in enumerate(st._best_programs, 1):
        print(f"[{i}] fitness(RankIC)={prog.raw_fitness_:.4f}  len={prog.length_}")
        print("    ", prog)
    return st, names


if __name__ == "__main__":
    run_gp()
