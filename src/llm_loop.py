"""
真·自动因子挖掘闭环(报告 3.4 因子进化的完整实现)。

流程(复用 dataset/operators/evaluate/gp_search/factor_store):
  三段切分: train(拟合GP) | val(循环选因子+反馈LLM) | test(全程不碰,最后终审)
  每轮:
    1. LLM(DeepSeek)按经济逻辑生成候选因子表达式(带上一轮反馈)
    2. GP 用现有算子搜因子
    3. 候选合池 → 在 val 上算 IC → 相关性去冗余
    4. 幸存者喂回 LLM 作下一轮参考
  循环 N=3 轮 → 最后在 test 上终审 → 入库 factor_lib/

跑:
  ~/quant-factor-mining/venv/bin/python src/llm_loop.py
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")
import json
import numpy as np
import pandas as pd

from dataset import load_panels, forward_return
import operators as op
from evaluate import rank_ic, ic_summary
from factor_store import factor_turnover, screen_and_store
import gp_search as G
from gplearn.genetic import SymbolicTransformer
from llm_client import chat

# ---- 三段时间切分 ----
TRAIN_END = pd.Timestamp("2025-03-31")
VAL_END = pd.Timestamp("2025-08-31")     # val: TRAIN_END~VAL_END ; test: >VAL_END
N_ROUNDS = 3
LLM_N = 8                                  # 每轮让 LLM 生成几个因子

# 可用字段(给 LLM 看)
FIELDS = ["open", "high", "low", "close", "vol", "amount", "lb", "wb",
          "PETTM", "PBMRQ", "PSTTM", "PCFTTM", "流通市值", "总市值", "换手率"]

OPERATOR_DOC = """
可用算子(全部作用于 date×code 面板,可任意嵌套):
基础: op.add(x,y) op.sub(x,y) op.mul(x,y) op.neg(x) op.abs_(x)
      op.safe_div(x,y)[带分母保护] op.log_(x)[符号保留对数]
      op.spread(x,y)[(x-y)/(|x|+|y|)] op.geom_mean(x,y) op.harm_mean(x,y)
截面(每天内跨股票): op.cs_rank(x)[分位排名0~1] op.cs_zscore(x) op.cs_demean(x)
时序(沿时间, 需给窗口w或天数d):
      op.ts_delay(x,d) op.ts_delta(x,d) op.ts_pct(x,d)[d日变化率]
      op.ts_mean(x,w) op.ts_std(x,w) op.ts_max(x,w) op.ts_min(x,w)
      op.ts_sum(x,w) op.ts_rank(x,w) op.ts_decay(x,w)
双变量时序: op.ts_corr(x,y,w) op.ts_cov(x,y,w) op.ts_beta(x,y,w)
字段用 P['字段名'] 取, 如 P['close'] P['PBMRQ'] P['换手率']
"""


def slice_icir(factor: pd.DataFrame, fwd: pd.DataFrame, lo, hi) -> dict:
    ic = rank_ic(factor, fwd)
    seg = ic[(ic.index > lo) & (ic.index <= hi)] if lo else ic[ic.index <= hi]
    return ic_summary(seg)


def eval_expr(expr: str, P, ns_extra=None):
    """安全 eval 一个因子表达式字符串 → date×code 面板。失败返回 (None, 错误信息)。"""
    ns = {"op": op, "P": P, "np": np}
    if ns_extra:
        ns.update(ns_extra)
    try:
        val = eval(expr, {"__builtins__": {}}, ns)
        if not isinstance(val, pd.DataFrame):
            return None, "结果不是 DataFrame"
        if val.shape != P["close"].shape:
            val = val.reindex(index=P["close"].index, columns=P["close"].columns)
        return val, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


# ---------------- LLM 生成因子 ----------------
def build_prompt(history: list[dict], errors: list[str]) -> list[dict]:
    sys = (
        "你是量化因子研究专家。任务:设计能预测A股未来5日收益的'量价×基本面'因子。"
        "每个因子必须有清晰经济逻辑(报告强调:有经济含义的因子样本外更稳)。"
        "只能用给定字段和算子,输出可直接 eval 的 Python 表达式。"
    )
    parts = [OPERATOR_DOC, f"可用字段: {FIELDS}"]
    if history:
        hist = "\n".join(
            f"  - {h['name']}: val_ICIR={h['val_icir']:.3f}  表达式={h['expr']}  逻辑={h['rationale']}"
            for h in history
        )
        parts.append(
            "已入选的因子(及其验证集ICIR)如下。请生成【新的、与这些逻辑不同】的因子,"
            "或在表现好的基础上改进;避免与已有因子高度相关:\n" + hist
        )
    if errors:
        parts.append("上一轮这些表达式报错了,请避免同类语法错误:\n" + "\n".join(errors[:5]))
    parts.append(
        f"请生成 {LLM_N} 个因子。严格输出 JSON:"
        '{"factors":[{"name":"简短中文名","expr":"op.cs_rank(...)","rationale":"一句经济逻辑"}]}'
        " expr 必须是合法 Python,只用 op.* 和 P['字段']。"
    )
    return [{"role": "system", "content": sys},
            {"role": "user", "content": "\n\n".join(parts)}]


def llm_generate(P, history, errors):
    msgs = build_prompt(history, errors)
    raw = chat(msgs, json_mode=True, temperature=1.1)
    try:
        data = json.loads(raw)
        return data.get("factors", [])
    except Exception as e:
        print("  [LLM] JSON 解析失败:", str(e)[:100])
        return []


# ---------------- GP 生成因子 ----------------
def gp_generate(P, fwd, train_mask, idx, X, y, names, n_comp=3):
    metric = G._make_rank_ic_metric(idx[train_mask])
    st = SymbolicTransformer(
        generations=5, population_size=500, hall_of_fame=20, n_components=n_comp,
        function_set=["add", "sub", "mul", G.safe_div_fn, G.safe_log_fn,
                      "abs", "neg", "sqrt", "max", "min"],
        metric=metric, feature_names=names, parsimony_coefficient=0.003,
        max_samples=1.0, random_state=np.random.randint(10000), n_jobs=1, verbose=0,
    )
    st.fit(X[train_mask], y[train_mask])
    comps = st.transform(X)
    out = {}
    for i in range(comps.shape[1]):
        panel = pd.Series(comps[:, i], index=idx).unstack()
        out[f"GP_{i+1}"] = {"panel": panel, "expr": str(st._best_programs[i]),
                            "rationale": "GP自动搜索"}
    return out


# ---------------- 主循环 ----------------
def main():
    P = load_panels()
    fwd = forward_return(P, horizon=5)

    # GP 用的样本矩阵(一次准备)
    feats = G.build_base_features(P)
    X, y, idx, names = G.assemble_matrix(feats, fwd)
    train_mask = idx.get_level_values("date") <= TRAIN_END

    history: list[dict] = []       # 累积入选因子(喂回 LLM)
    errors: list[str] = []
    kept_panels: dict[str, pd.DataFrame] = {}

    for rnd in range(1, N_ROUNDS + 1):
        print(f"\n{'='*60}\n第 {rnd} 轮\n{'='*60}")
        candidates: dict[str, dict] = {}

        # 1. LLM 生成
        llm_facs = llm_generate(P, history, errors)
        errors = []
        print(f"[LLM] 返回 {len(llm_facs)} 个候选")
        for f in llm_facs:
            panel, err = eval_expr(f.get("expr", ""), P)
            if err:
                errors.append(f"{f.get('expr','')[:60]} -> {err}")
                continue
            candidates[f["name"]] = {"panel": panel, "expr": f["expr"],
                                     "rationale": f.get("rationale", "")}
        print(f"[LLM] 可执行 {len(candidates)} 个;{len(errors)} 个报错")

        # 2. GP 生成
        gp_facs = gp_generate(P, fwd, train_mask, idx, X, y, names)
        candidates.update(gp_facs)
        print(f"[GP] 追加 {len(gp_facs)} 个")

        # 3. 在 val 上评估
        rows = []
        for name, d in candidates.items():
            v = slice_icir(d["panel"], fwd, TRAIN_END, VAL_END)
            rows.append({"因子": name, "val_ICIR": v["ICIR"], "val_IC": v["IC均值"],
                         "覆盖度": round(d["panel"].notna().mean(axis=1).mean(), 3)})
        board = pd.DataFrame(rows).set_index("因子")
        board = board.reindex(board["val_ICIR"].abs().sort_values(ascending=False).index)
        print("\n[val 成绩榜]\n", board.head(10).to_string())

        # 4. 筛选 + 去冗余(val_ICIR>=0.15 且覆盖>=0.6)
        passed = board[(board["val_ICIR"].abs() >= 0.15) & (board["覆盖度"] >= 0.6)].copy()
        passed["ICIR"] = passed["val_ICIR"]        # dedup 需要 ICIR 列名
        from factor_store import dedup_by_correlation
        panels = {n: candidates[n]["panel"] for n in passed.index}
        kept = dedup_by_correlation(panels, passed, thresh=0.7)
        print(f"[筛选] 过门槛 {len(passed)} → 去冗余 {len(kept)}")

        # 5. 更新 history(喂回 LLM)
        for n in kept:
            kept_panels[n] = candidates[n]["panel"]
            history.append({"name": n, "expr": candidates[n]["expr"],
                            "rationale": candidates[n]["rationale"],
                            "val_icir": float(passed.loc[n, "val_ICIR"])})
        # 去重 history,按 val_icir 保留最好的前12个喂回
        history = sorted({h["name"]: h for h in history}.values(),
                         key=lambda h: abs(h["val_icir"]), reverse=True)[:12]
        print(f"[累积] 因子库现有 {len(kept_panels)} 个")

    # ====== test 终审 ======
    print(f"\n{'='*60}\nTEST 终审(全程未用于选因子)\n{'='*60}")
    rows = []
    for name, panel in kept_panels.items():
        val = slice_icir(panel, fwd, TRAIN_END, VAL_END)
        test = slice_icir(panel, fwd, VAL_END, fwd.index.max())
        rows.append({"因子": name, "val_ICIR": val["ICIR"], "test_ICIR": test["ICIR"],
                     "test_IC": test["IC均值"]})
    final = pd.DataFrame(rows).set_index("因子")
    final = final.reindex(final["test_ICIR"].abs().sort_values(ascending=False).index)
    print(final.to_string())

    # ===== 结果存文件(避免终端滚屏看不到)=====
    import os
    res_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(res_dir, exist_ok=True)
    csv_path = os.path.join(res_dir, "loop_test_result.csv")
    txt_path = os.path.join(res_dir, "loop_test_result.txt")
    final.round(4).to_csv(csv_path)
    with open(txt_path, "w", encoding="utf-8") as fp:
        fp.write("因子挖掘闭环 · TEST终审结果(样本外,全程未参与选因子)\n")
        fp.write("="*60 + "\n")
        fp.write(final.round(4).to_string())
        fp.write(f"\n\n切分: train≤{TRAIN_END.date()} | val≤{VAL_END.date()} | test>{VAL_END.date()}\n")
        fp.write(f"共 {len(final)} 个因子入库。test_ICIR 绝对值越大越强(负号=方向反,翻符号即可用)。\n")
    print(f"\n结果已存:\n  {os.path.abspath(txt_path)}\n  {os.path.abspath(csv_path)}")

    # 入库(用 test 段之前的全部数据评估存档)
    screen_and_store(kept_panels, fwd, icir_min=0.0, cov_min=0.0)
    print("\n[done] 闭环结束,因子已入库 factor_lib/")


if __name__ == "__main__":
    main()
