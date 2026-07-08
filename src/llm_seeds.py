"""
第3层 · LLM 生成种子因子(对应报告 3.4.3 热启动与 LLM 迭代)。

报告思路:LLM 按经济逻辑生成"有解释力的候选表达式",作为 GP 的热启动种子,
而不是让 GP 在巨大空间里盲搜。这里每个种子都带:
  - 经济假设(为什么它该有 Alpha)
  - 用 operators 算子写的可执行表达式

工作流:
  1. evaluate_seeds() 评估全部种子,挑出 IC 高的
  2. 高分种子可喂回 LLM 做变异/迭代(generator → 评估 → 反馈 → 再生成)
  3. 也可作为 gp_search 的初始群体注入
"""
from __future__ import annotations
import pandas as pd
from dataset import load_panels, forward_return
import operators as op
from evaluate import evaluate


def seed_factors(P) -> dict[str, dict]:
    """LLM(我)按经济逻辑设计的种子因子库。key=因子名, value={expr, 假设}。"""
    close, vol, amount = P["close"], P["vol"], P["amount"]
    ret1 = op.ts_pct(close, 1)

    seeds = {}

    seeds["便宜且缩量企稳"] = dict(
        expr=op.geom_mean(op.cs_rank(-P["PBMRQ"]),
                          op.cs_rank(-op.ts_mean(P["换手率"], 10))),
        假设="低估值(价值锚)+ 近期低换手(无拥挤、筹码稳定)→ 稳定性资产,报告低波红利思想",
    )

    seeds["质量背离反转"] = dict(
        expr=op.spread(op.cs_rank(op.safe_div(amount, vol)),   # 均价(大单偏好)
                       op.cs_rank(op.ts_pct(close, 20))),       # 减去20日动量
        假设="成交均价高(机构定价)但价格还没涨(动量低)→ 价值未被确认,待修复",
    )

    seeds["量价背离_价升量缩"] = dict(
        expr=op.cs_rank(-op.ts_corr(close, vol, 10)),
        假设="价涨量缩(量价负相关)往往是健康上行/缩量惜售,A股经典反转信号",
    )

    seeds["低波动便宜股"] = dict(
        expr=op.harm_mean(op.cs_rank(-P["PETTM"]),
                         op.cs_rank(-op.ts_std(ret1, 20))),
        假设="低估值 + 低波动,调和平均要求两者都好(短板敏感),对应稳定性资产",
    )

    seeds["盈利性价比×超跌"] = dict(
        expr=op.geom_mean(op.cs_rank(op.safe_div(1.0, P["PETTM"].where(P["PETTM"] > 0))),  # 盈利收益率 E/P
                         op.cs_rank(-op.ts_pct(close, 5))),
        假设="高盈利收益率(便宜的盈利)+ 短期超跌 → 价值+定价确认的融合",
    )

    seeds["资金流入强度"] = dict(
        expr=op.cs_rank(op.ts_mean(op.safe_div(P["wb"], op.ts_std(P["wb"], 10)), 5)),
        假设="委比(主动买盘)稳定为正且强 → 资金持续流入,量价端定价确认",
    )

    return seeds


def evaluate_seeds():
    P = load_panels()
    fwd = forward_return(P, horizon=5)
    seeds = seed_factors(P)

    rows = []
    for name, d in seeds.items():
        res = evaluate(d["expr"], fwd, q=5)
        s = res["summary"]
        s["因子"] = name
        rows.append(s)

    df = pd.DataFrame(rows).set_index("因子")
    df = df.reindex(df["ICIR"].abs().sort_values(ascending=False).index)
    print("========== LLM 种子因子评估(按 |ICIR| 排序)==========")
    print(df[["IC均值", "ICIR", "IC>0占比", "t统计量", "覆盖度", "多空收益(Q5-Q1)"]].to_string())
    print("\n经济假设:")
    for name in df.index:
        print(f"  · {name}: {seeds[name]['假设']}")
    return df


if __name__ == "__main__":
    evaluate_seeds()
