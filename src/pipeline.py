# -*- coding: utf-8 -*-
"""端到端编排：一键跑 01 数据仿真 → 02–07 六大分析 → 总览页。

进程内按依赖顺序串行调用各模块 main()：
  01 数据 → 02 销售 / 03 采购 / 04 财务 / 05 风险 → 06 跨域(消费02/04/05) → 07 预测预警(消费02–06) → 总览页。
01 重生成数据后清空 data_loader 缓存，确保下游读到新数据。

跑法（务必用 uv 的 .venv，见 CLAUDE.md §7）：
  .venv/bin/python -m src.pipeline            # 全量：含数据仿真
  .venv/bin/python -m src.pipeline --no-sim   # 跳过01，复用现有 data/ 仅重算分析
  .venv/bin/python -m src.pipeline --only 06,07,overview   # 只跑部分步骤
  .venv/bin/python -m src.pipeline --keep-going            # 某步失败仍继续（默认遇错即停）
"""
from __future__ import annotations
import argparse
import importlib
import time
import traceback

from .common.data_loader import clear_cache

# (代号, 名称, 模块, 入口函数)。顺序即依赖顺序。
STEPS = [
    ("01", "数据仿真(25表)", "src.common.simulate_data", "main"),
    ("02", "销售域分析", "src.analysis.sales_analysis", "main"),
    ("03", "采购域分析", "src.analysis.purchase_analysis", "main"),
    ("04", "财务域分析", "src.analysis.finance_analysis", "main"),
    ("05", "风险域分析", "src.analysis.risk_analysis", "main"),
    ("06", "跨域联动分析", "src.analysis.cross_domain_analysis", "main"),
    ("07", "预测与预警", "src.analysis.forecast_alert", "main"),
    ("overview", "BI总览页", "src.common.overview", "main"),
]


def run(no_sim=False, only=None, keep_going=False):
    steps = STEPS
    if no_sim:
        steps = [s for s in steps if s[0] != "01"]
    if only:
        want = {x.strip() for x in only.split(",") if x.strip()}
        steps = [s for s in steps if s[0] in want]
        missing = want - {s[0] for s in steps}
        if missing:
            print(f"⚠️  未知步骤代号被忽略：{sorted(missing)}（可选：{[s[0] for s in STEPS]}）")
    if not steps:
        print("没有可执行的步骤。"); return 1

    print("=" * 64)
    print(f"TradeFin_Insight 端到端编排 · 共 {len(steps)} 步：{' → '.join(s[0] for s in steps)}")
    print("=" * 64)

    results, t_all = [], time.time()
    had_failure = False
    for code, name, mod, fn in steps:
        print(f"\n▶ [{code}] {name} …")
        # --keep-going 下前序已失败：本步经 load_output 读到的可能是上一轮的陈旧 outputs/，
        # 结果未必反映本次数据（06/07/overview 尤甚）——醒目警示，别静默混数据。
        if had_failure:
            print(f"  ⚠️  前序有步骤失败，[{code}] 可能消费上一轮的陈旧 outputs/，结果未必反映本次数据。")
        t0 = time.time()
        try:
            getattr(importlib.import_module(mod), fn)()
            if code == "01":
                clear_cache()   # 数据已重生成 → 清缓存让下游读新数据
            dt = time.time() - t0
            results.append((code, name, "✅", dt, ""))
            print(f"  ✅ [{code}] 完成（{dt:.1f}s）")
        except Exception as e:
            dt = time.time() - t0
            results.append((code, name, "❌", dt, str(e)))
            had_failure = True
            print(f"  ❌ [{code}] 失败（{dt:.1f}s）：{e}")
            traceback.print_exc()
            if not keep_going:
                print("\n遇错即停（加 --keep-going 可继续）。下游步骤已跳过。")
                break

    # 汇总
    ok = sum(1 for r in results if r[2] == "✅")
    print("\n" + "=" * 64)
    print(f"编排汇总：{ok}/{len(steps)} 成功 · 总耗时 {time.time() - t_all:.1f}s")
    print("-" * 64)
    for code, name, status, dt, err in results:
        line = f"  {status} [{code}] {name:<14} {dt:6.1f}s"
        print(line + (f"  ← {err}" if err else ""))
    skipped = len(steps) - len(results)
    if skipped:
        print(f"  ⏭  跳过 {skipped} 步（前序失败）")
    print("=" * 64)
    failed = len(results) - ok
    if failed == 0 and skipped == 0:
        print("🎉 全部完成。报告见 reports/（总览 reports/index.html），结论 CSV 见 outputs/。")
    return 0 if (failed == 0 and skipped == 0) else 1


def main():
    ap = argparse.ArgumentParser(description="TradeFin_Insight 端到端编排 01→07→overview")
    ap.add_argument("--no-sim", action="store_true", help="跳过 01 数据仿真，复用现有 data/")
    ap.add_argument("--only", metavar="CODES", help="只跑指定步骤，逗号分隔，如 06,07,overview")
    ap.add_argument("--keep-going", action="store_true", help="某步失败仍继续（默认遇错即停）")
    args = ap.parse_args()
    raise SystemExit(run(no_sim=args.no_sim, only=args.only, keep_going=args.keep_going))


if __name__ == "__main__":
    main()
