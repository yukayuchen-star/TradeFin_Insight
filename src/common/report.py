# -*- coding: utf-8 -*-
"""统一 HTML 报告生成器（PRD 08）。

自包含单文件：内联 CSS + matplotlib 图表转 base64 内嵌（无外部依赖、可离线打开）。
组件：KPI 卡 / 章节 / 段落 / 图表 / 表格 / 洞察-建议块 / 信号灯。
"""
from __future__ import annotations
import base64
import io
import datetime as dt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import sim_config as C

# 中文字体兜底（macOS 优先）
for _f in ["PingFang SC", "Heiti TC", "Arial Unicode MS", "STHeiti", "Songti SC", "SimHei"]:
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

LEVEL_COLOR = {"red": "#e74c3c", "yellow": "#f39c12", "green": "#27ae60", "info": "#2c7be5"}

_CSS = """
<style>
* { box-sizing: border-box; }
body { font-family: 'PingFang SC','Microsoft YaHei',sans-serif; margin:0; background:#f5f7fa; color:#2c3e50; }
.wrap { max-width:1100px; margin:0 auto; padding:24px; }
h1 { font-size:24px; margin:0 0 4px; }
.sub { color:#7f8c8d; font-size:13px; margin-bottom:20px; }
h2 { font-size:18px; border-left:4px solid #2c7be5; padding-left:10px; margin:28px 0 10px; }
.cards { display:flex; flex-wrap:wrap; gap:12px; margin:12px 0; }
.card { flex:1 1 160px; background:#fff; border-radius:10px; padding:14px 16px; box-shadow:0 1px 4px rgba(0,0,0,.06); }
.card .label { font-size:12px; color:#7f8c8d; }
.card .value { font-size:22px; font-weight:600; margin-top:4px; }
.card .delta { font-size:12px; margin-top:2px; }
.up { color:#e74c3c; } .down { color:#27ae60; }
.section { background:#fff; border-radius:10px; padding:16px 20px; margin:10px 0; box-shadow:0 1px 4px rgba(0,0,0,.05); }
.intro { color:#555; font-size:14px; margin-bottom:10px; }
img.chart { max-width:100%; height:auto; display:block; margin:8px 0; }
table { border-collapse:collapse; width:100%; font-size:13px; margin:8px 0; }
th,td { border:1px solid #e1e6eb; padding:6px 8px; text-align:right; }
th { background:#f0f3f7; text-align:center; }
td:first-child, th:first-child { text-align:left; }
.insight { background:#f8fbff; border-left:3px solid #2c7be5; padding:10px 14px; margin:8px 0; border-radius:4px; font-size:14px; }
.insight .act { color:#1a7f4b; font-weight:600; }
.dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }
.foot { color:#aab; font-size:12px; margin-top:24px; text-align:center; }
</style>
"""


def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Report:
    def __init__(self, title, subtitle=""):
        self.title = title
        self.subtitle = subtitle
        self.parts = []

    # ---- 组件 ----
    def kpi_cards(self, cards):
        """cards: list of dict(label, value, delta=None, level=None)。"""
        html = ['<div class="cards">']
        for c in cards:
            delta = ""
            if c.get("delta") is not None:
                cls = "up" if c["delta"] >= 0 else "down"
                arrow = "▲" if c["delta"] >= 0 else "▼"
                delta = f'<div class="delta {cls}">{arrow} {abs(c["delta"]):.1%}</div>'
            html.append(f'<div class="card"><div class="label">{c["label"]}</div>'
                        f'<div class="value">{c["value"]}</div>{delta}</div>')
        html.append("</div>")
        self.parts.append("".join(html))
        return self

    def section(self, title, intro=""):
        self._cur = [f'<div class="section"><h2>{title}</h2>']
        if intro:
            self._cur.append(f'<div class="intro">{intro}</div>')
        self.parts.append(("__SEC_OPEN__", self._cur))
        return self

    def _append(self, html):
        # 追加到当前 section（若有），否则独立
        if self.parts and isinstance(self.parts[-1], tuple):
            self.parts[-1][1].append(html)
        else:
            self.parts.append(html)

    def paragraph(self, text):
        self._append(f'<div class="intro">{text}</div>'); return self

    def chart(self, fig, caption=""):
        b64 = fig_to_base64(fig)
        self._append(f'<img class="chart" src="data:image/png;base64,{b64}"/>')
        if caption:
            self._append(f'<div class="intro" style="font-size:12px;color:#888">{caption}</div>')
        return self

    def table(self, df, max_rows=20, float_fmt="{:,.2f}"):
        d = df.head(max_rows).copy()
        for col in d.columns:
            if d[col].dtype.kind in "fc":
                d[col] = d[col].map(lambda x: float_fmt.format(x) if x == x else "")
        self._append(d.to_html(index=False, border=0, escape=False))
        return self

    def insights(self, items):
        """items: list of (洞察, 建议动作) 或 dict(text, action, level)。"""
        for it in items:
            if isinstance(it, (list, tuple)):
                text, action = it[0], (it[1] if len(it) > 1 else "")
                level = "info"
            else:
                text, action, level = it.get("text", ""), it.get("action", ""), it.get("level", "info")
            dot = f'<span class="dot" style="background:{LEVEL_COLOR.get(level,"#2c7be5")}"></span>'
            act = f'<br><span class="act">▸ 建议：{action}</span>' if action else ""
            self._append(f'<div class="insight">{dot}{text}{act}</div>')
        return self

    def close_section(self):
        if self.parts and isinstance(self.parts[-1], tuple):
            self.parts[-1][1].append("</div>")
        return self

    # ---- 渲染 ----
    def render(self) -> str:
        body = []
        for p in self.parts:
            if isinstance(p, tuple):
                seg = p[1]
                if not seg[-1].strip().endswith("</div>"):
                    seg = seg + ["</div>"]
                body.append("".join(seg))
            else:
                body.append(p)
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        return (f"<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'>"
                f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
                f"<title>{self.title}</title>{_CSS}</head><body><div class='wrap'>"
                f"<h1>{self.title}</h1><div class='sub'>{self.subtitle} · 生成于 {ts}</div>"
                + "".join(body)
                + "<div class='foot'>TradeFin_Insight · 自动生成报告（自包含，可离线打开）</div>"
                + "</div></body></html>")

    def save(self, filename) -> str:
        C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        path = C.REPORTS_DIR / filename
        path.write_text(self.render(), encoding="utf-8")
        return str(path)
