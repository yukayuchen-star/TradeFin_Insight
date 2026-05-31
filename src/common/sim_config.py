# -*- coding: utf-8 -*-
"""TradeFin_Insight 数据仿真 · 全局配置与常量（达仁堂中药制药模型，PRD 01）。

仅放“不变量/参数”，不放生成逻辑。所有随机性由 numpy Generator(seed=42) 驱动。
"""
from __future__ import annotations
from pathlib import Path

# ---- 路径 ----
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
GRAPH_DIR = DATA_DIR / "graph"
EDGELIST_DIR = GRAPH_DIR / "edgelist"
EVAL_DIR = DATA_DIR / "_eval"
FEATURES_DIR = DATA_DIR / "features"     # 特征宽表（可选落盘）
OUTPUTS_DIR = ROOT / "outputs"           # 结论 CSV（供 BI）
REPORTS_DIR = ROOT / "reports"           # HTML 报告
ENCODING = "utf-8-sig"

SEED = 42

# ---- 时间轴（PRD §1.3）----
START_MONTH = "2023-01"
END_MONTH = "2025-12"      # 36 个月
T0 = "2026-01-01"          # 仿真基准“当前日期”
CALC_DAYS_MONTH = 30       # 周转计算天数

# ---- 规模（PRD §12 已确认）----
N_CUSTOMERS = 200
N_SUPPLIERS = 30
N_MATERIALS = 70           # 中药材（原料）
N_PRODUCTS = 30            # 中成药（成品 SKU）

# ---- 信号目标（PRD §8 / §11，校验区间）----
BAD_DEBT_RATE_RANGE = (0.03, 0.06)
TOP1_CUSTOMER_SHARE_RANGE = (0.25, 0.32)
PRICE_OUTLIER_RATE_RANGE = (0.03, 0.05)
ANNUAL_GROWTH_RANGE = (0.08, 0.12)
GUIXI_SHOCK_MONTH = "2024-09"      # 贵细药材（牛黄）价格暴涨事件月
GUIXI_SHOCK_MULT = 1.5             # 环比 +50% 并维持高位

# ---- 维度枚举 ----
CUSTOMER_TYPES = ["公立医院", "民营医院", "连锁药店", "医药商业公司", "区域代理"]
HOSPITAL_GRADES = ["三级甲等", "三级", "二级", "一级"]
SALES_CHANNELS = ["医院", "零售药店", "商业批发", "OTC"]
CREDIT_GRADES = ["AAA", "AA", "A", "BBB", "BB", "B"]
COMPANY_SIZES = ["大型", "中型", "小型"]
DIST_TIERS = ["一级商业", "二级分销", "终端医院", "终端药店"]

SUPPLIER_CATES = ["GAP种植基地", "中药材专业市场", "产地贸易商", "进口代理"]
SUPPLIER_RATINGS = ["A", "B", "C", "D"]

MATERIAL_CATES = ["根茎类", "果实种子类", "全草类", "花叶类", "动物药", "矿物药", "贵细药材"]
DOSAGE_FORMS = ["滴丸", "蜜丸", "水丸", "散剂", "膏剂", "胶囊", "颗粒", "口服液"]
FUNC_CATES = ["心脑血管", "清热解毒", "解表祛暑", "补益安神", "外用", "呼吸"]
RX_TYPES = ["处方药", "OTC甲类", "OTC乙类"]

PROVINCES = ["天津", "北京", "河北", "山东", "河南", "江苏", "浙江", "广东",
             "四川", "湖北", "湖南", "辽宁", "陕西", "山西", "安徽", "福建"]
# 药材道地产区（用于产地依赖/地理网络）
DAODI_REGIONS = ["甘肃", "云南", "吉林", "内蒙古", "四川", "河南", "安徽",
                 "广东", "宁夏", "贵州", "山西", "西藏"]
PAY_METHODS = ["电汇", "承兑", "现金"]
COLLECT_METHODS = ["银行转账", "承兑汇票", "电汇", "现金"]

# ---- 命名素材 ----
# 部分真实达仁堂成品（其余程序化补足到 N_PRODUCTS）
DRT_PRODUCTS = [
    ("速效救心丸", "滴丸", "心脑血管", True),
    ("安宫牛黄丸", "蜜丸", "清热解毒", True),
    ("牛黄清心丸", "蜜丸", "补益安神", True),
    ("清咽滴丸", "滴丸", "清热解毒", False),
    ("藿香正气软胶囊", "胶囊", "解表祛暑", False),
    ("京万红软膏", "膏剂", "外用", False),
    ("血府逐瘀丸", "蜜丸", "心脑血管", False),
    ("通脉养心丸", "蜜丸", "心脑血管", False),
    ("六味地黄丸", "蜜丸", "补益安神", False),
    ("舒肝丸", "蜜丸", "补益安神", False),
    ("紫雪散", "散剂", "清热解毒", True),
    ("止嗽化痰丸", "蜜丸", "呼吸", False),
    ("感冒清热颗粒", "颗粒", "解表祛暑", False),
    ("益气养血口服液", "口服液", "补益安神", False),
    ("十滴水", "口服液", "解表祛暑", False),
    ("牛黄解毒片", "片剂", "清热解毒", True),
    ("复方丹参滴丸", "滴丸", "心脑血管", False),
    ("养血安神丸", "水丸", "补益安神", False),
]

# 部分真实中药材（含贵细标记）；其余程序化补足
DRT_MATERIALS = [
    ("当归", "根茎类", False), ("黄芪", "根茎类", False), ("丹参", "根茎类", False),
    ("三七", "根茎类", False), ("甘草", "根茎类", False), ("党参", "根茎类", False),
    ("白术", "根茎类", False), ("茯苓", "根茎类", False), ("川芎", "根茎类", False),
    ("地黄", "根茎类", False), ("金银花", "花叶类", False), ("连翘", "果实种子类", False),
    ("板蓝根", "根茎类", False), ("枸杞子", "果实种子类", False), ("山楂", "果实种子类", False),
    ("陈皮", "果实种子类", False), ("薄荷", "全草类", False), ("藿香", "全草类", False),
    ("黄芩", "根茎类", False), ("栀子", "果实种子类", False), ("石膏", "矿物药", False),
    ("朱砂", "矿物药", False), ("冰片", "矿物药", False),
    # 贵细药材
    ("牛黄", "贵细药材", True), ("麝香", "贵细药材", True), ("人参", "贵细药材", True),
    ("西红花", "贵细药材", True), ("川贝母", "贵细药材", True), ("冬虫夏草", "贵细药材", True),
    ("羚羊角", "贵细药材", True), ("珍珠", "贵细药材", True),
]

GUIXI_SHOCK_MATERIAL = "牛黄"   # 价格冲击的标的贵细药材
