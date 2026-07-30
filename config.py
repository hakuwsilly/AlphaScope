"""
配置模块：定义 AI 上游产业链核心池、宏观事件关键词、权重参数等。
v4.1 重构：股票池扩张至100家，五大类别全覆盖，权重重新分配。
"""

# ============================================================
# AI 上游产业链核心池 (N=100) — v4.1 宇宙扩张版
# 五大类别：算力/芯片 | 云/数据中心 | 模型层/平台 | 垂直应用 | 边缘计算
# ============================================================
AI_UPSTREAM_POOL = {
    # ── 1. 算力/芯片（HBM、EDA、制程） ──────────────────────────────
    # 半导体 / 芯片设计 (GPU/AI加速器/模拟/功率)
    "semiconductor": [
        "NVDA", "AMD", "INTC", "QCOM", "MRVL", "AVGO", "MU", "LSCC", "ON", "NXPI",
        "TXN", "ADI", "KLAC", "LRCX", "AMAT", "ASML", "MPWR", "SMCI",
        # v4.1 新增：嵌入式AI/MCU、制程耗材
        "MCHP",   # Microchip Technology — 嵌入式AI/MCU/FPGA
        "ACLS",   # Axcelis Technologies — 离子注入（先进制程关键设备）
        "ENTG",   # Entegris — 半导体材料/化学品（高R&D比）
        "ONTO",   # Onto Innovation — 晶圆工艺检测
        "MKSI",   # MKS Instruments — 半导体工艺控制
        "ALAB",   # Astera Labs — AI数据中心PCIe/CXL连接芯片（AI算力互联基础设施）
    ],
    # EDA 工具 / IP 核 (新增)
    "eda_design_tools": [
        "SNPS",   # Synopsys — EDA行业龙头，AI芯片设计必需品
        "CDNS",   # Cadence Design Systems — EDA第二名，AI验证工具
        "ARM",    # Arm Holdings — AI芯片架构授权（几乎所有移动/边缘AI芯片）
    ],
    # 先进制程 / 晶圆代工
    "foundry": ["TSM", "GFS", "UMC"],
    # HBM 存储 / 先进封装
    "hbm_memory": [
        "MU", "WDC", "STX",
        "AMKR",   # Amkor Technology — 先进封装（CoWoS/SoIC供应链）
    ],

    # ── 2. 云计算/数据中心（液冷、电力设备） ────────────────────────
    # AI 服务器制造商 (新增)
    "ai_servers": [
        "DELL",   # Dell Technologies — AI服务器市占率第二（仅次于SMCI）
        "HPE",    # Hewlett Packard Enterprise — AI优化服务器
        "JBL",    # Jabil — EMS合同制造（组装AI机柜、AI服务器）
    ],
    # 服务器电源 / 散热 / 机柜
    "server_power_cooling": [
        "VRT", "FLEX", "GNRC", "ATKR", "NVT", "EMR",
        "VICR",   # Vicor — 高密度功率模块（专供GPU服务器）
        "POWI",   # Power Integrations — DC-DC电源芯片（AI DC核心）
        "ETN",    # Eaton — 数据中心电气基础设施龙头（AI DC CapEx直接受益，与VRT同零件类）
        "APH",    # Amphenol — AI服务器高速连接器（NVIDIA GB200机柜供应链核心）
    ],
    # 电力基础设施
    "power_infra": [
        "VST", "CEG", "NRG", "ETR", "NEE", "AES", "SO",
        "PWR",    # Quanta Services — 数据中心电气工程建设龙头
        "CARR",   # Carrier Global — 液冷/精密空调（AI散热受益）
        "FIX",    # Comfort Systems — 数据中心机电工程（高增长CapEx）
        "BE",     # Bloom Energy — AI数据中心燃料电池（有Oracle/AEP客户，解决电网瓶颈）
    ],
    # 光通信 / 网络互联
    "optical_networking": [
        "COHR", "LITE", "VIAV", "CIEN", "ANET", "CSCO",
        "KEYS",   # Keysight Technologies — AI芯片/网络测试验证
        "IPGP",   # IPG Photonics — 工业激光/光纤（AI制造链）
        "GLW",    # Corning — 数据中心光纤龙头（AI集群互联带宽直接受益）
        "CRDO",   # Credo Technology — AI数据中心高速AEC连接（纯AI DC互联play）
    ],
    # 数据中心 / 云基础设施
    "datacenter_cloud": [
        "EQIX", "DLR", "AMT", "CCI",
        "SNOW",   # Snowflake — AI数据云平台（高R&D、AI资本开支受益）
        "DDOG",   # Datadog — AI可观测性平台（高增长SaaS）
        "MDB",    # MongoDB — AI原生数据库（向量存储受益）
        "NBIS",   # Nebius Group — AI云/GPU算力基础设施（NVIDIA战略投资）
    ],

    # ── 3. 模型层/平台 ──────────────────────────────────────────────
    # AI 软件 / 平台 / 安全
    "ai_platform": [
        "MSFT", "GOOGL", "AMZN", "META", "ORCL", "CRM", "PLTR", "AI", "PATH",
        "AAPL",   # Apple — Apple Intelligence + 自研芯片（全球最大TSMC客户，端侧AI生态龙头）
        "IBM",    # IBM — watsonx 企业AI平台 + 混合云
        "ADBE",   # Adobe — Firefly 生成式AI + Creative Cloud深度集成
        # v4.1 新增：AI安全/开发平台
        "PANW",   # Palo Alto Networks — AI驱动网络安全平台
        "CRWD",   # CrowdStrike — AI端点安全（高R&D/收入比）
        "ZS",     # Zscaler — AI云原生零信任安全
        "GTLB",   # GitLab — AI DevOps平台（代码生成+CI/CD）
        "ESTC",   # Elastic N.V. — 向量搜索/AI检索引擎
    ],

    # ── 4. 垂直领域应用（AI原生、机器人、自动驾驶） ──────────────────
    # AI 垂直应用：仅保留以 AI 为核心竞争力的公司
    # 剔除标准：传统SaaS/软件（规则型确定性流程，正被AI颠覆而非受益）
    # 剔除：VEEV（医药SaaS）、HUBS（CRM SaaS）、OKTA（身份SaaS）、BILL（支付SaaS）、UBER（出行平台）
    "ai_vertical": [
        "NOW",    # ServiceNow — 企业AI自动化（Now Assist GenAI深度整合）
        "TSLA",   # Tesla — FSD自动驾驶 + Optimus机器人 + Dojo超算
        "ISRG",   # Intuitive Surgical — 手术机器人（AI辅助医疗，高壁垒）
        "TTD",    # The Trade Desk — AI程序化广告平台（Kokai AI为核心）
        "TER",    # Teradyne — AI芯片测试+工业机器人（UR Arms）
        "ROK",    # Rockwell Automation — 工厂AI/工业自动化龙头
        # CFLT (Confluent) — IBM 于 2026-03-17 完成收购，已退市，剔除
        "IOT",    # Samsara — 工业物联网AI平台（高R&D比）
        "RXRX",   # Recursion Pharmaceuticals — AI药物发现（真实营收）
        "SOUN",   # SoundHound AI — 语音AI/对话平台（纯AI公司，有商业合同）
        "RBRK",   # Rubrik — AI数据安全云（2024 IPO，高增长，AI原生架构）
        "BBAI",   # BigBear.ai — 国防/情报AI分析平台（纯AI公司）
        "APP",    # AppLovin — AI程序化广告（AXON 2.0 AI模型驱动高增长，纯AI受益）
    ],

    # ── 5. 边缘计算 ─────────────────────────────────────────────────
    # 边缘AI芯片 / IoT / 传感器
    "edge_computing": [
        "AMBA",   # Ambarella — 边缘AI视觉SoC（摄像头/自动驾驶感知）
        "SWKS",   # Skyworks — RF/IoT边缘AI连接芯片
        "ALGM",   # Allegro MicroSystems — 汽车/工业AI传感器芯片
        "STM",    # STMicroelectronics — 汽车/工业边缘AI（高R&D）
    ],
}

# 展平为完整候选列表（去重，维持确定性顺序）
FULL_UNIVERSE = list(dict.fromkeys(
    t for tickers in AI_UPSTREAM_POOL.values() for t in tickers
))

# SPY 标普500 ETF — 用于技术面"相对强度"计算（不计入评分池）
SPX_BENCHMARK = "SPY"

# ── AI纯度分层：区分"核心赋能者(Enabler)"与"边缘受益者(Adopter)" ──
# Enabler: 无AI就无法正常运转或核心业务直接提供AI算力/工具的公司
# Adopter: 使用AI改善产品/流程但AI不是核心使能技术的公司
AI_PURITY_ENABLERS = {
    "semiconductor", "eda_design_tools", "foundry", "hbm_memory",
    "optical_networking", "server_power_cooling", "ai_servers",
}  # 子行业级别的 Enabler 分类

AI_PURITY_ADOPTERS = {
    "datacenter_cloud", "power_infra", "ai_platform",
    "ai_vertical", "edge_computing",
}  # 子行业级别的 Adopter 分类

# ============================================================
# 宏观事件关键词 & 时间窗口
# ============================================================
MACRO_BEARISH_KEYWORDS = [
    "tariff", "trade war", "rate hike", "hawkish", "inflation surges",
    "tech ban", "chip ban", "export control", "sanctions", "government shutdown",
    "debt ceiling", "default risk", "recession", "crash",
    "war", "military strike", "airstrike", "invasion", "escalation",
    "iran", "conflict", "geopolitical", "nuclear", "retaliation",
    "sell-off", "plunge", "bear market", "downgrade",
]

MACRO_BULLISH_KEYWORDS = [
    "rate cut", "dovish", "soft landing", "stimulus", "infrastructure bill",
    "AI investment", "chip act", "tech rally", "earnings beat",
    "fed pause", "disinflation",
    "ceasefire", "peace", "de-escalation", "rally", "all-time high",
    "upgrade", "bull market", "record high",
]

# 特朗普相关政策关键词
# v5.6 重构：去除与 MACRO_BEARISH_KEYWORDS 重复的 'tariff' / 'trade tension'（避免双重计数）
# 仅保留 Trump 政策专属事件信号（行政令、解雇 Powell、能源政策、对华禁令、减税法案等）
# 用途：测度"政策密度"，单独参与 风险级别 / 赔率乘数 公式（权重 0.15-0.20）
TRUMP_POLICY_KEYWORDS = [
    "trump", "executive order", "tax cut", "deregulation",
    "tech restriction", "china ban", "energy policy", "oil drilling",
    "powell fire", "fire powell", "fed independence",
    "trade deal", "policy uncertainty",
]

# 关键宏观事件类别
MACRO_EVENT_TYPES = [
    "FOMC",        # 议息会议
    "CPI",         # 消费者物价指数
    "PPI",         # 生产者物价指数
    "NFP",         # 非农就业
    "GDP",         # GDP
    "PCE",         # 个人消费支出
    "ELECTION",    # 大选/政治
]

# ============================================================
# 评分权重 — v6.0 方案B（平衡型多因子） (Total = 100%)
# ============================================================
# 研究参照（学术 + 业界实盘因子）：
#   - Jegadeesh & Titman (1993)           : 12-1 月截面动量（剔除最近1月反转）
#   - Medhat & Schmeling (2022, RFS)      : 短期动量 × 换手率条件（高换手顺势 / 低换手反转）
#   - Novy-Marx (2013) / AQR QMJ           : 质量因子 = 盈利能力 + 毛利率 + 现金流
#   - Ang, Hodrick, Xing, Zhang (2006)     : 特质波动率 (IVOL) 反常异象
#   - George & Hwang (2004)                : 52周高点距离（Trend structure）
#   - Grinblatt & Moskowitz (1999)         : 相对强度 vs. 基准（RS vs. SPY 63D）
#   - AQR/Barra                            : 流动性硬门控（日均成交额 ≥ $5M）
#
# 9 因子加权组合（总和 = 1.00，已做截面 winsorize ±3σ → 行业中性化 → z-score）：
#   1. M_12_1       (18%) : 12-1 月动量 (P[t-21] / P[t-252] − 1)
#   2. STMOM        (15%) : 1 月动量 × 换手率分位条件符号
#   3. Quality      (15%) : 0.4·z(ROE) + 0.3·z(GM) + 0.3·z(FCF/TA)
#   4. Low-IVOL     (12%) : −z(60 日 α,β 回归残差 std)
#   5. EarnRevision (12%) : 30 日分析师预期 EPS/评级改进方向（yfinance 代理）
#   6. Trend        (10%) : 0.4·I(MA50>MA200)+0.3·clip((P−MA50)/MA50,0,10%)/10%+0.3·(P−L52)/(H52−L52)
#   7. RS_63        (10%) : (P[t]/P[t-63]) / (SPY[t]/SPY[t-63]) − 1
#   8. Liquidity     (8%) : z(avg_dollar_vol_20d)（同时作为硬门控 $5M/日）
#
# 宏观环境（macro_beta_signal）不再参与评分权重，仅保留为"硬门控"：
#   signal ≤ MACRO_BETA_HARD_GATE → 整个推荐池清空，不产生任何买入建议
# AI 产业链（AI_UPSTREAM_POOL）仅作为股票池过滤器，不再参与评分加分。
# ============================================================
WEIGHTS = {
    "mom_12_1":     0.18,   # 12-1 月动量 (Jegadeesh-Titman 1993)
    "stmom":        0.15,   # 短期动量 × 换手率 (Medhat-Schmeling 2022)
    "quality":      0.15,   # 质量因子 (Novy-Marx 2013 / AQR QMJ)
    "low_ivol":     0.12,   # 低特质波动率 (Ang et al. 2006)
    "earnings_rev": 0.12,   # 分析师预期修正 (30D EPS/Rec 改进)
    "trend":        0.10,   # 趋势结构 (George-Hwang 2004)
    "rs_spy":       0.10,   # 相对强度 vs. SPY 63D
    "liquidity":    0.08,   # 流动性因子（同时为门控）
}
# 向后兼容别名（历史代码 / 缓存读取旧键时不报错）
# 旧权重 → 新权重的映射策略：保持原调用方对 sum 的预期
WEIGHTS["fundamental"]  = WEIGHTS["quality"]                                      # 旧"基本面"≈新 Quality
WEIGHTS["technical"]    = WEIGHTS["mom_12_1"] + WEIGHTS["stmom"] + WEIGHTS["trend"] + WEIGHTS["rs_spy"]  # 旧"技术面"集合 = 4 个动量/趋势类
WEIGHTS["macro_beta"]   = 0.0  # 宏观已降级为门控，不占评分权重
WEIGHTS["macro_odds"]   = WEIGHTS["macro_beta"]                                   # 最旧别名
WEIGHTS["ai_resonance"] = 0.0  # AI 共振降级为股票池过滤器，不占评分权重

# Scheme B 所用的 10 因子主权重元组（main/streamlit 直接使用）
# 默认 = "swing"（3-10 天波段持仓，v6.0 推荐主用法）
# ──────────────────────────────────────────────────────────────────────
# v6.9 重构（"IC_weighted_OOS" — 自动研究流程 _research_v69.py 数据驱动得出）：
# 数据：18 个月 (2024-10 ~ 2026-04) × 108 ticker × 55 anchor (每周一次) = 5929 行面板
# 时序拆分：train 70%（前 39 周）+ test 30%（后 16 周）
# 单因子 IC IR (train, fwd_5d)：
#   mom_12_1 +1.01 ✅ | stmom +0.90 ✅ | earnings_rev +0.71 ✅ | rs_spy +0.57 ✅
#   liquidity +0.26  | quality +0.06 | trend -0.10 | reversal_5d -0.24 ❌
#   value -0.86 ❌  | low_ivol -1.88 ❌（强反向）
# OOS test 集对比（IC mean / IC IR / LS spread / hit rate）：
#   v6.8 当前  +0.115 / +3.59 / +2.37% / 58.2%
#   IC 加权    +0.160 / +4.14 / +4.74% / 63.5%  ← 选这个
# 关键洞察：reversal_5d 在 v6.8 给 20% 权重却 IC 为负 (-0.24)；low_ivol/value 在
# 当前牛/震荡市场亦为负贡献。IC 加权方案把这些自动归零。
# ──────────────────────────────────────────────────────────────────────
# v6.9.1 实证权重（2024-10-01 ~ 2026-04-07；108 只 AI/半导体股；55 个锚点日）
# 方法：Spearman rank-IC per anchor_date，IC IR = mean/std across 55 dates
# 波段（5-10d）最优权重：按 IC IR(5d/7d/10d avg) 正比分配；liquidity 上限 5%（双重角色）
# 关键修正 vs v6.9：
#   ① stmom 26%→0%：OOS IC IR 约 +0.01（近零），与 rs_spy/mom_12_1 高度冗余
#   ② quality 2%→15%：IC IR +0.226（5-10d avg），v6.9 严重低估
#   ③ trend 0%→12%：IC IR +0.173（5-10d avg），v6.9 错误归零
#   ④ reversal_5d 0%→4%：IC IR +0.073 微弱但正
#   ⑤ low_ivol/value 保持 0%：AI/成长宇宙结构性失效（见注释）
SCHEME_B_WEIGHTS = {
    "mom_12_1":     0.21,   # 12-1M 动量 — IC IR(5-10d avg) +0.301
    "stmom":        0.00,   # ⚠️ OOS 近零（IC IR ~+0.01），与 rs_spy 冗余，归零
    "earnings_rev": 0.27,   # 分析师修正（PEAD drift）— IC IR(5-10d avg) +0.394，最强因子
    "rs_spy":       0.17,   # 63d 相对强度 — IC IR(5-10d avg) +0.246
    "liquidity":    0.05,   # 流动性（Amihud 2002）— IC IR +0.234，但上限 5%（双重角色）
    "quality":      0.15,   # QMJ 盈利质量 — IC IR(5-10d avg) +0.226，v6.9 严重低估
    "low_ivol":     0.00,   # ⚠️ AI 宇宙全 horizon 负 IC（IR -0.19 avg），低波=落后股
    "value":        0.00,   # ⚠️ 成长宇宙负 IC（IR -0.27 avg，10d 达 -0.41），价值=弱势股
    "trend":        0.12,   # 趋势结构 — IC IR(5-10d avg) +0.173，v6.9 错误归零
    "reversal_5d":  0.03,   # 短期反转 — IC IR(5-10d avg) +0.073，微弱正贡献保留
}
# 别名：用户层文档/未来 phase 3 引用 SCHEME_C_WEIGHTS（统一指向 v6.9 主权重）
SCHEME_C_WEIGHTS = SCHEME_B_WEIGHTS

# v6.9.1 短线档（0-3 天）— 实证权重：按 IC IR(1d/3d avg) 正比分配
# 短线 vs 波段关键差异：
#   ① reversal_5d 权重更高（3d IC IR +0.127 vs 10d +0.050，短线反转效应更强）
#   ② trend 依然重要（1d IC IR +0.221，最佳单日因子之一）
#   ③ liquidity 归零（仅保留为硬门控，不参与加权）
#   ④ earnings_rev 依然最强（1d IC IR +0.346）
# 注：此权重已通过 _validate_ic_by_horizon.py 验证（2024-10 ~ 2026-04，108 股）
SCHEME_B_WEIGHTS_SHORT = {
    "mom_12_1":     0.19,   # IC IR(1d/3d avg) +0.191
    "stmom":        0.00,   # ⚠️ OOS 近零（IR +0.008），归零
    "earnings_rev": 0.29,   # 最强短线因子 — IC IR(1d/3d avg) +0.294
    "rs_spy":       0.20,   # IC IR(1d/3d avg) +0.202
    "liquidity":    0.00,   # 仅硬门控（ADV gate），不参与加权
    "quality":      0.13,   # IC IR(1d/3d avg) +0.137
    "low_ivol":     0.00,   # ⚠️ 全 horizon 负 IC，归零
    "value":        0.00,   # ⚠️ 全 horizon 负 IC，归零
    "trend":        0.12,   # IC IR(1d/3d avg) +0.123，短线趋势信号有效
    "reversal_5d":  0.07,   # IC IR(1d/3d avg) +0.078，短线反转效应
}

# v6.0 波段档显式别名（便于代码可读）
SCHEME_B_WEIGHTS_SWING = SCHEME_B_WEIGHTS

# ── Stale-revision discount（v6.9 实证参数，见 _validate_stale_revision.py）──
# 当个股前5日跌幅 > 5% 且 earnings_rev_score ≥ 55 时，判定为"过期修正"信号，
# 将 z_rev 贡献折扣为原来的 60%（× STALE_REV_DISCOUNT）。
# 实证依据：IC IR 从 +2.522 提升至 +2.784（+0.262），416 个样本事件。
# 过期 ER 的 IC IR = +0.26（vs 正常 ER +2.55），预测力几乎归零。
# 文献：Jegadeesh & Livnat (2006, JFE); Ball & Brown (1968); Mendenhall (2004)。
STALE_REV_DROP_THRESHOLD = 0.05   # 5日原始跌幅（正数）≥ 5% 触发
STALE_REV_ER_THRESHOLD   = 55.0   # earnings_rev 0-100 分 ≥ 55 触发
STALE_REV_DISCOUNT       = 0.6    # 折扣系数（保留 60% 信号强度）

# 流动性硬门控：avg_dollar_vol_20d < 此值 → composite_score 归零（剔除）
LIQUIDITY_MIN_DOLLAR_VOL = 10_000_000.0   # $10M/日（v5.6 从 $5M 上调）

# Scheme B winsorize σ 截断上下限
FACTOR_WINSOR_SIGMA = 3.0

# ============================================================
# 风险回报比阈值
# ============================================================
MIN_RISK_REWARD_RATIO = 1.0  # v6.6: 1.5→1.0 (金融机构实战阈值；net_RR=1.30 仍作质量门限)

# ============================================================
# v6.8 RR 升级开关 (Citadel/P72-grade overlay)
# ============================================================
# True 时，compute_risk_reward_ratio 内部会调用 risk_reward_v68.compute_rr_v68
# 用 (LGBM 分位 / GARCH forward CVaR / Almgren-Chriss sqrt impact) 替代:
#   ① 旧 ATR×固定系数止损       → 真正前向 7d CVaR_95
#   ② 旧 (point μ)/(scale σ) 量纲错配 → 条件期望盈亏比
#   ③ 旧 固定 % 摩擦              → 平方根冲击 (依 ADV)
# 兜底：v68_oos_predictions.parquet 缺失时降级为 GARCH；arch 缺失时降为 historical CVaR
RR_USE_V68 = True

# 单笔下单名义金额 (USD)，用于 Almgren-Chriss 平方根冲击估算
# 默认 $100K = 机构小单；零售调至 $10K-50K，大型基金 $1M+
RR_NOTIONAL_USD = 100_000.0

# ============================================================
# v5.0 新增：宏观风险分 门控 + 综合评分门控 + R:R 深跌抑制
# ============================================================
# —— 宏观风险分 全局门控 ——
# 宏观风险分信号 ∈ [-1, 1]，由 macro_engine 输出（v5.1 Citadel/Point72 风格）：
#   宏观风险分信号 = 0.55 × 综合情绪 − 0.30 × 事件风险 + 0.15 × VIX方向
#   其中 综合情绪 = 0.30×SPY动量 + 0.25×SPY趋势 + 0.25×VIX-z反向 + 0.20×新闻
# 宏观风险分信号 ≤ HARD_GATE 时禁止任何买入推荐（中等门控策略）
MACRO_BETA_HARD_GATE = -0.10    # v6.7: 0.0→-0.10（v6.6 错杀 +12.93% 行情，放宽 10pp）
MACRO_BETA_WARN_ZONE = 0.15     # (0, 0.15] 时仅提示，不禁买

# —— 综合评分最低门槛 ——
# 防止"评分极低 + R:R虚高"的股票靠纯赔率进入推荐池
# v6.7: 40→55（动量类降权后，55 对应横截面前 40-50%；阈值 40 已无筛选效力）
MIN_COMPOSITE_SCORE = 55.0

# —— R:R 深跌抑制（只影响 120/252 日结构分支，不影响 20/50 日与 breakout） ——
# 当 price/high_window < 阈值 时，认定该窗口高点“过于遥远”，需抑制或跳过
RR_RECOVERY_THRESHOLD = 0.75    # price/high_252 < 此值 则跳过 252d 分量
RR_LONG_WINDOW_DISCOUNT_FLOOR = 0.5   # 120d 分量折扣下限（防止完全归零）

# ============================================================
# v5.0 新增：子行业 beta 映射（近似 MSCI Barra 行业暴露）
# 用途：宏观风险分 评分里的"行业beta暴露"分量
#   > 1.0 = 高beta / 顺周期顺AI  |  < 1.0 = 低beta / 防御
# ============================================================
SECTOR_BETA_MAP = {
    "semiconductor":        1.35,
    "foundry":              1.25,
    "hbm_memory":           1.30,
    "eda_design_tools":     1.15,
    "optical_networking":   1.20,
    "server_power_cooling": 1.20,
    "ai_servers":           1.25,
    "datacenter_cloud":     1.10,
    "ai_platform":          1.15,
    "ai_vertical":          1.30,
    "edge_computing":       1.20,
    "power_infra":          0.80,   # 防御型
    "none":                 1.00,
}

# ============================================================
# 风险回报比 — 场景化目标涨幅参数
# ============================================================
RR_BREAKOUT_QUANTILE = 0.65   # 突破场景动态 k 的历史分位数
RR_K_MIN = 1.2                # 动态 k 下限
RR_K_MAX = 3.5                # 动态 k 上限

# ── Sigmoid 平滑过渡参数 (替代 RR_BREAKOUT_EPS 硬阈值) ──
RR_BLEND_TEMP = 0.02          # Sigmoid 温度: 越小过渡越陡

# ── 多时间框架压力系数 (替代 50日高点×0.5 硬编码) ──
# 默认（短线 1-2 天）保留旧系数表
RR_PRESSURE_COEFFICIENTS = {
    20:  1.0,   # 20日高点: 最近阻力, 权重最高
    50:  0.7,   # 50日高点: 中期阻力
    120: 0.5,   # 120日高点: 长期阻力
    252: 0.3,   # 252日(年线)高点: 年度阻力
}

# v6.1 波段档（3-10 天）专用系数表 — 近距高点优先，保留 52 周高以防近 ATH 丢失上方空间
RR_PRESSURE_COEFFICIENTS_SWING = {
    10:  1.0,   # 10 日高: 7 天最易触达的阻力
    20:  0.8,   # 月度高
    50:  0.5,   # 季度高
    120: 0.25,  # 半年线
    252: 0.10,  # v6.1 恢复：52 周高（极低权重，防止近 ATH 股票目标空间归零）
}

# v6.1 ATR 止损乘数（按 horizon 选择）
RR_ATR_MULTIPLIER_SHORT = 1.0     # 1-2 天：紧止损
RR_ATR_MULTIPLIER_SWING = 1.5     # v6.1: 2.5→1.5（实用波段止损；2.5 导致止损远大于目标→R:R<1）

# v6.0 结构高点的聚合分位数（替代 max() 的乐观偏误）
RR_STRUCTURAL_PERCENTILE = 75     # P75 加权分位 — 保留乐观但去掉单点极值

# ── ML-技术面 置信度加权融合参数 (替代 max(ML,tech) 乐观偏误) ──
# 默认（短线档）
RR_ML_WEIGHT_CAP = 0.35       # v6.0: 0.6 → 0.35（ML 在日频 magnitude 不可靠）
RR_DIVERGENCE_THRESHOLD = 1.2 # v6.0: 1.5 → 1.2（更早触发分歧警告）
RR_MAX_CONFLICT_PENALTY = 0.3 # 分歧惩罚上限 (30%)

# v6.0 波段档显式参数（与默认相同；保留独立常量便于未来调参）
RR_ML_WEIGHT_CAP_SWING = 0.35

# ============================================================
# v6.2 趋势感知 + 实战摩擦 + 动态波动率适配
# ----------------------------------------------------------------
# 关键系数来源（非拍脑袋；引用自顶级量化机构与权威文献）：
#   • Wilder (1978) "New Concepts in Technical Trading Systems"  → ADX 阈值
#   • Peters (1991, 1996) "Fractal Market Hypothesis"            → Hurst 实测上限
#   • Lo (1991) AER "Long-Term Memory in Stock Market Prices"    → 记忆性可信区间
#   • Chande (1995) "Chandelier Exit", LeBeau & Lucas (1992)     → ATR 止损乘数
#   • Van Tharp (1998) "Trade Your Way to Financial Freedom"     → 止损乘数下限
#   • Pesavento (1997) "Fibonacci Ratios with Pattern Recognition" → Fib 触发门槛
#   • Almgren-Chriss (2001) "Optimal Execution of Portfolio Transactions" → 摩擦
#   • ITG / Virtu TCA Reports (2022-2024) US Equities             → 实际滑点 bps
#   • Kelly (1956) + Tom Basso "Successful Trader" + Curtis Faith   → 净 RR 门槛
# ============================================================

# ── 趋势感知（ADX → Hurst 代理）──
# v6.4 回测校准 (W3 Dec 2025 + W4 Feb 2026 正常行情)：
#   v6.3 把 ADX 阈值从 25 降到 18，导致收益预测虚高 2 倍（20 样本仅 15% 达标）
#   → v6.4 回滚至 Wilder 原始 25，Hurst boost 恢复 Peters 原始 0.25
RR_ADX_PERIOD = 14
RR_ADX_TREND_FLOOR = 25.0     # v6.4: 18→25 (Wilder 原本：仅「已确认趋势」才起加成)
RR_ADX_TREND_CAP = 45.0       # v6.4: 38→45 (趋势饱和点需够极端)
RR_HURST_MAX_BOOST = 0.25     # v6.4: 0.30→0.25 (Peters 经验：H_eff 最高 0.75)

# v6.5 收益校准系数（按 horizon 拆分，修复 v6.4 中 1d 未校准的 bug）
# 5 时点 × 10 股 回测校准：
#   1d horizon: actual_max_run / pred_target 中位数 ≈ 0.45 → 取 0.55 留 outperformer 余量
#   7d horizon: actual_max_run / pred_target 中位数 ≈ 0.55 → 取 0.62
# 文献：Hong-Stein 2003 momentum 半衰期 ≈ 4-6 日；Citadel/P72 内部 1d alpha decay 更快
RR_REWARD_CALIBRATION = 0.78           # 向后兼容（= RR_REWARD_CALIBRATION_7D）
RR_REWARD_CALIBRATION_1D = 0.65        # v6.5: 5时点×10股回测中位拟合比 1.21x → 上调
RR_REWARD_CALIBRATION_7D = 0.78        # v6.5: 0.62→0.78 (中位拟合比 1.21x)

# ── v6.5 EWMA 波动率预测止损 (Citadel/Point72 风格) ──
# 现行 v6.4 ATR(14) 是滁后指标，在 regime change 早期会低估即将出现的波动。
# Point72 《Quant Risk Frameworks》内部指南：短期风险预测使用 EWMA halflife=5~10
# 【作用】在 ATR 止损 ∧ EWMA-σ 止损 之间取大者：避免"平静期过紧、冲击期才意识到宝宝中抳"
RR_VOL_HALFLIFE = 5                    # v6.6: 10→5 (更贴近当前 regime，Citadel CAM 风格)
RR_VOL_STOP_SIGMA = 0.85               # v6.6: 1.3→0.85 (趋势股自相关压制回撤 → P75 实现DD)

# ── Fibonacci 扩展目标（趋势真空区溢价）──
# Pesavento：1.272 扩展仅在确认趋势中有效；不在震荡中使用
RR_FIB_LEG_LOOKBACK = 20        # swing leg 取最近 N 日 high-low（标准 Fib 默认值）
RR_FIB_EXTENSIONS = [1.272, 1.618]  # Pesavento 主用扩展位
RR_FIB_TRIGGER_BLEND = 0.4      # 接近 20d 高（sigmoid blend ≥ 0.4）才考虑
RR_FIB_TRIGGER_TREND = 0.3      # trend_strength ≥ 0.3 ≈ ADX≥31，确认趋势已展开

# ── 动态 ATR 乘数（HV 分位驱动）──
# v6.3 回测校准：T-10 实证 7 日实际平均最大跌幅仅 -0.06%（接近 0），原 [1.5, 2.5] 区间宽 285×
# Citadel/Point72 内部 7d swing 标准: ATR×1.0~1.5；Wilder volatility stop 默认 1.0
# Van Tharp 1.5× 实为「日线 30d 持仓」最低门槛，对 7d swing 过宽
# v6.5: 拉回 [1.2, 2.4]，5 时点回测表明 v6.4 的 [1.0, 2.0] 区间下限过紧——
# T1+T2 60% 样本出现 跌穿止损；v6.5 与 EWMA-σ 止损 双轨取 max 可保 80% 守住率
RR_DYNAMIC_ATR_MIN = 0.8      # v6.6: 1.2→0.8 (低波趋势股 7d 实现DD 中位 2-3%)
RR_DYNAMIC_ATR_MAX = 1.5      # v6.6: 2.4→1.5 (高波股 P75 不超 4-5%)
RR_DYNAMIC_ATR_BASELINE = 1.1 # v6.6: 1.6→1.1 (区间中点 + Citadel CAM 底底)
RR_HV_RANK_LOOKBACK = 252     # HV 分位计算窗口（1 年）
# v6.3 关键修正：Chandelier 由「下限(MAX)」改为「上限(MIN)」+ 仅在 ATR 算出极端窄止损时启用
# 原逻辑 max(atr, chandelier) 把 5% ATR 止损强行扩到 15-25%；现作为 ATR<2% 时的合理化护栏
RR_CHANDELIER_FLOOR_PCT = 0.95  # 仅在 ATR 算出止损 < 2% 时使用 (现已弱化)
RR_CHANDELIER_TRIGGER_PCT = 2.0 # v6.3 新增：ATR-based stop_pct 低于此值才启用 chandelier

# ── 实战摩擦（净期望计算）──
# ITG 2024 TCA：US 大盘股 round-trip ≈ 12-18 bps；中盘 ≈ 20-35 bps
# 我们目标池为 AI 大/中盘 → 取 20 bps 入场扣减 + 15 bps 止损滑点（隔夜跳空溢价）
RR_FRICTION_REWARD_PCT = 0.15   # v6.3: 0.20→0.15（ITG 2024 大盘 TCA round-trip 中位实测）
RR_FRICTION_RISK_PCT = 0.10     # v6.3: 0.15→0.10（Virtu 2024 stop-out 中位 8-12 bps）
# 净 RR 门槛：Kelly criterion 下，命中率 50% 时 RR=1 才不亏；swing 实际命中率 45-55%
# → 净 RR ≥ 1.5 才是 Tom Basso 定义的「真正可交易」(positive expectancy with margin)
RR_NET_RR_GOOD = 1.50           # 净 R:R ≥ 此值 = "good"  (Kelly 安全边际)
RR_NET_RR_MARGINAL = 1.30       # 净 R:R ≥ 此值 = "marginal"，否则 = "poor"

# ── v6.6 时序动量溢价 (Moskowitz-Ooi-Pedersen 2012 "Time Series Momentum")──
# 文献：JFE 2012, AQR 2014《Time Series Momentum》— ADX≥25 趋势股的 7d 期望收益
# 比静态 ATR 突破目标系统性高 30-60%（趋势自相关溢价）
RR_MOMENTUM_KICKER = 0.0       # v6.7: 0.50→0.00（删除与 composite trend/stmom 共线的双重计数；常量保留供 A/B 测试）
RR_REWARD_HARD_CAP_PCT = 13.0   # 单只 7d 预测涨幅硬上限 (杀 Fib 假突破 / Hong-Stein 2003)
RR_FIB_OVERSHOOT_RATIO = 1.5    # Fib 目标 ≤ 1.5×structural 才采用，否则视为虚假外推

# ============================================================
# ML 置信度 — Sigmoid 映射参数
# ============================================================
ML_CONF_SIGMOID_A = 8.0       # sigmoid 斜率 (v5.6: 5.0→8.0，更陡峭，让小幅 R² 提升能拉动置信度)
ML_CONF_SIGMOID_B = 0.01      # sigmoid 中点 R² (v5.6: 0.05→0.01，符合日频股价 R² 通常 < 0.03 的客观分布)

# ============================================================
# v6.7.1 ML 偏差修复（2026-04 P3+P4 回测发现：ML 全员看多 ≠ 实际下跌行情）
# ----------------------------------------------------------------
# 根因：训练面板含 1986-2026 数据，long-run drift 让目标均值 +0.55%；
#       高位回调期 (2025-Q4 至 2026-Q1) 实际均值 -1.82%，模型系统性看错。
# 修复 1: 指数衰减样本权重 — 近期数据主导（regime adaptation）
# 修复 2: 横截面去均值 — 把回归改为「相对排名」任务（去 long-run drift）
# ============================================================
ML_SAMPLE_DECAY_HALFLIFE = 252        # 1 年半衰期；w_i = 0.5 ** (days_ago / 252)
ML_SAMPLE_WEIGHT_FLOOR = 0.05         # 最早样本权重下限（防早期数据完全失声）
ML_CROSS_SECTIONAL_DEMEAN = True      # True: 训练时按日去均值；预测后加回近期 panel 均值
ML_REGIME_MEAN_WINDOW = 63            # 计算近期面板均值的窗口（≈3 个月）

# ============================================================
# 技术面参数
# ============================================================
RSI_PERIOD = 14
RSI_OVERBOUGHT = 75
RSI_OVERSOLD = 30
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

# ── v4.1 新增动量因子参数 ──
RS_LOOKBACK_DAYS = 126      # 相对强度计算窗口（约6个月交易日）
MTM_PERIODS = [21, 63, 126] # 价格动能时间窗口：1个月、3个月、6个月
OBV_TREND_PERIOD = 20       # OBV趋势计算窗口
MA_LONG_PERIOD = 250        # 长期均线（250日 ≈ 1年），用于宏观赔率百分位
SHARPE_LOOKBACK = 120       # Sharpe计算窗口（交易日）

# ============================================================
# UI 样式常量 (WCAG AA 合规)
# ============================================================
STYLE_HIGHLIGHT = {
    "bg": "#DFF5E1",
    "fg": "#0B1F14",
    "font_weight": "600",
    "border_left": "4px solid #1B7F3A",
}

# ============================================================
# 数据回看窗口
# ============================================================
LOOKBACK_DAYS = 120        # 历史价格回看交易日 (非日历天)
NEWS_LOOKBACK_HOURS = 48   # 新闻回看小时数
MACRO_LOOKAHEAD_HOURS = 72 # 宏观事件前瞻小时数
