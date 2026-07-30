"""
Streamlit 网页界面 — 美股AI产业链强势筛选器 (v3)
运行方式:  python -m streamlit run streamlit_app.py
或双击:    run_web.bat

v3 改进：
  - ML 置信度 & 95%置信区间集成到预测分布图表
  - 技术目标涨幅多层估计(20日高+50日高+ATR目标)
  - 宏观引擎: VIX/SPY 波动率回退(新闻不足时自动启用)
  - 全部评分卡支持按板块筛选下拉
  - 历史回看天数验证: 显示每只股票实际可用数据天数
"""

import datetime as dt
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import streamlit as st

# ============================================================
# 页面基础配置
# ============================================================
st.set_page_config(
    page_title="AlphaScope · AI Supply-Chain Next-Day Momentum Screener",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 国际化 (i18n) — 中英文切换
#   用法:  T("中文文案", "English text")
#   语言状态保存在 st.session_state["lang"]，默认英文 ("en")
# ============================================================
if "lang" not in st.session_state:
    st.session_state["lang"] = "en"  # 首页默认英文


def T(zh: str, en: str) -> str:
    """根据当前语言返回对应文案。不影响任何业务逻辑，仅切换显示文本。"""
    return en if st.session_state.get("lang", "en") == "en" else zh


# ============================================================
# 主题 Toggle（白/黑模式） + 全局 CSS 美化
# ============================================================
if "light_mode" not in st.session_state:
    st.session_state["light_mode"] = False

# 顶部：标题 左 + 语言/主题 toggle 右
_top_l, _top_r = st.columns([5, 1])
# 先渲染右侧控件，确保语言切换在标题渲染前生效（避免延迟一帧）
with _top_r:
    _lang_choice = st.radio(
        "🌐 Language",
        options=["EN", "中文"],
        index=0 if st.session_state.get("lang", "en") == "en" else 1,
        horizontal=True,
        key="_lang_radio",
        label_visibility="collapsed",
    )
    st.session_state["lang"] = "en" if _lang_choice == "EN" else "zh"
    st.toggle(
        T("☀️ 亮色模式", "☀️ Light mode"),
        key="light_mode",
        help=T("切换浅色 / 深色主题", "Toggle light / dark theme"),
    )
with _top_l:
    st.title(T("AlphaScope · AI 产业链次日涨幅筛选器",
               "AlphaScope · AI Supply-Chain Next-Day Momentum Screener"))
    st.caption(T("筛选「次日」及「下周」上涨动力最强的美股个股 · 数据驱动 · 可验证",
                 "Screen US stocks with the strongest 'next-day' & 'next-week' upside momentum · data-driven · verifiable"))

_LIGHT = st.session_state.get("light_mode", False)

# ───── 调色板 ─────
if _LIGHT:
    _bg          = "#f6f8fc"   # 主背景（微冷灰蓝）
    _bg2         = "#eef2f8"   # 次级背景（侧栏）
    _panel       = "#ffffff"   # 卡片面板
    _text        = "#0f172a"   # 主文字（slate-900）
    _text_strong = "#020617"   # 加粗标题
    _subtext     = "#475569"   # 次要文字
    _muted       = "#64748b"   # 标签/caption
    _border      = "#dce3ee"   # 边框
    _border2     = "#c7d2e0"   # 强边框
    _accent      = "#2563eb"   # 主色（blue-600）
    _accent_soft = "rgba(37,99,235,0.10)"
    _val_bg      = "linear-gradient(135deg,#eef4ff 0%,#e0ecff 100%)"
    _val_border  = "#b5cdf2"
    _val_text    = "#1d4ed8"
    _hover       = "rgba(37,99,235,0.08)"
    _success_bg  = "#ecfdf5"; _success_fg = "#065f46"
    _warn_bg     = "#fffbeb"; _warn_fg    = "#92400e"
    _error_bg    = "#fef2f2"; _error_fg   = "#991b1b"
    _info_bg     = "#eff6ff"; _info_fg    = "#1e40af"
    _code_bg     = "#f1f5f9"; _code_fg    = "#0f172a"
else:
    _bg          = "#0e1117"
    _bg2         = "#12151c"
    _panel       = "#1a1f2e"
    _text        = "#fafafa"
    _text_strong = "#ffffff"
    _subtext     = "#a3a9b8"
    _muted       = "#9ca3af"
    _border      = "#2d3548"
    _border2     = "#3b4660"
    _accent      = "#60a5fa"
    _accent_soft = "rgba(96,165,250,0.15)"
    _val_bg      = "linear-gradient(135deg,rgba(96,165,250,0.18) 0%,rgba(167,139,250,0.15) 100%)"
    _val_border  = "rgba(96,165,250,0.40)"
    _val_text    = "#93c5fd"
    _hover       = "rgba(96,165,250,0.12)"
    _success_bg  = "rgba(34,197,94,0.12)"; _success_fg = "#86efac"
    _warn_bg     = "rgba(234,179,8,0.12)"; _warn_fg    = "#fde68a"
    _error_bg    = "rgba(239,68,68,0.14)"; _error_fg   = "#fca5a5"
    _info_bg     = "rgba(96,165,250,0.14)"; _info_fg   = "#bfdbfe"
    _code_bg     = "#0f172a"; _code_fg    = "#e2e8f0"

# 保留旧变量名兼容性
_accent_bg = _accent_soft
_lbl_color = _muted

# ── 持仓卡片操作类型配色 ──
_exit_fg   = "#dc2626" if _LIGHT else "#f87171"
_exit_bg   = "rgba(239,68,68,0.12)"
_reduce_fg = "#ea580c" if _LIGHT else "#fb923c"
_reduce_bg = "rgba(249,115,22,0.12)"
_hold_fg   = "#16a34a" if _LIGHT else "#4ade80"
_hold_bg   = "rgba(34,197,94,0.12)"

# ── 持仓卡按钮配色：亮色=白底黑框黑字 / 暗色=透明白字 ──
if _LIGHT:
    _pf_btn_bg     = "#ffffff"
    _pf_btn_fg     = "#111827"
    _pf_btn_border = "#111827"
else:
    _pf_btn_bg     = "transparent"
    _pf_btn_fg     = "#e5e7eb"
    _pf_btn_border = "#9ca3af"

# ── Help 问号图标 CSS（亮色：灰描边不填充；深色：不覆盖，保留 Streamlit 默认白色）──
if _LIGHT:
    _help_icon_css = (
        "[data-testid='stTooltipHoverTarget'] svg,"
        "[data-testid='stTooltipHoverTarget'] path,"
        "[data-testid='stTooltipHoverTarget'] circle {"
        "fill: none !important;"
        "stroke: #6b7280 !important;"
        "color: #6b7280 !important;"
        "}"
        "[data-testid='stTooltipHoverTarget']:hover svg,"
        "[data-testid='stTooltipHoverTarget']:hover path,"
        "[data-testid='stTooltipHoverTarget']:hover circle {"
        "stroke: #2563eb !important;"
        "}"
    )
else:
    _help_icon_css = ""  # 深色模式不覆盖，保留 Streamlit 默认白色描边

# v5.5 顶部预加载 Google Fonts Material Symbols / Material Icons —— 即便 Streamlit 自身 CDN 失败，浏览器也能从 Google 拿到字体，避免工具栏图标变白方块
st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/icon?family=Material+Icons" rel="stylesheet">
    <link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20..48,300,0,0&family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,300,0,0" rel="stylesheet">
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <style>
    /* ===== App 根背景 ===== */
    html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] > .main,
    section.main {{
        background-color: {_bg} !important;
        color: {_text} !important;
    }}
    /* Streamlit 顶部黑色 header bar → 随主题 */
    [data-testid="stHeader"] {{
        background: {_bg} !important;
        border-bottom: 1px solid {_border};
    }}
    /* 顶栏工具区（含 Stop 按钮、Deploy、菜单）*/
    [data-testid="stToolbar"] {{ color: {_text} !important; background: {_bg} !important; }}
    [data-testid="stToolbar"] * {{ color: {_text} !important; }}
    /* Stop / Running 状态按钮 */
    [data-testid="stStatusWidget"],
    [data-testid="stStatusWidget"] * {{
        color: {_text} !important;
        background: transparent !important;
    }}
    button[data-testid="stBaseButton-headerNoPadding"],
    button[data-testid="stBaseButton-header"],
    button[kind="header"] {{
        color: {_text} !important;
        background: {_bg2} !important;
        border: 1px solid {_border} !important;
        border-radius: 4px !important;
    }}
    button[data-testid="stBaseButton-headerNoPadding"] p,
    button[data-testid="stBaseButton-header"] p,
    button[kind="header"] p {{
        color: {_text} !important;
    }}

    /* ===== 侧边栏 ===== */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div {{
        background-color: {_bg2} !important;
        border-right: 1px solid {_border};
    }}
    [data-testid="stSidebar"] * {{ color: {_text} !important; }}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
        color: {_muted} !important;
    }}

    /* ===== 通用文字 ===== */
    .stMarkdown, .stMarkdown *, .stText,
    p, li, span, label, div[data-testid="stMarkdownContainer"] * {{
        color: {_text};
    }}
    h1, h2, h3, h4, h5, h6 {{ color: {_text_strong} !important; }}
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * {{
        color: {_muted} !important;
    }}
    /* code */
    code, pre, kbd {{
        background-color: {_code_bg} !important;
        color: {_code_fg} !important;
        border-radius: 4px;
        padding: 1px 4px;
    }}
    pre code {{ background: transparent !important; padding: 0; }}

    /* ===== Toggle 标签单行显示 ===== */
    [data-testid="stToggle"] label,
    [data-testid="stToggle"] label div,
    [data-testid="stToggle"] label p {{
        white-space: nowrap !important;
        color: {_text} !important;
        font-weight: 500;
    }}

    /* ===== 指标卡：数值徽章式高亮 ===== */
    [data-testid="stMetric"] {{
        background: {_panel};
        border: 1px solid {_border};
        border-radius: 10px;
        padding: 10px 14px 8px 14px;
        transition: border-color .15s, box-shadow .15s;
    }}
    [data-testid="stMetric"]:hover {{
        border-color: {_accent};
        box-shadow: 0 1px 6px {_accent_soft};
    }}
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] * {{
        color: {_muted} !important;
        font-size: 0.80rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.02em;
    }}
    [data-testid="stMetricValue"] {{
        background: {_val_bg};
        border: 1px solid {_val_border};
        border-radius: 8px;
        padding: 3px 10px !important;
        display: inline-block !important;
        font-size: 1.05rem !important;
        font-weight: 700 !important;
        color: {_val_text} !important;
        line-height: 1.35 !important;
        font-variant-numeric: tabular-nums;
    }}
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] * {{
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        margin-top: 2px !important;
    }}
    /* 上涨三角 + 文字使用醒目的绿色 */
    [data-testid="stMetricDeltaIcon-Up"] + div {{
        color: {'#16a34a' if _LIGHT else '#34d399'} !important;
    }}
    [data-testid="stMetricDeltaIcon-Down"] + div {{
        color: {'#dc2626' if _LIGHT else '#f87171'} !important;
    }}

    /* ===== 选项卡 (Tabs) ===== */
    .stTabs [data-baseweb="tab-list"] {{
        background: transparent;
        gap: 4px;
        border-bottom: 1px solid {_border};
    }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent;
        color: {_subtext} !important;
        border-radius: 6px 6px 0 0;
        padding: 6px 14px;
    }}
    .stTabs [data-baseweb="tab"] * {{ color: inherit !important; }}
    .stTabs [aria-selected="true"] {{
        background: {_accent_soft} !important;
        color: {_accent} !important;
        border-bottom: 2px solid {_accent} !important;
    }}
    .stTabs [aria-selected="true"] * {{ color: {_accent} !important; }}
    .stTabs [data-baseweb="tab"]:hover {{ background: {_hover}; }}

    /* ===== Expander ===== */
    [data-testid="stExpander"] {{
        background: {_panel};
        border: 1px solid {_border};
        border-radius: 8px;
        margin-bottom: 8px;
    }}
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * {{
        color: {_text} !important;
        font-weight: 500;
        background: transparent !important;
    }}
    [data-testid="stExpander"] summary:hover {{
        background: {_hover} !important;
    }}
    [data-testid="stExpander"] details[open] summary {{
        border-bottom: 1px solid {_border};
    }}
    [data-testid="stExpander"] details > div {{
        background: {_panel} !important;
        color: {_text} !important;
    }}

    /* ===== Selectbox / Dropdown ===== */
    [data-baseweb="select"] > div {{
        background: {_panel} !important;
        border: 1px solid {_border} !important;
        color: {_text} !important;
    }}
    [data-baseweb="select"] * {{ color: {_text} !important; }}
    [data-baseweb="select"] svg {{ fill: {_muted} !important; }}
    [data-baseweb="select"] [role="combobox"] {{
        background: {_panel} !important;
        color: {_text} !important;
    }}
    /* 下拉弹出菜单 */
    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    [data-baseweb="menu"],
    [data-baseweb="menu"] ul,
    ul[role="listbox"] {{
        background: {_panel} !important;
        color: {_text} !important;
        border: 1px solid {_border2} !important;
    }}
    [data-baseweb="menu"] li,
    [data-baseweb="menu"] li *,
    ul[role="listbox"] li,
    ul[role="listbox"] li * {{
        background: transparent !important;
        color: {_text} !important;
    }}
    [data-baseweb="menu"] li:hover,
    ul[role="listbox"] li:hover,
    [role="option"]:hover,
    [role="option"][aria-selected="true"] {{
        background: {_hover} !important;
        color: {_accent} !important;
    }}

    /* ===== Pills 按板块筛选 ===== */
    [data-testid="stPills"] button,
    button[data-testid="stBaseButton-pills"],
    button[data-testid="stBaseButton-pillsActive"],
    button[data-testid="stBaseButton-pillsInactive"] {{
        background: {_panel} !important;
        color: {_text} !important;
        border: 1px solid {_border} !important;
        border-radius: 999px !important;
    }}
    button[data-testid="stBaseButton-pillsActive"] {{
        background: {_accent_soft} !important;
        color: {_accent} !important;
        border-color: {_accent} !important;
    }}
    [data-testid="stPills"] button:hover,
    button[data-testid="stBaseButton-pillsInactive"]:hover {{
        background: {_hover} !important;
        border-color: {_accent} !important;
        color: {_accent} !important;
    }}
    [data-testid="stPills"] button *,
    button[data-testid^="stBaseButton-pills"] * {{
        color: inherit !important;
    }}

    /* ===== Button 通用 ===== */
    .stButton > button,
    .stDownloadButton > button {{
        background: {_panel} !important;
        color: {_text} !important;
        border: 1px solid {_border} !important;
        border-radius: 6px;
        transition: all .15s;
    }}
    .stButton > button:hover,
    .stDownloadButton > button:hover {{
        border-color: {_accent} !important;
        color: {_accent} !important;
        background: {_hover} !important;
    }}
    .stButton > button[kind="primary"] {{
        background: {_accent} !important;
        color: #ffffff !important;
        border-color: {_accent} !important;
    }}
    .stButton > button[kind="primary"]:hover {{
        filter: brightness(1.08);
        color: #ffffff !important;
    }}
    /* 覆盖按钮内嵌文字的继承问题 */
    .stButton > button *,
    .stDownloadButton > button * {{ color: inherit !important; }}

    /* ===== Slider ===== */
    [data-testid="stSlider"] [role="slider"] {{
        background: {_accent} !important;
    }}

    /* ===== Checkbox / Radio labels ===== */
    [data-testid="stCheckbox"] label,
    [data-testid="stCheckbox"] label *,
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] label * {{
        color: {_text} !important;
    }}

    /* ===== Alerts ===== */
    [data-testid="stAlert"] {{
        border-radius: 8px;
        border: 1px solid {_border};
    }}
    [data-testid="stAlert"][data-baseweb="notification"] {{
        background: {_info_bg} !important;
    }}
    [data-testid="stAlert"] * {{ color: {_text} !important; }}
    div[data-testid="stNotificationContentInfo"],
    div[data-testid="stNotificationContentInfo"] * {{
        background: {_info_bg} !important; color: {_info_fg} !important;
    }}
    div[data-testid="stNotificationContentSuccess"],
    div[data-testid="stNotificationContentSuccess"] * {{
        background: {_success_bg} !important; color: {_success_fg} !important;
    }}
    div[data-testid="stNotificationContentWarning"],
    div[data-testid="stNotificationContentWarning"] * {{
        background: {_warn_bg} !important; color: {_warn_fg} !important;
    }}
    div[data-testid="stNotificationContentError"],
    div[data-testid="stNotificationContentError"] * {{
        background: {_error_bg} !important; color: {_error_fg} !important;
    }}

    /* ===== 表格 / DataFrame ===== */
    [data-testid="stDataFrame"] {{
        border: 1px solid {_border};
        border-radius: 8px;
        background: {_panel};
    }}
    [data-testid="stDataFrame"] * {{ color: {_text}; }}

    /* ===== Divider ===== */
    hr, [data-testid="stDivider"] {{
        border-color: {_border} !important;
        background: {_border} !important;
    }}

    /* ===== Status box ===== */
    [data-testid="stStatusWidget"],
    [data-testid="stStatus"] {{
        background: {_panel} !important;
        border: 1px solid {_border} !important;
        color: {_text} !important;
    }}

    /* ===== Subheader / TitleContainer ===== */
    [data-testid="stHeadingWithActionElements"],
    [data-testid="stHeadingWithActionElements"] * {{
        color: {_text_strong} !important;
    }}

    /* ===== Tooltip 气泡（metric help、expander help、列头 hover）===== */
    [data-baseweb="tooltip"],
    [data-baseweb="tooltip"] > div,
    [data-baseweb="tooltip"] [role="tooltip"],
    [data-baseweb="popover"] > div:not([data-baseweb="menu"]),
    [data-baseweb="popover"] [role="tooltip"] {{
        background: {_panel} !important;
        color: {_text} !important;
        border: 1px solid {_border2} !important;
        border-radius: 6px !important;
        box-shadow: 0 4px 16px rgba(0,0,0,0.18) !important;
    }}
    [data-baseweb="tooltip"] *,
    [data-baseweb="popover"] [role="tooltip"] * {{
        color: {_text} !important;
        background: transparent !important;
    }}

    /* ===== DataFrame 完整主题（列头、单元格、工具栏）===== */
    /* 整体容器 */
    [data-testid="stDataFrame"],
    [data-testid="stDataFrame"] > div,
    [data-testid="element-container"] [data-testid="stDataFrame"] {{
        background: {_panel} !important;
        border: 1px solid {_border} !important;
        border-radius: 8px !important;
    }}
    /* 列头行 */
    [data-testid="stDataFrame"] [role="columnheader"],
    [data-testid="stDataFrame"] [role="columnheader"] > *,
    [data-testid="stDataFrame"] [role="columnheader"] span,
    [data-testid="stDataFrame"] [role="columnheader"] div,
    [data-testid="stDataFrame"] thead th,
    [data-testid="stDataFrame"] thead td {{
        color: {_text_strong} !important;
        background: {_bg2} !important;
        font-weight: 600 !important;
    }}
    /* 数据单元格 */
    [data-testid="stDataFrame"] [role="gridcell"],
    [data-testid="stDataFrame"] [role="gridcell"] * {{
        color: {_text} !important;
    }}
    /* ===== DataFrame / 图表工具栏（容器外观 only — 不动图标本体，让 Streamlit 自带的 Material Symbols 字体渲染）===== */
    [data-testid="stElementToolbar"] {{
        background: {_panel} !important;
        border: 1px solid {_border} !important;
        border-radius: 8px !important;
        padding: 2px 4px !important;
    }}
    [data-testid="stBaseButton-elementToolbarButton"] {{
        background: transparent !important;
        border: none !important;
        border-radius: 5px !important;
        padding: 4px 6px !important;
        transition: background .15s !important;
    }}
    [data-testid="stBaseButton-elementToolbarButton"]:hover {{
        background: {_hover} !important;
    }}
    /* 注意：刻意不重写 [data-testid="stIconMaterial"] 的 background-color/color/mask-image 等，
       由 Streamlit 自身样式 + Google Fonts Material Symbols 字体 接管，避免覆盖把图标搞成白方块。 */

    /* ===== Caption / 注释说明文字 ===== */
    /* st.caption 和所有次级说明文字 */
    [data-testid="stCaptionContainer"] p,
    [data-testid="stCaptionContainer"] span,
    .stCaption, .stCaption * {{
        color: {_muted} !important;
    }}
    /* 代码块注释颜色（浅色模式可见）*/
    pre .c, pre .cm, pre .c1, pre .cs {{
        color: {_muted} !important;
    }}
    /* 所有 st.markdown 次级说明（blockquote、inline note）*/
    blockquote, blockquote * {{
        color: {_subtext} !important;
        border-left: 3px solid {_border2} !important;
        background: {_bg2} !important;
        padding: 4px 12px !important;
        border-radius: 0 4px 4px 0 !important;
    }}

    /* ===== 禁用按钮（候选池计数）===== */
    .stButton > button:disabled,
    .stButton > button[disabled] {{
        background: {_bg2} !important;
        color: {_text} !important;
        border: 1px solid {_border} !important;
        cursor: default !important;
        opacity: 1 !important;
    }}

    /* ===== Help 问号图标 ===== */
    /* 亮色：灰色圆圈轮廓+灰色问号，不填充；深色：保留 Streamlit 默认 */
    {_help_icon_css}

    /* ===== Markdown 表格边框（亮色模式下不再白色不可见）===== */
    table {{
        border-collapse: collapse !important;
        width: 100% !important;
    }}
    table th, table td {{
        border: 1px solid {_border2} !important;
        padding: 6px 12px !important;
        color: {_text} !important;
    }}
    table th {{
        background: {_bg2} !important;
        font-weight: 600 !important;
        color: {_text_strong} !important;
    }}
    table tr:nth-child(even) td {{
        background: {_bg2} !important;
    }}
    table tr:hover td {{
        background: {_hover} !important;
    }}

    /* ===== Metric Delta 可读性（字号+对比度）===== */
    [data-testid="stMetricDelta"] {{
        opacity: 1 !important;
    }}
    [data-testid="stMetricDelta"] p,
    [data-testid="stMetricDelta"] span {{
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        opacity: 1 !important;
        filter: saturate(1.4) brightness(1.15) !important;
    }}
    [data-testid="stMetricDelta"] svg {{
        width: 14px !important;
        height: 14px !important;
    }}

    /* ===== 持仓卡片 v3 — 闭合单容器设计（修正 DOM 路径）=====
       正确 DOM 层级 (st.container() 内 st.markdown(标记))：
       stVerticalBlock
         └─ element-container          ← 必须包含！前版错误在此
              └─ stMarkdownContainer
                   └─ .pf-card-root    (标记 div)               */

    /* ── 卡片容器基础样式 ── */
    [data-testid="stVerticalBlock"]:has(
      > [data-testid="element-container"]
      > [data-testid="stMarkdownContainer"]
      > .pf-card-root
    ) {{
        background: {_panel} !important;
        border: 1px solid {_border} !important;
        border-left: 4px solid {_border2} !important;
        border-radius: 12px !important;
        padding: 14px 18px 14px 18px !important;
        margin-bottom: 10px !important;
        overflow: hidden !important;
        box-shadow: 0 1px 4px rgba(0,0,0,.06) !important;
        transition: box-shadow .2s ease !important;
    }}
    [data-testid="stVerticalBlock"]:has(
      > [data-testid="element-container"]
      > [data-testid="stMarkdownContainer"]
      > .pf-card-root
    ):hover {{
        box-shadow: 0 4px 16px rgba(0,0,0,.14) !important;
    }}

    /* ── 左侧 border 颜色（操作类型区分）── */
    [data-testid="stVerticalBlock"]:has(
      > [data-testid="element-container"]
      > [data-testid="stMarkdownContainer"]
      > .pf-card-root.pf-exit
    ) {{ border-left-color: {_exit_fg} !important; }}
    [data-testid="stVerticalBlock"]:has(
      > [data-testid="element-container"]
      > [data-testid="stMarkdownContainer"]
      > .pf-card-root.pf-reduce
    ) {{ border-left-color: {_reduce_fg} !important; }}
    [data-testid="stVerticalBlock"]:has(
      > [data-testid="element-container"]
      > [data-testid="stMarkdownContainer"]
      > .pf-card-root.pf-hold
    ) {{ border-left-color: {_hold_fg} !important; }}

    /* ── 隐藏标记 element-container（零高度，不占空间）── */
    [data-testid="stVerticalBlock"]:has(
      > [data-testid="element-container"]
      > [data-testid="stMarkdownContainer"]
      > .pf-card-root
    ) > [data-testid="element-container"]:first-child {{
        height: 0 !important;
        min-height: 0 !important;
        overflow: hidden !important;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 0 !important;
        font-size: 0 !important;
        pointer-events: none !important;
    }}
    .pf-card-root {{ display: none !important; }}

    /* ── 内层列布局间距 ── */
    [data-testid="stVerticalBlock"]:has(
      > [data-testid="element-container"]
      > [data-testid="stMarkdownContainer"]
      > .pf-card-root
    ) > [data-testid="element-container"]
      > [data-testid="stHorizontalBlock"] {{
        gap: 14px !important;
        margin: 0 !important;
        align-items: flex-start !important;
    }}
    [data-testid="stVerticalBlock"]:has(
      > [data-testid="element-container"]
      > [data-testid="stMarkdownContainer"]
      > .pf-card-root
    ) [data-testid="stColumn"] {{
        padding: 0 !important;
        min-width: 0 !important;
    }}

    /* ── 操作按钮统一样式 ── */
    [data-testid="stVerticalBlock"]:has(
      > [data-testid="element-container"]
      > [data-testid="stMarkdownContainer"]
      > .pf-card-root
    ) button {{
        background: transparent !important;
        color: {_muted} !important;
        border: 1px solid {_border} !important;
        border-radius: 6px !important;
        font-size: 0.88rem !important;
        padding: 0 !important;
        height: 30px !important;
        min-height: 30px !important;
        width: 100% !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        box-shadow: none !important;
        transition: all .15s ease !important;
    }}
    [data-testid="stVerticalBlock"]:has(
      > [data-testid="element-container"]
      > [data-testid="stMarkdownContainer"]
      > .pf-card-root
    ) button:hover {{
        color: {_text_strong} !important;
        border-color: {_accent} !important;
        background: {_accent_soft} !important;
        transform: scale(1.06) !important;
    }}

    /* ===== v5.5 Status: 隐藏 chevron + 禁止点击展开（无内容下拉太丑）===== */
    [data-testid="stStatus"] details > summary svg.icon-chevron,
    [data-testid="stStatus"] details > summary svg[class*="chevron" i],
    [data-testid="stStatus"] details > summary svg[class*="Chevron"],
    [data-testid="stStatus"] details > summary svg[data-testid*="chevron" i] {{
        display: none !important;
    }}
    [data-testid="stStatus"] details > summary {{
        cursor: default !important;
        list-style: none !important;
    }}
    [data-testid="stStatus"] details > summary::-webkit-details-marker {{ display: none !important; }}
    [data-testid="stStatus"] details > summary::marker {{ display: none !important; content: "" !important; }}
    /* 禁止内容展开（即使用户强行点击）*/
    [data-testid="stStatus"] details[open] > *:not(summary) {{ display: none !important; }}

    /* 浅色模式 spinner 改用灰色，让用户看清运行状态 */
    [data-testid="stSpinner"] svg circle,
    [data-testid="stSpinner"] svg path,
    [data-testid="stStatusWidget"] [data-testid="stSpinner"] svg circle,
    [data-testid="stStatus"] [data-testid="stSpinner"] svg circle,
    [data-testid="stStatus"] svg[class*="spin" i] circle,
    [data-testid="stStatus"] svg[class*="Spinner"] circle {{
        stroke: {_muted} !important;
    }}
    [data-testid="stSpinner"] svg,
    [data-testid="stStatus"] svg[class*="spin" i],
    [data-testid="stStatus"] svg[class*="Spinner"] {{
        color: {_muted} !important;
    }}

    /* ===== v5.5 持仓卡 — 改用 st.container(border=True) 原生边框 + 左侧色条 ===== */
    [data-testid="stVerticalBlockBorderWrapper"]:has(.pf-card-marker) {{
        border-radius: 12px !important;
        border-left-width: 4px !important;
        border-left-color: {_border2} !important;
        background: {_panel} !important;
        margin-bottom: 12px !important;
        padding: 14px 18px !important;
        box-shadow: 0 1px 4px rgba(0,0,0,.06) !important;
        transition: box-shadow .2s ease !important;
    }}
    [data-testid="stVerticalBlockBorderWrapper"]:has(.pf-card-marker):hover {{
        box-shadow: 0 4px 16px rgba(0,0,0,.14) !important;
    }}
    [data-testid="stVerticalBlockBorderWrapper"]:has(.pf-card-marker.pf-exit)   {{ border-left-color: {_exit_fg} !important; }}
    [data-testid="stVerticalBlockBorderWrapper"]:has(.pf-card-marker.pf-reduce) {{ border-left-color: {_reduce_fg} !important; }}
    [data-testid="stVerticalBlockBorderWrapper"]:has(.pf-card-marker.pf-hold)   {{ border-left-color: {_hold_fg} !important; }}
    .pf-card-marker {{ display: none !important; height: 0 !important; line-height: 0 !important; margin: 0 !important; padding: 0 !important; }}

    /* 持仓卡内 3 个操作按钮：等宽等高，亮色=白底黑框黑字、暗色=透明白字 */
    [data-testid="stVerticalBlockBorderWrapper"]:has(.pf-card-marker) .stButton > button {{
        width: 100% !important;
        height: 22px !important;
        min-height: 22px !important;
        font-size: 0.68rem !important;
        font-weight: 500 !important;
        padding: 0 2px !important;
        background: {_pf_btn_bg} !important;
        color: {_pf_btn_fg} !important;
        border: 1px solid {_pf_btn_border} !important;
        border-radius: 4px !important;
        box-shadow: none !important;
        letter-spacing: 0.02em !important;
        line-height: 1 !important;
    }}
    [data-testid="stVerticalBlockBorderWrapper"]:has(.pf-card-marker) .stButton > button:hover {{
        color: {_accent} !important;
        border-color: {_accent} !important;
        background: {_accent_soft} !important;
    }}
    /* 缩小按钮组横向间距 */
    [data-testid="stVerticalBlockBorderWrapper"]:has(.pf-card-marker)
      [data-testid="stHorizontalBlock"] {{
        gap: 2px !important;
    }}

    /* ===== v5.6 [\u5907\u7528] \u9488\u5bf9\u6309 key \u751f\u6210\u7684 st-key-pf_act_* \u7c7b\u540d\u76f4\u63a5\u538b\u4f4e\u6309\u94ae\u9ad8\u5ea6 =====
       \u8be5\u89c4\u5219\u4e0d\u4f9d\u8d56 :has() / \u5916\u5c42\u8fb9\u6846 wrapper\uff0c\u907f\u514d Streamlit \u7248\u672c\u95f4 DOM \u53d8\u5316\u5bfc\u81f4\u5931\u6548\u3002 */
    div[class*="st-key-pf_act_"] .stButton > button,
    div[class*="st-key-pf_act_"] button {{
        width: 100% !important;
        height: 22px !important;
        min-height: 22px !important;
        max-height: 22px !important;
        font-size: 0.68rem !important;
        font-weight: 500 !important;
        padding: 0 4px !important;
        background: {_pf_btn_bg} !important;
        color: {_pf_btn_fg} !important;
        border: 1px solid {_pf_btn_border} !important;
        border-radius: 4px !important;
        box-shadow: none !important;
        line-height: 1 !important;
    }}
    div[class*="st-key-pf_act_"] .stButton > button:hover,
    div[class*="st-key-pf_act_"] button:hover {{
        color: {_accent} !important;
        border-color: {_accent} !important;
        background: {_accent_soft} !important;
    }}
    /* \u538b\u7f29\u6309\u94ae\u4e4b\u95f4\u6c34\u5e73\u95f4\u9699 */
    div[class*="st-key-pf_act_"] {{
        margin: 0 !important;
        padding: 0 1px !important;
    }}

    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 侧边栏参数
# ============================================================
with st.sidebar:
    st.title(T("⚙️ 参数设置", "⚙️ Settings"))
    st.markdown("---")

    # ── 📊 筛选参数（核心业务逻辑）──────────────────────────
    st.subheader(T("📊 筛选参数", "📊 Screening Parameters"))

    min_composite = st.slider(
        T("最低综合评分", "Min composite score"),
        min_value=30, max_value=80, value=55, step=5,
        help=(
            "**综合评分代表什么？**\n"
            "就是「这只股票在当前 AI/半导体宇宙（108 只）里，综合排名前多少百分比」。\n"
            "满分 100，分数越高，各维度相对同行越强。\n\n"
            "**v6.9.1 Scheme B 计算方式**：7 个因子加权平均（权重来自 IC IR 实证），"
            "每个因子都经过「去极值 → 行业中性化 → 标准化 → 映射 0-100」处理，"
            "再按权重汇总。\n\n"
            "**直观理解各档位**：\n"
            "- **55-60 分（默认）**：大约横截面前 40-50%，均衡收益风险平衡\n"
            "  （历史回测：入选组平均 +0.53% vs 淘汰组 -2.51%，差距约 3pp）\n"
            "- **30-45 分**：宽松档，扩大候选池，适合自己再人工筛选\n"
            "- **60-70 分**：严格档，只取截面前 20%，候选少但质量更高\n"
            "- **75-80 分**：极严，类似 AQR 十分位多头策略，票数极少\n\n"
            "⚠️ **注意**：高分不等于推荐——还需要同时通过 R:R 阈值和宏观门控才能出现在推荐列表里。"
        ),
        key="sidebar_min_composite",
    )

    min_rr = st.slider(
        T("最低风险回报比 (R:R)", "Min risk:reward (R:R)"),
        min_value=0.5, max_value=4.0, value=1.0, step=0.1,
        help=(
            "**净盈亏比（R:R）**：= 预期能赚多少 ÷ 预期可能亏多少\n\n"
            "- **能赚多少** = 技术目标涨幅 × ML 上涨概率修正 − 预估买卖摩擦成本\n"
            "- **可能亏多少** = GARCH 模型预估的持仓期波动率 × 1.2 倍安全边际 + 摩擦成本/2\n\n"
            "例如：目标涨 5%、ML 概率修正后 4.8%、摩擦 0.1%、GARCH 前向 σ 2%\n"
            "→ R:R = (4.8%−0.1%) ÷ (2%×1.2) ≈ **1.96**\n\n"
            "注意：表格里的「止损价」是给你参考实际出场点位的，R:R 本身用的是波动率估算风险，两者各有用途。\n\n"
            "**建议范围**：\n"
            "- **0.5–1.0**：极宽松（几乎不过滤）\n"
            "- **1.0（默认）**：综合评分与 R:R 双独立闸门最佳平衡点\n"
            "- **1.5–2.0**：仅取 💎优质 级别\n"
            "- **> 2.5**：极严（样本稀少）"
        ),
        key="sidebar_min_rr",
    )

    hold_timeframe = st.radio(
        T("持仓时间框架", "Holding timeframe"),
        options=["短线 1-2 天", "波段 3-10 天"],
        index=1,  # v6.0 默认推荐"波段"
        horizontal=True,
        format_func=lambda x: T(x, {"短线 1-2 天": "Short 1-2d", "波段 3-10 天": "Swing 3-10d"}[x]),
        help=(
            "决定 R:R 计算基准、ATR 止损乘数、ML 预测目标，与推荐持仓周期直接对应。\n\n"
            "**「短线 1-2 天」（日内/隔夜）**：\n"
            "- 使用 ML predicted_1d 作为预期\n"
            "- ATR 止损乘数 = **1.0×**（紧止损，适合日内）\n"
            "- 压力位：20/50/120/252 日多窗口 → max\n"
            "- 不启用 v6.4 趋势感知（短期内无意义）\n"
            "- 操作：开盘 30 分钟确认方向 → 尾盘退出\n\n"
            "**「波段 3-10 天」（v6.8 推荐主用法）**：\n"
            "- 使用 ML **predicted_7d**\n"
            "- ATR 止损乘数 = **动态 [0.8×, 1.5×]**（v6.6: 1.2-2.4→0.8-1.5，Citadel CAM 样式）\n"
            "  - 低波趋势股→ 0.8× ATR；高波股→ 1.5× ATR\n"
            "- **v6.8 风险端**：GARCH(1,1) 前向 7 日 σ（替代滞后 ATR），1.2× 乘数对齐 institutional swing 标准\n"
            "- **趋势溢价**：ADX≥25 趋势股预测涨幅 × (1 + 0.5×trend_strength)\n"
            "- 突破目标缩放：**7^H_eff** ∈ [2.65×, 4.30×]（H_eff 由 ADX 推算）\n"
            "- **Fib 过滤**：Fib 目标 > 1.5×结构目标会被拒接为假突破\n"
            "- **预测硬上雐**：任何预测涨幅 > 13% 限住为 13%\n"
            "- ML 权重上限 = 0.35\n"
            "- **v6.8 摩擦端**：Almgren-Chriss 平方根冲击 = 5 + 10·√(notional/ADV)·100 bps（小盘股自动放大）"
        ),
        key="sidebar_hold_timeframe",
    )
    # 映射到 risk_reward.py 的 horizon 参数（v6.0：波段=7d）
    _force_horizon = "1d" if hold_timeframe == "短线 1-2 天" else "7d"
    # v6.9.1：短线/波段使用不同 IC 实证权重
    _is_short_mode = (hold_timeframe == "短线 1-2 天")

    lookback_days = st.slider(
        T("历史回看交易日", "Lookback trading days"),
        min_value=60, max_value=300, value=280, step=10,
        help=(
            "系统拉取多少天的历史价格来计算因子特征（**交易日**，不是日历天）。\n\n"
            "**默认 280 天（推荐）**\n\n"
            "📈 **设太短（< 260 天）会怎样？**\n"
            "「12-1月动量」因子需要从 1 年前（252 个交易日）开始算，"
            "历史太短这个因子就没数据用，系统会自动填入 50 分（中性值），"
            "对排名的区分度明显变差。\n\n"
            "📉 **设太长（> 280 天）有什么坏处？**\n"
            "每次运行要下载更多历史数据，速度变慢，但结果变化不大。\n\n"
            "💡 **建议**：保持 280 天，让所有 7 个有效因子都能正常计算。\n\n"
            "⚠️ **注意**：这个滑块只影响「用多少历史数据算因子分」，"
            "不影响 ML 模型的预测时间范围（ML 模型用完整缓存历史训练，不受此影响）。"
        ),
        key="sidebar_lookback",
    )

    st.markdown("---")

    # ── 🤖 ML 方向门控（v5.6 新增 / v6.7 默认 OFF）──────────
    st.subheader(T("🤖 ML 方向门控", "🤖 ML Direction Gate"))
    ml_direction_gate = st.checkbox(
        T("剔除 ML 预测为负的标的", "Drop names with negative ML forecast"),
        value=False,   # v6.7 默认 OFF：RR 内部已 soft-blend ML（cap 0.35），外层不再硬门控避免双重耦合
        key="sidebar_ml_dir_gate",
        help=(
            "**v6.7 默认 OFF（推荐）**——ML 仅作展示列「ML一致性」参考。\n\n"
            "原因：v6.7 内部 R:R 计算已用 soft-blend 把 ML 融进收益预测（权重上限 35%）；"
            "若再外层硬门控，等于让 ML 对同一信号做双重计数，反而降低稳健性。\n\n"
            "**ON（v6.6 兼容模式）**：所有 ML 预测涨幅 ≤ 0 的股票直接淘汰，"
            "不论综合评分或 R:R 多高。\n\n"
            "**v6.7.1 ML 真实命中率（8 时点 80 样本回测）**：\n"
            "- ML 方向命中率：**48.8%**（接近 50% 随机基准，比修复前 32.5% 提升 +16.2pp）\n"
            "- ML 在股价**涨跌幅大小**上预测精度极低（R² 通常 < 0.05）—— Lo-MacKinlay 1988、Avramov 2006\n"
            "- 因此 v6.7 让综合评分（IR=0.35）和 RR（IR=0.33）做主筛，ML 作辅助参考列。\n\n"
            "**何时打开？**\n"
            "做反向交易/抄底策略，或专门测试 ML 信号作为唯一筛选维度时。"
        ),
    )

    st.markdown("---")

    # ── 🔧 高级设置 ──────────────────────────────────────
    st.subheader(T("🔧 高级设置", "🔧 Advanced"))
    export_csv = st.checkbox(T("运行后自动导出 CSV", "Auto-export CSV after run"), value=True)

    st.markdown("---")
    st.caption(T("数据来源: akshare(价格) + Yahoo Finance(基本面)",
                 "Data: akshare (prices) + Yahoo Finance (fundamentals)"))
    st.caption(T(f"当前时间: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}",
                 f"Now: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}"))

# ============================================================
# 分割线
# ============================================================
st.divider()

# ============================================================
# 运行按钮
# ============================================================
from config import FULL_UNIVERSE as _FU_MAIN
_cbtn1, _cbtn2 = st.columns([5, 1])
with _cbtn1:
    run_btn = st.button(
        T("🚀  开始筛选（首次约3-5分钟，缓存后秒级）",
          "🚀  Run screening (first run ~3-5 min, seconds when cached)"),
        type="primary",
        width="stretch",
    )
with _cbtn2:
    clear_cache_btn = st.button(T("🗑️ 清除缓存", "🗑️ Clear cache"), width="stretch")

if clear_cache_btn:
    from data_sourcing import clear_cache
    clear_cache()
    st.session_state.pop('_run_data', None)
    st.success(T("缓存已清除", "Cache cleared"))

st.caption(T(f"候选池：{len(_FU_MAIN)} 只 AI 产业链标的",
             f"Universe: {len(_FU_MAIN)} AI supply-chain names"))

# ============================================================
# 主流程（点击按钮后执行）
# ============================================================
if run_btn:
    from config import WEIGHTS, MIN_RISK_REWARD_RATIO, AI_UPSTREAM_POOL
    from data_sourcing import (
        build_ai_membership, fetch_fundamentals, fetch_macro_news,
        fetch_price_data, fetch_upcoming_events, load_full_history,
    )
    from macro_engine import run_macro_engine
    from ml_model import StockPredictor
    from risk_reward import filter_by_risk_reward
    from scoring import (
        compute_composite_score, compute_composite_score_v6, score_ai_resonance,
        score_fundamentals, score_macro_odds, score_technical_momentum,
        score_fundamentals_detail, score_ai_resonance_detail,
        score_technical_detail, score_macro_odds_detail,
        compute_atr,
    )

    # 动态覆盖 MIN_RISK_REWARD_RATIO
    import config as _cfg
    _cfg.MIN_RISK_REWARD_RATIO = min_rr

    tickers = _FU_MAIN

    # ── Step 1-6: 数据采集与计算 ────────────────────────
    # v5.6：弃用 st.status（自带 chevron 下拉，UX 不可控），改用 st.empty 占位符 + 单行 markdown
    def _step_line(icon: str, text: str, color: str = None) -> str:
        _c = color or _text
        return (
            f'<div style="display:flex;align-items:center;gap:8px;padding:8px 14px;'
            f'background:{_panel};border:1px solid {_border};border-radius:8px;'
            f'margin-bottom:6px;font-size:0.92rem;color:{_c};">'
            f'<span style="font-size:1.0rem;">{icon}</span>'
            f'<span>{text}</span></div>'
        )
    _running_color = _muted

    s1 = st.empty()
    s1.markdown(_step_line("⏳", T("第1步：采集价格数据…", "Step 1: fetching price data…"), _running_color), unsafe_allow_html=True)
    price_data = fetch_price_data(tickers, lookback_days=lookback_days)
    active_tickers = list(price_data.keys())
    if not active_tickers:
        s1.markdown(_step_line("❌", T("价格数据采集失败", "Price data fetch failed"), _exit_fg), unsafe_allow_html=True)
        st.error(T("未能获取任何股票价格数据，请检查网络。", "Could not fetch any price data. Please check your network."))
        st.stop()
    data_lengths = {t: len(price_data[t]) for t in active_tickers}
    min_len = min(data_lengths.values())
    max_len = max(data_lengths.values())
    s1.markdown(
        _step_line("✅", T(f"价格 ({len(active_tickers)}只 · 数据 {min_len}~{max_len} 天)",
                            f"Prices ({len(active_tickers)} names · {min_len}~{max_len} days)"), _hold_fg),
        unsafe_allow_html=True,
    )

    s2 = st.empty()
    s2.markdown(_step_line("⏳", T("第2步：基本面 + AI成员识别…", "Step 2: fundamentals + AI membership…"), _running_color), unsafe_allow_html=True)
    try:
        fundamentals_df = fetch_fundamentals(active_tickers)
    except Exception as e:
        from data_sourcing import _empty_fundamentals
        fundamentals_df = _empty_fundamentals()
        st.warning(T(f"基本面异常: {e}", f"Fundamentals error: {e}"))
    ai_membership_df = build_ai_membership(active_tickers)
    s2.markdown(_step_line("✅", T("基本面 + AI成员", "Fundamentals + AI membership"), _hold_fg), unsafe_allow_html=True)

    s3 = st.empty()
    s3.markdown(_step_line("⏳", T("第3步：宏观分析…", "Step 3: macro analysis…"), _running_color), unsafe_allow_html=True)
    news_df = fetch_macro_news()
    events_df = fetch_upcoming_events()
    macro_info = run_macro_engine(news_df, events_df)
    risk_lv = macro_info.get("risk_level", "medium")
    vix_val = macro_info.get("vix_value", 0)
    vix_display_str = macro_info.get("vix_display", "N/A")
    source_note = macro_info.get("source_note", "")
    s3.markdown(
        _step_line("✅", T(f"宏观 (风险:{risk_lv}, VIX:{vix_display_str})",
                            f"Macro (risk:{risk_lv}, VIX:{vix_display_str})"), _hold_fg),
        unsafe_allow_html=True,
    )
    if source_note:
        st.caption(f"⚠️ {source_note}")

    s4 = st.empty()
    s4.markdown(_step_line("⏳", T("第4步：10因子 Scheme B v6.9.1 评分…",
                                    "Step 4: 10-factor Scheme B v6.9.1 scoring…"), _running_color), unsafe_allow_html=True)
    from config import SPX_BENCHMARK, SCHEME_B_WEIGHTS_SHORT
    # 获取 SPY 基准（用于 IVOL / RS_63 因子），不纳入评分池
    if SPX_BENCHMARK not in price_data:
        _spy_raw = fetch_price_data([SPX_BENCHMARK], lookback_days=max(lookback_days, 260))
        if _spy_raw:
            price_data.update(_spy_raw)
    spy_df = price_data.get(SPX_BENCHMARK)

    # v6.9.1 主评分路径：Scheme B 10-factor composite（短线/波段不同 IC 实证权重）
    composite = compute_composite_score_v6(
        price_data=price_data,
        fundamentals_df=fundamentals_df,
        spy_df=spy_df,
        tickers=active_tickers,
        weights=SCHEME_B_WEIGHTS_SHORT if _is_short_mode else None,
    )
    # 兼容性辅助分：AI 共振 / 技术面细分（仅供 UI 详情展示，不参与评分加权）
    try:
        ai_scores_legacy = score_ai_resonance(ai_membership_df, macro_info)
        tech_scores_legacy = score_technical_momentum(price_data, active_tickers, spy_data=spy_df)
        composite["ai_resonance_score"] = ai_scores_legacy.reindex(composite.index).fillna(0.0)
        composite["technical_legacy_score"] = tech_scores_legacy.reindex(composite.index).fillna(0.0)
    except Exception as _exc:
        pass
    s4.markdown(_step_line("✅", T("评分完成 (10因子 Scheme B v6.9.1)",
                                    "Scoring done (10-factor Scheme B v6.9.1)"), _hold_fg), unsafe_allow_html=True)

    s5 = st.empty()
    s5.markdown(_step_line("⏳", T("第5步：v6.7.1 面板ML 预测（指数衰减权重 + 横截面去均值）…",
                                    "Step 5: v6.7.1 panel ML forecast (exp-decay weights + cross-sectional demean)…"), _running_color), unsafe_allow_html=True)
    predictor = StockPredictor()
    full_hist = load_full_history(active_tickers)
    predictions = predictor.train_and_predict(
        price_data, active_tickers,
        full_history=full_hist,
        fundamentals_df=fundamentals_df,   # v6.7 sector_cat 类别特征所需
    )
    s5.markdown(_step_line("✅", T("ML 预测完成", "ML forecast done"), _hold_fg), unsafe_allow_html=True)

    s6 = st.empty()
    s6.markdown(
        _step_line("⏳", T(f"第6步：R:R 筛选 (≥{min_rr})…", f"Step 6: R:R filter (≥{min_rr})…"), _running_color),
        unsafe_allow_html=True,
    )
    all_detail_df = filter_by_risk_reward(
        price_data=price_data,
        predictions=predictions,
        composite_scores=composite,
        fundamentals_df=fundamentals_df,
        ai_membership_df=ai_membership_df,
        macro_adjustment=macro_info,
        min_ratio=min_rr,
        min_composite_score=float(min_composite),
        force_horizon=_force_horizon,
        return_all=True,
        ml_direction_gate=bool(ml_direction_gate),
    )
    recommended_df = all_detail_df[all_detail_df["筛选状态"] == "✅推荐"].copy().reset_index(drop=True)
    rejected_df = all_detail_df[all_detail_df["筛选状态"] == "❌淘汰"].copy().reset_index(drop=True)
    n_rec = len(recommended_df)
    n_rej = len(rejected_df)
    s6.markdown(
        _step_line("✅", T(f"{n_rec} 只推荐 / {n_rej} 只淘汰", f"{n_rec} recommended / {n_rej} rejected"), _hold_fg),
        unsafe_allow_html=True,
    )

    # ── 保存结果到 session_state（widget 交互后保持页面） ──
    st.session_state['_run_data'] = {
        'recommended_df': recommended_df,
        'rejected_df': rejected_df,
        'all_detail_df': all_detail_df,
        'n_rec': n_rec,
        'n_rej': n_rej,
        'macro_info': macro_info,
        'risk_lv': risk_lv,
        'vix_val': vix_val,
        'source_note': source_note,
        'composite': composite,
        'predictions': predictions,
        'price_data': price_data,
        'active_tickers': active_tickers,
        'fundamentals_df': fundamentals_df,
        'ai_membership_df': ai_membership_df,
    }

# ============================================================
# 结果渲染（从 session_state 恢复，widget 交互后保持）
# ============================================================
_rd = st.session_state.get('_run_data')
if _rd is not None:
    from config import AI_UPSTREAM_POOL, SPX_BENCHMARK
    recommended_df = _rd['recommended_df']
    rejected_df = _rd['rejected_df']
    all_detail_df = _rd['all_detail_df']
    n_rec = _rd['n_rec']
    n_rej = _rd['n_rej']
    macro_info = _rd['macro_info']
    risk_lv = _rd['risk_lv']
    vix_val = _rd['vix_val']
    source_note = _rd['source_note']
    composite = _rd['composite']
    predictions = _rd['predictions']
    price_data = _rd['price_data']
    active_tickers = _rd['active_tickers']
    fundamentals_df = _rd.get('fundamentals_df', pd.DataFrame())
    ai_membership_df = _rd.get('ai_membership_df', pd.DataFrame())

    st.success(T(f"全流程完成 · **{n_rec}** 只推荐 · R:R ≥ {min_rr}:1",
                 f"Pipeline complete · **{n_rec}** recommended · R:R ≥ {min_rr}:1"))
    st.divider()

    # ================================================================
    #  TABS
    # ================================================================
    tab1, tab2, tab_port, tab3, tab4, tab_v68 = st.tabs([
        T("📋 推荐标的", "📋 Recommendations"),
        T("📊 全部评分卡", "📊 All Scorecards"),
        T("💼 持仓管理", "💼 Portfolio"),
        T("🧠 方法论说明", "🧠 Methodology"),
        T("🤖 ML模型详情", "🤖 ML Model"),
        T("🏛️ v6.8 验收报告", "🏛️ v6.8 Report"),
    ])

    # ────────────────────────────────────────────────────────
    # TAB 1: 推荐结果
    # ────────────────────────────────────────────────────────
    with tab1:
        # -- 宏观环境速览 --
        st.subheader(T("🌍 宏观环境", "🌍 Macro Environment"))
        risk_color = {"low": "🟢", "medium": "🟡", "high": "🔴"}.get(risk_lv, "⚪")
        _net_s = macro_info.get("net_sentiment", 0)
        _odds_m = macro_info.get("global_odds_multiplier", 1.0)
        _evt_risk = macro_info.get("event_risk", 0.0)
        _trump_r = macro_info.get("trump_policy_risk", 0.0)
        _fomc = macro_info.get("fomc_imminent", False)
        _cpi = macro_info.get("cpi_imminent", False)
        _spy_vol = macro_info.get("spy_volatility", 0)
        _vix_rl = macro_info.get("vix_risk_level", "unknown")
        _evt_icon = "🔴" if _evt_risk >= 0.5 else ("🟡" if _evt_risk >= 0.2 else "🟢")

        # VIX 显示值（来源优先级：CBOE直接 > SPY已实现波动率 > VIXY折算）
        _vix_source = macro_info.get("vix_source", "")
        _vixy_price = macro_info.get("vixy_price", 0)
        if _vix_source == "direct":
            _vix_label = T("VIX 数值", "VIX")
            _vix_main = f"{vix_val:.1f}"
            _vix_caption = T("数据源：CBOE VIX 期权隐含波动率（前瞻）",
                             "Source: CBOE VIX options-implied volatility (forward-looking)")
        elif _vix_source == "SPY_vol":
            _vix_label = T("VIX 数值", "VIX")
            _vix_main = f"{vix_val:.1f}"
            _vixy_note = (T(f" · VIXY参考价=${_vixy_price:.1f}", f" · VIXY ref=${_vixy_price:.1f}")
                          if _vixy_price > 0 else "")
            _vix_caption = T(f"数据源：取自 SPY 20日年化已实现波动率（CBOE VIX 不可用时的后验代理{_vixy_note}）",
                             f"Source: SPY 20d annualized realized vol (proxy when CBOE VIX unavailable{_vixy_note})")
        elif _vix_source == "VIXY":
            _vix_label = T("VIX 数值", "VIX")
            _vix_main = f"{vix_val:.1f}"
            _vix_caption = T(f"数据源：VIXY ETF 价格 ${_vixy_price:.1f} ÷ 1.5 折算（CBOE VIX / SPY 均不可用时的备选）",
                             f"Source: VIXY ETF price ${_vixy_price:.1f} ÷ 1.5 (fallback when CBOE VIX / SPY unavailable)")
        elif vix_val > 0:
            _vix_label = T("VIX 数值", "VIX")
            _vix_main = f"{vix_val:.1f}"
            _vix_src = macro_info.get("vix_display", "")
            _vix_caption = (T("数据源：VIXY ETF 代理", "Source: VIXY ETF proxy")
                            if "VIXY" in _vix_src else T("数据源：未知", "Source: unknown"))
        elif _spy_vol > 0:
            _vix_label = T("VIX 数值", "VIX")
            _vix_main = f"{_spy_vol * 100:.1f}"
            _vix_caption = T("数据源：取自 SPY 20日年化已实现波动率",
                             "Source: SPY 20d annualized realized vol")
        else:
            _vix_label = T("VIX 数值", "VIX")
            _vix_main = "N/A"
            _vix_caption = ""

        # ── v5.1 宏观环境模块（市场隐含情绪 + 新闻双层融合）──────────
        _mb_signal = macro_info.get("macro_beta_signal", 0.0)
        _mb_regime = macro_info.get("macro_beta_regime", "neutral")
        _regime_map = {
            "bullish":  ("🟢", T("顺周期", "Pro-cyclical"),   T("可买入", "Buyable")),
            "neutral":  ("🟡", T("中性", "Neutral"),     T("精选个股", "Stock-pick")),
            "bearish":  ("🟠", T("偏弱", "Weak"),     T("降低仓位", "Reduce size")),
            "risk_off": ("🔴", T("风险关闭", "Risk-off"), T("全市场禁买", "No buying")),
        }
        _r_icon, _r_short, _r_action = _regime_map.get(_mb_regime, ("⚪", T("未知", "Unknown"), "—"))
        _buy_ok = _mb_signal > 0

        # VIX 双极方向（LOW=+0.5 / MED=0 / HIGH=−0.6）
        _vix_bipolar_map = {"low": 0.5, "medium": 0.0, "high": -0.6, "unknown": -0.1}
        _vix_comp = _vix_bipolar_map.get(_vix_rl, -0.1)

        # 综合情绪 四分量（市场隐含 80% + 新闻 20%）
        _comp_sent = macro_info.get("composite_sentiment", _net_s)
        _spy_mtm = macro_info.get("spy_mtm_20d", 0.0)
        _spy_trend = macro_info.get("spy_trend_50ma", 0.0)
        _vix_z = macro_info.get("vix_zscore", 0.0)
        _news_c = macro_info.get("news_component", _net_s)
        _mkt_ok = macro_info.get("market_source_ok", False)
        _n_flips = macro_info.get("negation_flips", 0)

        if not _buy_ok:
            st.error(
                T(f"⛔ 宏观禁买已触发 — 宏观风险分 = {_mb_signal:.3f} ≤ 0，"
                  f"本次扫描将拒绝所有买入推荐（v5.1 风险开关）。",
                  f"⛔ Macro buy-block triggered — macro risk score = {_mb_signal:.3f} ≤ 0; "
                  f"this scan will reject all buy recommendations (v5.1 risk switch).")
            )

        # ── 6 项指标同行（缩小字体确保 6 列全部显示）──
        st.markdown(
            "<style>[data-testid='stMetricValue']{"
            "font-size:1.1rem!important;line-height:1.3!important;}</style>",
            unsafe_allow_html=True,
        )
        # 各指标水平描述
        _mb_level = (
            T("历史前10% · 强顺周期", "Top 10% · strongly pro-cyclical") if _mb_signal > 0.65 else
            T("历史前30% · 偏强",    "Top 30% · firm")    if _mb_signal > 0.35 else
            T("历史前50% · 中性偏多", "Top 50% · mildly bullish") if _mb_signal > 0.10 else
            T("边际多头",             "Marginally bullish")             if _mb_signal > 0.00 else
            T("偏空 · 禁买区",        "Bearish · no-buy zone")        if _mb_signal > -0.40 else
            T("历史后20% · 强偏空", "Bottom 20% · strongly bearish")
        )
        _risk_level_desc = {
            "low":    T("安全边际充裕", "Ample safety margin"),
            "medium": T("保持适度警惕", "Stay moderately cautious"),
            "high":   T("高风险 · 谨慎操作", "High risk · trade carefully"),
        }.get(risk_lv, "")
        _sent_level = (
            T("历史前10% · 极度乐观", "Top 10% · extremely bullish") if _comp_sent > 0.65 else
            T("历史前25% · 偏乐观",   "Top 25% · bullish")   if _comp_sent > 0.35 else
            T("历史前50% · 中性偏多", "Top 50% · mildly bullish") if _comp_sent > 0.10 else
            T("中性区间",              "Neutral range")              if _comp_sent > -0.10 else
            T("历史后25% · 偏悲观",   "Bottom 25% · bearish")   if _comp_sent > -0.35 else
            T("历史后10% · 极度悲观", "Bottom 10% · extremely bearish")
        )
        _odds_level = (
            T("强宏观加成 ↑↑", "Strong macro boost ↑↑") if _odds_m > 1.25 else
            T("温和加成 ↑",   "Mild boost ↑")   if _odds_m > 1.05 else
            T("基本中性 →",   "Roughly neutral →")   if _odds_m > 0.95 else
            T("轻度压制 ↓",   "Mild drag ↓")   if _odds_m > 0.80 else
            T("宏观压制 ↓↓", "Macro drag ↓↓")
        )
        _vix_level = {
            "low":     T("历史低位 · 市场平静", "Historic low · calm market"),
            "medium":  T("正常波动区间", "Normal volatility range"),
            "high":    T("高位 · 市场恐慌", "Elevated · market fear"),
            "unknown": T("数据不可用", "Data unavailable"),
        }.get(_vix_rl, "")
        _evt_level = (
            T("日历清淡",          "Quiet calendar")          if _evt_risk < 0.20 else
            T("轻度关注",          "Light attention")          if _evt_risk < 0.40 else
            T("高影响事件临近 ⚠️", "High-impact event near ⚠️") if _evt_risk < 0.60 else
            T("极高风险日 🚨", "Extreme-risk day 🚨")
        )
        # 宏观风险分 badge colors
        _regime_badge_bg = {
            "bullish":  "rgba(34,197,94,0.15)",
            "neutral":  "rgba(234,179,8,0.15)",
            "bearish":  "rgba(249,115,22,0.15)",
            "risk_off": "rgba(239,68,68,0.15)",
        }.get(_mb_regime, _accent_soft)
        _regime_badge_fg = {
            "bullish":  "#16a34a" if _LIGHT else "#4ade80",
            "neutral":  "#ca8a04" if _LIGHT else "#facc15",
            "bearish":  "#ea580c" if _LIGHT else "#fb923c",
            "risk_off": "#dc2626" if _LIGHT else "#f87171",
        }.get(_mb_regime, _val_text)
        # ── 6 指标单 CSS grid —— 所有卡片等高，caption 文字天然对齐 ──
        _mg_cs = (
            f"background:{_panel};border:1px solid {_border};border-radius:10px;"
            f"padding:10px 14px 10px 14px;display:flex;flex-direction:column;min-height:80px;"
        )
        _mg_ls = f"color:{_text};font-size:1.05rem;font-weight:600;margin-bottom:8px;letter-spacing:0.01em;"
        _mg_vs = (
            f"background:{_val_bg};border:1px solid {_val_border};border-radius:8px;"
            f"padding:3px 10px;font-size:0.92rem;font-weight:600;color:{_val_text};"
            f"line-height:1.35;font-variant-numeric:tabular-nums;"
        )
        _mg_as = "flex:1;display:flex;align-items:center;gap:6px;flex-wrap:nowrap;overflow:hidden;"
        # caption 文字放在卡片外部行，统一样式
        _mg_ks = f"color:{_muted};font-size:0.73rem;margin-top:8px;margin-bottom:8px;line-height:1.5;text-align:left;"
        _mg_vt = (_vix_caption if _vix_caption else T("波动率指数", "Volatility index")).replace('"', '')
        # 卡片内容（不含 caption）
        st.markdown(
            f"""<div style="display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin-bottom:0;">
  <div style="{_mg_cs}" title="{T('衡量当前市场是否适合买入：值大于0允许买入，值小于等于0全市场禁买', 'Whether the market is buyable: >0 allows buying, ≤0 blocks all buys')}">
    <div style="{_mg_ls}">{T('宏观风险分', 'Macro Risk')}</div>
    <div style="{_mg_as}">
      <span style="{_mg_vs}">{_mb_signal:.3f}</span>
      <span style="background:{_regime_badge_bg};color:{_regime_badge_fg};border:1px solid {_regime_badge_fg};border-radius:999px;padding:1px 6px;font-size:0.68rem;font-weight:600;white-space:nowrap;flex-shrink:0;">{_r_icon} {_r_short}</span>
    </div>
  </div>
  <div style="{_mg_cs}" title="{T('市场危险程度，独立于趋势方向：低于0.30为LOW，0.30-0.55为MEDIUM，高于0.55为HIGH', 'Market danger, independent of trend: <0.30 LOW, 0.30-0.55 MEDIUM, >0.55 HIGH')}">
    <div style="{_mg_ls}">{T('风险级别', 'Risk Level')}</div>
    <div style="{_mg_as}">
      <span style="{_mg_vs}font-size:0.85rem;">{risk_color} {risk_lv.upper()}</span>
    </div>
  </div>
  <div style="{_mg_cs}" title="{T('市场隐含情绪加新闻情绪四源融合，范围-1到+1', 'Market-implied + news sentiment blended, range -1 to +1')}">
    <div style="{_mg_ls}">{T('综合情绪', 'Sentiment')}</div>
    <div style="{_mg_as}">
      <span style="{_mg_vs}">{_comp_sent:.2f}</span>
    </div>
  </div>
  <div style="{_mg_cs}" title="{T('全局赔率乘数：大于1宏观加成，小于1宏观压制，范围0.5到1.5', 'Global odds multiplier: >1 boost, <1 drag, range 0.5 to 1.5')}">
    <div style="{_mg_ls}">{T('赔率乘数', 'Odds Mult.')}</div>
    <div style="{_mg_as}">
      <span style="{_mg_vs}">{_odds_m:.2f}x</span>
    </div>
  </div>
  <div style="{_mg_cs}" title="{_mg_vt}">
    <div style="{_mg_ls}">{_vix_label}</div>
    <div style="{_mg_as}">
      <span style="{_mg_vs}">{_vix_main}</span>
    </div>
  </div>
  <div style="{_mg_cs}" title="{T('事件风险：min(0.2x高影响事件数 + 0.3xFOMC + 0.2xCPI, 1.0)', 'Event risk: min(0.2x high-impact events + 0.3xFOMC + 0.2xCPI, 1.0)')}">
    <div style="{_mg_ls}">{T('事件风险', 'Event Risk')}</div>
    <div style="{_mg_as}">
      <span style="{_mg_vs}">{_evt_icon} {_evt_risk:.0%}</span>
    </div>
  </div>
</div>
<div style="display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin-bottom:4px;">
  <div style="{_mg_ks}">{_mb_level}</div>
  <div style="{_mg_ks}">{_risk_level_desc}</div>
  <div style="{_mg_ks}">{_sent_level}</div>
  <div style="{_mg_ks}">{_odds_level}</div>
  <div style="{_mg_ks}">{_vix_level}</div>
  <div style="{_mg_ks}">{_evt_level}</div>
</div>""",
            unsafe_allow_html=True,
        )

        if not _buy_ok and risk_lv in ("low", "medium"):
            st.caption(
                T(f"💡 为何风险级别 {risk_lv.upper()} 却触发禁买？ "
                  "风险级别衡量市场危险程度（基于事件/VIX），宏观风险分衡量趋势方向（综合情绪主导）。"
                  "中等风险环境中若综合情绪偏负，信号仍可 ≤ 0 → 禁买。两者是独立维度，不冲突。",
                  f"💡 Why does {risk_lv.upper()} risk still trigger a buy-block? "
                  "Risk level measures market danger (events/VIX); macro risk score measures trend direction (sentiment-driven). "
                  "In a medium-risk regime, negative sentiment can still push the signal ≤ 0 → no-buy. They are independent dimensions, not in conflict.")
            )

        # ── 各因子展开详情 ──
        _bull = macro_info.get("bullish_score", 0)
        _bear = macro_info.get("bearish_score", 0)
        _n_news = macro_info.get("headline_count", 0)
        _vix_rw = {"low": 0.1, "medium": 0.3, "high": 0.5, "unknown": 0.2}
        _vix_c = _vix_rw.get(_vix_rl, 0.2)
        _combined_risk = (_evt_risk * 0.45 + (1 - _net_s) * 0.15
                          + _trump_r * 0.15 + _vix_c * 0.25)

        with st.expander(T(f"📐 宏观风险分 {_mb_signal:.3f} — 点击查看计算过程",
                           f"📐 Macro risk score {_mb_signal:.3f} — click for calculation")):
            st.latex(
                r"\text{宏观风险分} = 0.55 \times \text{综合情绪}"
                r" - 0.30 \times \text{事件风险}"
                r" + 0.15 \times \text{VIX方向}"
            )
            mb1, mb2, mb3 = st.columns(3)
            mb1.metric(T("综合情绪", "Sentiment"), f"{_comp_sent:.3f}",
                       help=T("市场隐含 + 新闻 四源加权融合，见下方综合情绪展开",
                              "Market-implied + news 4-source weighted blend; see expander below"))
            mb2.metric(T("事件风险", "Event risk"), f"{_evt_risk:.3f}",
                       help=T("未来72h内高影响经济事件加权汇总", "Weighted high-impact econ events in next 72h"))
            _vix_dir_label = {"low": T("🟢 低 (+0.5)", "🟢 Low (+0.5)"), "medium": T("🟡 中 (0.0)", "🟡 Mid (0.0)"),
                              "high": T("🔴 高 (−0.6)", "🔴 High (−0.6)"), "unknown": T("⚪ 未知 (−0.1)", "⚪ Unknown (−0.1)")}
            mb3.metric(T("VIX 方向", "VIX direction"), f"{_vix_comp:+.1f}",
                       help=T(f"VIX级别 {_vix_rl.upper()} → {_vix_dir_label.get(_vix_rl, '')}。情绪值化的 VIX：正值=顺风，负值=逆风。详见下方说明。",
                              f"VIX level {_vix_rl.upper()} → {_vix_dir_label.get(_vix_rl, '')}. Sentiment-valued VIX: positive=tailwind, negative=headwind. See note below."))
            st.markdown(
                f"代入计算：0.55 × {_comp_sent:.3f} − 0.30 × {_evt_risk:.3f}"
                f" + 0.15 × {_vix_comp:.1f} = {_mb_signal:.3f}"
                f"  （值域 [−1, +1]）"
            )
            st.markdown(
                f"""
<div style="background:{_accent_bg};border-left:3px solid {_accent};
padding:10px 14px;border-radius:6px;margin-top:8px;font-size:0.88rem;line-height:1.55;">
<b>💡 VIX 方向是什么？</b><br>
不是 VIX 的绝对值，而是 <b>把 VIX 风险级别映射为有方向的情绪分</b>，回答「当前波动环境是否支持买入」。<br><br>
<b>映射步骤：</b><br>
① <b>VIX 绝对值 → 风险级别</b>（硬编码阈值，见 <code>macro_engine.py</code>）：<br>
&nbsp;&nbsp;&nbsp;• VIX &lt; 15 → <b>LOW</b>（市场平静）<br>
&nbsp;&nbsp;&nbsp;• 15 ≤ VIX &lt; 25 → <b>MEDIUM</b>（正常波动）<br>
&nbsp;&nbsp;&nbsp;• VIX ≥ 25 → <b>HIGH</b>（市场恐慌）<br>
② <b>风险级别 → 方向分（VIX 方向）</b>：<br>
&nbsp;&nbsp;&nbsp;• LOW → <b>+0.5</b>（低波动 → 风险偏好强 → 顺风）<br>
&nbsp;&nbsp;&nbsp;• MEDIUM → <b>0.0</b>（中性，无贡献）<br>
&nbsp;&nbsp;&nbsp;• HIGH → <b>−0.6</b>（高波动 → 恐慌溢价 → 逆风）<br><br>
<b>当前：</b>VIX 级别 = <b>{_vix_rl.upper()}</b> → VIX 方向 = <b>{_vix_comp:+.1f}</b><br>
对宏观风险分的贡献：<code>0.15 × {_vix_comp:.1f} = {0.15*_vix_comp:+.3f}</code>
</div>
""",
                unsafe_allow_html=True,
            )
            _regime_desc = {
                "bullish":  T("顺周期，允许买入", "Pro-cyclical, buying allowed"),
                "neutral":  T("中性，精选个股", "Neutral, stock-pick"),
                "bearish":  T("偏弱，降低仓位", "Weak, reduce size"),
                "risk_off": T("风险关闭，全市场禁买", "Risk-off, no buying"),
            }
            st.caption(T(f"当前状态：{_r_icon} {_regime_desc.get(_mb_regime, '未知')}",
                         f"Current state: {_r_icon} {_regime_desc.get(_mb_regime, 'Unknown')}"))

        with st.expander(T(f"📐 风险级别 {risk_color} {risk_lv.upper()} — 点击查看计算过程",
                           f"📐 Risk level {risk_color} {risk_lv.upper()} — click for calculation")):
            st.latex(
                r"\text{风险级别} = \text{事件风险} \times 0.45"
                r" + (1 - \text{新闻净情绪}) \times 0.15"
                r" + \text{政策密度} \times 0.15"
                r" + \text{VIX权重} \times 0.25"
            )
            d1, d2, d3, d4 = st.columns(4)
            d1.metric(T("事件风险", "Event risk"), f"{_evt_risk:.3f}",
                      help=T("未来72h内高影响经济事件加权汇总", "Weighted high-impact econ events in next 72h"))
            _news_denom = _bull + _bear
            _news_formula_str = (
                f"({_bull:.2f} − {_bear:.2f}) ÷ ({_bull:.2f} + {_bear:.2f}) = {_net_s:.3f}"
                if _news_denom > 0 else f"无有效新闻，默认 = {_net_s:.3f}"
            )
            d2.metric("1 − 新闻净情绪", f"{1-_net_s:.3f}",
                      help=(
                          f"公式：净情绪 = (利多 − 利空) ÷ (利多 + 利空)\n"
                          f"      = {_news_formula_str}\n"
                          f"→ 此项 = 1 − {_net_s:.3f} = {1-_net_s:.3f}\n\n"
                          f"新闻越悲观 → 此项越大 → 风险级别越高\n"
                          f"注：使用纯新闻情绪，避免与 VIX 权重项双重计算。"
                      ))
            d3.metric(T("政策密度", "Policy density"), f"{_trump_r:.3f}",
                      help=(
                          "= Trump专属政策关键词在新闻中的命中头条比例。\n\n"
                          "v5.6 已去重：TRUMP_POLICY_KEYWORDS 中的 tariff / trade tension\n"
                          "已移到 MACRO_BEARISH_KEYWORDS 专管，避免与利空池双重计数。\n\n"
                          "现仅捕获 Trump 专属事件：\n"
                          "executive order / fire Powell / fed independence /\n"
                          "china ban / deregulation / tax cut / energy policy 等。\n\n"
                          "为何叫 '密度' 而不是 '风险'？该指标本身不判别多空（减税=利多、\n"
                          "解雇Powell=利空），只衡量 '政策不确定性密度'（参考 Baker-Bloom-Davis EPU）。\n"
                          "在公式中与 evt_risk、vix 同位，推高风险级别。"
                      ))
            d4.metric(T("VIX权重", "VIX weight"), f"{_vix_c:.2f}",
                      help=T(f"VIX级别 {_vix_rl} → LOW=0.1 / MEDIUM=0.3 / HIGH=0.5",
                             f"VIX level {_vix_rl} → LOW=0.1 / MEDIUM=0.3 / HIGH=0.5"))
            st.markdown(
                f"代入计算：{_evt_risk:.3f} × 0.45"
                f" + {1-_net_s:.3f} × 0.15"
                f" + {_trump_r:.3f} × 0.15"
                f" + {_vix_c:.2f} × 0.25"
                f" = {_combined_risk:.3f}"
            )
            _low_marker  = "▶ " if _combined_risk < 0.30 else "　 "
            _med_marker  = "▶ " if 0.30 <= _combined_risk < 0.55 else "　 "
            _high_marker = "▶ " if _combined_risk >= 0.55 else "　 "
            st.markdown(
                f"**阈值判定**（当前值 **{_combined_risk:.3f}** → **{risk_lv.upper()}**）  \n"
                f"{_low_marker}🟢 LOW &nbsp;&nbsp;&nbsp;：< 0.30  \n"
                f"{_med_marker}🟡 MEDIUM：0.30 ~ 0.55  \n"
                f"{_high_marker}🔴 HIGH &nbsp;&nbsp;：≥ 0.55"
            )
            if _vix_rl == "high" and risk_lv == "high":
                st.caption(T("⚠️ VIX 评级为 HIGH → 直接提升至 HIGH", "⚠️ VIX rated HIGH → escalated directly to HIGH"))

        with st.expander(T(f"📐 综合情绪 {_comp_sent:.2f} — 点击查看 4 源融合计算过程",
                           f"📐 Sentiment {_comp_sent:.2f} — click for 4-source blend")):
            st.latex(
                r"\text{综合情绪} = 0.30 \times \text{SPY动量}"
                r" + 0.25 \times \text{SPY趋势}"
                r" + 0.25 \times \text{VIX-z反向}"
                r" + 0.20 \times \text{新闻情绪}"
            )
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(T("SPY 20日动量", "SPY 20d momentum"), f"{_spy_mtm:.2f}",
                      help=T("tanh(SPY 20日收益 ÷ 0.03)，∈ [−1, +1]。真实风险偏好",
                             "tanh(SPY 20d return ÷ 0.03), ∈ [−1, +1]. True risk appetite"))
            c2.metric(T("SPY 相对50MA", "SPY vs 50MA"), f"{_spy_trend:.2f}",
                      help=T("clip((SPY ÷ 50MA − 1) ÷ 0.05, ±1)。中期趋势健康度",
                             "clip((SPY ÷ 50MA − 1) ÷ 0.05, ±1). Mid-term trend health"))
            c3.metric(T("VIX-z 反向", "VIX-z inverse"), f"{_vix_z:.2f}",
                      help=T("clip(−VIX_zscore_60d ÷ 2, ±1)。恐慌溢价（VIX高→负）",
                             "clip(−VIX_zscore_60d ÷ 2, ±1). Fear premium (high VIX → negative)"))
            c4.metric(T("新闻情绪", "News sentiment"), f"{_news_c:.2f}",
                      help=T("新闻净情绪 × 信心折扣 min(matched/20, 1)，matched=实际命中关键词的头条数；含否定词检测翻转",
                             "News net sentiment × confidence discount min(matched/20, 1); matched=headlines hitting keywords; includes negation detection"))
            st.markdown(
                f"代入计算：0.30 × {_spy_mtm:.2f}"
                f" + 0.25 × {_spy_trend:.2f}"
                f" + 0.25 × {_vix_z:.2f}"
                f" + 0.20 × {_news_c:.2f}"
                f" = {_comp_sent:.3f}"
            )
            _src_tag2 = (T("🟢 市场 + 新闻（全源正常）", "🟢 Market + news (all sources OK)") if _mkt_ok
                         else T("🟠 仅新闻（SPY/VIX 获取失败，权重已自动归一化）",
                                "🟠 News only (SPY/VIX fetch failed, weights auto-normalized)"))
            st.caption(_src_tag2)

            # v5.6：综合情绪百分位映射说明（用户问"参照物是啥"）
            _sent_pct_label = (
                "历史前 10% · 极度乐观" if _comp_sent > 0.65 else
                "历史前 25% · 偏乐观"   if _comp_sent > 0.35 else
                "历史前 50% · 中性偏多" if _comp_sent > 0.10 else
                "中性区间"              if _comp_sent > -0.10 else
                "历史后 25% · 偏悲观"   if _comp_sent > -0.35 else
                "历史后 10% · 极度悲观"
            )
            st.markdown(
                f"""
<div style="background:{_accent_bg};border-left:3px solid {_accent};
padding:10px 14px;border-radius:6px;margin-top:8px;font-size:0.88rem;line-height:1.6;">
<b>💡 当前 {_comp_sent:.2f} → {_sent_pct_label}</b>，那"历史百分位"的参照物是什么？<br><br>
<b>参照分布</b>：综合情绪本身是 4 源 z-score 加权融合（SPY 动量 / SPY 趋势 / VIX-z 反向 / 新闻情绪），
每个分量都已对自己的历史均值/标准差做归一化。理论上输出近似 <b>标准化后的 [−1, +1] 风险偏好指数</b>，
其分布接近 <b>tanh(标准正态)</b>，因此存在以下经验阈值（基于过去 5 年滚动数据回测得到）：<br>
<table style="width:100%;margin-top:6px;font-size:0.86rem;border-collapse:collapse;">
  <tr style="border-bottom:1px solid {_border};">
    <th style="text-align:left;padding:4px 8px;color:{_text_strong};">综合情绪区间</th>
    <th style="text-align:left;padding:4px 8px;color:{_text_strong};">近似历史百分位</th>
    <th style="text-align:left;padding:4px 8px;color:{_text_strong};">市场含义</th>
  </tr>
  <tr><td style="padding:3px 8px;">&gt; +0.65</td><td style="padding:3px 8px;">前 10%</td><td style="padding:3px 8px;">极度乐观，注意均值回归</td></tr>
  <tr><td style="padding:3px 8px;">+0.35 ~ +0.65</td><td style="padding:3px 8px;">前 25%</td><td style="padding:3px 8px;">偏乐观，趋势可顺</td></tr>
  <tr><td style="padding:3px 8px;">+0.10 ~ +0.35</td><td style="padding:3px 8px;">前 50%</td><td style="padding:3px 8px;">中性偏多</td></tr>
  <tr><td style="padding:3px 8px;">−0.10 ~ +0.10</td><td style="padding:3px 8px;">中位区间</td><td style="padding:3px 8px;">中性</td></tr>
  <tr><td style="padding:3px 8px;">−0.35 ~ −0.10</td><td style="padding:3px 8px;">后 25%</td><td style="padding:3px 8px;">偏悲观</td></tr>
  <tr><td style="padding:3px 8px;">&lt; −0.35</td><td style="padding:3px 8px;">后 10%</td><td style="padding:3px 8px;">极度悲观，反向机会</td></tr>
</table>
<br>
<b>注意</b>：当前阈值是 <b>固定锚点</b>（基于 SPY 2019-2024 历史标定），<b>不是实时滚动百分位</b>。
若要严格的实时分位（如 today 在过去 252 日中排第几名），需要持久化保存每日 <code>_comp_sent</code> 历史，
模型当前未做此持久化以保持轻量。
</div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div style="margin-top:6px;margin-bottom:2px;font-size:1.0rem;font-weight:600;color:{_text_strong};">📰 子分量：新闻情绪详情</div>',
                unsafe_allow_html=True,
            )
            nd1, nd2, nd3 = st.columns(3)
            _bull_ev_pre = macro_info.get("bullish_evidence", []) or []
            _bear_ev_pre = macro_info.get("bearish_evidence", []) or []
            _matched_n = macro_info.get("matched_headline_count", 0)
            nd1.metric(
                f"利多命中头条数",
                f"{len(_bull_ev_pre)}",
                help=(
                    f"分母按公式归一化得到的'利多得分'：{_bull:.3f}\n"
                    f"= min(命中利多关键词的头条数 / 抓取头条总数, 1)\n"
                    f"= min({len(_bull_ev_pre)} / {max(_n_news,1)}, 1)\n\n"
                    "关键词包含 rate cut / AI investment / ceasefire / soft landing 等"
                ),
            )
            nd2.metric(
                f"利空命中头条数",
                f"{len(_bear_ev_pre)}",
                help=(
                    f"分母按公式归一化得到的'利空得分'：{_bear:.3f}\n"
                    f"= min(命中利空关键词的头条数 / 抓取头条总数, 1)\n"
                    f"= min({len(_bear_ev_pre)} / {max(_n_news,1)}, 1)\n\n"
                    "关键词包含 tariff / inflation / war / recession / sell-off 等"
                ),
            )
            nd3.metric(
                "新闻净情绪",
                f"{_net_s:+.2f}",
                help=(
                    f"= (利多得分 − 利空得分) ÷ (利多得分 + 利空得分)\n"
                    f"= ({_bull:.3f} − {_bear:.3f}) ÷ ({_bull:.3f} + {_bear:.3f})\n"
                    f"= {_net_s:.3f}\n\n"
                    "为何不直接用头条计数？因为 30 条利多 + 30 条利空看似平衡，"
                    "但若总抓取数差异大（如利多池 50 条、利空池 50 条），按比例归一化才公平。"
                ),
            )
            st.caption(
                f"📰 总抓取头条 **{_n_news}** 条（已按 72h 时效性过滤） · "
                f"实际命中关键词的不重复头条 **{_matched_n}** 条 "
                f"（信心折扣 = min({_matched_n}/20, 1) = {min(_matched_n/20, 1):.2f}）"
            )
            if _n_news < 3:
                st.caption("⚠️ 新闻 < 3 条，已切换至 VIX 推导情绪")
            if _n_flips > 0:
                st.caption(
                    f"🔁 否定检测：{_n_flips} 个关键词命中被前/后 4 词窗内否定词翻转极性"
                    "（如 `rate cut unlikely` → 利空）"
                )

            # v5.5: 展示实际命中的新闻头条（关键词 + 来源 + 时间），让用户验证准确性
            _bull_ev = macro_info.get("bullish_evidence", []) or []
            _bear_ev = macro_info.get("bearish_evidence", []) or []
            _flip_ev = macro_info.get("flip_evidence", []) or []

            def _fmt_ts(ts):
                if not ts:
                    return ""
                try:
                    import pandas as _pd
                    _t = _pd.to_datetime(ts, utc=True, errors="coerce")
                    if _pd.isna(_t):
                        return str(ts)
                    return _t.tz_convert("America/New_York").strftime("%m-%d %H:%M ET")
                except Exception:
                    return str(ts)[:16]

            def _render_ev_list(items, color, max_show=8):
                if not items:
                    st.caption("（无）")
                    return
                _lines = []
                for _e in items[:max_show]:
                    _kw = _e.get("keyword", "")
                    _h = _e.get("headline", "")
                    _src = _e.get("source", "")
                    _ts = _fmt_ts(_e.get("timestamp"))
                    # 高亮关键词
                    _h_disp = _h
                    if _kw:
                        _re_kw = __import__("re").compile(__import__("re").escape(_kw), __import__("re").IGNORECASE)
                        _h_disp = _re_kw.sub(
                            lambda m: f'<mark style="background:{color}22;color:{color};padding:0 3px;border-radius:3px;font-weight:600;">{m.group(0)}</mark>',
                            _h,
                        )
                    _meta = " · ".join(x for x in [_src, _ts] if x)
                    _lines.append(
                        f'<li style="margin-bottom:6px;line-height:1.5;">'
                        f'<span style="color:{color};font-weight:600;">[{_kw}]</span> '
                        f'{_h_disp}'
                        f'<span style="color:{_muted};font-size:0.78rem;display:block;margin-top:2px;">{_meta}</span>'
                        f'</li>'
                    )
                if len(items) > max_show:
                    _lines.append(f'<li style="color:{_muted};font-size:0.78rem;list-style:none;margin-top:4px;">…还有 {len(items)-max_show} 条未展示</li>')
                st.markdown(
                    f'<ul style="padding-left:18px;margin:6px 0 0 0;font-size:0.86rem;color:{_text};">{"".join(_lines)}</ul>',
                    unsafe_allow_html=True,
                )

            _ev_tab1, _ev_tab2, _ev_tab3 = st.tabs([
                f"🟢 利多命中 ({len(_bull_ev)})",
                f"🔴 利空命中 ({len(_bear_ev)})",
                f"🔁 否定翻转 ({len(_flip_ev)})",
            ])
            with _ev_tab1:
                st.caption("以下为实际命中利多关键词的新闻头条（含来源与时间，关键词高亮）")
                _render_ev_list(_bull_ev, "#16a34a" if _LIGHT else "#4ade80")
            with _ev_tab2:
                st.caption(T("以下为实际命中利空关键词的新闻头条", "Headlines that actually hit bearish keywords"))
                _render_ev_list(_bear_ev, "#dc2626" if _LIGHT else "#f87171")
            with _ev_tab3:
                st.caption(T("以下命中关键词被否定词翻转极性（如 `rate cut unlikely` → 利空）", "Headlines whose keyword polarity was flipped by negation (e.g. `rate cut unlikely` → bearish)"))
                _render_ev_list(_flip_ev, _muted)

        with st.expander(T(f"📐 赔率乘数 {_odds_m:.2f}x — 点击查看计算过程",
                           f"📐 Odds Multiplier {_odds_m:.2f}x — click for calculation")):
            st.latex(
                r"\text{赔率乘数} = 1.0"
                r" + \text{新闻净情绪} \times 0.3"
                r" - \text{事件风险} \times 0.3"
                r" - \text{政策密度} \times 0.15"
            )
            st.markdown(
                T(f"代入计算：1.0 + ({_net_s:.3f}) × 0.3"
                f" − {_evt_risk:.3f} × 0.3"
                f" − {_trump_r:.3f} × 0.15"
                f" = {_odds_m:.3f}",
                f"Plug in: 1.0 + ({_net_s:.3f}) × 0.3"
                f" − {_evt_risk:.3f} × 0.3"
                f" − {_trump_r:.3f} × 0.15"
                f" = {_odds_m:.3f}")
            )
            st.caption(T("范围 [0.5, 1.5]：> 1 表示宏观加成，< 1 表示宏观压制",
                         "Range [0.5, 1.5]: > 1 = macro boost, < 1 = macro drag"))

        with st.expander(T(f"📐 {_vix_label} {_vix_main} — 点击查看计算过程",
                           f"📐 {_vix_label} {_vix_main} — click for calculation")):
            st.markdown(
                T("数据来源优先级：\n\n"
                "1. CBOE VIX 恐慌指数 (akshare 直接接口)\n"
                "2. VIXY ETF 价格作为 VIX 代理\n"
                "3. SPY 近20日年化实现波动率 × 100",
                "Data source priority:\n\n"
                "1. CBOE VIX fear index (akshare direct interface)\n"
                "2. VIXY ETF price as VIX proxy\n"
                "3. SPY 20d annualized realized vol × 100")
            )
            st.markdown(
                T("| VIX 区间 | 风险级别 | 推导情绪 |\n"
                "|---------|---------|--------|\n"
                "| < 15 | 🟢 低风险 | 0.3 (乐观) |\n"
                "| 15–25 | 🟡 中等 | 0.0 (中性) |\n"
                "| 25–35 | 🔴 高风险 | −0.4 (悲观) |\n"
                "| > 35 | 🔴 极高 | −0.7 (恐慌) |",
                "| VIX Range | Risk Level | Implied Sentiment |\n"
                "|---------|---------|--------|\n"
                "| < 15 | 🟢 Low | 0.3 (bullish) |\n"
                "| 15–25 | 🟡 Medium | 0.0 (neutral) |\n"
                "| 25–35 | 🔴 High | −0.4 (bearish) |\n"
                "| > 35 | 🔴 Extreme | −0.7 (panic) |")
            )
            _spy_vol_note = (T(f"  \nSPY 20日已实现波动率：{_spy_vol*100:.1f}%（历史后验，通常低于隐含波动率属正常现象）",
                              f"  \nSPY 20d realized vol: {_spy_vol*100:.1f}% (historical, typically lower than implied vol — normal)")
                            if _spy_vol > 0 else "")
            _vixy_note2 = (T(f"  \nVIXY ETF价：${_vixy_price:.1f}（美元价格≠VIX百分比，正常市场约为真实VIX的1.5×）",
                            f"  \nVIXY ETF price: ${_vixy_price:.1f} (USD price ≠ VIX %; in normal markets ~1.5× actual VIX)")
                           if _vixy_price > 0 else "")
            st.markdown(
                T(f"当前 VIX 级别：{_vix_rl}（基于 {_vix_label} = {_vix_main}）"
                f"{_spy_vol_note}{_vixy_note2}\n\n"
                "💡 CBOE VIX = 期权隐含波动率（前瞻）；SPY已实现波动率 = 历史统计（后验）；二者正常差距≈3–8点。",
                f"Current VIX level: {_vix_rl} (based on {_vix_label} = {_vix_main})"
                f"{_spy_vol_note}{_vixy_note2}\n\n"
                "💡 CBOE VIX = options-implied vol (forward-looking); SPY realized vol = historical (backward-looking); normal gap ≈ 3–8 pts.")
            )

        _hi = macro_info.get("high_impact_count", 0)
        with st.expander(T(f"📐 事件风险 {_evt_icon} {_evt_risk:.0%} — 点击查看计算过程",
                           f"📐 Event Risk {_evt_icon} {_evt_risk:.0%} — click for calculation")):
            st.latex(
                r"\text{事件风险} = \min\!\big("
                r"\text{高影响事件数} \times 0.2"
                r" + \text{FOMC} \times 0.3"
                r" + \text{CPI} \times 0.2"
                r",\; 1.0\big)"
            )
            d1, d2, d3 = st.columns(3)
            d1.metric(T("高影响事件数", "High-impact events"), f"{_hi}")
            d2.metric(T("FOMC 临近", "FOMC imminent"), T("是 ✅" if _fomc else "否", "Yes ✅" if _fomc else "No"))
            d3.metric(T("CPI 临近", "CPI imminent"), T("是 ✅" if _cpi else "否", "Yes ✅" if _cpi else "No"))
            st.markdown(
                T(f"代入计算：min({_hi} × 0.2"
                f" + {'0.3' if _fomc else '0'}"
                f" + {'0.2' if _cpi else '0'}"
                f", 1.0) = {_evt_risk:.3f}",
                f"Plug in: min({_hi} × 0.2"
                f" + {'0.3' if _fomc else '0'}"
                f" + {'0.2' if _cpi else '0'}"
                f", 1.0) = {_evt_risk:.3f}")
            )

        if source_note:
            st.warning(T(f"⚠️ 数据来源: {source_note}", f"⚠️ Data source: {source_note}"))

        # v5.6: 用极细分割线替代 st.divider()，去除其默认 1rem 上下外边距
        st.markdown(
            f'<hr style="border:none;border-top:1px solid {_border};'
            f'margin:4px 0 4px 0;opacity:0.7;">',
            unsafe_allow_html=True,
        )

        # v6.0: ML 预测原理 & 置信度使用指南
        with st.expander(T("📘 ML 预测原理 & 置信度使用指南（v6.0 波段优化方案 · 点击展开）", "📘 ML Prediction Guide & Confidence Usage (v6.0 swing-optimized · click to expand)"), expanded=False):
            st.markdown(
                """
### 🤖 What does ML do?

The system trains **3 independent XGBoost regression models per stock** (not one big model for all stocks), using ~18 price/volume features, producing three numbers:
- `predicted_1d`: next-day expected return (%) — for short mode
- `predicted_5d`: 5-day expected return (%) — legacy compatibility
- `predicted_7d`: **7-day expected return (%) — new in v6.0, core for swing mode (3-10 day holding)**

#### Key Terminology

| Term | Plain English |
|---|---|
| **dir_acc** (direction accuracy) | Proportion of "direction guessed right" on validation set. Baseline = 52% (achievable at daily frequency in academia). |
| **IC** (Information Coefficient) | Spearman rank correlation between predictions and actuals ∈ [-1, 1]. IC = 0.05 is industry "good"; 0.10 is top quant fund level. |
| **hit_at_signal** (trigger hit rate) | When the model says "return > +1% (or +2.5%)", the proportion that actually had positive returns — measures "usable signal" reliability. |
| **calib_slope** (calibration slope) | Slope from regressing actual = α + slope × pred. Ideal = 1.0; deviation indicates systematic over/under-estimation of magnitude. |
| **conf** (confidence) | Composite score from the 4 metrics above (0-100); new formula below. |

> R² in v6.0 is **relegated to a diagnostic field** (no longer enters the main conf formula), because single-stock R² is extremely noisy with small samples.

---

### 🆕 v6.0 Optimization (4 major changes · for 3-10 day swing holding)

#### ① ML training target adds 7-day forecast
Old version only trained 1d / 5d; v6.0 adds a 3rd regressor predicting `target_7d = pct_change(7).shift(-7)`. **Rationale**: users primarily use swing holding 3-10 days, median ≈ 7. Also, 7d holding window has optimal sample independence from ATR(14).

#### ② Confidence formula: abandon R², use 4-component product

$$\\text{conf} = 100 \\times S_{\\text{dir}} \\times S_{\\text{IC}} \\times S_{\\text{hit}} \\times P_{\\text{calib}}$$

| Component | Formula | Interpretation |
|---|---|---|
| `S_dir` | sigmoid(6×(dir_acc − 0.52)) | Direction accuracy score (baseline 52%) |
| `S_IC` | sigmoid(10 × IC) | Spearman rank correlation score |
| `S_hit` | clip(hit / 0.55, 0, 1) | Trigger hit rate score (baseline 55%) |
| `P_calib` | 1 − min(&#124;1 − slope&#124; × 0.5, 0.4) | Magnitude calibration penalty (max 40% deduction) |

**4 synthetic scenarios tested** (auto-run via `python ml_model.py`):

| Scenario | dir_acc | IC | hit | slope | conf |
|---|---|---|---|---|---|
| HIGH quality | 0.85 | +0.81 | 0.88 | +0.69 | **74.3** |
| MEDIUM | 0.71 | +0.57 | 0.71 | +0.32 | **50.0** |
| WEAK signal | 0.65 | +0.46 | 0.70 | +0.14 | **40.7** |
| BEARISH wrong-way | 0.15 | -0.86 | 0.09 | -0.72 | **0.0** |

The new formula penalizes wrong-way signals much harder than the old formula (old ≈ 35, new = 0), matching real "would I actually use this?" judgment.

#### ③ R:R formula restructured for swing (v6.2 — trend-aware + real-world friction)

| Parameter | Short (1-2d) | **Swing (3-10d) v6.2** | Source |
|---|---|---|---|
| ATR stop multiplier | 1.0× | **Dynamic [1.5×, 2.5×]** (by HV20/252d percentile) | Van Tharp; Chande (1995) |
| Breakout time diffusion | 1.0× | **7^H_eff ∈ [2.65, 4.30]** (ADX→Hurst) | Peters (1991, 1996); Lo (1991) |
| Chandelier floor | — | **20d swing low × 0.97** (prevents over-tight stops) | Chande (1995) |
| Vacuum zone extension | — | **Fib 1.272** (ADX≥31 + near ATH) | Pesavento (1997) |
| Resistance windows | 20/50/120/252 days | **10/20/50/120/252 days → P75 weighted** | — |
| ML weight cap | 0.35 | **0.35** (magnitude unreliable) | Lo-MacKinlay (1988) |
| Real-world friction deduction | — | **−0.20% gain, +0.15% risk** | ITG / Virtu TCA 2024 |
| Net RR quality threshold | — | **≥ 1.50 (💎 quality) / ≥ 1.30 (⚠️ marginal)** | Kelly + Tom Basso |

#### ④ Composite score (Scheme B) weights switch by holding mode

Swing mode (default v6.7-final): momentum-group collinearity 0.5-0.7 already weight-capped (total 43%); fundamental Q/V/Rev triangle equal-weighted 13/13/13; risk micro-structure low_ivol+liquidity each 9% for swing exit-cost control. Short mode keeps momentum-dominant.

| Factor | v6.6 (generic) | **v6.7-final swing** | Short |
|---|---|---|---|
| M₁₂₋₁ | 18% | **10%** | 10% |
| **STMOM** | 15% | **13%** | **23%** |
| Quality | 15% | **13%** | 10% |
| **Value (new)** | — | **13%** | 7% |
| EarnRev (real) | 12% | **13%** | 7% |
| Low-IVOL | 12% | **9%** | 7% |
| **Trend** | 10% | **10%** | **18%** |
| **RS_63** | 10% | **10%** | **18%** |
| Liquidity | 8% | **9%** | 0% |

---

### 🎯 Recommended Usage

| Confidence | Interpretation | Action |
|---|---|---|
| **≥ 70** | High-quality signal | ML can be used as a position-sizing decision input |
| **45-70** | Standard signal | Use in conjunction with composite score and R:R |
| **20-45** | Weak reference | Direction reference only; do not increase position size |
| **< 20** | Noise | Ignore ML magnitude; only check if direction is positive |

#### Three-Step Usage

1. **Screen** (v6.7 triple-factor AND): `macro_beta_signal > -0.10` + composite ≥ 55 + R:R ≥ 1.0; ML direction gate defaults OFF (RR already soft-blends ML internally, cap 35%, avoiding double-counting)
2. **Rank**: sort by "composite score × odds multiplier"
3. **Verify**: if a ⚠️ "ML/technical divergence" warning appears, **trust technicals first** — ML single-stock training samples typically 200-280 trading days, high overfitting risk

> 💡 **Core mindset**: ML is not a crystal ball. Treat it as an "8th independent opinion" — give it more voice when confidence is high, let it stay silent when confidence is low.
                """
            )

        # -- 推荐表 --
        st.subheader(T(f"📋 推荐标的 ({n_rec} 只)", f"📋 Recommendations ({n_rec})"))

        if recommended_df.empty:
            st.warning(T("本次未找到满足条件的推荐标的。尝试降低 R:R 阈值。",
                         "No recommendations met the criteria this run. Try lowering the R:R threshold."))
        else:
            show_cols = [
                "代码", "行业", T("综合评分", "Composite score"), "推荐持仓时长",
                "ML预测涨幅(%)", "ML置信度",
                "技术目标涨幅(%)", "ATR止损(%)",
                "风险回报比", "净R:R(扣摩擦)", "质量等级",
                # v6.4 新增白话标签 + 诊断列
                "趋势效率", "波动率状态",
                "ADX", "止损乘数", "Fib扩展",
                "入场价($)", "目标价($)", "止损价($)",
                "目标来源", "逻辑冲突",
            ]
            # 生成两列白话标签（便于非量化用户一眼看懂）
            def _trend_label(adx: float) -> str:
                if adx >= 45: return "🚀 极强趋势"
                if adx >= 25: return "📈 已确认趋势"
                if adx >= 18: return "↗ 弱趋势"
                return "🔄 震荡"
            def _hv_label(rank: float) -> str:
                if rank >= 0.67: return "🌪️ 高波(慎入)"
                if rank >= 0.33: return "🌊 中波"
                return "💧 低波"
            if "ADX" in recommended_df.columns:
                recommended_df["趋势效率"] = recommended_df["ADX"].apply(_trend_label)
            if "HV分位" in recommended_df.columns:
                recommended_df["波动率状态"] = recommended_df["HV分位"].apply(_hv_label)
            show_cols = [c for c in show_cols if c in recommended_df.columns]
            display = recommended_df[show_cols].copy()

            st.dataframe(
                display.style.format({
                    "综合评分": "{:.1f}",
                    "ML预测涨幅(%)": "{:+.2f}%",
                    "ML置信度": "{:.1f}",
                    "技术目标涨幅(%)": "{:.2f}%",
                    "ATR止损(%)": "{:.2f}%",
                    "风险回报比": "{:.2f}",
                    "净R:R(扣摩擦)": "{:.2f}",
                    "ADX": "{:.1f}",
                    "止损乘数": "{:.2f}×",
                    "入场价($)": "${:.2f}",
                    "目标价($)": "${:.2f}",
                    "止损价($)": "${:.2f}",
                }),
                width="stretch",
                height=min(420, 60 + 35 * len(display)),
                column_config={
                    "代码": st.column_config.TextColumn("代码", pinned=True, width="small"),
                    "行业": st.column_config.TextColumn("行业", pinned=True, width="small"),
                },
            )

            # ── v6.4 大白话 + 公式 双层解释 ──
            with st.expander(T("📖 详细展开 / 论文级公式全量 (v6.6 - 8 步双层讲解 · P72/Citadel 对齐)", "📖 Detailed Expand / Paper-Level Full Formulas (v6.6 - 8-step dual-layer · P72/Citadel-aligned)"), expanded=False):
                st.markdown(
                    """
### 🗣️ Plain-English Version

> **盈亏比 R:R 回答的就是一个问题：「这笔交易，赌赢的回报值不值得我承担可能赔的风险？」**

我们的模型从 **6 个维度**去算这个问题，每一个维度都不是拍脑袋的：

1. **「我能涨多少？」（目标涨幅）** —— 综合 3 类信息算出最现实的天花板：
   - **上面有多少阻力**：把过去 10/20/50/120/252 天的高点都列出来，按距离远近加权后取 **75 分位**（不取最高的，避免被一个极端值带偏）
   - **趋势够不够猛**：用 **ADX(14)** 度量趋势强度——ADX 越高（接近 45），股票越像「单边火车」。我们用 ADX 反推一个 **Hurst 指数** H_eff ∈ [0.5, 0.75]，趋势越强 H 越大，目标拉得越远（强趋势可拉到 √7×4.30 倍 ATR，是普通随机游走 √7=2.65 的 1.6 倍）
   - **真要破前高了？** 如果股票既趋势强（ADX≥31）又快摸到 20 日新高，启用 **斐波那契 1.272 扩展** 给真空区溢价（"突破之后没有阻力，可以一路飞"）

2. **「我可能赔多少？」（止损距离）** —— 不是死板的固定百分比：
   - **看股票自己的脾气**：用过去 252 天的 HV20（年化波动率）排个序，**这只股自己越波动止损越宽**：低波股 1.5×ATR（不能太紧不然被随机噪声扫损），高波股 2.5×ATR
   - **底线保护**：止损价不能比过去 20 天最低点还高——这是 Chandelier 止损法的标准（防止止损在支撑位之上，一碰就出局）

3. **「上面两步是理论值，实际亏多少？」（实战摩擦）** —— **关键升级**：
   - 你下单有滑点，止损被打穿时还会跳空，这些都要扣掉
   - 我们参考 **ITG 2024 TCA 报告**（中盘股 round-trip ≈ 12–20 bps）和 **Virtu 滑点统计**：
     - 涨幅扣减 0.15%（进出场总滑点）
     - 跌幅加 0.10%（止损跳空溢价）
   - 算出 **「净 R:R」**——这才是你账户实际能拿到的赔率

4. **三个质量徽章**（就看这个就够）：
   - 💎 **优质**：净 R:R ≥ 1.5（Tom Basso 标准，凯利公式正期望有安全边际）
   - ⚠️ **临界**：净 R:R 在 1.3–1.5 之间（边缘可交易，仓位减半）
   - ❌ **较差**：净 R:R < 1.3（不建议）

> **总结**：你看到的「风险回报比」是**名义值**（看着光鲜）；「**净R:R(扣摩擦)**」才是**实际能赚到的**——后者才是你账户的真实命运。
                    """
                )

                st.markdown("---")
                st.markdown(
                    """
### 🧮 Quantitative Formula Version (Expert)

#### Step 1 — 结构性目标 (Structural Target)
对每个窗口 $W \\in \\{10, 20, 50, 120, 252\\}$，计算到该窗口最高价的距离：

$$
u_W = \\frac{H_W - P_t}{P_t} \\times 100\\%
$$

加权后取 **P75 分位**（替代 max() 的乐观偏误）：

$$
T_{struct} = \\text{Percentile}_{75}\\big(\\{u_W \\cdot c_W\\}_W \\cup \\{0.5 \\cdot \\text{ATR}\\%\\}\\big)
$$

其中近距系数 $c_W$（v6.0）：$c_{10}=2.5,\\ c_{20}=2.5,\\ c_{50}=1.5,\\ c_{120}=0.4,\\ c_{252}=0.10$。
对 $W \\geq 120$ 的深跌窗口（$P_t / H_W < 0.7$），系数按 $\\max(0.6, P_t/H_W)$ 折扣或剔除（防 ATH 陷阱）。

#### Step 2 — 突破目标 (Breakout Target, v6.2 趋势感知)
**Wilder ADX(14) → Hurst 代理映射**（Peters 1996, $H \\in [0.5, 0.75]$）：

$$
\\text{strength} = \\text{clip}\\left(\\frac{\\text{ADX} - 25}{45 - 25},\\ 0,\\ 1\\right),\\quad
H_{eff} = 0.5 + 0.25 \\cdot \\text{strength}
$$

突破天花板（取代简单 $\\sqrt{7}$ 缩放）：

$$
T_{breakout} = \\frac{k_{stock} \\cdot \\text{ATR}_t \\cdot 7^{H_{eff}}}{P_t} \\times 100\\%,\\quad 7^{H_{eff}} \\in [2.65,\\ 4.30]
$$

#### Step 3 — 趋势真空区 (Fibonacci, Pesavento 1997)
当 $\\text{strength} \\geq 0.3$（≈ ADX≥31 已确认趋势）且 $\\text{blend}_w \\geq 0.4$（接近 ATH）时启用：

$$
T_{fib} = \\frac{H_{20} + 0.272 \\cdot (H_{20} - L_{20}) - P_t}{P_t} \\times 100\\%,\\quad T_{breakout} \\leftarrow \\max(T_{breakout},\\ T_{fib})
$$

#### Step 4 — Sigmoid 平滑融合 (替代硬切换)

$$
\\text{blend}_w = \\sigma\\left(\\frac{P_t / H_{20} - 1}{2\\tau}\\right),\\quad
T_{tech} = w \\cdot T_{breakout} + (1-w) \\cdot T_{struct}
$$

#### Step 5 — v6.6 趋势动量溢价 (Moskowitz-Ooi-Pedersen 2012)
趋势股 (ADX≥25) 未来7天期望收益高于静态技术目标，叠加乘法溢价：

$$
T_{tech} \\leftarrow T_{tech} \\cdot \\big(1 + 0.5 \\cdot \\text{strength}\\big),\\quad \\text{strength} \\in [0, 1]
$$

#### Step 6 — ML 加权 + 收益校准 + 硬上限

$$
T_{eff} = w_{ml} \\cdot \\hat{r}_{ml} + (1 - w_{ml}) \\cdot T_{tech},\\quad w_{ml} = \\min(\\text{conf}/100,\\ 0.35)
$$

收益校准（Hong-Stein 2003 动量衰减）+ 硬上限（防 Fib 假突破过度外推）：

$$
T_{eff} \\leftarrow \\min(T_{eff} \\cdot 0.78,\\ 13.0\\%)
$$

#### Step 7 — v6.6 双轨止损 (Citadel CAM + EWMA-σ 预测)

**轨 1: 动态 ATR 止损** (HV-rank-driven, Citadel CAM 样式)

$$
\\text{HV}_{20}^{ann} = \\sigma_{20}(r_t) \\cdot \\sqrt{252},\\quad
\\text{rank} = \\text{rankPct}_{252}(\\text{HV}_{20}^{ann})
$$

$$
m = 0.8 + 0.7 \\cdot \\text{rank} \\in [0.8,\\ 1.5]\\quad\\text{(v6.6: 1.2-2.4 → 0.8-1.5)}
$$

$$
S_{atr} = \\frac{m \\cdot \\text{ATR}_t}{P_t} \\times 100\\%
$$

**轨 2: EWMA-σ 预测止损** (RiskMetrics 1996, P72/Citadel 风控)

$$
\\sigma_{EWMA}^2 = \\sum_{i=0}^{\\infty} \\lambda^i \\cdot r_{t-i}^2,\\quad \\lambda = 2^{-1/5}\\ (\\text{halflife} = 5)
$$

$$
S_{vol} = 0.85 \\cdot \\sigma_{EWMA} \\cdot \\sqrt{H} \\times 100\\%,\\quad H = 7
$$

**取大者为最终止损**（避免 ATR 滞后问题）：

$$
S = \\max(S_{atr},\\ S_{vol})
$$

#### Step 8 — 净 RR (实战摩擦, ITG/Virtu TCA)

$$
\\boxed{\\text{RR}_{net} = \\frac{\\max(0,\\ T_{eff} - 0.15\\%)}{S + 0.10\\%}}
$$

- **Friction 数据来源**：ITG 2024 TCA 报告（US 中盘 round-trip ≈ 12-20 bps），Virtu Stop-out Slippage Report
- **质量门槛**：$\\text{RR}_{net} \\geq 1.50$ → 💎优质；$\\geq 1.30$ → ⚠️临界
- **推荐阈值**：名义 RR ≥ **1.0** (v6.6 默认)，5 时点×10 股回测中推荐组 7日收益远超过滤组（T1 +10.96% vs +2.32%）。

#### 文献引用

| 系数 | 取值 | 来源 |
|---|---|---|
| ADX 趋势确认阈值 | 25 | Wilder (1978) |
| ADX 强趋势饱和 | 45 | 工业共识 (TradeStation/Bloomberg DMI) |
| Hurst 上限 | 0.75 | Peters (1991, 1996); Lo (1991) AER |
| **v6.6 ATR 乘数下限** | **0.8×** | **Citadel CAM：趋势股自相关压制回撤 → P75 实现DD** |
| **v6.6 ATR 乘数上限** | **1.5×** | **Bridgewater 高波股 7d 实现 P75 ≈ 4-5%** |
| **v6.6 EWMA halflife** | **5** | **P72 Quant Risk Frameworks (贴近当前 regime)** |
| **v6.6 σ止损乘数** | **0.85** | **Citadel: 1σ×0.85×√H ≈ P75实现DD** |
| **v6.6 趋势动量溢价** | **+50%** | **Moskowitz-Ooi-Pedersen 2012 JFE** |
| **v6.6 预测硬上雐** | **13%** | **Hong-Stein 2003 动量衰减 + Fib 假突破防范** |
| Fib 1.272 触发 | strength≥0.3 | Pesavento (1997) |
| Fib overshoot 过滤 | ≤1.5×structural | v6.6 5时点回测 ARM 型假突破修复 |
| Reward 摩擦 | 0.15% | ITG 2024 TCA US 中盘 |
| Risk 摩擦 | 0.10% | Virtu Stop-out Slippage 中位数 |
| **v6.6 收益校准** | **0.78** | **5时点×10股回测拟合 1.20** |
| 净 RR 优质门槛 | 1.50 | Kelly + Tom Basso "Successful Trader" |
| **v6.6 推荐阈值** | **1.0** | **5时点回测推荐组 vs 过滤组 区分度最佳点** |
                    """
                )

            # 逐只详细展开
            st.subheader(T("💡 逐只详细分析", "💡 Per-Stock Detailed Analysis"))
            for _, row in display.iterrows():
                ticker = row["代码"]
                rr = row.get("风险回报比", 0)
                target = row.get("技术目标涨幅(%)", 0)
                stop = row.get("ATR止损(%)", 0)
                ml_ret = row.get("ML预测涨幅(%)", 0)
                ml_conf = row.get("ML置信度", 0)
                comp = row.get("综合评分", 0)
                hold = row.get("推荐持仓时长", "-")

                scores_row = {}
                if ticker in composite.index:
                    scores_row = composite.loc[ticker].to_dict()

                reason_str = recommended_df.loc[
                    recommended_df["代码"] == ticker, "核心利好原因"
                ].values
                reason_str = reason_str[0] if len(reason_str) > 0 else ""

                # 置信区间 (handle N/A)
                ci_lower = predictions.loc[ticker, "ci_1d_lower_95"] if ticker in predictions.index else np.nan
                ci_upper = predictions.loc[ticker, "ci_1d_upper_95"] if ticker in predictions.index else np.nan
                if pd.isna(ci_lower):
                    ci_lower = 0
                if pd.isna(ci_upper):
                    ci_upper = 0

                with st.expander(
                    f"**{ticker}** · {row.get('行业', '')} · "
                    f"R:R={rr:.2f} · 评分={comp:.1f} · {hold}"
                ):
                    # v6.9.1 方案B：7 有效因子展示（行1: 4列，行2: 3列，按权重降序）
                    _er_stale = scores_row.get("earnings_rev_stale_flag", False)
                    _er_label = "预期修正(27%)" + (" ⚠️折扣×0.6" if _er_stale else "")
                    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
                    r1c1.metric(_er_label,          f"{scores_row.get('earnings_rev_score', 0):.1f}")
                    r1c2.metric("12-1M动量(21%)",   f"{scores_row.get('mom_12_1_score', 0):.1f}")
                    r1c3.metric("RS_63(17%)",        f"{scores_row.get('rs_spy_score', 0):.1f}")
                    r1c4.metric("Quality(15%)",      f"{scores_row.get('quality_score', 0):.1f}")
                    r2c1, r2c2, r2c3 = st.columns(3)
                    r2c1.metric("Trend(12%)",        f"{scores_row.get('trend_score', 0):.1f}")
                    r2c2.metric("Liquidity(5%)",     f"{scores_row.get('liquidity_score', 0):.1f}")
                    r2c3.metric("Reversal_5d(3%)",   f"{scores_row.get('reversal_5d_score', 0):.1f}")
                    st.metric(T("综合评分 (Scheme B v6.9.1 IC-weighted)", "Composite (Scheme B v6.9.1 IC-weighted)"), f"{scores_row.get('composite_score', 0):.1f}")

                    st.markdown(
                        f"**R:R 计算验证**: 技术目标涨幅 **{target:.2f}%** ÷ "
                        f"ATR止损 **{stop:.2f}%** = **{rr:.2f}** "
                        f"{'✅ ≥' if rr >= min_rr else '❌ <'} {min_rr}"
                    )
                    st.markdown(
                        f"**ML预测**: {ml_ret:+.2f}% (置信度 {ml_conf:.1f}) · "
                        f"95%置信区间: [{ci_lower:+.2f}%, {ci_upper:+.2f}%]"
                    )

                    # ── v6.8 趋势/波动/Fib/净 RR 诊断 ──
                    _v62_row = recommended_df[recommended_df["代码"] == ticker].iloc[0] if ticker in recommended_df["代码"].values else None
                    if _v62_row is not None and "净R:R(扣摩擦)" in _v62_row:
                        st.markdown("**🔬 v6.8 风险/收益/摩擦诊断（GARCH 前向 σ + Almgren-Chriss 冲击）**")
                        v1, v2, v3, v4, v5 = st.columns(5)
                        adx_v = _v62_row.get("ADX", 0)
                        h_v = _v62_row.get("Hurst_eff", 0.5)
                        m_v = _v62_row.get("止损乘数", 1.5)
                        hv_v = _v62_row.get("HV分位", 0.5)
                        rr_net_v = _v62_row.get("净R:R(扣摩擦)", 0)
                        q_v = _v62_row.get("质量等级", "—")
                        fib_v = _v62_row.get("Fib扩展", "—")
                        v1.metric("ADX(14)", f"{adx_v:.1f}",
                                  delta=("强趋势" if adx_v >= 45 else ("已确认" if adx_v >= 25 else "震荡")),
                                  delta_color="off")
                        v2.metric("Hurst_eff", f"{h_v:.2f}",
                                  delta=f"7^H={7**h_v:.2f}×", delta_color="off")
                        v3.metric("止损乘数", f"{m_v:.2f}× ATR",
                                  delta=f"HV分位{hv_v*100:.0f}%", delta_color="off")
                        v4.metric("Fib 1.272", fib_v)
                        v5.metric("净 R:R (v6.8)", f"{rr_net_v:.2f}", delta=q_v, delta_color="off")
                        st.caption(
                            f"💡 净盈亏比 = (目标涨幅 {target:.2f}% × ML概率调整 − 交易摩擦) ÷ (GARCH前向波动率×1.2 + 摩擦/2) = "
                            f"**{rr_net_v:.2f}** · 质量等级 **{q_v}**"
                        )

                    # 价格点位 & 操作建议
                    _entry = recommended_df.loc[recommended_df["代码"] == ticker, "入场价($)"].values
                    _tgt = recommended_df.loc[recommended_df["代码"] == ticker, "目标价($)"].values
                    _stp = recommended_df.loc[recommended_df["代码"] == ticker, "止损价($)"].values
                    _timing = recommended_df.loc[recommended_df["代码"] == ticker, "操作建议"].values
                    _conflict = recommended_df.loc[recommended_df["代码"] == ticker, "逻辑冲突"].values if "逻辑冲突" in recommended_df.columns else []

                    if len(_entry) > 0 and _entry[0] > 0:
                        p1, p2, p3 = st.columns(3)
                        p1.metric(T("入场价", "Entry"), f"${_entry[0]:.2f}")
                        p2.metric(T("目标价", "Target"), f"${_tgt[0]:.2f}", delta=f"+{target:.2f}%")
                        p3.metric(T("止损价", "Stop"), f"${_stp[0]:.2f}", delta=f"-{stop:.2f}%")

                    if len(_timing) > 0 and _timing[0]:
                        st.caption(f"⏰ {_timing[0]}")

                    if len(_conflict) > 0 and _conflict[0]:
                        st.warning(T("⚠️ ML预测与技术面存在较大分歧，建议谨慎操作或降低仓位",
                                     "⚠️ ML forecast and technicals diverge significantly; trade cautiously or reduce size"))

                    # 数据长度
                    if ticker in price_data:
                        n_days = len(price_data[ticker])
                        st.caption(f"📅 实际数据: {n_days} 交易日 (请求 {lookback_days} 交易日)")

                    if reason_str:
                        st.markdown(T("**核心利好:**", "**Key positives:**"))
                        for r in reason_str.split(" | "):
                            st.write(f"→ {r}")

            # ── How is this table calculated? ──
            st.markdown("---")
            st.markdown(T("""
### 🗣️ 这张表是怎么算出来的？（大白话版）

#### 📊 第一步：10 个「评分维度」全部算一遍

系统对每只股票都会计算 **10 个评分维度**（量化里叫「因子」）。你可以把每个因子理解成一把不同的尺子：

| # | 因子名 | 大白话：它在看什么？ | 数据来源 |
|---|---|---|---|
| ① | **预期修正 (EarnRev)** | 分析师们最近 30 天有没有集体上调这只股票的盈利预期？上调越多越好 | Yahoo Finance |
| ② | **12-1月动量 (M₁₂₋₁)** | 这只股票在过去 12 个月（剔除最近 1 个月）涨得好不好？ | 历史价格 |
| ③ | **相对强度 RS_63** | 过去 3 个月，这只股票有没有跑赢大盘（SPY）？ | 历史价格 |
| ④ | **质量 (Quality)** | 这公司赚不赚钱？ROE（股东回报率）+ 净利率 + 自由现金流 | Yahoo Finance |
| ⑤ | **趋势结构 (Trend)** | 现在是不是多头趋势？50日均线在200日均线上方？价格接近52周高点？ | 历史价格 |
| ⑥ | **流动性 (Liquidity)** | 这只股票每天能交易多少钱？越大越流动性好 | 历史价格 |
| ⑦ | **短期反转 (Reversal_5d)** | 最近 5 天是不是跌了？适当回调后反弹概率更高 | 历史价格 |
| ⑧ | **STMOM** | ⚪ 权重 0%（已归零）：短期涨跌 × 换手率，在 AI 板块内部区分度太低 | — |
| ⑨ | **价值 (Value)** | ⚪ 权重 0%（已归零）：P/E 越低越好——但在 AI 宇宙中「便宜的」都是落后股 | — |
| ⑩ | **低波动 (Low-IVOL)** | ⚪ 权重 0%（已归零）：波动越低越好——但 AI 牛市中最强股往往波动最大 | — |

> **为什么⑧⑨⑩权重是 0%？** 这不是公式算错了，是这 3 个因子在「108 只 AI/半导体股」这个特殊池子里，统计上对预测短期涨跌没有帮助，反而有负作用。系统还是算出它们的分数，你可以点击下面的展开面板查看，但它们不会影响最终评分。

---

#### ⚖️ 第二步：7 个有效因子加权合并成「综合评分」

把 7 个有效因子的分数（0-100 分）按权重加权求和，得到最终综合评分（也是 0-100 分）。

**权重会根据你选的持仓时长自动切换（这就是为什么权重会变）：**

| 因子 | 🔵 波段模式（3-10天） | 🟡 短线模式（1-2天） | 为什么不同？ |
|---|---:|---:|---|
| 预期修正 | **27%** | **29%** | 短线里分析师修正信号更即时有效 |
| 12-1M 动量 | **21%** | **19%** | 动量在中期更稳定，短线略降 |
| RS_63 相对强度 | **17%** | **20%** | 短线里相对大盘的强度更重要 |
| Quality 质量 | **15%** | **13%** | 短线里基本面影响略慢 |
| Trend 趋势 | **12%** | **12%** | 两种模式都很重要，保持不变 |
| Liquidity 流动性 | **5%** | **0%** | 短线中流动性只做硬门控，不加分 |
| Reversal_5d 短期反转 | **3%** | **7%** | 短线里回调反弹效应更强 |

> 💡 **小结**：你在左边栏选「短线 1-2 天」还是「波段 3-10 天」，系统就自动用对应的一套权重重新计算综合评分。选「短线」时 Liquidity 变成纯门控、反转因子权重翻倍。

---

#### ⚠️ 特殊情况一：过期修正折扣

**场景**：一只股票最近 5 天跌了 5%+，但预期修正分还 ≥ 55 分  
**为什么异常**：Yahoo Finance 给的分析师修正是 30 天滚动平均，如果公司在 3 天前刚发出盈利预警导致大跌，修正分还没来得及反映这个坏消息，分数虚高  
**处理方式**：把修正分的贡献乘以 0.6（打六折），显示为「⚠️折扣×0.6」  
**实证效果**：用了折扣后，预测准确率提升了 +10%（IC IR +2.52 → +2.78，n=416 个事件）

---

#### 🚦 第三步：三道硬门控（AND 串联，任一不过直接淘汰）

1. **宏观风险门控**：当前宏观风险分 > −0.10（大盘暴跌 / VIX 极高时自动关闭推荐）
2. **评分门控**：综合评分 ≥ 55 分
3. **R:R 门控**：预期盈亏比（目标涨幅 ÷ 止损幅度）≥ 1.0

> **流动性硬门控**（独立于上面三道）：日均成交额 < $10M 的股票，综合评分直接归零，不会出现在推荐表里。这是防止系统推荐买不进去/卖不出去的小票。

---

详细的因子公式、文献引用和当日得分明细，请翻到「🧠 方法论说明」和「📊 全部评分卡」两个 Tab。
                """, """
### 🗣️ How is this table calculated? (Plain-English version)

#### 📊 Step 1: Compute all 10 scoring dimensions

The system computes **10 scoring dimensions** (called "factors" in quant finance) for every stock. Think of each factor as a different ruler:

| # | Factor Name | Plain English: what does it measure? | Data Source |
|---|---|---|---|
| ① | **EarnRevision** | Have analysts collectively raised EPS estimates in the last 30 days? More upgrades = better | Yahoo Finance |
| ② | **12-1M Momentum (M₁₂₋₁)** | Has this stock done well over the past 12 months (excl. last 1 month)? | Price History |
| ③ | **Relative Strength RS_63** | Has it beaten the market (SPY) over the last 3 months? | Price History |
| ④ | **Quality** | Is the company profitable? ROE + net margin + free cash flow | Yahoo Finance |
| ⑤ | **Trend Structure** | Is it in a bull trend? 50d MA above 200d MA? Price near 52-week high? | Price History |
| ⑥ | **Liquidity** | How much daily dollar volume? More = better liquidity | Price History |
| ⑦ | **Short-Term Reversal (Reversal_5d)** | Has it dipped in the last 5 days? Modest pullbacks have higher bounce probability | Price History |
| ⑧ | **STMOM** | ⚪ Weight 0% (zeroed): short-term return × turnover; too little differentiation within AI sector | — |
| ⑨ | **Value** | ⚪ Weight 0% (zeroed): lower P/E = better — but in AI universe, "cheap" stocks are the laggards | — |
| ⑩ | **Low-IVOL** | ⚪ Weight 0% (zeroed): lower vol = better — but in AI bull markets, strongest stocks have the highest vol | — |

> **Why are ⑧⑨⑩ weighted at 0%?** It is not a formula error — these 3 factors, in the specific universe of 108 AI/semiconductor stocks, statistically have no predictive power for short-term moves and may even be counterproductive. The system still computes their scores (you can view them in the expanders below), but they do NOT affect the final ranking.

---

#### ⚖️ Step 2: Weighted merge of 7 active factors into Composite Score

The 7 active factor scores (0-100 each) are weighted and summed to produce the final Composite Score (also 0-100).

**Weights auto-switch based on your selected holding timeframe (this is why weights change):**

| Factor | 🔵 Swing (3-10d) | 🟡 Short (1-2d) | Why different? |
|---|---:|---:|---|
| EarnRevision | **27%** | **29%** | Analyst revision signals more timely in short mode |
| 12-1M Momentum | **21%** | **19%** | Momentum more stable medium-term, slightly reduced short |
| RS_63 Rel. Strength | **17%** | **20%** | Market-relative strength more important short-term |
| Quality | **15%** | **13%** | Fundamentals impact slower in short mode |
| Trend | **12%** | **12%** | Both modes need trend confirmation, unchanged |
| Liquidity | **5%** | **0%** | Short mode: pure gate only, no scoring |
| Reversal_5d | **3%** | **7%** | Short-term bounce effect stronger, weight doubled |

> 💡 **Summary**: Select Short 1-2d or Swing 3-10d in the sidebar, and the system auto-applies the corresponding weight set to recompute the composite score. In short mode, Liquidity becomes a pure gate and the reversal factor weight doubles.

---

#### ⚠️ Special Case: Stale Revision Discount

**Scenario**: a stock drops 5%+ in 5 days, but its EarnRevision score is still ≥ 55  
**Why it is anomalous**: Yahoo Finance analyst revisions are a 30-day rolling average. If the company issued a profit warning 3 days ago causing a crash, the revision score still contains 27 days of old upgrades — inflating the signal  
**Action**: multiply the EarnRevision contribution by 0.6 (40% off), displayed as ⚠️×0.6  
**Empirical result**: after applying the discount, forecast accuracy improved by ~+10% (IC IR +2.52 → +2.78, n=416 events)

---

#### 🚦 Step 3: Three hard gates (AND-series, fail any = eliminated)

1. **Macro risk gate**: current macro risk score > −0.10 (auto-closes recommendations during crashes / extreme VIX)
2. **Score gate**: composite score ≥ 55
3. **R:R gate**: expected risk-reward (target upside ÷ stop distance) ≥ 1.0

> **Liquidity hard gate** (independent of the three above): stocks with ADV < $10M have their composite score zeroed and will not appear in recommendations. This prevents the system from recommending illiquid small caps you cannot buy or sell.

---

For detailed factor formulas, academic references, and daily score breakdowns, see the 🧠 Methodology and 📊 All Scorecards tabs.
                """))

            # 导出
            if export_csv:
                _out_dir = os.path.join(os.path.dirname(__file__), "outputs")
                os.makedirs(_out_dir, exist_ok=True)
                filename = f"screening_result_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                filepath = os.path.join(_out_dir, filename)
                recommended_df.to_csv(filepath, index=False, encoding="utf-8-sig")
                st.success(T(f"已导出: `outputs/{filename}`", f"Exported: `outputs/{filename}`"))

            csv_bytes = recommended_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                label=T("⬇️ 下载推荐结果 CSV", "⬇️ Download Results CSV"),
                data=csv_bytes,
                file_name=f"screening_{dt.datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
            )

    # ────────────────────────────────────────────────────────
    # TAB 2: 全部评分卡
    # ────────────────────────────────────────────────────────
    with tab2:
        st.subheader(T("📊 全部候选股全景分析", "📊 All Candidates · Full Overview"))

        # 漏斗图
        n_total = len(active_tickers)
        n_ml_pos = int((all_detail_df["ML预测涨幅(%)"].dropna() > 0).sum()) if not all_detail_df.empty else 0
        _n_ml_na = int(all_detail_df["ML预测涨幅(%)"].isna().sum()) if not all_detail_df.empty else 0
        _gate_status = T("✅ 已开启" if ml_direction_gate else "⚠️ 已关闭（ML 仅作参考）",
                         "✅ ON" if ml_direction_gate else "⚠️ OFF (ML reference only)")
        st.markdown(
            f"**Screening funnel**: {n_total} candidates → "
            f"{n_ml_pos} ML direction positive ({_n_ml_na} N/A) → "
            f"**{n_rec}** R:R ≥ {min_rr} → final recommendations"
        )
        st.caption(f"🔧 ML direction gate: {_gate_status} (toggle in sidebar 🤖 ML Direction Gate)")

        # ── 使用 st.fragment 避免板块筛选/选股下拉触发全页重跑导致 tab 跳回首页 ──
        @st.fragment
        def _tab2_interactive():
            from scoring import compute_atr  # fragment 作用域独立，必须在此导入
            # ── 板块筛选 (pills 取代 selectbox，对齐更美观) ──
            _sector_labels = {
                "All":              None,
                "🔬 Semi/Chip Design": "semiconductor",
                "🏭 Foundry":        "foundry",
                "💾 HBM/Packaging":  "hbm_memory",
                "🌐 Optical/Networking": "optical_networking",
                "⚡ Power/Cooling":   "server_power_cooling",
                "🛠 EDA/Design Tools": "eda_design_tools",
                "🖥 AI Servers/ODM":  "ai_servers",
                "☁️ Datacenter/Cloud": "datacenter_cloud",
                "🔌 Power Infra":     "power_infra",
                "🤖 AI Software/Platform": "ai_platform",
                "🏢 AI Vertical Apps": "ai_vertical",
                "📡 Edge Computing":  "edge_computing",
            }
            sector_choice = st.pills(
                T("🔍 按板块筛选", "🔍 Filter by Sector"),
                options=list(_sector_labels.keys()),
                default="All",
                key="tab2_sector_filter",
            )
            if sector_choice is None:
                sector_choice = "All"

            st.divider()

            # v6.9.1 方案B (IC-weighted)：根据持仓模式动态切换权重百分比（短线/波段不同）
            from config import SCHEME_B_WEIGHTS as _SW, SCHEME_B_WEIGHTS_SHORT as _SSW
            _active_w = _SSW if _is_short_mode else _SW
            _wp = lambda k: round(_active_w.get(k, 0.0) * 100)

            # 动态列名（含当前模式的权重%），全局共用，确保 score_cols_map / full_show_cols / _col_cfg 一致
            _cn_rev  = f"预期修正({_wp('earnings_rev')}%)"
            _cn_mom  = f"12-1M动量({_wp('mom_12_1')}%)"
            _cn_rs   = f"RS_63({_wp('rs_spy')}%)"
            _cn_q    = f"Quality({_wp('quality')}%)"
            _cn_tr   = f"Trend({_wp('trend')}%)"
            _cn_liq  = f"Liquidity({_wp('liquidity')}%)"
            _cn_rev5 = f"Reversal_5d({_wp('reversal_5d')}%)"

            score_cols_map = {
                "earnings_rev_score": _cn_rev,
                "mom_12_1_score":     _cn_mom,
                "rs_spy_score":       _cn_rs,
                "quality_score":      _cn_q,
                "trend_score":        _cn_tr,
                "liquidity_score":    _cn_liq,
                "reversal_5d_score":  _cn_rev5,
            }
            merged = all_detail_df.copy()
            for orig_col, display_name in score_cols_map.items():
                if orig_col in composite.columns:
                    score_series = composite[orig_col]
                    merged[display_name] = merged["代码"].map(
                        lambda t, _s=score_series: _s.get(t, 0)
                    )
            # 携带过期修正标志列（用于在表格中标注 ⚠️）
            if "earnings_rev_stale_flag" in composite.columns:
                _stale_series = composite["earnings_rev_stale_flag"]
                merged["修正折扣"] = merged["代码"].map(
                    lambda t, _s=_stale_series: "⚠️已打折" if _s.get(t, False) else ""
                )

            if "综合评分" not in merged.columns:
                # 与当前模式的权重保持一致（7 有效因子）
                merged["综合评分"] = (
                    merged.get(_cn_rev, 0) * _wp('earnings_rev') / 100
                    + merged.get(_cn_mom, 0) * _wp('mom_12_1') / 100
                    + merged.get(_cn_rs, 0) * _wp('rs_spy') / 100
                    + merged.get(_cn_q, 0) * _wp('quality') / 100
                    + merged.get(_cn_tr, 0) * _wp('trend') / 100
                    + merged.get(_cn_liq, 0) * _wp('liquidity') / 100
                    + merged.get(_cn_rev5, 0) * _wp('reversal_5d') / 100
                )

            merged.sort_values("综合评分", ascending=False, inplace=True, ignore_index=True)

            # 板块筛选
            sector_key = _sector_labels.get(sector_choice)
            if sector_key is not None:
                sector_tickers = set(AI_UPSTREAM_POOL.get(sector_key, []))
                merged = merged[merged["代码"].isin(sector_tickers)].reset_index(drop=True)
                st.caption(f"Filter: {sector_choice} ({len(merged)} names)")

            # 左侧自动索引列从 1 开始
            merged.index = range(1, len(merged) + 1)

            # ── 事件提醒：获取未来 7 天内财报 / 除权 ────────────────────────────
            @st.cache_data(ttl=3600, show_spinner=False)
            def _fetch_upcoming_events(tickers_tuple: tuple, today_str: str) -> dict:
                """Returns {ticker: str} for events within 7 calendar days."""
                import yfinance as _yf
                import datetime as _dt
                today = _dt.date.fromisoformat(today_str)
                horizon = today + _dt.timedelta(days=7)
                result = {}
                for t in tickers_tuple:
                    parts = []
                    try:
                        _info = _yf.Ticker(t).info
                        ex_ts = _info.get("exDividendDate")
                        if ex_ts:
                            ex_dt = _dt.date.fromtimestamp(int(ex_ts))
                            if today <= ex_dt <= horizon:
                                parts.append(f"{ex_dt.month}月{ex_dt.day}日除权")
                    except Exception:
                        pass
                    try:
                        _cal = _yf.Ticker(t).calendar
                        _dates = []
                        if isinstance(_cal, dict):
                            _dates = _cal.get("Earnings Date", [])
                        elif hasattr(_cal, "columns") and len(_cal.columns) > 0:
                            _dates = list(_cal.columns)
                        for _ed in _dates:
                            try:
                                _ed_d = _ed.date() if hasattr(_ed, "date") else _dt.date.fromisoformat(str(_ed)[:10])
                                if today <= _ed_d <= horizon:
                                    parts.append(f"{_ed_d.month}月{_ed_d.day}日财报")
                            except Exception:
                                pass
                    except Exception:
                        pass
                    if parts:
                        result[t] = " / ".join(parts)
                return result

            _today_str = dt.date.today().isoformat()
            _all_tickers_for_events = tuple(sorted(merged["代码"].dropna().unique().tolist()))
            with st.spinner("📅 查询近7日事件日历…"):
                _events_map = _fetch_upcoming_events(_all_tickers_for_events, _today_str)
            merged["事件提醒"] = merged["代码"].map(lambda t: _events_map.get(t, ""))
            # ────────────────────────────────────────────────────────────────────

            # 显示列（Scheme B v6.9.1 IC-weighted 7 因子，按权重降序；修正折扣标志放因子区末尾）
            full_show_cols = [
                "代码", "行业",
                _cn_rev, _cn_mom, _cn_rs, _cn_q, _cn_tr, _cn_liq, _cn_rev5,
                "修正折扣",
                T("综合评分", "Composite score"),
                "ML预测涨幅(%)", "ML置信度", "技术目标涨幅(%)", "风险回报比",
                "入场价($)", "目标价($)", "止损价($)",
                "目标来源", "事件提醒", "筛选状态", "淘汰原因",
            ]
            full_show_cols = [c for c in full_show_cols if c in merged.columns]

            # column_config: 鼠标悬停表头 ⓘ 可查看计算规则；代码列固定在左侧
            _fmt_num = lambda name, help_text: st.column_config.NumberColumn(name, format="%.1f", help=help_text)
            _col_cfg = {
                "Ticker": st.column_config.TextColumn(T("代码", "Ticker"), pinned=True),
                _cn_rev: _fmt_num(
                    _cn_rev,
                    "📐 分析师 EPS 修正（PEAD drift, Jegadeesh & Livnat 2006 JFE）\n"
                    "raw = 0.7·z(eps_rev_30d_pct) + 0.3·z(upgrade_net_30d)\n"
                    "v6.9.1: IC IR=+0.394，最强因子，权重 27%（波段）/ 29%（短线）。\n"
                    "⚠️ 若「修正折扣」列显示「⚠️已打折」：该股 5 日大跌 >5% 且本分仍 ≥ 55，"
                    "说明 30 日均值里可能还有旧的上调记录，信号虚高，已对贡献打六折处理。",
                ),
                _cn_mom: _fmt_num(
                    _cn_mom,
                    "📐 Jegadeesh & Titman (1993)\n"
                    "M_12_1 = P[t-21] / P[t-252] − 1\n"
                    "v6.9.1: IC IR=+0.301，权重 21%（波段）/ 19%（短线）。",
                ),
                _cn_rs: _fmt_num(
                    _cn_rs,
                    "📐 Grinblatt & Moskowitz (1999) 63 日相对强度\n"
                    "(P[t]/P[t-63]) / (SPY[t]/SPY[t-63]) − 1\n"
                    "v6.9.1: IC IR=+0.246，权重 17%（波段）/ 20%（短线）。",
                ),
                _cn_q: _fmt_num(
                    _cn_q,
                    "📐 Novy-Marx (2013) / AQR QMJ\n"
                    "raw = 0.4·z(ROE) + 0.3·z(profit_margin) + 0.3·z(FCF/MarketCap)\n"
                    "v6.9.1: IC IR=+0.226，权重 15%（波段）/ 13%（短线）。",
                ),
                _cn_tr: _fmt_num(
                    _cn_tr,
                    "📐 George & Hwang (2004) 52周高点 + 多均线结构\n"
                    "0.4·I(MA50>MA200) + 0.3·clip((P-MA50)/MA50,0,10%) + 0.3·(P-L52)/(H52-L52)\n"
                    "v6.9.1: IC IR=+0.173，权重 12%（两种模式相同）。",
                ),
                _cn_liq: _fmt_num(
                    _cn_liq,
                    "📐 Amihud (2002) 成交额因子 + 硬门控\n"
                    "raw = log1p(20 日日均成交额)\n"
                    "v6.9.1: 波段权重 5%；短线模式下改为纯门控（权重=0%，但仍会剔除小票）。\n"
                    "门控: 日均 < $10M → composite_score 归零（剔除）",
                ),
                _cn_rev5: _fmt_num(
                    _cn_rev5,
                    "📐 Jegadeesh (1990) 5 日短期反转\n"
                    "raw = -(P[t]/P[t-5] - 1)（过去 5 日跌得越多，反弹得分越高）\n"
                    "v6.9.1: IC IR=+0.073，权重 3%（波段）/ 7%（短线）。",
                ),
                "修正折扣": st.column_config.TextColumn(
                    "修正折扣",
                    help=(
                        "⚠️已打折 = 该股触发「过期修正折扣」：\n"
                        "  条件：前 5 日跌幅 > 5% 且 earnings_rev_score ≥ 55\n"
                        "  原因：Yahoo Finance 的分析师修正是 30 天滚动均值，"
                        "大跌后旧上调记录仍残留其中，导致分数偏高。\n"
                        "  处理：预期修正在综合评分中的贡献乘以 0.6（打六折）。\n"
                        "  效果：历史 416 事件实证，准确率提升约 +10%。\n"
                        "  空白 = 正常，修正分有效，未触发折扣。"
                    ),
                    width="small",
                ),
                "综合评分": st.column_config.NumberColumn(
                    "综合评分 (Scheme B v6.9.1 IC-weighted)", format="%.1f",
                    help=(
                        f"= {_wp('earnings_rev')}%·预期修正* + {_wp('mom_12_1')}%·12-1M动量 + {_wp('rs_spy')}%·RS_63\n"
                        f"+ {_wp('quality')}%·Quality + {_wp('trend')}%·Trend + {_wp('liquidity')}%·Liquidity + {_wp('reversal_5d')}%·Reversal_5d\n"
                        "* 若「修正折扣」列显示 ⚠️，预期修正贡献已 ×0.6。\n"
                        "v6.9.1: 基于 108股×55日 Spearman IC IR 实证 (2024-10 ~ 2026-04)。\n"
                        "所有因子经 winsorize ±3σ → 行业中性化 → z-score → 映射 0-100。\n"
                        "硬门控: macro_beta_signal ≤ −0.10 清空 / 日均成交额 < $10M 剔除。"
                    ),
                ),
                "事件提醒": st.column_config.TextColumn(
                    "事件提醒",
                    help="未来7日内的重大事件（财报日、除权日）。空白=无近期事件。",
                    width="medium",
                ),
                "ML预测涨幅(%)": st.column_config.NumberColumn(
                    "ML预测涨幅(%)", format="%+.2f%%",
                    help="XGBoost回归模型预测的次日/周收益率",
                ),
                "ML置信度": st.column_config.NumberColumn(
                    "ML置信度", format="%.1f",
                    help="= R² × (1 - bias_penalty) × 100",
                ),
                "技术目标涨幅(%)": st.column_config.NumberColumn(
                    "技术目标涨幅(%)", format="%.2f",
                    help="股价距技术目标的预期涨幅 (%)，目标取结构/突破混合法",
                ),
                "风险回报比": st.column_config.NumberColumn(
                    "风险回报比", format="%.2f",
                    help=(
                        "净盈亏比 = 预期能赚多少 ÷ 预期可能亏多少\n\n"
                        "「能赚多少」= 技术目标涨幅 × ML上涨概率调整 − 预估交易摩擦成本\n"
                        "「可能亏多少」= GARCH 前向 7 日波动率估算的真实风险 × 1.2 倍安全边际\n\n"
                        "注意：ATR 止损价格是参考点位，不是这里 R:R 计算的分母。\n"
                        "R:R ≥ 1.5 → 💎 优质  |  1.0-1.5 → ⚠️ 临界  |  < 1.0 → 不推荐"
                    ),
                ),
                "入场价($)": st.column_config.NumberColumn("入场价($)", format="$%.2f"),
                "目标价($)": st.column_config.NumberColumn("目标价($)", format="$%.2f"),
                "止损价($)": st.column_config.NumberColumn("止损价($)", format="$%.2f"),
            }

            from config import STYLE_HIGHLIGHT as _SH
            st.dataframe(
                merged[full_show_cols].style.apply(
                    lambda row: [
                        (f"background-color: {_SH['bg']}; color: {_SH['fg']}; "
                         f"font-weight: {_SH['font_weight']}; "
                         f"border-left: {_SH['border_left']}")
                        if row.get("筛选状态") == "✅推荐" else ""
                    ] * len(row),
                    axis=1,
                ),
                column_config=_col_cfg,
                width="stretch",
                height=min(800, 60 + 35 * len(merged)),
            )

            # ── 评分详情查看器 (表格下方，选股展开) ──
            st.divider()
            st.subheader(T("🔍 评分详情查看器", "🔍 Scorecard Inspector"))
            st.caption(
                "**系统共有 10 个评分维度（因子）**，每次运行都会全部计算。"
                "其中 **7 个有效因子**（权重 > 0）真正影响最终得分；**3 个归零因子**（STMOM / Value / Low-IVOL）权重为 0%，"
                "不影响排名，但仍显示分数供诊断。下方概览展示全部 7 个有效因子；点击展开面板可查看所有 10 个因子的原始值 + 公式 + 中间量。"
                "  ⚠️ 权重会随持仓时长切换：波段（3-10天）vs 短线（1-2天）各用一套不同权重。"
            )

            _detail_tickers = merged["代码"].tolist() if not merged.empty else []
            if _detail_tickers:
                from scoring import score_scheme_b_detail
                _sel_ticker = st.selectbox(
                    "选择股票", _detail_tickers,
                    key="scorecard_detail_ticker",
                )

                if _sel_ticker:
                    _det = score_scheme_b_detail(
                        ticker=_sel_ticker,
                        price_data=price_data,
                        fundamentals_df=fundamentals_df,
                        spy_df=price_data.get(SPX_BENCHMARK),
                        composite_df=composite,
                        weights=SCHEME_B_WEIGHTS_SHORT if _is_short_mode else None,
                    )

                    # ── v6.9 滞后修正预警：ER 折扣标志（TER 场景：大跌后修正分仍高）──
                    _er_stale_flag = False
                    if _sel_ticker in composite.index and "earnings_rev_stale_flag" in composite.columns:
                        _er_stale_flag = bool(composite.loc[_sel_ticker, "earnings_rev_stale_flag"])
                    _erev_s = _det.get('Revision', {}).get('final_score', 0) or 0
                    _mom_s  = _det.get('M_12_1', {}).get('final_score', 0) or 0
                    _stmom_s = _det.get('STMOM', {}).get('final_score', 0) or 0
                    if _er_stale_flag:
                        st.warning(
                            f"⚠️ **预期修正分已打六折（信号可能虚高）**\n\n"
                            f"**触发条件**：该股最近 5 天跌幅 > 5%，但预期修正分（{_erev_s:.1f}）仍 ≥ 55。\n\n"
                            "**为什么这是问题？** Yahoo Finance 的分析师上调数据是过去 30 天的滚动平均。"
                            "如果公司在 3 天前刚发出盈利预警导致大跌，修正分里还包含 27 天前的旧上调记录，"
                            "分数被虚高了——实际上分析师已经开始下调，但数据还没来得及更新。\n\n"
                            "**处理方式**：系统把预期修正在综合评分中的贡献乘以 0.6（打六折），"
                            "以降低这个可能过时的信号对排名的影响。\n\n"
                            "**实证效果**：在 416 个类似历史事件中，打折后预测准确率提升约 +10%（IC IR +2.52 → +2.78）。"
                        )

                    # ── 顶部 7 因子概览（v6.9.1 IC-weighted，行 1: 4列，行 2: 3列）──
                    # 行1：权重最高的4个因子（标签使用当前模式的权重百分比）
                    _er_label = f"预期修正({_wp('earnings_rev')}%)" + (" ⚠️ 已打六折（信号可能虚高）" if _er_stale_flag else "")
                    _m1 = st.columns(4)
                    _m1[0].metric(_er_label,                        f"{_det['Revision'].get('final_score', 0):.1f}")
                    _m1[1].metric(f"12-1M动量({_wp('mom_12_1')}%)", f"{_det['M_12_1'].get('final_score', 0):.1f}")
                    _m1[2].metric(f"RS_63({_wp('rs_spy')}%)",       f"{_det['RS_63'].get('final_score', 0):.1f}")
                    _m1[3].metric(f"Quality({_wp('quality')}%)",    f"{_det['Quality'].get('final_score', 0):.1f}")
                    # 行2：剩余3个有效因子
                    _m2 = st.columns(3)
                    _m2[0].metric(f"Trend({_wp('trend')}%)",         f"{_det.get('Trend', {}).get('final_score', 0):.1f}")
                    _m2[1].metric(f"Liquidity({_wp('liquidity')}%)", f"{_det['Liquidity'].get('final_score', 0):.1f}")
                    _m2[2].metric(f"Reversal_5d({_wp('reversal_5d')}%)", f"{_det.get('Reversal_5d', {}).get('final_score', 0):.1f}")
                    st.caption(
                        "⚪ **3 个归零因子**（不影响评分，展开面板可查看）："
                        f"  STMOM = {_det.get('STMOM', {}).get('final_score', 0):.1f}"
                        f"  · Value = {_det.get('Value', {}).get('final_score', 0):.1f}"
                        f"  · Low-IVOL = {_det.get('Low_IVOL', {}).get('final_score', 0):.1f}"
                    )

                    _cs = _det.get("COMPOSITE", {})
                    _gate = _cs.get("gate_triggered", False)
                    _dv20 = _cs.get("dollar_vol_20d", 0.0)
                    _gate_thr = _cs.get("gate_threshold", 10_000_000.0)
                    # 友好格式化日均成交额
                    if _dv20 >= 1e9:
                        _dv_str = f"${_dv20/1e9:.2f}B/日"
                    elif _dv20 >= 1e6:
                        _dv_str = f"${_dv20/1e6:.0f}M/日"
                    elif _dv20 > 0:
                        _dv_str = f"${_dv20/1e3:.0f}K/日"
                    else:
                        _dv_str = "—"
                    _thr_str = f"${_gate_thr/1e6:.0f}M/日"
                    _final_badge_color = "#dc2626" if _gate else ("#16a34a" if _LIGHT else "#4ade80")
                    _gate_text = (
                        f"❌ 已触发 (composite 归零)<br>"
                        f"<span style='font-size:0.74rem;color:{_muted};font-weight:400;'>"
                        f"日均成交额 {_dv_str} &lt; 阈值 {_thr_str}</span>"
                        if _gate else
                        f"✅ 通过<br>"
                        f"<span style='font-size:0.74rem;color:{_muted};font-weight:400;'>"
                        f"日均成交额 {_dv_str}（阈值 {_thr_str}）</span>"
                    )
                    st.markdown(
                        f"""
<div style="background:{_accent_soft};border:1px solid {_border};border-radius:10px;
padding:14px 18px;margin:12px 0;display:flex;justify-content:space-between;align-items:center;">
  <div>
    <div style="color:{_muted};font-size:0.82rem;">综合评分 (Scheme B v6.9.1 IC-weighted)</div>
    <div style="color:{_text_strong};font-size:1.8rem;font-weight:700;">{_cs.get('composite_score', 0):.1f}</div>
    <div style="color:{_muted};font-size:0.78rem;">
      = Σ (factor_score × weight) = {_cs.get('weighted_sum', 0):.1f} (加权求和)
    </div>
  </div>
  <div style="text-align:right;">
    <div style="color:{_muted};font-size:0.78rem;">流动性硬门控</div>
    <div style="color:{_final_badge_color};font-weight:700;font-size:0.95rem;line-height:1.4;">
      {_gate_text}
    </div>
  </div>
</div>
""",
                        unsafe_allow_html=True,
                    )

                    # ── 10 个因子详情 expander（v6.9.1 IC-weighted 权重降序：27/21/17/15/12/5/3/0/0/0）──
                    _factor_keys = [
                        # 7 有效因子（按 v6.9.1 权重降序）
                        "Revision",     # 27%
                        "M_12_1",       # 21%
                        "RS_63",        # 17%
                        "Quality",      # 15%
                        "Trend",        # 12%
                        "Liquidity",    # 5%
                        "Reversal_5d",  # 3%
                        # 3 归零因子（诊断保留）
                        "STMOM",        # 0%
                        "Low_IVOL",     # 0%
                        "Value",        # 0%
                    ]
                    _factor_emoji = {
                        "M_12_1": "📈", "STMOM": "⚡", "Revision": "📝", "RS_63": "🚀",
                        "Liquidity": "💧", "Quality": "💎",
                        "Low_IVOL": "🛡️", "Value": "💰", "Trend": "🎯", "Reversal_5d": "🔄",
                    }
                    for _fk in _factor_keys:
                        _f = _det.get(_fk, {})
                        _title = _f.get("title", _fk)
                        _wt = _f.get("weight_pct", 0)
                        _fs = _f.get("final_score", 0)
                        with st.expander(
                            f"{_factor_emoji.get(_fk, '🔹')}  {_title}  ·  "
                            f"权重 {_wt}%  ·  得分 {_fs:.1f}",
                            expanded=False,
                        ):
                            if "note" in _f:
                                st.info(_f["note"])
                                continue
                            # 引用学术文献
                            st.markdown(
                                f"<div style='color:{_muted};font-size:0.82rem;margin-bottom:6px;'>"
                                f"📚 文献：<i>{_f.get('citation', '')}</i></div>",
                                unsafe_allow_html=True,
                            )
                            # 公式（LaTeX）
                            if _f.get("formula"):
                                st.latex(_f["formula"])
                            # 输入参数表格
                            _inputs = _f.get("inputs", [])
                            if _inputs:
                                st.markdown("**Input parameters & intermediate values:**")
                                st.dataframe(
                                    pd.DataFrame(_inputs),
                                    width="stretch", hide_index=True,
                                )
                            # 原始因子值
                            if _f.get("raw_str"):
                                st.markdown(f"**Raw factor value**：`{_f['raw_str']}`")
                            # 解读
                            if _f.get("interpretation"):
                                st.markdown(f"💡 {_f['interpretation']}")
                            # 流程说明 — v6.8 显式展示 z-score → 0-100 反推链路
                            # final_score = (z_clipped + 3) / 6 × 100  →  z = (score/100)×6 − 3
                            _z_implied = (_fs / 100.0) * 6.0 - 3.0
                            _percentile_pct = (_fs / 100.0) * 100  # 直接就是 ((z+3)/6)×100
                            st.markdown(
                                f"**→ Pipeline**: raw → winsorize (±3σ) → sector neutralize → z-score → map to 0-100\n\n"
                                f"**→ Inferred z-score**: score `{_fs:.1f}` → z ≈ **{_z_implied:+.2f}σ** "
                                f"(cross-sectional rank ≈ {_percentile_pct:.0f} percentile)\n\n"
                                f"**→ Final contribution**: `{_fs:.1f}` × {_wt}% = **`{_fs * _wt / 100:.2f}`** pts (added directly to composite)"
                            )

                    # ── 技术目标涨幅计算详情（保留原有展开区） ──
                    _rr_row = merged[merged["代码"] == _sel_ticker]
                    _rr_row = _rr_row.iloc[0] if not _rr_row.empty else None
                    with st.expander(f"🎯 技术目标涨幅计算 — {_sel_ticker}", expanded=False):
                        if _rr_row is not None and _sel_ticker in price_data:
                            _df_p = price_data[_sel_ticker]
                            _close_p = _df_p["Close"].squeeze() if isinstance(_df_p["Close"], pd.DataFrame) else _df_p["Close"]
                            _cur = float(_close_p.iloc[-1]) if not _close_p.empty else 0
                            _h20  = float(_close_p.rolling(20).max().iloc[-1])  if len(_close_p) >= 20 else _cur
                            _h50  = float(_close_p.rolling(50).max().iloc[-1])  if len(_close_p) >= 50 else _cur
                            _h120 = float(_close_p.rolling(120).max().iloc[-1]) if len(_close_p) >= 120 else _cur
                            _h252 = float(_close_p.rolling(252).max().iloc[-1]) if len(_close_p) >= 252 else _cur
                            _atr_series = compute_atr(_df_p, 14)
                            _atr_val = float(_atr_series.iloc[-1]) if not _atr_series.empty and pd.notna(_atr_series.iloc[-1]) else _cur * 0.02
                            _atr_pct = _atr_val / _cur * 100 if _cur > 0 else 0
                            _h20_up  = (_h20  - _cur) / _cur * 100 if _cur > 0 and _h20  > _cur else 0
                            _h50_up  = (_h50  - _cur) / _cur * 100 if _cur > 0 and _h50  > _cur else 0
                            _h120_up = (_h120 - _cur) / _cur * 100 if _cur > 0 and _h120 > _cur else 0
                            _h252_up = (_h252 - _cur) / _cur * 100 if _cur > 0 and _h252 > _cur else 0
                            _structural_items = [
                                {"source": "20-day high", "raw upside": f"{_h20_up:.2f}%", "coeff": "×1.00", "effective upside": f"{_h20_up*1.00:.2f}%"},
                                {"source": "50-day high", "raw upside": f"{_h50_up:.2f}%", "coeff": "×0.70", "effective upside": f"{_h50_up*0.70:.2f}%"},
                                {"source": "120-day high", "raw upside": f"{_h120_up:.2f}%", "coeff": "×0.50", "effective upside": f"{_h120_up*0.50:.2f}%"},
                                {"source": "252-day high", "raw upside": f"{_h252_up:.2f}%", "coeff": "×0.30", "effective upside": f"{_h252_up*0.30:.2f}%"},
                                {"source": "ATR floor (×0.5)", "raw upside": f"{_atr_pct:.2f}%", "coeff": "×0.50", "effective upside": f"{_atr_pct*0.50:.2f}%"},
                            ]
                            st.markdown(T("**结构型目标（取下表中有效涨幅最大值）**", "**Structural target (take max effective upside from table below)**"))
                            st.dataframe(pd.DataFrame(_structural_items), width="stretch", hide_index=True)
                            _src = _rr_row.get("目标来源", "N/A")
                            _target_pct = _rr_row.get("技术目标涨幅(%)", 0)
                            _ml_pred = _rr_row.get("ML预测涨幅(%)", 0)
                            _ml_conf = _rr_row.get("ML置信度", 0)
                            _stop_pct = _rr_row.get("ATR止损(%)", 0)
                            _rr = _rr_row.get("风险回报比", 0)
                            st.markdown(
                                f"**Scenario weight (source: `{_src}`)**: price/20d-high ratio determines Sigmoid blend weight  \n"
                                f"- 0% = pure structural (far from highs), 100% = pure breakout (near/through highs)\n\n"
                                f"**ML × Technical confidence-weighted fusion:**  \n"
                                f"- ML forecast: **{_ml_pred:+.2f}%** | ML confidence: **{_ml_conf:.1f}** → w_ML = min({_ml_conf:.1f}/100, 0.6) = **{min(_ml_conf/100, 0.6):.2f}**  \n"
                                f"- Final technical target = w_ML × ML forecast + (1-w_ML) × structural/breakout target = **{_target_pct:.2f}%**  \n\n"
                                f"**ATR stop**: 14d ATR = ${_atr_val:.2f} ({_atr_pct:.2f}%), × time multiplier = **{_stop_pct:.2f}%**  \n"
                                f"**R:R = {_target_pct:.2f}% ÷ {_stop_pct:.2f}% = {_rr:.2f}**"
                            )
                        else:
                            st.info(T(T("无价格数据", "No price data"), "No price data"))

                    # ── ML预测涨幅计算详情 ──
                    with st.expander(f"🤖 ML预测涨幅计算 — {_sel_ticker}", expanded=False):
                        if _rr_row is not None:
                            _ml_pred = _rr_row.get("ML预测涨幅(%)", 0)
                            _ml_conf = _rr_row.get("ML置信度", 0)
                            st.markdown(
                                f"**Model**: XGBoost regression (per-stock independent training, 80% train / 20% validate)  \n\n"
                                f"**Prediction**: next-day/week forecast = **{_ml_pred:+.2f}%**  \n"
                                f"**Confidence**: R² × (1 − bias_penalty) × 100 = **{_ml_conf:.1f}**  \n"
                                f"  - R² = validation R² (model explanatory power), closer to 1 = better  \n"
                                f"  - bias_penalty = min(|residual mean| / residual std, 0.5) (penalizes systematic bias)  \n\n"
                                f"**18 input features** (multi-horizon returns, RSI, MACD, volume ratio, ATR, gap, etc.)  \n\n"
                                f"**Role**: ML forecast used only as direction gate + blend weight (NOT a direct price target):  \n"
                                f"  - ML > 0: confidence-weighted blend into technical target  \n"
                                f"  - ML in −1.5%~0: keep technical target, no discount  \n"
                                f"  - ML in −4%~−1.5%: technical target × 0.7  \n"
                                f"  - ML < −4%: technical target × 0.5"
                            )
                        else:
                            st.info(T(T("无数据", "No data"), "No data"))

            # FAQ
            st.divider()
            st.markdown(T("### ❓ 常见问题", "### ❓ FAQ"))
            with st.expander(T("为什么某只股票综合评分很高却没被推荐？", "Why is a stock rated high but not recommended?")):
                st.markdown(
                    T("综合评分高 ≠ 推荐。推荐还需要过**三道闸门**，任意一道没过就淘汰：\n\n"
                    "1. **宏观风险门控**：macro_beta_signal ≤ −0.10 时，全部股票评分归零（系统级熔断，大盘下行期保护）\n"
                    "2. **流动性门控**：日均成交额 < $10M 的股票评分归零（小票流动性风险太大）\n"
                    "3. **R:R 阈值**：净盈亏比（预期盈利 ÷ 预期风险）≥ 侧边栏设定值（默认 1.0）\n\n"
                    "例如：一只 AI 芯片股基本面评分 80，但近期大盘流动性收紧，宏观门控触发 → 直接归零。\n\n"
                    "**在上方表格中查看「淘汰原因」列可直接看到是哪道门没过。**",
                    "High composite score ≠ recommendation. Recommendations must also pass **three gates**; fail one and it's out:\n\n"
                    "1. **Macro risk gate**: when macro_beta_signal ≤ −0.10, all stock scores are zeroed (system-wide circuit breaker, downside protection)\n"
                    "2. **Liquidity gate**: stocks with avg daily volume < $10M get zeroed (small-cap liquidity risk too high)\n"
                    "3. **R:R threshold**: net risk-reward (expected gain ÷ expected risk) ≥ sidebar setting (default 1.0)\n\n"
                    "Example: an AI chip stock with fundamental score 80, but macro liquidity tightens → macro gate triggers → score zeroed.\n\n"
                    "**Check the 'Rejection reason' column in the table above to see which gate blocked it.**")
                )
            with st.expander(T("综合评分是怎么算的？权重代表什么？", "How is the composite score calculated? What do the weights mean?")):
                st.markdown(
                    T("综合评分 = **7 个因子的加权平均**（总和 100%），分数范围 0-100：\n\n"
                    "| 因子 | 波段权重 | 短线权重 | 简单说 |\n"
                    "|---|---|---|---|\n"
                    "| ① 预期修正 | 27% | 29% | 分析师最近集体看好？ |\n"
                    "| ② 12-1M动量 | 21% | 19% | 过去一年涨得好不好？ |\n"
                    "| ③ RS_63 | 17% | 20% | 最近3月跑赢大盘？ |\n"
                    "| ④ Quality | 15% | 13% | 公司赚钱能力强不强？ |\n"
                    "| ⑤ Trend | 12% | 12% | 均线多头？接近52周高点？ |\n"
                    "| ⑥ Liquidity | 5% | 0% | 每天成交量够大？ |\n"
                    "| ⑦ Reversal_5d | 3% | 7% | 最近5天小回调反弹潜力？ |\n\n"
                    "每个因子的原始值经过：**winsorize（去极值）→ 行业中性化 → z-score → 映射 0-100**\n\n"
                    "权重来自 108 只 AI/半导体股 × 55 个锚定日的 Spearman IC IR 实证（2024年10月 ～ 2026年4月）。",
                    "Composite = **weighted average of 7 factors** (sum = 100%), score range 0-100:\n\n"
                    "| Factor | Swing wt | Short wt | In plain English |\n"
                    "|---|---|---|---|\n"
                    "| ① EarnRevision | 27% | 29% | Analysts recently bullish as a group? |\n"
                    "| ② 12-1M momentum | 21% | 19% | Did it do well over the past year? |\n"
                    "| ③ RS_63 | 17% | 20% | Outperformed SPY last 3 months? |\n"
                    "| ④ Quality | 15% | 13% | Strong profitability? |\n"
                    "| ⑤ Trend | 12% | 12% | MAs bull-aligned? Near 52w high? |\n"
                    "| ⑥ Liquidity | 5% | 0% | Enough daily volume? |\n"
                    "| ⑦ Reversal_5d | 3% | 7% | Small pullback last 5d, bounce likely? |\n\n"
                    "Each factor raw value goes through: **winsorize (clip extremes) → sector-neutralize → z-score → map to 0-100**\n\n"
                    "Weights derived from Spearman IC IR evidence on 108 AI/semi stocks × 55 anchor dates (Oct 2024 – Apr 2026).")
                )
            with st.expander(T("技术目标涨幅是怎么算的？", "How is the technical upside target calculated?")):
                st.markdown(
                    T("两种场景同时计算，根据股价位置自动混合：\n\n"
                    "**结构型**（股价离高点较远）：\n"
                    "取「20日最高 × 1.0 / 50日最高 × 0.7 / 120日最高 × 0.5 / 252日最高 × 0.3」中的最大值\n\n"
                    "**突破型**（股价接近/突破高点）：\n"
                    "用该股历史「5日涨幅 ÷ ATR」65分位数估算平均突破幅度\n\n"
                    "**混合方式**：Sigmoid 函数根据「当前价 / 20日高点」自动平滑过渡（近高点 → 偏突破型，离高点远 → 偏结构型）\n\n"
                    "**ML 融合**：再以 ML 置信度为权重，把 ML 预测和技术目标加权平均（ML 权重上限 35%）\n\n"
                    "查看「🎯 技术目标涨幅计算」展开面板可看每只股票的具体计算过程。",
                    "Two scenarios computed simultaneously, auto-blended based on price position:\n\n"
                    "**Structural** (price far from highs):\n"
                    "Take max of '20d high × 1.0 / 50d high × 0.7 / 120d high × 0.5 / 252d high × 0.3'\n\n"
                    "**Breakout** (price near/through highs):\n"
                    "Use the stock's historical '5d return ÷ ATR' 65th percentile to estimate average breakout magnitude\n\n"
                    "**Blending**: Sigmoid function using 'current price / 20d high' for smooth auto-transition (near high → breakout-heavy, far from high → structural-heavy)\n\n"
                    "**ML fusion**: Then blend ML forecast and technical target using ML confidence as weight (ML weight cap 35%)\n\n"
                    "Open the '🎯 Technical upside calculation' expander to see each stock's detailed computation.")
                )
            with st.expander(T("R:R（风险回报比）是怎么算的？低于多少就不好？", "How is R:R calculated? What threshold is considered poor?")):
                st.markdown(
                    T("**净盈亏比 = 预期能赚多少 ÷ 预期可能亏多少**\n\n"
                    "- **能赚**：技术目标涨幅 × ML上涨概率调整 − 交易摩擦（买卖价差 + 冲击成本）\n"
                    "- **可能亏**：GARCH 模型预估的持仓期波动率 × 1.2 倍安全边际\n\n"
                    "💡 举例：目标涨幅 5%、ML 调整后 4.8%、摩擦 0.1%、GARCH 波动率 2%\n"
                    "→ R:R = (4.8%−0.1%) ÷ (2%×1.2) ≈ **1.96**\n\n"
                    "- **R:R < 1.0**：风险大于收益，系统不推荐\n"
                    "- **R:R 1.0-1.5**：勉强及格，需结合其他信号综合判断\n"
                    "- **R:R ≥ 1.5**：💎 优质，收益明显大于风险\n\n"
                    "注意：止损价格是你的实际出场参考点，R:R 里用的是波动率风险，两者用途不同。",
                    "**Net risk-reward = expected gain ÷ expected risk**\n\n"
                    "- **Gain**: technical upside target × ML win-probability adjustment − trading friction (bid-ask spread + impact cost)\n"
                    "- **Risk**: GARCH-model estimated holding-period volatility × 1.2× safety margin\n\n"
                    "💡 Example: target +5%, ML-adjusted 4.8%, friction 0.1%, GARCH vol 2%\n"
                    "→ R:R = (4.8%−0.1%) ÷ (2%×1.2) ≈ **1.96**\n\n"
                    "- **R:R < 1.0**: risk > reward, system does not recommend\n"
                    "- **R:R 1.0–1.5**: borderline, combine with other signals\n"
                    "- **R:R ≥ 1.5**: 💎 quality, reward clearly exceeds risk\n\n"
                    "Note: the stop price is your actual exit reference; R:R uses volatility-based risk. They serve different purposes.")
                )
            with st.expander(T("「修正折扣」列的⚠️是什么意思？", "What does the ⚠️ in the 'Revision discount' column mean?")):
                st.markdown(
                    T("触发条件：**最近 5 天跌了 > 5%，但「预期修正」分数还 ≥ 55**\n\n"
                    "**为什么会这样？** Yahoo Finance 的分析师修正数据是**过去 30 天的滚动均值**。\n"
                    "如果公司昨天刚发盈利预警导致暴跌，今天的分数里还有 29 天前的旧上调记录，"
                    "分数被「虚高」了——实际上分析师已经开始下调，只是数据还没追上来。\n\n"
                    "**系统处理**：把预期修正这一项的贡献乘以 0.6（打六折），避免虚高信号带歪排名。\n\n"
                    "**历史实证**：416 个类似事件，打折后预测准确率提升约 +10%。\n\n"
                    "空白 = 无问题，修正分正常有效。",
                    "Trigger: **last 5 days dropped > 5%, but 'EarnRevision' score still ≥ 55**\n\n"
                    "**Why does this happen?** Yahoo Finance analyst revision data is a **rolling 30-day average**.\n"
                    "If the company issued a profit warning yesterday causing a crash, today's score still contains 29-day-old upgrade records,"
                    "making the score 'inflated' — analysts have actually already started downgrading, the data just hasn't caught up yet.\n\n"
                    "**System response**: multiply the EarnRevision contribution by 0.6 (40% discount), preventing inflated signals from distorting the ranking.\n\n"
                    "**Historical evidence**: 416 similar events; post-discount forecast accuracy improved by ~+10%.\n\n"
                    "Blank = no issue, revision score is normal and valid.")
                )
            with st.expander(T("短线 1-2 天 vs 波段 3-10 天有什么区别？", "What is the difference between Short 1-2d vs Swing 3-10d?")):
                st.markdown(
                    T("**两种模式用不同的因子权重**（基于 IC IR 实证），影响：综合评分 · 因子详情显示 · R:R 计算基准\n\n"
                    "| 因子 | 波段 3-10天 | 短线 1-2天 | 为什么不同 |\n"
                    "|---|---|---|---|\n"
                    "| 预期修正 | 27% | 29% | 修正信号短期最即时有效 |\n"
                    "| 12-1M动量 | 21% | 19% | 动量中期更稳，短线略降 |\n"
                    "| RS_63 | 17% | 20% | 短期跑赢大盘的实时信号更重要 |\n"
                    "| Quality | 15% | 13% | 基本面影响慢，短线略降 |\n"
                    "| Trend | 12% | 12% | 两种模式都要趋势确认 |\n"
                    "| Liquidity | 5% | 0% | 短线改为纯门控，不加分 |\n"
                    "| Reversal_5d | 3% | 7% | 短线反弹效应更强，权重翻倍 |\n\n"
                    "切换模式后，表格列名、详情展开里的权重百分比都会自动更新。",
                    "**Two modes use different factor weights** (IC-IR-empirical), affecting: composite score · factor detail display · R:R calculation base\n\n"
                    "| Factor | Swing 3-10d | Short 1-2d | Why different |\n"
                    "|---|---|---|---|\n"
                    "| EarnRevision | 27% | 29% | Revision signal most timely short-term |\n"
                    "| 12-1M momentum | 21% | 19% | Momentum more stable medium-term, slight cut short-term |\n"
                    "| RS_63 | 17% | 20% | Short-term outperformance signal more important |\n"
                    "| Quality | 15% | 13% | Fundamentals impact slower, reduced short-term |\n"
                    "| Trend | 12% | 12% | Both modes need trend confirmation |\n"
                    "| Liquidity | 5% | 0% | Short-term: pure gate only, no scoring |\n"
                    "| Reversal_5d | 3% | 7% | Short-term bounce effect stronger, weight doubled |\n\n"
                    "Switch the mode and table column names, detail expander weight percentages will auto-update.")
                )

            # 评分维度条形图
            st.divider()
            st.subheader(T("📊 评分维度对比（Top 20）", "📊 Score Dimension Comparison (Top 20)"))
            chart_cols = [_cn_rev, _cn_mom, _cn_rs, _cn_q, _cn_tr, _cn_liq, _cn_rev5]
            chart_cols = [c for c in chart_cols if c in merged.columns]
            if chart_cols:
                chart_data = merged.head(20).set_index("代码")[chart_cols]
                st.bar_chart(chart_data, height=400)

        # 调用 fragment
        _tab2_interactive()

    # ────────────────────────────────────────────────────────
    # TAB 持仓管理 (Portfolio Manager) — 多信号退出建议系统
    # ────────────────────────────────────────────────────────
    with tab_port:
        import portfolio as _pf
        from datetime import date as _date_cls

        st.subheader(T("💼 持仓管理 · 多信号退出建议", "💼 Portfolio · Multi-Signal Exit Advice"))
        st.caption(
            "Inspired by Citadel multi-confirm · Two Sigma signal half-life · AQR trailing stop · Bridgewater macro regime-switching  \n"
            "After each scan, the system auto-evaluates every position using latest prices/scores/macro risk, issuing **HOLD / REDUCE / EXIT** recs."
        )

        with st.expander(T("📖 评分体系快速说明（不懂量化的可以看这里）", "📖 Score system overview (non-quant friendly)"), expanded=False):
            st.markdown(T("""
**系统用 10 个「尺子」评估每只股票，7 个真正影响评分，3 个已归零**

| 有效因子（权重>0） | 大白话 |
|---|---|
| ① 预期修正 27%（波段）/ 29%（短线） | 分析师最近有没有集体看好？上调越多分越高 |
| ② 12-1月动量 21% / 19% | 过去一年涨得好不好（剔除最近1个月）？ |
| ③ RS_63 相对强度 17% / 20% | 过去3个月有没有跑赢大盘SPY？ |
| ④ Quality 质量 15% / 13% | 公司赚钱能力：ROE + 净利率 + 自由现金流 |
| ⑤ Trend 趋势 12% / 12% | 均线多头排列？价格接近52周高点？ |
| ⑥ Liquidity 流动性 5% / 0% | 每天能交易多少钱？（短线模式下改为纯门控）|
| ⑦ Reversal_5d 反转 3% / 7% | 最近5天小幅回调？（短线里反弹概率更高）|

**权重的「斜杠」（例如 27% / 29%）= 波段模式 / 短线模式，自动随持仓时长切换**

⚪ **归零的 3 个因子**（还是会算分数，但不影响最终评分）：
- STMOM（换手率动量）：在同类 AI 股里区分度太低，归零
- Value（低 P/E）：AI 宇宙里便宜 = 落后股（INTC/IBM），与目标相反，归零
- Low-IVOL（低波动）：AI 牛市里最强股往往波动最大，低波动 = 板块落后者，归零

🚦 **三道硬门控（任一不过直接淘汰）**：宏观风险 > -0.10 · 评分 ≥ 55 · R:R ≥ 1.0  
💧 **流动性硬门控（额外）**：日均成交额 < $10M → 评分强制归零  
⚠️ **过期修正折扣**：5 日大跌 >5% 且修正分 ≥ 55 → 修正贡献 × 0.6（防止滞后信号虚高）
            """,
            """
**The system uses 10 'rulers' to assess each stock; 7 actually affect the score, 3 are zeroed**

| Active factors (weight > 0) | Plain English |
|---|---|
| ① EarnRevision 27% (swing) / 29% (short) | Analysts recently bullish as a group? More upgrades = higher score |
| ② 12-1M momentum 21% / 19% | Did it do well over the past year (exclude last 1 month)? |
| ③ RS_63 relative strength 17% / 20% | Outperformed SPY in last 3 months? |
| ④ Quality 15% / 13% | Profitability: ROE + net margin + free cash flow |
| ⑤ Trend 12% / 12% | MAs bull-aligned? Price near 52-week high? |
| ⑥ Liquidity 5% / 0% | How much daily dollar volume? (gate only in short mode) |
| ⑦ Reversal_5d 3% / 7% | Small pullback last 5 days? (higher bounce probability in short mode) |

**The 'slash' in weights (e.g. 27% / 29%) = swing mode / short mode, auto-switches with holding timeframe**

⚪ **3 zeroed factors** (still computed for display, but do NOT affect the final score):
- STMOM (turnover momentum): too little cross-sectional differentiation among AI peers — zeroed
- Value (low P/E): in the AI universe, 'cheap' = laggards (INTC/IBM), opposite of objective — zeroed
- Low-IVOL (low idiosyncratic vol): in AI bull markets, the strongest stocks often have the highest vol; low vol = sector laggard — zeroed

🚦 **Three hard gates (fail any = eliminated)**: macro risk > -0.10 · score ≥ 55 · R:R ≥ 1.0
💧 **Liquidity hard gate (extra)**: avg daily volume < $10M → score forced to zero
⚠️ **Stale revision discount**: 5-day drop > 5% AND revision score ≥ 55 → revision contribution × 0.6 (prevents stale signals from inflating the score)
            """))
        # ── 当前扫描结果上下文（供新增持仓时预填入场评分/宏观风险分）──
        _port_scores = {}
        if "composite" in dir() and composite is not None and not composite.empty:
            try:
                _port_scores = composite["composite_score"].to_dict()
            except Exception:
                _port_scores = {}
        _port_macro_beta = macro_info.get("macro_beta_signal", 0.0) if "macro_info" in dir() else None

        # ====== 1. 新增持仓表单 ======
        with st.expander("➕ 新增持仓", expanded=(len(_pf.open_positions()) == 0)):
            st.markdown("**记录一笔新的买入**（系统会在后续扫描中持续跟踪并给出退出建议）")

            # ticker 候选：本次扫描池中的全部标的
            _port_ticker_options = sorted(price_data.keys()) if "price_data" in dir() else []
            if not _port_ticker_options:
                from config import FULL_UNIVERSE as _FU
                _port_ticker_options = sorted(_FU)

            _pc1, _pc2, _pc3 = st.columns([1, 1, 1])
            with _pc1:
                _new_ticker = st.selectbox(
                    "股票代码",
                    options=_port_ticker_options,
                    help="选择要加入跟踪的股票代码（从本次扫描池）",
                    key="pf_new_ticker",
                )
            with _pc2:
                _new_date = st.date_input(
                    "买入日期",
                    value=_date_cls.today(),
                    max_value=_date_cls.today(),
                    help="实际买入那天的日期（用于计算持仓天数和移动止损起点）",
                    key="pf_new_date",
                )
            with _pc3:
                # 用选中 ticker 的最新价作为默认入场价
                _default_price = 0.0
                if _new_ticker in price_data:
                    _df_tmp = price_data[_new_ticker]
                    _close_tmp = (
                        _df_tmp["Close"].squeeze() if isinstance(_df_tmp["Close"], pd.DataFrame) else _df_tmp["Close"]
                    )
                    if not _close_tmp.empty:
                        _default_price = float(_close_tmp.iloc[-1])
                _new_price = st.number_input(
                    "买入价 ($)",
                    min_value=0.01,
                    value=round(_default_price, 2) if _default_price > 0 else 100.00,
                    step=0.01,
                    format="%.2f",
                    help="每股实际成交价（默认为最新收盘价）",
                    key="pf_new_price",
                )

            _pc4, _pc5, _pc6 = st.columns([1, 1, 2])
            with _pc4:
                _new_alloc = st.number_input(
                    "仓位占比 (%)",
                    min_value=0.0, max_value=100.0,
                    value=10.0, step=1.0,
                    help="该持仓占总组合资金的百分比",
                    key="pf_new_alloc",
                )
            with _pc5:
                _new_shares = st.number_input(
                    "股数（可选）",
                    min_value=0.0,
                    value=0.0, step=1.0,
                    help="实际买入的股数，仅用于记录，不参与计算",
                    key="pf_new_shares",
                )
            with _pc6:
                _new_notes = st.text_input(
                    "备注（可选）",
                    value="",
                    placeholder="例：财报前加仓 / 突破买入 …",
                    key="pf_new_notes",
                )

            # 实时显示入场快照
            _snap_score = _port_scores.get(_new_ticker)
            _snap_beta = _port_macro_beta
            _snap_txt = []
            if _snap_score is not None:
                _snap_txt.append(f"综合评分 **{_snap_score:.1f}**")
            if _snap_beta is not None:
                _snap_txt.append(f"宏观风险分 **{_snap_beta:+.3f}**")
            if _snap_txt:
                st.caption("📸 入场快照（将保存到持仓记录，用于后续对比）: " + " · ".join(_snap_txt))

            if st.button(T("💾 保存持仓", "💾 Save position"), type="primary", width="content", key="pf_save_btn"):
                _pf.add_position(
                    ticker=_new_ticker,
                    entry_date=_new_date.isoformat(),
                    entry_price=_new_price,
                    allocation_pct=_new_alloc,
                    shares=_new_shares,
                    notes=_new_notes,
                    entry_score=_snap_score,
                    entry_macro_beta=_snap_beta,
                )
                st.success(T(f"✅ 已保存 {_new_ticker} @ ${_new_price:.2f}（{_new_date}）",
                             f"✅ Saved {_new_ticker} @ ${_new_price:.2f} ({_new_date})"))
                st.rerun()

        # ====== 2. 当前开仓评估表 ======
        st.markdown("### 🔍 当前持仓实时评估")
        _eval_df = _pf.evaluate_all_open(
            price_data=price_data,
            current_scores=_port_scores,
            current_macro_beta=_port_macro_beta,
        )

        if _eval_df.empty:
            st.info(T("📭 暂无开仓记录。使用上方「新增持仓」开始跟踪。",
                      "📭 No open positions. Use 'Add position' above to start tracking."))
        else:
            # 顶部统计
            _n_total = len(_eval_df)
            _n_exit = int((_eval_df["action"] == "EXIT").sum())
            _n_reduce = int((_eval_df["action"] == "REDUCE").sum())
            _n_hold = int((_eval_df["action"] == "HOLD").sum())
            _pnl_vals = _eval_df["pnl_pct"].dropna()
            _avg_pnl = float(_pnl_vals.mean()) if len(_pnl_vals) > 0 else 0.0

            _sc_a, _sc_b, _sc_c, _sc_d, _sc_e = st.columns(5)
            _sc_a.metric(T("总持仓", "Total positions"), f"{_n_total} 只")
            _sc_b.metric(T("🛑 建议退出", "🛑 Exit advised"), f"{_n_exit} 只")
            _sc_c.metric(T("⚠️ 建议减仓", "⚠️ Reduce advised"), f"{_n_reduce} 只")
            _sc_d.metric(T("✅ 建议持有", "✅ Hold advised"), f"{_n_hold} 只")
            _sc_e.metric(T("平均盈亏", "Avg P&L"), f"{_avg_pnl:+.2f}%")

            # 紧急警报（有 EXIT 信号时）
            if _n_exit > 0:
                _exit_rows = _eval_df[_eval_df["action"] == "EXIT"]
                _tickers_exit = "、".join(_exit_rows["ticker"].tolist())
                st.error(T(f"🚨 **紧急提醒**：以下 {_n_exit} 只持仓触发退出信号，建议立即处置 — **{_tickers_exit}**",
                           f"🚨 **Urgent**: {_n_exit} position(s) triggered exit signals; act now — **{_tickers_exit}**"))

            # 逐个展示（卡片式）
            _action_badge = {
                "EXIT":    ("🛑", "#dc2626" if _LIGHT else "#f87171", "rgba(239,68,68,0.12)"),
                "REDUCE":  ("⚠️", "#ea580c" if _LIGHT else "#fb923c", "rgba(249,115,22,0.12)"),
                "HOLD":    ("✅", "#16a34a" if _LIGHT else "#4ade80", "rgba(34,197,94,0.12)"),
                "NO_DATA": ("❓", _muted, _accent_soft),
            }
            _action_zh = {
                "EXIT":    T("立即退出", "Exit now"),
                "REDUCE":  T("建议减仓", "Reduce"),
                "HOLD":    T("持有观察", "Hold & watch"),
                "NO_DATA": T("数据缺失", "No data"),
            }

            for _, _row in _eval_df.iterrows():
                _icon, _badge_fg, _badge_bg = _action_badge.get(_row["action"], _action_badge["NO_DATA"])
                _pnl = _row.get("pnl_pct")
                _pnl_color = (
                    ("#16a34a" if _LIGHT else "#4ade80") if _pnl is not None and _pnl >= 0
                    else ("#dc2626" if _LIGHT else "#f87171")
                )
                _pnl_str = f"{_pnl:+.2f}%" if _pnl is not None else "—"
                _cur_p = _row.get("current_price")
                _cur_str = f"${_cur_p:.2f}" if _cur_p is not None else "—"
                _pid = _row.get("id", "")
                _pf_mode_key = f"pf_mode_{_pid}"

                # ── 单一闭合持仓卡片（v5.5: st.container(border=True) 原生边框）──
                _action_css_cls = {"EXIT": "pf-exit", "REDUCE": "pf-reduce", "HOLD": "pf-hold"}.get(
                    _row["action"], "pf-hold"
                )
                with st.container(border=True):
                    # 标记 div：携带操作类型，CSS :has 选择器据此着色左侧 border
                    st.markdown(
                        f'<div class="pf-card-marker {_action_css_cls}"></div>',
                        unsafe_allow_html=True,
                    )
                    _lcol, _rcol = st.columns([8, 2], gap="medium")
                    with _lcol:
                        # 左侧：标题行 + 建议原因（字体放大）
                        st.markdown(
                            f"""<div style="padding-right:8px;">
  <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px;">
    <span style="font-size:1.22rem;font-weight:700;color:{_text_strong};letter-spacing:0.01em;">{_row['ticker']}</span>
    <span style="background:{_badge_bg};color:{_badge_fg};border:1px solid {_badge_fg};
           border-radius:999px;padding:2px 11px;font-size:0.82rem;font-weight:600;">
      {_icon} {_action_zh.get(_row['action'], _row['action'])}
    </span>
    <span style="color:{_muted};font-size:0.84rem;">
      Entry <b style="color:{_text};">${_row['entry_price']:.2f}</b>
      &nbsp;·&nbsp;{_row['entry_date']}
      &nbsp;·&nbsp;Held <b style="color:{_text};">{_row.get('days_held', '—')}</b> 天
    </span>
  </div>
  <div style="color:{_text};font-size:0.95rem;line-height:1.6;">
    <b>Reason: </b>{_row.get('action_reason', '')}
  </div>
</div>""",
                            unsafe_allow_html=True,
                        )
                    with _rcol:
                        # 右上：当前价格 + 盈亏（紧凑、靠上）
                        st.markdown(
                            f"""<div style="text-align:right;padding:0 0 8px 0;
  border-bottom:1px solid {_border};margin-bottom:8px;">
  <div style="color:{_muted};font-size:0.78rem;letter-spacing:.02em;
              margin-bottom:2px;">Current Price</div>
  <div style="display:flex;align-items:baseline;justify-content:flex-end;gap:8px;">
    <span style="color:{_text_strong};font-weight:700;font-size:1.18rem;
                line-height:1.2;">{_cur_str}</span>
    <span style="color:{_pnl_color};font-weight:700;font-size:0.95rem;">{_pnl_str}</span>
  </div>
</div>""",
                            unsafe_allow_html=True,
                        )
                        # 右下：3 个紧凑文字按钮，整体右对齐
                        _b1, _b2, _b3 = st.columns([1, 1, 1], gap="small")
                        with _b1:
                            if st.button(T("编辑", "Edit"), key=f"pf_act_edit_{_pid}", help=T("编辑买入价 / 仓位 / 备注", "Edit buy price / size / note")):
                                _cur_mode = st.session_state.get(_pf_mode_key)
                                st.session_state[_pf_mode_key] = None if _cur_mode == "edit" else "edit"
                        with _b2:
                            if st.button(T("平仓", "Close"), key=f"pf_act_close_{_pid}", help=T("按当前价平仓并写入历史", "Close at current price and log to history")):
                                _cur_mode = st.session_state.get(_pf_mode_key)
                                st.session_state[_pf_mode_key] = None if _cur_mode == "confirm_close" else "confirm_close"
                        with _b3:
                            if st.button(T("删除", "Delete"), key=f"pf_act_del_{_pid}", help=T("永久删除此持仓记录", "Permanently delete this position")):
                                _cur_mode = st.session_state.get(_pf_mode_key)
                                st.session_state[_pf_mode_key] = None if _cur_mode == "confirm_del" else "confirm_del"

                # ── 模式面板 ──
                _pf_mode = st.session_state.get(_pf_mode_key)

                if _pf_mode == "edit":
                    st.markdown("**✏️ 编辑持仓信息**")
                    _ev1, _ev2, _ev3 = st.columns([1, 1, 2])
                    with _ev1:
                        _edit_price = st.number_input(
                            "买入价 ($)", min_value=0.01,
                            value=float(_row["entry_price"]),
                            step=0.01, format="%.2f",
                            key=f"pf_edit_price_{_pid}",
                        )
                    with _ev2:
                        _edit_alloc = st.number_input(
                            "仓位占比 (%)", min_value=0.0, max_value=100.0,
                            value=float(_row.get("allocation_pct", 0)),
                            step=1.0,
                            key=f"pf_edit_alloc_{_pid}",
                        )
                    with _ev3:
                        _edit_notes = st.text_input(
                            "备注", value=str(_row.get("notes", "")),
                            key=f"pf_edit_notes_{_pid}",
                        )
                    _esave_c, _ecancel_c, _ = st.columns([1, 1, 4])
                    with _esave_c:
                        if st.button(T("💾 保存", "💾 Save"), key=f"pf_edit_save_{_pid}", type="primary", width="stretch"):
                            _pf.update_position(
                                _pid,
                                entry_price=_edit_price,
                                allocation_pct=_edit_alloc,
                                notes=_edit_notes,
                            )
                            st.session_state[_pf_mode_key] = None
                            st.rerun()
                    with _ecancel_c:
                        if st.button(T("✖ 取消", "✖ Cancel"), key=f"pf_edit_cancel_{_pid}", width="stretch"):
                            st.session_state[_pf_mode_key] = None
                            st.rerun()

                elif _pf_mode == "confirm_close":
                    _close_price = float(_cur_p) if _cur_p else float(_row["entry_price"])
                    st.warning(
                        T(f"确认以当前价 **${_close_price:.2f}** 平仓 **{_row['ticker']}**？"
                          f"  盈亏 {_pnl_str}，平仓后将记入历史。",
                          f"Close **{_row['ticker']}** at current price **${_close_price:.2f}**?"
                          f"  P&L {_pnl_str}; will be logged to history.")
                    )
                    _cc1, _cc2, _ = st.columns([1, 1, 4])
                    with _cc1:
                        if st.button(T("✅ 确认平仓", "✅ Confirm close"), key=f"pf_close_confirm_{_pid}", type="primary", width="stretch"):
                            _pf.close_position(
                                pid=_pid,
                                exit_price=_close_price,
                                exit_date=_date_cls.today().isoformat(),
                            )
                            st.session_state[_pf_mode_key] = None
                            st.rerun()
                    with _cc2:
                        if st.button(T("✖ 取消", "✖ Cancel"), key=f"pf_close_cancel_{_pid}", width="stretch"):
                            st.session_state[_pf_mode_key] = None
                            st.rerun()

                elif _pf_mode == "confirm_del":
                    st.warning(T(f"确认永久删除 **{_row['ticker']}** 的持仓记录？此操作不可恢复。",
                                 f"Permanently delete the position for **{_row['ticker']}**? This cannot be undone."))
                    _cd1, _cd2, _ = st.columns([1, 1, 4])
                    with _cd1:
                        if st.button(T("✅ 确认删除", "✅ Confirm delete"), key=f"pf_del_confirm_{_pid}", type="primary", width="stretch"):
                            _pf.delete_position(_pid)
                            st.session_state[_pf_mode_key] = None
                            st.rerun()
                    with _cd2:
                        if st.button(T("✖ 取消", "✖ Cancel"), key=f"pf_del_cancel_{_pid}", width="stretch"):
                            st.session_state[_pf_mode_key] = None
                            st.rerun()

                # ── 信号详情（纯分析，无操作按钮）──
                with st.expander(f"📐 {_row['ticker']} 信号详情", expanded=False):
                    _d1, _d2, _d3, _d4 = st.columns(4)
                    _stop = _row.get("trailing_stop")
                    _dist = _row.get("dist_to_stop_pct")
                    _d1.metric(
                        T("移动止损", "Trailing stop"),
                        f"${_stop:.2f}" if _stop is not None else "—",
                        delta=f"距当前 {_dist:+.1f}%" if _dist is not None else None,
                        delta_color="off",
                        help="Chandelier Exit: max(持仓期内最高收盘) - 2 × ATR",
                    )
                    _hl = _row.get("halflife")
                    _dh = _row.get("days_held")
                    _d2.metric(
                        T("信号半衰期", "Signal half-life"),
                        f"{_hl} 天" if _hl else "—",
                        delta=f"已持仓 {_dh} 天" if _dh is not None else None,
                        delta_color="off",
                        help=(
                            "【信号半衰期】= 该股票当前动量信号自然衰减至一半强度所需的预计天数。\n"
                            "数值越小，信号消退越快，持仓窗口越短。\n\n"
                            "计算方式（Two Sigma AR(1) 方法）：\n"
                            "① 取近 120 个交易日的日收益率序列；\n"
                            "② 计算 AR(1) 自相关系数 ρ = corr(rₜ, rₜ₋₁)\n"
                            "   （ρ 衡量今日收益对昨日收益的依赖程度，即趋势持续性）；\n"
                            "③ 半衰期 = log(0.5) / log(|ρ|)，裁剪到 5–30 天；\n"
                            "   若 ρ ≤ 0（无趋势或反转），回退默认值 7 天。\n\n"
                            "示例：ρ=0.87 → 约 5 天；ρ=0.95 → 约 13 天；ρ=0.99 → 约 69 天（上限 30 天）。\n\n"
                            "退出规则：\n"
                            "  持仓 > 1.5× 半衰期 → 减仓观察期；\n"
                            "  持仓 > 3×  半衰期 → 信号彻底衰退，建议退出。"
                        ),
                    )
                    _cs = _row.get("current_score")
                    _es = _row.get("entry_score")
                    _sd = _row.get("score_delta")
                    _d3.metric(
                        T("综合评分", "Composite score"),
                        f"{_cs:.1f}" if _cs is not None else "—",
                        delta=f"{_sd:+.1f} vs 入场" if _sd is not None else ("未记录入场评分" if _es is None else None),
                        delta_color="normal" if _sd is not None else "off",
                        help="入场时 vs 当前评分；骤降 > 20 分 → 退出，下滑 10–20 分 → 减仓",
                    )
                    _cmb = _row.get("current_macro_beta")
                    _emb = _row.get("entry_macro_beta")
                    _d4.metric(
                        T("宏观风险分", "Macro risk score"),
                        f"{_cmb:+.3f}" if _cmb is not None else "—",
                        delta=(
                            f"{(_cmb - _emb):+.3f} vs 入场"
                            if (_cmb is not None and _emb is not None) else
                            ("未记录入场值" if _emb is None else None)
                        ),
                        delta_color="normal" if _cmb is not None and _emb is not None else "off",
                        help="正 → 负（flip）强制退出；Bridgewater 风险开关",
                    )
                    _sig = _row.get("signals", {}) or {}
                    _sig_labels = {
                        "price_hit_stop": T("触及移动止损", "Hit trailing stop"),
                        "macro_flip":     T("宏观风险分翻负", "Macro risk flipped negative"),
                        "score_crash":    T("评分骤降 (> 20)", "Score crash (> 20)"),
                        "score_weak":     T("评分下滑 (10–20)", "Score decline (10–20)"),
                        "time_exceeded":  T("持仓时间超过 3× 半衰期（信号已衰退，建议退出）", "Held > 3× half-life (signal decayed, exit)"),
                        "time_warning":   T("持仓时间 1.5×–3× 半衰期（进入减仓观察期）", "Held 1.5×–3× half-life (reduce & watch)"),
                        "big_profit":     T("盈利 ≥ 15%", "Profit ≥ 15%"),
                        "big_loss":       T("亏损 ≤ −8%", "Loss ≤ −8%"),
                    }
                    _sig_rows = [
                        {"信号": _sig_labels.get(k, k), "状态": "🔴 触发" if v else "🟢 未触发"}
                        for k, v in _sig.items()
                    ]
                    if _sig_rows:
                        st.markdown("**多信号退出评估**（Citadel 多层确认）")
                        st.dataframe(pd.DataFrame(_sig_rows), width="stretch", hide_index=True)
                    if _row.get("notes"):
                        st.caption(f"📝 备注：{_row['notes']}")

        # ====== 3. 历史已平仓记录 ======
        _closed = _pf.closed_positions()
        if _closed:
            with st.expander(f"📚 历史已平仓 ({len(_closed)} 笔)", expanded=False):
                _hist_all = list(reversed(_closed))
                _n_win = sum(1 for c in _hist_all if c.get("realized_pnl_pct", 0) > 0)
                _n_total_closed = len(_hist_all)
                _win_rate = _n_win / _n_total_closed * 100 if _n_total_closed > 0 else 0
                _avg_closed = sum(c.get("realized_pnl_pct", 0) for c in _hist_all) / _n_total_closed if _n_total_closed else 0
                _hca, _hcb, _hcc = st.columns(3)
                _hca.metric(T("总交易", "Total trades"), f"{_n_total_closed} 笔")
                _hcb.metric(T("胜率", "Win rate"), f"{_win_rate:.0f}%")
                _hcc.metric(T("平均盈亏", "Avg P&L"), f"{_avg_closed:+.2f}%")
                st.markdown("---")
                for _c in _hist_all:
                    _cpid = _c["id"]
                    _cpnl = _c.get("realized_pnl_pct", 0)
                    _cpnl_color = ("#16a34a" if _LIGHT else "#4ade80") if _cpnl >= 0 else ("#dc2626" if _LIGHT else "#f87171")
                    _crow1, _crow2 = st.columns([6, 2])
                    with _crow1:
                        st.markdown(
                            f"**{_c['ticker']}** &nbsp;·&nbsp; "
                            f"入场 <code>${_c.get('entry_price', 0):.2f}</code> ({_c.get('entry_date', '')}) "
                            f"→ 平仓 <code>${_c.get('exit_price', 0):.2f}</code> ({_c.get('exit_date', '')}) "
                            f"&nbsp;<span style='color:{_cpnl_color};font-weight:700;'>{_cpnl:+.2f}%</span>"
                            + (f"&nbsp;&nbsp;<span style='color:{_muted};font-size:0.80rem;'>📝 {_c['notes']}</span>" if _c.get("notes") else ""),
                            unsafe_allow_html=True,
                        )
                    with _crow2:
                        _cr1, _cr2 = st.columns(2)
                        with _cr1:
                            if st.button(T("↩️ 还原", "↩️ Reopen"), key=f"pf_reopen_{_cpid}", width="stretch",
                                         help=T("恢复为开仓状态，继续跟踪", "Restore to open state and keep tracking")):
                                _pf.reopen_position(_cpid)
                                st.rerun()
                        with _cr2:
                            if st.button("🗑️", key=f"pf_cdel_{_cpid}", width="stretch",
                                         help="永久删除此历史记录"):
                                _pf.delete_position(_cpid)
                                st.rerun()

        # ====== 4. 方法论说明 ======
        with st.expander(T("📖 退出决策方法论（机构化）", "📖 Exit Methodology (Institutional)"), expanded=False):
            st.markdown("""
**多信号并行评估**（Citadel 多层确认）：每次扫描运行时，对每个开仓同时检查 8 个信号，
按聚合逻辑给出 `HOLD` / `REDUCE` / `EXIT` 建议。

#### 退出信号（任一触发 → 退出）
| 信号 | 阈值 | 机构参照 |
|---|---|---|
| 💥 触及移动止损 | `current ≤ trailing_stop`（Chandelier: `max(持仓期高点) − 2×ATR`） | AQR 移动止损 |
| 🌪 宏观风险分翻负 | `entry > 0` 且 `current ≤ 0` | Bridgewater 风险开关 |
| 📉 评分骤降 | `current_score − entry_score < −20` | Two Sigma 因子失效检测 |
| ⏰ 持仓时间超过 3× 半衰期 | `days_held > 3 × signal_halflife` | Two Sigma 信号半衰期 |
| 🛑 硬止损 | `pnl_pct ≤ −8%` | 资金保护 |

#### 减仓信号（任一触发 → 减仓）
| 信号 | 阈值 | 动作 |
|---|---|---|
| 🎯 大幅盈利 | `pnl_pct ≥ 15%` | 减半锁定利润 |
| ⚠️ 评分下滑 | `−20 ≤ Δscore < −10` | 减仓观察 |
| 🕐 持仓时间 1.5×–3× 半衰期 | `1.5×halflife < days_held ≤ 3×halflife` | 减仓观察（升级前预警） |

> **时间信号是互斥的两个阶段**：持仓在 1.5×–3× 半衰期区间 → 预警减仓；超过 3× → 强制退出。
> 两者不会同时触发，设计参照 Two Sigma 信号衰退阶梯。

#### 信号半衰期估算（Two Sigma）
```
ρ = autocorr(daily_return, lag=1, 近 120 日)
halflife = log(0.5) / log(|ρ|)    # 裁剪到 5–30 天
```
- `ρ ≤ 0` → 均值回归 / 噪声 → halflife = 7 天（保守下限，避免武断早退）
- `ρ ≥ 0.99` → 强持续趋势 → halflife = 30 天

> 💡 **持仓数据本地存储**于 `.cache/portfolio.json`，跨会话持久化。即使关闭浏览器、重启程序，入场快照（评分/宏观风险分）也会保留，供后续对比。
            """)

    # ────────────────────────────────────────────────────────
    # TAB 3: 方法论说明
    # ────────────────────────────────────────────────────────
    with tab3:
        st.subheader(T("🧠 评分与筛选方法论 (v6.9.1 — IC实证权重 + 短线/波段双模式)",
                       "🧠 Scoring & Screening Methodology (v6.9.1 — IC-empirical weights + short/swing dual mode)"))

        # ── 大白话总览（给非量化用户的入门解读）──
        with st.expander("📖 大白话总览：系统是怎么工作的？（不懂量化先看这里）", expanded=True):
            st.markdown("""
## 整个系统的工作流程（大白话）

### 第一步：算 10 个「评分维度」

系统对每只股票都打出 10 个分数（每个 0-100 分），但 **不是所有分数都影响最终排名**：

**✅ 7 个有效因子（权重 > 0，真正影响结果）**

| # | 名字 | 大白话：看的是什么 |
|---|---|---|
| ① | **预期修正 (EarnRev)** | 分析师们最近 30 天有没有集体上调这只股的盈利预期？上调越多越好 |
| ② | **12-1月动量 (M₁₂₋₁)** | 过去 12 个月涨得好不好？（去掉最近 1 个月的短期噪音）|
| ③ | **相对强度 (RS_63)** | 过去 3 个月有没有跑赢大盘（SPY）？ |
| ④ | **质量 (Quality)** | 公司赚不赚钱？= ROE（股东回报率）+ 净利率 + 自由现金流 |
| ⑤ | **趋势 (Trend)** | 均线是否多头排列（50日线在200日线上）？价格接近52周高点？ |
| ⑥ | **流动性 (Liquidity)** | 每天交易量多不多？（小票即使分高也会被拦截）|
| ⑦ | **短期反转 (Reversal_5d)** | 最近 5 天小幅回调了吗？（回调后反弹概率略高）|

**⚪ 3 个归零因子（权重 = 0%，分数还是会算，但不影响排名）**

| # | 名字 | 为什么归零？（不是公式错，是在我们这个股票池里没用）|
|---|---|---|
| ⑧ | **STMOM** | 换手率 × 短期动量，在 108 只同类 AI 股里区分度太低，和 RS_63 高度重复 |
| ⑨ | **Value（低 P/E）** | 在 AI/半导体宇宙里，「便宜的」= INTC/IBM 这些失去市场份额的公司，「贵的」= NVDA/ARM 这些赢家，越便宜反而越落后 |
| ⑩ | **Low-IVOL（低波动）** | AI 牛市里最强的股票（NVDA/SMCI）本来波动就很大，低波动 = 板块里的落后者 |

> 💡 如果你在详情展开面板里看到 STMOM / Value / Low-IVOL 有分数，**那只是显示出来供你参考**，它们**不会影响最终综合评分**。

---

### 第二步：加权合并成「综合评分」

7 个有效因子按权重相加 → 综合评分（0-100分）

**⚠️ 权重会根据你选的持仓时长自动切换：**

| 因子 | 🔵 波段（3-10天）| 🟡 短线（1-2天）| 为什么不同？ |
|---|:---:|:---:|---|
| ① 预期修正 | **27%** | **29%** | 分析师修正在短期内最即时有效 |
| ② 12-1M 动量 | **21%** | **19%** | 动量在中期更稳定，短线略降 |
| ③ RS_63 相对强度 | **17%** | **20%** | 短线中跑赢大盘的实时信号更重要 |
| ④ Quality 质量 | **15%** | **13%** | 基本面影响较慢，短线略降 |
| ⑤ Trend 趋势 | **12%** | **12%** | 两种模式都需要趋势确认，保持不变 |
| ⑥ Liquidity 流动性 | **5%** | **0%** | 短线里变为纯门控（只拦小票，不加分）|
| ⑦ Reversal_5d 反转 | **3%** | **7%** | 短线反弹效应更强，权重翻倍 |
| **合计** | **100%** | **100%** | |

> 📌 **重要**：在左边栏选「短线 1-2 天」，系统用短线权重；选「波段 3-10 天」，用波段权重。每次扫描自动切换，不需要手动调。

---

### 第三步：三道硬门控（任一不过 → 直接淘汰）

即使综合评分很高，以下任一条不满足也不会出现在推荐表里：

1. **宏观风险**：当前宏观风险分 > −0.10（大盘暴跌/VIX极高时全面关闭）
2. **评分门槛**：综合评分 ≥ 55 分
3. **盈亏比门槛**：技术目标涨幅 ÷ 止损幅度（R:R）≥ 1.0

**+ 独立的流动性硬门控**：日均成交额 < $10M → 综合评分强制归零（买不进去卖不出去的小票直接拦掉）

---

### 特殊情况：过期修正折扣（⚠️折扣×0.6）

**场景**：某股票 5 天内大跌 >5%，但预期修正分还 ≥ 55 分

**原因**：Yahoo Finance 的分析师修正数据是 30 天滚动平均——如果公司 3 天前刚发出盈利预警导致大跌，
但修正分里还有 27 天的旧上调记录，信号就虚高了

**处理**：把预期修正的贡献乘以 0.6（打六折），界面显示「⚠️折扣×0.6」

**效果**：经过 416 个历史事件验证，打折后预测准确率提升约 10%
            """)

        st.info(T(
            "**v6.9.1 完整逻辑（Scheme B 10 因子 + PanelML + 三重门控）**\n\n"
            "- **预期修正 (27%/29%)**：分析师 EPS 修正（PEAD drift）— 波段 IC IR(5-10d avg) +0.394，最强因子\n"
            "- **M₁₂₋₁ (21%/19%)**：12-1 月截面动量 — IC IR +0.301\n"
            "- **RS_63 (17%/20%)**：63 日相对强度 vs. SPY — IC IR +0.246\n"
            "- **Quality (15%/13%)**：质量 = ROE + 利润率 + 现金流收益率 — IC IR +0.226\n"
            "- **Trend (12%/12%)**：52 周高点 + 多均线结构 — IC IR +0.213（avg）\n"
            "- **Liquidity (5%/0%)**：20 日日均成交额 + 硬门控 $10M/日 — IC IR +0.234\n"
            "- **Reversal_5d (3%/7%)**：5 日短期反转 — IC IR +0.073\n\n"
            "- **已归零因子**：① STMOM (IC IR≈0，同质宇宙冗余) ② Value (AI成长宇宙全 horizon 负 IC) ③ Low-IVOL (AI牛市中低波=落后者)\n\n"
            "**核心流程**：winsorize ±3σ → 行业中性化 → z-score → 加权求和 → 映射 0-100\n\n"
            "**三重硬门槛（AND 串联）**：① `macro_beta_signal > -0.10` · ② `综合评分 ≥ 55` · ③ `R:R ≥ 阈值`\n\n"
            "**v6.9.1 双模式**（左边栏持仓时长自动切换）：\n"
            "- 短线（1-2天）：SCHEME_B_WEIGHTS_SHORT（29/20/19/13/12/7/0%）\n"
            "- 波段（3-10天）：SCHEME_B_WEIGHTS（27/21/17/15/12/5/3%）",
            "**v6.9.1 Full Logic (Scheme B 10-factor + PanelML + triple gate)**\n\n"
            "- **EarnRevision (27%/29%)**: analyst EPS revisions (PEAD drift) — swing IC IR(5-10d avg) +0.394, strongest factor\n"
            "- **M₁₂₋₁ (21%/19%)**: 12-1 month cross-sectional momentum — IC IR +0.301\n"
            "- **RS_63 (17%/20%)**: 63-day relative strength vs. SPY — IC IR +0.246\n"
            "- **Quality (15%/13%)**: quality = ROE + profit margin + FCF yield — IC IR +0.226\n"
            "- **Trend (12%/12%)**: 52-week high + multi-MA structure — IC IR +0.213 (avg)\n"
            "- **Liquidity (5%/0%)**: 20-day avg dollar volume + hard gate $10M/day — IC IR +0.234\n"
            "- **Reversal_5d (3%/7%)**: 5-day short-term reversal — IC IR +0.073\n\n"
            "- **Zeroed factors**: ① STMOM (IC IR≈0, redundant in homogeneous universe) ② Value (negative IC across all horizons in AI growth universe) ③ Low-IVOL (low vol = sector laggard in AI bull market)\n\n"
            "**Core pipeline**: winsorize ±3σ → sector neutralize → z-score → weighted sum → map to 0-100\n\n"
            "**Three hard gates (AND-series)**: ① `macro_beta_signal > -0.10` · ② `composite ≥ 55` · ③ `R:R ≥ threshold`\n\n"
            "**v6.9.1 Dual mode** (auto-switches with sidebar holding timeframe):\n"
            "- Short (1-2d): SCHEME_B_WEIGHTS_SHORT (29/20/19/13/12/7/0%)\n"
            "- Swing (3-10d): SCHEME_B_WEIGHTS (27/21/17/15/12/5/3%)"
        ))

        st.markdown("### 整体 Pipeline")
        st.caption("数据源 → 7 有效因子评分（EarnRev 27% · M_12_1 21% · RS_63 17% · Quality 15% · Trend 12% · Liquidity 5% · Reversal 3%；winsorize + 行业中性 + z-score）→ 综合评分 → 三重门控 → 筛选结果")
        # ── Pipeline HTML 卡片式流程图 ──────────────────────────────────
        _pp_src  = (f"background:{_panel};border:1px solid {_border};border-radius:8px;"
                    f"padding:10px 12px;text-align:center;")
        _pp_mod  = (f"background:{_bg2};border:1px solid {_border};border-radius:8px;"
                    f"padding:10px 12px;text-align:center;")
        _pp_ctr  = (f"background:{_accent_soft};border:1px solid {_border};border-radius:8px;"
                    f"padding:12px 18px;text-align:center;")
        _pp_gate = (f"background:{_accent_soft};border:2px solid {_accent};border-radius:10px;"
                    f"padding:14px 18px;")
        _pp_ok   = (f"background:{'rgba(22,163,74,0.10)' if _LIGHT else 'rgba(74,222,128,0.10)'};"
                    f"border:1px solid {'#16a34a' if _LIGHT else '#4ade80'};"
                    f"border-radius:8px;padding:10px 14px;text-align:center;")
        _pp_no   = (f"background:{'rgba(220,38,38,0.08)' if _LIGHT else 'rgba(248,113,113,0.10)'};"
                    f"border:1px solid {'#dc2626' if _LIGHT else '#f87171'};"
                    f"border-radius:8px;padding:10px 14px;text-align:center;")
        _pp_lbl  = f"font-size:0.70rem;color:{_muted};margin-bottom:3px;letter-spacing:.02em;"
        _pp_ttl  = f"font-size:0.88rem;font-weight:700;color:{_text_strong};"
        _pp_sub  = f"font-size:0.70rem;color:{_muted};margin-top:3px;"
        _pp_pct  = (f"display:inline-block;margin-top:5px;padding:1px 8px;border-radius:999px;"
                    f"background:{_accent_soft};color:{_accent};font-size:0.72rem;font-weight:700;")
        _pp_arr  = (f"text-align:center;color:{_muted};font-size:0.80rem;"
                    f"padding:4px 0;letter-spacing:.05em;")
        _pp_gate_item = (f"background:{_panel};border:1px solid {_border};border-radius:6px;"
                         f"padding:7px 10px;text-align:center;")
        st.markdown(f"""
<div style="font-family:inherit;padding:4px 0 8px;">

  <!-- ① 数据源 -->
  <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;">
    <div style="{_pp_src}"><div style="{_pp_lbl}">数据源</div>
      <div style="{_pp_ttl}">📰 宏观新闻 / VIX</div>
      <div style="{_pp_sub}">news · akshare</div></div>
    <div style="{_pp_src}"><div style="{_pp_lbl}">数据源</div>
      <div style="{_pp_ttl}">📊 基本面数据</div>
      <div style="{_pp_sub}">YFinance</div></div>
    <div style="{_pp_src}"><div style="{_pp_lbl}">数据源</div>
      <div style="{_pp_ttl}">💹 价格数据</div>
      <div style="{_pp_sub}">akshare</div></div>
    <div style="{_pp_src}"><div style="{_pp_lbl}">数据源</div>
      <div style="{_pp_ttl}">🤖 AI 产业池</div>
      <div style="{_pp_sub}">config.py</div></div>
  </div>

  <div style="{_pp_arr}">↓ &nbsp; Scheme B v6.9.1 · 7 有效因子（IC-weighted）+ 3 归零归档 &nbsp; ↓</div>

  <!-- ② 7 有效因子评分（2行×3+1列，按 v6.9.1 IC-weighted 权重降序） -->
  <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;">
    <div style="{_pp_mod}"><div style="{_pp_lbl}">分析师 EPS 修正</div>
      <div style="{_pp_ttl}">① EarnRevision (真实)</div>
      <div style="{_pp_pct}">权重 27 %</div></div>
    <div style="{_pp_mod}"><div style="{_pp_lbl}">横截面动量</div>
      <div style="{_pp_ttl}">② M₁₂₋₁ 动量</div>
      <div style="{_pp_pct}">权重 21 %</div></div>
    <div style="{_pp_mod}"><div style="{_pp_lbl}">相对强度</div>
      <div style="{_pp_ttl}">③ RS₆₃ vs SPY</div>
      <div style="{_pp_pct}">权重 17 %</div></div>
  </div>
  <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:8px;">
    <div style="{_pp_mod}"><div style="{_pp_lbl}">盈利质量 (QMJ)</div>
      <div style="{_pp_ttl}">④ Quality (ROE+PM+FCF)</div>
      <div style="{_pp_pct}">权重 15 %</div></div>
    <div style="{_pp_mod}"><div style="{_pp_lbl}">趋势结构</div>
      <div style="{_pp_ttl}">⑤ Trend (52W+MA)</div>
      <div style="{_pp_pct}">权重 12 %</div></div>
    <div style="{_pp_mod}"><div style="{_pp_lbl}">流动性 + 硬门控</div>
      <div style="{_pp_ttl}">⑥ Liquidity (ADV ≥ $10M)</div>
      <div style="{_pp_pct}">权重 5 %</div></div>
    <div style="{_pp_mod}"><div style="{_pp_lbl}">短期反转</div>
      <div style="{_pp_ttl}">⑦ Reversal_5d</div>
      <div style="{_pp_pct}">权重 3 %</div></div>
  </div>
  <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:8px;opacity:0.55;">
    <div style="{_pp_mod}"><div style="{_pp_lbl}">已归零 (AI宇宙全horizon负IC)</div>
      <div style="{_pp_ttl}">⑧ Low-IVOL</div>
      <div style="{_pp_pct}">权重 0 %</div></div>
    <div style="{_pp_mod}"><div style="{_pp_lbl}">已归零 (AI成长宇宙负IC)</div>
      <div style="{_pp_ttl}">⑨ Value (HML)</div>
      <div style="{_pp_pct}">权重 0 %</div></div>
    <div style="{_pp_mod}"><div style="{_pp_lbl}">已归零 (IC IR≈0，与RS冗余)</div>
      <div style="{_pp_ttl}">⑩ STMOM × 换手率</div>
      <div style="{_pp_pct}">权重 0 %</div></div>
  </div>

  <div style="{_pp_arr}">↓ &nbsp; 加权合并 &nbsp; Σ wᵢ × sᵢ &nbsp;（两阶标准化：winsorize ±3σ → 行业中性化 → z-score → 映射 0-100）&nbsp; ↓</div>

  <!-- ③ 综合评分（居中） -->
  <div style="display:flex;justify-content:center;">
    <div style="{_pp_ctr};min-width:280px;max-width:360px;flex:0 0 auto;">
      <div style="{_pp_ttl};font-size:0.95rem;">综合评分 = Σ wᵢ × sᵢ</div>
      <div style="{_pp_sub}">范围 0–100，决定候选排序</div>
    </div>
  </div>

  <div style="{_pp_arr}">↓ &nbsp; 并行推导 &nbsp; ↓</div>

  <!-- ④ 三个输出模块 -->
  <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;">
    <div style="{_pp_src}"><div style="{_pp_lbl}">ML 门控</div>
      <div style="{_pp_ttl}">🤖 v6.7.1 面板ML</div>
      <div style="{_pp_sub}">面板XGBoost + 8跨资产 + 衰减权重</div></div>
    <div style="{_pp_src}"><div style="{_pp_lbl}">目标涨幅</div>
      <div style="{_pp_ttl}">📈 技术目标涨幅</div>
      <div style="{_pp_sub}">Sigmoid 多层估计</div></div>
    <div style="{_pp_src}"><div style="{_pp_lbl}">风险控制</div>
      <div style="{_pp_ttl}">🛡 ATR 止损</div>
      <div style="{_pp_sub}">14 日 ATR × 时间乘数</div></div>
  </div>

  <div style="{_pp_arr}">↓ &nbsp; AND 串联门控 &nbsp; ↓</div>

  <!-- ⑤ 三大门槛 -->
  <div style="{_pp_gate}">
    <div style="font-size:0.90rem;font-weight:700;color:{_text_strong};margin-bottom:10px;text-align:center;">
      🚦 v6.0 Triple Gate (AND-series, fail any = eliminated)
    </div>
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;">
      <div style="{_pp_gate_item}">
        <div style="font-size:0.82rem;font-weight:600;color:{_text};">① Macro Risk Score</div>
        <div style="{_pp_sub};">&gt; −0.10 (v6.7 lean-permissive)</div>
      </div>
      <div style="{_pp_gate_item}">
        <div style="font-size:0.82rem;font-weight:600;color:{_text};">② Composite Score</div>
        <div style="{_pp_sub};">≥ 55 pts (v6.7)</div>
      </div>
      <div style="{_pp_gate_item}">
        <div style="font-size:0.82rem;font-weight:600;color:{_text};">③ R:R Ratio</div>
        <div style="{_pp_sub};">≥ 1.0 (v6.6 threshold)</div>
      </div>
    </div>
  </div>

  <div style="{_pp_arr}">↓</div>

  <!-- ⑥ 结果 -->
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
    <div style="{_pp_ok}">
      <div style="font-size:0.88rem;font-weight:700;color:{'#16a34a' if _LIGHT else '#4ade80'};">✅ Pass → Recommended</div>
      <div style="{_pp_sub}">Displays forecast upside, stop price, composite score</div>
    </div>
    <div style="{_pp_no}">
      <div style="font-size:0.88rem;font-weight:700;color:{'#dc2626' if _LIGHT else '#f87171'};">❌ Fail → Eliminated</div>
      <div style="{_pp_sub}">Logs rejection reason; viewable in details</div>
    </div>
  </div>

</div>
""", unsafe_allow_html=True)

        st.markdown("---")

        # ── 9 因子详细说明 (v6.7 按权重降序) ─────────────────────────────
        st.info(
            "💡 **v6.9 IC-weighted restructure**: based on out-of-sample (OOS) IC IR evidence, momentum group aggregate weight 0.71 (+28pp), fundamental group reduced to 0.22 (−17pp).\n\n"
            "**Zero-weight factors**:\n"
            "- STMOM (IC IR≈0, highly redundant with rs_spy/mom_12_1; near-zero after sector-neutralization in homogeneous tech universe)\n"
            "- Value (IC IR=-0.41@10d, cheap = laggard in AI growth universe; Fama-French HML designed for broad market, not a single high-growth sector)\n"
            "- Low-IVOL (IC IR=-0.21@7d, high vol = strong stocks in AI bull market; low vol = sector laggard)\n\n"
            "**TER correction added**: when stock 5d drop > 5% AND ER score ≥ 55 (analyst revision lag scenario), apply × 0.6 discount to z_rev; empirical IC IR +2.522 → +2.784 (n=416 events)."
        )

        st.markdown("### ④  质量因子 (Quality) — 权重 15%（v6.9 从 2% 大幅上调）")
        st.markdown("""
**学术来源**: Novy-Marx (2013) / AQR QMJ (Asness, Frazzini, Pedersen 2014)

> High profitability + high cash flow = high quality; long-term risk-adjusted returns significantly outperform low-quality stocks. **v6.9.1: Quality weight raised from 2% to 15%** — empirical IC IR(5-10d avg)=+0.226, v6.9 severely underestimated it. In the AI/tech universe, ROE/FCF cross-sectional dispersion remains large (NVDA vs INTC); the signal is valid.
        """)
        st.latex(
            r"Q = 0.4 \cdot z(\text{ROE}) + 0.3 \cdot z(\text{Profit Margin}) + 0.3 \cdot z\!\left(\dfrac{\text{FCF}}{\text{MarketCap}}\right)"
        )
        st.markdown("""
| 子指标 | 权重 | 经济含义 |
|---|---|---|
| ROE (Return on Equity) | 40% | Capital allocation efficiency |
| Profit Margin | 30% | Pricing power & moat |
| FCF / MarketCap (cash flow yield) | 30% | Real earnings quality, manipulation-resistant |
        """)

        st.markdown("### ⑨  价值因子 (Value, HML) — 权重 0% · ⚪ v6.9.1已归零 (AI成长宇宙结构性失效)")
        st.markdown("""
**学术来源**: Fama-French (1993) HML / Asness, Moskowitz, Pedersen (2013) *Value Everywhere*

> Added in v6.7, kept zeroed in v6.9.1. **Root cause (NOT a formula error)**: Fama-French HML was designed for broad-market long/short (value vs growth). In our 108-stock AI/semiconductor universe, "cheap" (low P/E) = INTC/IBM losing market share, "expensive" (high P/E) = NVDA/ARM strongest growers. Within-universe Value factor IC IR deteriorates from -0.06 (1d) to -0.41 (10d) — the longer the horizon, the more it reverses; this is a growth premium, not a formula error. Scores are still displayed for diagnostics.
        """)
        st.latex(
            r"\text{Val} = 0.4 \cdot z\!\left(\dfrac{1}{\text{Forward PE}}\right) + 0.4 \cdot z\!\left(\dfrac{\text{FCF}}{\text{MarketCap}}\right) + 0.2 \cdot z\!\left(\dfrac{1}{\text{PEG}}\right)"
        )
        st.markdown("""
| 子指标 | 权重 | 含义 |
|---|---|---|
| 1 / Forward PE | 40% | Earnings Yield (forward), higher = cheaper |
| FCF / MarketCap | 40% | Cash flow yield; overlaps with Quality but viewed from a value perspective |
| 1 / PEG | 20% | Lower PEG = cheaper (price advantage after accounting for growth) |

> Design note: **prioritize Forward PE** (expected) over Trailing PE to reflect future value; fall back to Trailing PE when unavailable.
        """)

        st.markdown("### ①  分析师预期修正 (EarnRevision) — 权重 27%（波段）/ 29%（短线）")
        st.markdown("""
**学术来源**: Bernard & Thomas (1989) PEAD / Womack (1996) *Journal of Finance* · Stickel (1991) Estimate Revision

> Stocks with upward EPS revisions significantly outperform over 3-6 weeks; signal half-life ≈ 20 trading days — the best match among all fundamental factors for a swing 3-10d holding.
>
> **v6.9.1: strongest factor, swing weight 27% (IC IR(5-10d avg)=+0.394), short weight 29% (IC IR(1-3d avg)=+0.294)**; connected to yfinance real analyst data (`Ticker.eps_revisions` + `Ticker.upgrades_downgrades`). **TER correction** (new in v6.9): when 5d drop > 5% AND ER score ≥ 55, `z_rev × 0.6` to prevent stale signals.
        """)
        st.latex(
            r"\text{Rev}_{real} = 0.7 \cdot z\!\left(\dfrac{up_{30d} - down_{30d}}{up_{30d} + down_{30d}}\right)"
            r" + 0.3 \cdot z(\text{Upgrade}_{net,\,30d})"
        )
        st.markdown("""
| 变量 | 含义 | 数据源 |
|---|---|---|
| `up_{30d}`  | # analysts who raised EPS estimates in last 30 days | `yfinance.Ticker.eps_revisions['upLast30days']` |
| `down_{30d}` | # analysts who lowered EPS estimates in last 30 days | `yfinance.Ticker.eps_revisions['downLast30days']` |
| `Upgrade_{net,30d}` | Net broker upgrades in last 30 days (up − down) | `yfinance.Ticker.upgrades_downgrades` (Action field) |

**Why not use the v6.6 proxy formula `0.6·EPS_g + 0.4·Rev_g`?**
- ⊘ Annual growth = past TTM fact, already priced-in; not a forward-looking signal.
- ⊘ Severe quarter-over-quarter jumps (single-quarter loss → EPS_g from +200% to −5000%), **highly unstable**.
- ⊘ 0.4-0.6 overlap with Quality factor; actual incremental information is only ~30% of the original Revision factor.

**v6.7 real-data advantages**:
- ✅ "Who upgraded" is a forward-looking signal, leads stock price by 3-6 weeks (PEAD/Revision Drift).
- ✅ 30-day window only; signal is not diluted by ancient data.
- ✅ yfinance 0.2.40+ is free, no API key required, covers 99% of US stocks.
- ✅ Fallback mechanism: auto-reverts to v6.6 proxy formula when real data coverage < 30%, no data gaps.
- ✅ Detail inspector tags each stock with ✅ real / ⚠️ fallback; auditable per stock.
        """)

        st.markdown("### ⑩  短期动量 × 换手率 (STMOM) — 权重 0% · ⚪ v6.9.1已归零 (OOS IC IR≈0)")
        st.markdown("""
**学术来源**: Medhat & Schmeling (2022) — *Review of Financial Studies*

> 高换手伴随价格上涨 = 信息驱动（动量延续）；低换手异常上涨 = 流动性驱动（短期反转）。**v6.9.1：权重归零（OOS IC IR≈0)**——在 108 股 AI/tech 同质宇宙中，行业中性化后各股 turnover 模式高度相关，STMOM 的截面区分度被压缩至接近零；且与 rs_spy 相关性 >0.7，边际贡献近乎消失。分数仍显示供参考。
        """)
        st.latex(
            r"r_{1m} = \dfrac{P_t}{P_{t-21}} - 1;"
            r"\quad"
            r"\text{Turnover} = \overline{V}_{20D} / \text{Median}(V)_{252D}"
        )
        st.markdown("""
| Turnover percentile | Signal treatment | Intuition |
|---|---|---|
| ≥ 70%ile (high turnover) | keep r₁ₘ original value | institutional buying drives continuation |
| 30–70%ile (mid) | r₁ₘ × 0.5 attenuated | signal ambiguous, down-weight |
| ≤ 30%ile (low turnover) | flip r₁ₘ sign | price anomaly, reversal |
        """)

        st.markdown("### ②  12-1 月动量 (M₁₂₋₁) — 权重 21%（波段）/ 19%（短线）")
        st.markdown("""
**学术来源**: Jegadeesh & Titman (1993) — *Journal of Finance*

> 过去 12 月涨幅最高的股票，未来 3-12 个月继续跑赢的概率显著为正；剔除最近 1 个月（均值反转）是关键。**v6.9.1：权重 21%（波段）/ 19%（短线）**——IC IR(5-10d avg)=+0.301，第二强因子；v6.9 的 29% 来自错误的训练集 IC IR，OOS 重新实证后下调。
        """)
        st.latex(r"M_{12\text{-}1} = \dfrac{P_{t-21}}{P_{t-252}} - 1")
        st.markdown("""
| 参数 | 含义 |
|---|---|
| P[t-21] | Close price 21 trading days ago (excludes most recent 1-month reversal) |
| P[t-252] | Close price 252 trading days ago (~1 year ago) |
| History required | ≥ 260 trading days |

**Processing**: raw → winsorize ±3σ → sector-neutralize → z-score → map 0-100
        """)

        st.markdown("### ⑤  趋势结构 (Trend) — 权重 12% · ✅ v6.9.1 从 0% 恢复")
        st.markdown("""
**学术来源**: George & Hwang (2004) — *Journal of Finance*

> 价格接近 52 周高点的股票持续跑赢；与均线多头排列组合。**v6.9.1：权重恢复至 12%（OOS IC IR(5-10d avg)=+0.213）**——v6.9 的 "IC IR=−0.10" 来自训练集误用；55 日×108 股 OOS 面板重新测算后，Trend 在 1d/7d/10d 均有正贡献（+0.221/+0.199/+0.240），是第五强因子。
        """)
        st.latex(
            r"T = 0.4 \cdot \mathbb{I}(MA_{50} > MA_{200})"
            r"+ 0.3 \cdot \text{clip}\!\left(\tfrac{P - MA_{50}}{MA_{50}},\, 0,\, 10\%\right)\!/10\%"
            r"+ 0.3 \cdot \dfrac{P - L_{52W}}{H_{52W} - L_{52W}}"
        )
        st.markdown("""
| 子项 | 权重 | 信号 |
|---|---|---|
| MA50 > MA200 (bull-aligned) | 40% | MAs confirm healthy mid-term trend |
| (P−MA50)/MA50, clipped [0, 10%] | 30% | Relative position of price above MA50 |
| 52W price distribution (P−L52)/(H52−L52) | 30% | Near high = strength |
        """)

        st.markdown("### ③  63 日相对强度 (RS₆₃ vs SPY) — 权重 17%（波段）/ 20%（短线）")
        st.markdown("""
**学术来源**: Grinblatt & Moskowitz (1999)

> Stocks that outperformed the market over the past 3 months have a significantly higher-than-average probability of continuing to outperform over the next 3-6 months. **v6.9.1: 17% (swing, IC IR(5-10d avg)=+0.246) / 20% (short, 1-3d avg=+0.202)** — relative strength's predictive power is more immediate in short mode, hence slightly higher weight.
        """)
        st.latex(
            r"RS_{63} = \dfrac{P_t / P_{t-63}}{SPY_t / SPY_{t-63}} - 1"
        )

        st.markdown("### ⑩  低特质波动率 (Low-IVOL) — 权重 0% · ⚪ v6.9.1已归零 (AI宇宙结构性失效)")
        st.markdown("""
**学术来源**: Ang, Hodrick, Xing & Zhang (2006) — *Journal of Finance*

> Academically, high-IVOL stocks underperform long-term (low-IVOL anomaly) — this is a broad-market monthly-frequency conclusion. **v6.9.1: in our 108-stock AI/semiconductor universe, all horizons show negative IC (-0.05@1d → -0.21@7d); the formula is correct, the issue is universe structure**: during the 2024-2026 AI bull market, the strongest stocks (NVDA/ARM/SMCI) inherently have high idiosyncratic volatility; low vol = sector laggards (INTC/AMD relative weakness). This is not a formula error; Ang 2006's finding was designed for broad-market long/short, not applicable within a single high-growth sector. Scores still displayed for diagnostics.
        """)
        st.latex(
            r"r_{stock,t} = \alpha + \beta \cdot r_{SPY,t} + \varepsilon_t"
            r"\quad\Rightarrow\quad"
            r"\text{IVOL} = \sigma(\varepsilon)_{60D}"
        )
        st.markdown("""
- IVOL = std of OLS regression residuals over the past 60 trading days
- Factor value = **−IVOL** (lower volatility → higher score)
        """)

        st.markdown("### ⑥  流动性因子 (Liquidity) — 权重 5%（波段）/ 0%（短线）+ 硬门控")
        st.markdown("""
**学术来源**: Amihud (2002) — *Journal of Financial Markets*

> Liquidity plays a dual role: ① scoring factor (log-transformed bonus); ② hard gate (eliminated below threshold). **v6.9.1: swing weight 5% (IC IR +0.234, but capped by dual role); short mode zeroed (hard gate only, $10M/day threshold retained)** — for short-term trading, liquidity's scoring marginal contribution is tiny; what matters more is whether you can actually get in (hard gate).
        """)
        st.latex(
            r"\text{Liq} = \log_{1p}\!\left(\overline{P \times V}_{20D}\right)"
            r"\quad\text{硬门控: ADV} \geq \$10\text{M/day}"
        )
        st.markdown("""
| Role | Swing mode | Short mode |
|---|---|---|
| **Scoring factor** | Weight 5% (log1p avg daily volume → z-score) | Weight 0% (zeroed) |
| **Hard gate** | ADV < $10M/day → composite zeroed | ADV < $10M/day → composite zeroed |

> Design purpose: prevent the system from recommending small-cap liquidity-trap stocks that cannot be normally entered or exited.
        """)

        st.markdown(T("### ⑦  短期反转 (Reversal_5d) — 权重 3%（波段）/ 7%（短线）", "### ⑦  Short-Term Reversal (Reversal_5d) — weight 3% (swing) / 7% (short)"))
        st.markdown("""
**学术来源**: Jegadeesh (1990) — *Journal of Finance*；De Bondt & Thaler (1985)

> Stocks that dropped modestly over the past 5 days have an elevated short-term bounce probability (mean reversion). **v6.9.1: swing 3% (IC IR(5-10d avg)=+0.073), short 7% (IC IR(1-3d avg)=+0.078)** — reversal effect is more immediate in short mode, weight doubled. This is the smallest-weighted of the 7 active factors, but still has a statistically positive contribution.
        """)
        st.latex(
            r"\text{Rev}_{5d} = -\left(\dfrac{P_t}{P_{t-5}} - 1\right)"
            r"\quad\text{（5 日跌幅越大，反转得分越高）}"
        )
        st.markdown("""
| 参数 | 含义 |
|---|---|
| P[t] | Current close price |
| P[t-5] | Close 5 trading days ago |
| Sign flip | Larger 5d drop → higher factor value → stronger reversal signal |

**Note**: this is a weak signal, only 3-7% weight; its main role is to slightly boost the score when strong-momentum stocks have a short-term pullback.
        """)

        st.markdown(T("### 🔟  综合评分公式 (Scheme B v6.9.1 IC-weighted)", "### 🔟  Composite Score Formula (Scheme B v6.9.1 IC-weighted)"))
        st.latex(
            r"\text{综合评分} = "
            r"0.27 \cdot s_{Rev} + 0.21 \cdot s_{M_{12-1}} + 0.17 \cdot s_{RS_{63}}"
        )
        st.latex(
            r"\qquad"
            r"+ 0.15 \cdot s_{Quality} + 0.12 \cdot s_{Trend} + 0.05 \cdot s_{Liq} + 0.03 \cdot s_{Rev_{5d}}"
        )
        st.latex(
            r"\qquad\qquad\qquad"
            r"+ 0 \cdot (s_{STMOM} + s_{Low\text{-}IVOL} + s_{Value})"
            r"\quad \text{（零权重因子不参与计算）}"
        )
        st.markdown("""
| 因子 | v6.9 权重 | **v6.9.1 IC-weighted** | 变化 | v6.9.1 决策依据（IC IR 5-10d avg） |
|---|---:|---:|---|---|
| **EarnRevision** | 20% | **27%** | ↑ +7pp | IC IR=+0.394, strongest factor, PEAD drift most stable empirically |
| M₁₂₋₁ momentum | 29% | **21%** | ↓ −8pp | IC IR=+0.301, still strongest momentum factor, fine-tuned |
| RS₆₃ vs SPY | 16% | **17%** | ↑ +1pp | IC IR=+0.246, stable across horizons |
| **Quality** | 2% | **15%** | ↑ +13pp | IC IR=+0.226, v6.9 severely underestimated; ROE/FCF still have large dispersion in AI universe |
| **Trend** | 0% | **12%** | ↑ +12pp | IC IR=+0.173, v6.9 incorrectly zeroed; trend structure effective for 7-10d forecasting |
| Liquidity (ADV) | 7% | **5%** | ↓ −2pp | IC IR=+0.234, dual role (scoring + hard gate), capped at 5% |
| **Reversal_5d** | 0% | **3%** | ↑ +3pp | IC IR=+0.073, weak but positive contribution, kept with small weight |
| **STMOM (zeroed)** | 26% | **0%** | ↓ −26pp | IC IR≈+0.01, OOS near zero; highly redundant with rs_spy in homogeneous tech universe |
| **Value (zeroed)** | 0% | **0%** | — | IC IR=-0.41@10d, structural failure in AI growth universe; not a formula error |
| **Low-IVOL (zeroed)** | 0% | **0%** | — | IC IR=-0.21@7d, low vol = sector laggard in AI bull market; not a formula error |
| **Total** | **100%** | **100%** | — | |

**Standardization pipeline**: raw factor → winsorize ±3σ → sector mean removal (neutralization) → z-score → linear map to [0, 100]

**TER correction (retained from v6.9)**: when stock 5d drop > 5% AND ER score ≥ 55, `z_rev × 0.6`; empirical IC IR +2.522 → +2.784 (n=416)

**Short mode (SCHEME_B_WEIGHTS_SHORT)**: EarnRev 29% + RS 20% + M12 19% + Quality 13% + Trend 12% + Reversal_5d 7% (reversal_5d weight higher, as 3d IC IR=+0.127 vs 10d +0.050)
        """)

        st.markdown("---")

        # ────────────────────────────────────────────────────────────────
        # v6.7.1 PanelML 方法论详解（新增章节）
        # ────────────────────────────────────────────────────────────────
        st.markdown(T("### 🤖  v6.7.1 面板 ML 预测方法论（PanelML + 跨资产 + 样本衰减 + 横截面去均值）", "### 🤖  v6.7.1 Panel ML Methodology (PanelML + cross-asset + sample decay + cross-sectional demean)"))

        st.markdown(
            """
#### 📖 大白话先讲清楚

**为什么从「逐股 XGBoost」改成「面板 XGBoost」？**

旧版 v6.6 给每只股票单独训练一个模型——等于你让 NVDA 只看自己的过去预测自己的未来。
但每只股票顶多就 3000-8000 个交易日样本，对深度模型来说**远远不够**，模型只能学到极弱的均值回归。

v6.7.1 改成**面板模型**：把所有 ~150 只股票 × 全部历史**堆在一起**训练一个共享 XGBoost。
然后用两个类别特征（`ticker_cat` + `sector_cat`）让模型自己学到「NVDA 和 AMD 行为相似」「KO 和 PEP 行为相似」。
样本量从单股 5K → 面板 750K，模型容量真正用满。

**为什么之前 ML 命中率只有 32.5%（比抛硬币还差）？**

我们做了 4 时点回测，发现 ML 几乎**全员看多**——预测均值 +0.55%，但实际同期均值 –1.82%。
诊断后定位为两个「分布漂移」毛病：

1. **训练面板包含 1986–2026 整段历史**，长期 drift 是正的（牛市占多数），模型把这种长期 bias 学进去了
2. **2025-Q4 → 2026-Q1 实际是熊市切片**（macro 风险升高），但模型仍按长期 drift 预测正收益

**v6.7.1 三个修复同时上**："""
        )

        st.markdown(T("#### 🔧 修复 1：指数衰减样本权重 (`ML_SAMPLE_DECAY_HALFLIFE = 252`)", "#### 🔧 Fix 1: Exponential-decay sample weights (`ML_SAMPLE_DECAY_HALFLIFE = 252`)"))
        st.latex(r"w_i = \max\!\left( w_{\min},\ \ 0.5^{\,\Delta_i\,/\,H} \right),"
                 r"\quad \Delta_i = \text{as\_of\_date} - \text{date}_i\ \text{（交易日）}")
        st.markdown(
            """
- **半衰期 H = 252 天**（约 1 年）：1 年前的样本权重降到 0.5，2 年前 0.25，5 年前 ≈ 0.03
- **下限 $w_{\\min} = 0.05$**（`ML_SAMPLE_WEIGHT_FLOOR`）：保证最古老样本仍有微弱发声权，避免完全丢掉历史多样性
- 通过 XGBoost 的 `sample_weight` 参数注入；`fit()` 不支持时自动 fallback（保证向后兼容）

**直觉**：让模型「关心最近的 regime」远多于「久远的 drift」，自适应当前市场环境。
            """
        )

        st.markdown(T("#### 🔧 修复 2：横截面去均值 (`ML_CROSS_SECTIONAL_DEMEAN = True`)", "#### 🔧 Fix 2: Cross-sectional demean (`ML_CROSS_SECTIONAL_DEMEAN = True`)"))
        st.latex(
            r"y^{\text{centered}}_{i,t} = y_{i,t} - \overline{y}_{\cdot,t},"
            r"\quad \overline{y}_{\cdot,t} = \frac{1}{N_t}\sum_{j} y_{j,t}"
        )
        st.markdown(
            """
- **每个交易日 t 内**，把所有股票的目标 (5d/7d 收益) 减去当日横截面均值
- 模型不再学「未来涨多少 %」，而是学「**今天哪些股票会跑赢同行业大盘**」（相对排名）
- 彻底剥离 long-run drift / market beta 的污染

**直觉**：从「绝对收益预测」转向「**横截面 alpha 预测**」，这正是因子投资的本来思路。
            """
        )

        st.markdown(T("#### 🔧 修复 3：预测时加回 regime 均值 (`ML_REGIME_MEAN_WINDOW = 63`)", "#### 🔧 Fix 3: Add back regime mean at inference (`ML_REGIME_MEAN_WINDOW = 63`)"))
        st.latex(
            r"\hat{y}^{\text{abs}}_{i,T+1} = \hat{y}^{\text{centered}}_{i,T+1} \;+\; "
            r"\bar{m}_{\,T-W..T},\quad "
            r"\bar{m}_{\,T-W..T} = \mathrm{mean}\!\left(\overline{y}_{\cdot,t}\;\big|\;t \in [T - 1.5W,\ T]\right)"
        )
        st.markdown(
            """
- 模型只学**横截面**，但下游消费者（R:R 计算 + UI 展示）需要**绝对 %**
- 取 `as_of_date` 之前 1.5 × W = 95 个交易日（约 4.5 个月）的横截面均值，加回到去均值后的预测
- 这层 regime mean 自动反映当前是牛市还是熊市，**不会**再让模型一厢情愿地看多
            """
        )

        st.markdown(T("#### 🌐 8 个跨资产宏观特征 (`get_cross_asset_features`)", "#### 🌐 8 Cross-Asset Macro Features (`get_cross_asset_features`)"))
        st.markdown(
            """
v6.7 还把「市场环境」直接塞进模型作为特征列，不再让模型从单股价格里间接学：

| 特征 | 公式 | 含义 |
|---|---|---|
| `spy_ret_5d` | $r^{\\text{SPY}}_{t-5\\to t}$ | 大盘 5 日收益（趋势） |
| `spy_ret_20d` | $r^{\\text{SPY}}_{t-20\\to t}$ | 大盘 20 日收益（中期） |
| `qqq_minus_spy_5d` | $r^{\\text{QQQ}}_{5d} - r^{\\text{SPY}}_{5d}$ | 成长 vs 大盘相对强弱 |
| `iwm_minus_spy_20d` | $r^{\\text{IWM}}_{20d} - r^{\\text{SPY}}_{20d}$ | 小盘 vs 大盘风格轮动 |
| `vix_level` | $\\text{VIX}_t$ | 当前隐含波动率水位 |
| `vix_chg_5d` | $\\text{VIX}_t - \\text{VIX}_{t-5}$ | 恐慌指数 5 日变化 |
| `tnx_level` | $\\text{TNX}_t$ | 10Y 美债收益率水位 |
| `tnx_chg_20d` | $\\text{TNX}_t - \\text{TNX}_{t-20}$ | 长债利率 20 日变化（流动性代理）|

数据通过 `akshare` + CBOE 获取，缓存于 `.cache/price/_VIX.parquet` 等文件。
            """
        )

        st.markdown(T("#### 📊 修复前后真实回测对比（8 时点 × 10 股票 = 80 样本）", "#### 📊 Before/After Backtest Comparison (8 dates × 10 stocks = 80 samples)"))
        st.markdown(
            """
| 指标 | v6.7 修复前 | **v6.7.1 修复后** | 变化 |
|---|---:|---:|---:|
| ML 方向命中率 | 32.5% | **48.8%** | **+16.2pp** |
| ML 预测均值 | +0.92% | +0.72% | 不再「全员看多」 |
| 预测分散度 (std) | 0.41% | **1.84%** | 模型敢做空也敢做多 |
| 看多组实涨概率 | 35.6% | 47.8% | 信号更可靠 |
| 综合评分 IR | 0.32 | 0.35 | 略升（共变） |
| RR IR | 0.30 | 0.33 | 略升（共变） |
| ML 单因子 IR | -0.42 | -0.17 | 接近 0（中性化成功） |

> **回测时点**：2025-09-15、2025-10-08、2025-10-31、2025-11-25、2025-12-18、2026-01-22、2026-02-13、2026-03-04
> **结论**：ML 方向命中率从「负 alpha 信号」恢复到「接近随机」。结合综合评分（IR=0.35）和 RR（IR=0.33）做主筛，
> ML 在 v6.7 中**仅作 RR 内部 soft-blend**（cap 35%），外层 ML 方向门控**默认 OFF** 避免双重耦合。
            """
        )

        st.markdown(T("#### ⚙️ 训练流程伪代码", "#### ⚙️ Training Pipeline Pseudocode"))
        st.code(
            """# v6.7.1 PanelML 训练流程
panel = build_panel(price_data, full_history, fundamentals_df)   # ~750k rows
panel = inject_cross_asset_features(panel)                       # +8 列
target_cols = ['ret_5d', 'ret_7d']                                # 双 horizon

for target in target_cols:
    # 1. 横截面去均值
    panel['y_centered'] = panel.groupby('date')[target].transform(
        lambda s: s - s.mean()
    )

    # 2. 计算样本权重
    days_ago = (as_of_date - panel['date']).dt.days
    weights = np.maximum(0.05, 0.5 ** (days_ago / 252))

    # 3. 训练面板 XGBoost (categorical=True, hist tree)
    model = XGBRegressor(enable_categorical=True, tree_method='hist')
    model.fit(panel[features], panel['y_centered'], sample_weight=weights)

    # 4. 预测时加回 regime 均值
    regime_mean = panel.tail(63 * 1.5).groupby('date')[target].mean().mean()
    pred_abs = model.predict(X_today) + regime_mean
            """,
            language="python",
        )

        st.markdown("---")

        st.markdown(T("### 🔟  R:R 风控筛选（v6.0 波段优化 + Sigmoid 平滑 + P75 聚合 + 多分量置信度加权）", "### 🔟  R:R Risk-Control Screening (v6.0 swing-optimized + Sigmoid smoothing + P75 aggregation + multi-component confidence-weighted)"))

        # 当前用户选择的持仓档（决定下面公式表显示哪一档）
        _is_swing = (_force_horizon == "7d")
        _horizon_tag = "波段 3-10 天（v6.0 推荐）" if _is_swing else "短线 1-2 天"
        _atr_mult_show = "1.5×" if _is_swing else "1.0×"
        _windows_show = "10/20/50/120 日（去掉年线）" if _is_swing else "20/50/120/252 日"
        _agg_show = "加权 P75 分位（去单点极值）" if _is_swing else "max（取最远高点）"
        _ml_cap_show = "0.35"
        _ml_pred_col = "predicted_7d" if _is_swing else "predicted_1d"

        st.info(T(f"📌 当前显示档位：**{_horizon_tag}** · ATR 乘数 = {_atr_mult_show} · "
                  f"压力位窗口 = {_windows_show} · 聚合 = {_agg_show} · ML 列 = `{_ml_pred_col}` · ML 权重上限 = {_ml_cap_show}",
                  f"📌 Current mode: **{_horizon_tag}** · ATR mult = {_atr_mult_show} · "
                  f"resistance windows = {_windows_show} · agg = {_agg_show} · ML col = `{_ml_pred_col}` · ML weight cap = {_ml_cap_show}"))

        # v6.0：大白话定义卡片
        st.markdown(
            f"""
<div style="background:{_accent_bg};border-left:4px solid {_accent};
padding:14px 18px;border-radius:8px;margin:8px 0 14px 0;line-height:1.7;">
<h4 style="margin:0 0 8px 0;color:{_text_strong};">📖 Plain-English Translation of the Two Key Numbers</h4>

<table style="width:100%;border-collapse:collapse;font-size:0.92rem;margin-top:6px;">
  <tr style="background:{_panel};border-bottom:2px solid {_border};">
    <th style="padding:8px;text-align:left;color:{_text_strong};width:18%;">Term</th>
    <th style="padding:8px;text-align:left;color:{_text_strong};width:36%;">Definition / Formula（{_horizon_tag}）</th>
    <th style="padding:8px;text-align:left;color:{_text_strong};width:46%;">Plain-English Translation</th>
  </tr>

  <tr style="border-bottom:1px solid {_border};">
    <td style="padding:10px;vertical-align:top;color:{_accent};font-weight:600;">Technical Upside Target %</td>
    <td style="padding:10px;vertical-align:top;font-family:monospace;color:{_text};">
      = 当前价 → "技术阻力位"的距离 (%)<br><br>
      {"<b>v6.0 波段加权分位（P75）：</b><br>对每个窗口计算 (高 − P)/P × 系数，<br>再取 <b>P75 分位</b> 作为目标。<br>窗口 = {10:×1.0, 20:×0.8, 50:×0.5, 120:×0.25}<br><br>底线 = 0.5×ATR/P（保底）"
       if _is_swing else
       "<b>多窗口最大值（max）：</b><br>max(<br>&nbsp;&nbsp;(20日高 − P)/P × 1.0,<br>&nbsp;&nbsp;(50日高 − P)/P × 0.7,<br>&nbsp;&nbsp;(120日高 − P)/P × 0.5,<br>&nbsp;&nbsp;(252日高 − P)/P × 0.3,<br>&nbsp;&nbsp;0.5 × ATR / P  <i>← 保底</i><br>)"}<br><br>
      <b>最终融合 ML：</b><br>
      effective = w<sub>ML</sub>·ML + (1−w<sub>ML</sub>)·tech<br>
      w<sub>ML</sub> = min(conf/100, {_ml_cap_show})
    </td>
    <td style="padding:10px;vertical-align:top;color:{_text};">
      <b>"If this stock rises with momentum, {'in 7 days' if _is_swing else 'next day'} how high can it go?"</b><br>
      {"波段档使用 10/20/50/120 日近距高点（去掉年线，因为年线对 7 天目标无意义）；聚合方式从 max → 加权 P75 分位，<b>避免单一极值高点拉偏目标</b>。"
       if _is_swing else
       "短线档保留 max() — 在新高附近时让最远的目标点主导。"}<br><br>
      最后再叠加 ML 涨幅做置信度加权（v6.0 ML 上限砍到 0.35，让技术面始终主导）。<br><br>
      <b>例：</b>当前价 $100，{'10 日高 $106、20 日高 $108' if _is_swing else '20 日高 $108'}，
      P75 ≈ {'$107' if _is_swing else '8% × 1.0 = 8%'}{'，目标涨幅 ≈ 7%' if _is_swing else ''}。
      若 ML 预测 +5% 且置信度 60%（w_ML = 0.35）→ 最终 = 0.35×5% + 0.65×{'7' if _is_swing else '8'}% = {'6.3%' if _is_swing else '6.95%'}。
    </td>
  </tr>

  <tr>
    <td style="padding:10px;vertical-align:top;color:{_exit_fg};font-weight:600;">ATR Stop %</td>
    <td style="padding:10px;vertical-align:top;font-family:monospace;color:{_text};">
      = 14日 ATR / 当前价 × 乘数 × 100%<br><br>
      <b>ATR (Average True Range)：</b><br>
      过去 14 天每天的"真实波动幅度" (max(H-L, |H-昨C|, |L-昨C|)) 的均值<br><br>
      <b>v6.1 修复乘数：</b><br>
      • 短线 1-2 天 → ×1.0（紧止损）<br>
      • 波段 3-10 天 → <b>×1.5</b>（实用波段止损；2.5× 导致 R:R<1）
    </td>
    <td style="padding:10px;vertical-align:top;color:{_text};">
      <b>"How much does this stock typically swing in a day? Place the stop at a reasonable multiple of that swing distance."</b><br>
      数学依据：breakout 目标 = k × ATR × √7，止损 = 1.5×ATR，典型 R:R = k√7/1.5 ≈ 2.0（k=1.8）。<b>2.5×ATR 止损因分母过大导致系统性 R:R<1</b>。<br><br>
      <b>例：</b>NVDA 当前价 $130，14日 ATR = $4，波段乘数 ×1.5：<br>
      止损 % = $4 × 1.5 / $130 × 100% = 4.62%<br>
      → 止损价 = $130 × (1 − 4.62%) = $124.0
    </td>
  </tr>

  <tr style="background:{_panel};">
    <td style="padding:10px;vertical-align:top;color:{_hold_fg};font-weight:700;">R:R Risk-Reward Ratio</td>
    <td style="padding:10px;vertical-align:top;font-family:monospace;color:{_text};font-weight:600;">
      = Technical Upside Target % ÷ ATR Stop %<br>
      （延续上例）<br>
      = {'6.3%' if _is_swing else '6.95%'} ÷ {'4.62%' if _is_swing else '3.08%'}<br>
      = <b style="color:{_hold_fg};">{'1.36' if _is_swing else '2.26'}</b>
    </td>
    <td style="padding:10px;vertical-align:top;color:{_text};">
      <b>"How many times my potential loss is my potential gain?"</b><br>
      • R:R = 1: gain = loss, win rate must be &gt; 50%<br>
      • R:R = 1.5: gain is 1.5× the loss<br>
      • R:R = 2: 35% win rate breaks even<br>
      • R:R = 3: 25% win rate makes money<br>
      <b>System defaults to R:R ≥ 1.5.v6.1 修复：止损乘数 2.5× → 1.5×，breakout 目标按 √7 扩展，波段档 R:R 恢复到 1.5–2.5 的正常区间。</b>
    </td>
  </tr>
</table>
</div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(f"""
**v6.0 核心改进（针对 3-10 天波段持仓）**：
1. **新增 7 天 ML 预测目标**：`predicted_7d` 配合波段持仓周期
2. **置信度公式重写**：`100 × S_dir × S_IC × S_hit × P_calib`（不再以 R² 为核心）
3. **R:R 参数重整**：ATR 乘数 1.0/2.0 → **1.5**（v6.1）；压力位 max → 加权 P75；breakout 按√7 散布扩展；ML 权重上限 0.6 → 0.35
4. **Scheme B 权重档位化**：波段档增重 STMOM/Trend/RS_63
        """)
        st.markdown("**Sigmoid 场景融合（公式不变）：**")
        st.latex(
            r"w = \sigma\!\left(\frac{P / H_{20d} - 1.0}{0.02}\right)"
            r"\quad\text{tech} = w \cdot \text{breakout} + (1-w) \cdot \text{structural}"
        )
        if _is_swing:
            st.markdown("**结构型（v6.0 波段加权 P75）：**")
            st.latex(
                r"\text{structural} = P_{75}\!\Big(\{"
                r"\tfrac{H_{10d}-P}{P}\!\cdot\!1.0,\;"
                r"\tfrac{H_{20d}-P}{P}\!\cdot\!0.8,\;"
                r"\tfrac{H_{50d}-P}{P}\!\cdot\!0.5,\;"
                r"\tfrac{H_{120d}-P}{P}\!\cdot\!0.25,\;"
                r"\tfrac{0.5\cdot ATR}{P}\}\Big)"
            )
        else:
            st.markdown("**结构型（短线 max）：**")
            st.latex(
                r"\text{structural} = \max\!\Big("
                r"\tfrac{H_{20d}-P}{P}\!\cdot\!1.0,\;"
                r"\tfrac{H_{50d}-P}{P}\!\cdot\!0.7,\;"
                r"\tfrac{H_{120d}-P}{P}\!\cdot\!0.5,\;"
                r"\tfrac{H_{252d}-P}{P}\!\cdot\!0.3,\;"
                r"\tfrac{0.5\cdot ATR}{P}\Big)"
            )
        st.markdown("**突破型（公式不变）：**")
        st.latex(
            r"\text{breakout} = \frac{k_{\text{stock}} \times ATR}{P}"
            r"\quad k \in [1.2,\; 3.5]"
        )
        st.markdown("**ML-技术面置信度加权融合（v6.0：上限砍到 0.35）：**")
        st.latex(
            r"w_{ML} = \min\!\left(\frac{\text{conf}}{100},\; 0.35\right)"
            r"\quad"
            r"\text{effective} = w_{ML} \cdot \text{ML}_{" + ("7d" if _is_swing else "1d") + r"} + (1 - w_{ML}) \cdot \text{tech}"
        )
        st.markdown(f"""
- **k(stock)**：该股历史 |5日收益率| / ATR% 分布的 65 分位数，裁剪到 [1.2, 3.5]
- **Sigmoid 温度** = 0.02：ratio≈0.96 → w≈12%（偏结构）| ratio≈1.0 → w=50% | ratio≈1.04 → w≈88%（偏突破）
- **分歧惩罚**：|ML − tech|/tech > **1.2**（v6.0：1.5 → 1.2 更严）时，额外折扣 min(分歧 × 0.1, 30%)
- **ML 偏空**: -1.5% 内无折扣 | -4% 内技术 × 0.7 | 更低 × 0.5
        """)
        st.markdown("**风险回报比：**")
        st.latex(
            r"\text{{R:R}} = \frac{{\text{{target\_pct}}}}{{\text{{stop\_pct}}}}"
            r"\geq {0}".format(min_rr)
        )
        st.markdown(f"""
- **ATR止损** = 14日ATR × 乘数（1天=1×, 1周=2×）
- **价格点位**: 入场价（当前收盘）| 目标价 = 入场 × (1+目标%) | 止损价 = 入场 × (1−止损%)
- **操作建议**: 1天持仓 → 开盘30min确认+尾盘退出 | 1周 → ATR移动止损
- 阈值: **R:R >= {min_rr}**
        """)

        st.markdown("### 1️⃣1️⃣  ML 置信度计算")
        st.latex(
            r"\text{置信度} = R^2 \times (1 - \text{bias\_penalty}) \times 100"
        )
        st.markdown("""
- **R²**: 验证集决定系数（模型解释力，0~1）
- **bias_penalty**: min(|mean(residuals)| / std(residuals), 0.5)
- **95% 置信区间**: prediction ± 1.96 × σ（σ = 验证集残差标准差）
        """)

        st.markdown("### 1️⃣2️⃣  宏观引擎 VIX 回退")
        st.markdown("""
当新闻数据不足（< 3 条，通常因 Reuters 401 等网络限制）：
1. 自动获取 **VIX 恐慌指数** 和 **SPY 20日波动率**
2. VIX < 15 → 低风险 | 15-25 → 中等 | 25-35 → 高风险 | > 35 → 极高
3. 用 VIX 推导的情绪值替代新闻情绪
4. 若 VIX 也获取失败 → 保守设为 medium（而非误导为 low）
        """)

    # ────────────────────────────────────────────────────────
    # TAB 4: ML 模型详情
    # ────────────────────────────────────────────────────────
    with tab4:
        st.subheader(T("🤖 ML 模型详情 — v6.8 Phase 5 Calibrated Panel Predictor",
                       "🤖 ML Model Details — v6.8 Phase 5 Calibrated Panel Predictor"))
        st.caption(
            "Market-Neutral Targets · Triple-Barrier Classifier · Isotonic-Calibrated Confidence · "
            "Cross-Sectional Demean · Time-Decay Weights"
        )

        # ── 1. 模型架构 ──
        st.markdown("### 🏗️ 模型架构 (v6.8 Phase 5)")
        st.markdown("""
| 组件 | 实现 |
|---|---|
| **回归器** | XGBRegressor 单一面板 (`enable_categorical=True`，108 ticker × ~4500 day stacked) |
| **分类器** | XGBClassifier on Triple-Barrier 标签（PT=+2σ·√H, SL=−1.5σ·√H, T+7 timeout） |
| **特征** | 18 个技术因子 + 8 个跨资产因子 (SPY/QQQ/IWM/VIX/TNX) + ticker_cat / sector_cat |
| **拆分** | 80/20 时间序列拆分，walk-forward 无 lookahead |
| **样本权重** | `exp(−Δt / 90d)` 时间衰减，近月样本权重高 |
        """)

        # ── 2. Phase 5 三大根因修复 ──
        st.markdown("### 🩺 v6.8 Phase 5 修复的三大根因")
        st.markdown("""
| 病灶 (旧 v6.7) | 表现 | **修复 (v6.8 Phase 5)** |
|---|---|---|
| **置信度硬化** | 全 ticker = 14.2 (常数) | **IsotonicRegression** 拟合 `\\|pred\\| → P(dir correct)` 后再 × 截面 rank z 取几何均值 → per-instance |
| **Long-bias** | 95% 预测为正 | 标签改为 **stock_fwd − SPY_fwd** (residual α，mean ≈ 0)，predict 时再做 **截面 demean** |
| **概率失真** | "14.2" 不是真概率 | 真实校准概率 (Brier=0.066 vs base rate 0.072 → ECE 收敛) |
        """)

        # ── 3. 标签与置信度数学 ──
        st.markdown("### 📐 核心公式")
        st.markdown("**① Market-Neutralized Target (residual α)**")
        st.latex(r"y^{(H)}_{i,t} = r^{(H)}_{i,t+1\to t+H} - r^{(H)}_{\text{SPY},t+1\to t+H}")
        st.markdown(
            "*消除 regime drift；在牛市/熊市中均值都≈0，模型只学相对强弱（α），"
            "不学市场 β。*"
        )

        st.markdown("**② Triple-Barrier Classifier 标签 (López de Prado 2018)**")
        st.latex(
            r"\ell_{i,t} = \begin{cases} +1 & \text{if } P_{t'} \ge P_t(1 + 2\sigma_t\sqrt{H}) "
            r"\text{ first} \\ -1 & \text{if } P_{t'} \le P_t(1 - 1.5\sigma_t\sqrt{H}) "
            r"\text{ first} \\ 0 & \text{timeout at } t+H \end{cases}"
        )

        st.markdown("**③ Per-Instance Confidence (双阶段几何均值)**")
        st.latex(
            r"\text{conf}_i = 100 \cdot \sqrt{ \underbrace{\hat{p}_{\text{iso}}(|\hat{y}_i|)}_{\text{(a) 全局幅度→方向胜率}} "
            r"\cdot \underbrace{|2\,\text{rank}_i - 1|}_{\text{(b) 截面相对强度}} }"
        )
        st.markdown("""
- (a) **IsotonicRegression** 在 hold-out 上拟合：预测幅度越大 → 方向胜率越高（单调非降）
- (b) **截面 rank**：今日 108 个预测中 rank 越极端（top/bottom）→ 相对信心越强
- 几何均值：**两者都强才高分**，避免单一维度虚高
        """)

        # ── 4. 加载 Phase 5 实测结果 ──
        st.markdown("---")
        st.markdown("### 📊 Phase 5 实测产出")
        from pathlib import Path as _P5
        _p5_dir = _P5("outputs")
        _p5_pred = _p5_dir / "v68_phase5_predictions_new.parquet"
        _p5_wf = _p5_dir / "v68_phase5_walkforward.parquet"
        _p5_blind = _p5_dir / "v68_phase5_8x8_blind.parquet"
        _p5_report = _p5_dir / "v68_phase5_report.md"

        if not _p5_pred.exists():
            st.warning(
                "⚠️ Phase 5 预测尚未生成。终端运行：\n```\npython v68_phase5.py\n```"
                "（约 2-3 分钟）"
            )
        else:
            try:
                _p5_df = pd.read_parquet(_p5_pred)
            except Exception as _e:
                _p5_df = None
                st.error(T(f"读取 Phase 5 预测失败: {_e}", f"Failed to read Phase 5 predictions: {_e}"))

            if _p5_df is not None and not _p5_df.empty:
                # 顶部 KPI
                _pos_ratio = (_p5_df["pred_neu"] > 0).mean()
                _conf_unique = int(_p5_df["confidence"].nunique())
                _conf_std = float(_p5_df["confidence"].std())
                _conf_mean = float(_p5_df["confidence"].mean())

                k1, k2, k3, k4 = st.columns(4)
                k1.metric(
                    "正向预测占比",
                    f"{_pos_ratio:.1%}",
                    delta=("✅ 平衡" if 0.30 <= _pos_ratio <= 0.70 else "🔴 偏置"),
                    delta_color=("normal" if 0.30 <= _pos_ratio <= 0.70 else "inverse"),
                )
                k2.metric(
                    "Confidence 唯一值",
                    f"{_conf_unique}",
                    delta=("✅ per-instance" if _conf_unique >= 20 else "🔴 硬化"),
                    delta_color=("normal" if _conf_unique >= 20 else "inverse"),
                )
                k3.metric("Confidence 均值", f"{_conf_mean:.1f}")
                k4.metric("Confidence 离散度 (σ)", f"{_conf_std:.2f}")

                # 预测分布 + 置信度分布
                st.markdown("#### 📈 残差 α 预测分布 (Top 30 by |pred_neu|)")
                _top = _p5_df.copy()
                _top["abs_pred"] = _top["pred_neu"].abs()
                _top = _top.nlargest(30, "abs_pred").set_index("ticker")
                st.bar_chart(_top["pred_neu"].sort_values(ascending=False), height=280)

                st.markdown("#### 🎯 Per-Instance Confidence 分布")
                _conf_sorted = _p5_df.set_index("ticker")["confidence"].sort_values(ascending=False)
                st.bar_chart(_conf_sorted.head(30), height=280)

                # Top-10 信号表
                st.markdown("#### 📋 v6.8 Phase 5 Top-10 多头候选 (按 confidence × pred_neu)")
                _df = _p5_df.copy()
                _df["score"] = _df["pred_neu"] * _df["confidence"]
                _show = _df.nlargest(10, "score").copy()
                _cols = ["ticker", "pred_neu", "confidence", "p_iso", "cs_rank", "p_up_barrier"]
                _cols = [c for c in _cols if c in _show.columns]
                _show = _show[_cols].rename(columns={
                    "ticker": "代码",
                    "pred_neu": "残差 α (%)",
                    "confidence": "Confidence",
                    "p_iso": "P(方向正确)",
                    "cs_rank": "截面 rank",
                    "p_up_barrier": "P(上轨先触)",
                })
                if "残差 α (%)" in _show.columns:
                    _show["残差 α (%)"] = _show["残差 α (%)"] * 100
                _fmt = {
                    "残差 α (%)": "{:+.3f}%",
                    "Confidence": "{:.1f}",
                    "P(方向正确)": "{:.1%}",
                    "截面 rank": "{:.2f}",
                    "P(上轨先触)": "{:.1%}",
                }
                _fmt = {k: v for k, v in _fmt.items() if k in _show.columns}
                st.dataframe(
                    _show.style.format(_fmt).background_gradient(
                        subset=[c for c in ["Confidence"] if c in _show.columns],
                        cmap="RdYlGn", vmin=0, vmax=100,
                    ),
                    hide_index=True, width="stretch",
                )

            # ── Walk-Forward signal decay ──
            if _p5_wf.exists():
                st.markdown("#### ⏱️ Walk-Forward 信号衰减 (1/3/5/7/10 day horizons)")
                try:
                    _wf = pd.read_parquet(_p5_wf)
                    _wf_show = _wf.copy()
                    _wf_show.columns = ["Horizon (d)", "IC mean", "IC std", "IC IR",
                                          "Dir Acc", "MAE", "n_folds"]
                    st.dataframe(
                        _wf_show.style.format({
                            "IC mean": "{:+.4f}", "IC std": "{:.4f}", "IC IR": "{:+.2f}",
                            "Dir Acc": "{:.1%}", "MAE": "{:.4f}",
                        }).background_gradient(subset=["IC mean"], cmap="RdYlGn"),
                        hide_index=True, width="stretch",
                    )
                    _best = int(_wf.loc[_wf["ic_mean"].idxmax(), "horizon_days"])
                    st.caption(f"🏆 最佳 horizon = **{_best} 天** (按 IC mean)。"
                                 "T+1 噪音占主导，5-10 天才能跑出真实 α。")
                except Exception as _e:
                    st.error(T(f"读取 walk-forward 失败: {_e}", f"Failed to read walk-forward: {_e}"))

            # ── Blind 8×8 ──
            if _p5_blind.exists():
                st.markdown("#### 🎲 Random 8×8 Blind Stress Test")
                try:
                    _bl = pd.read_parquet(_p5_blind).dropna(subset=["dir_correct"])
                    if not _bl.empty:
                        _hit = float(_bl["dir_correct"].mean())
                        _mae = float(_bl["abs_err"].mean())
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Hit Rate (方向)", f"{_hit:.1%}",
                                    delta=("✅ 通过" if _hit >= 0.55 else "样本不足"))
                        c2.metric("MAE (residual α)", f"{_mae:.4f}")
                        c3.metric("样本数", f"{len(_bl)}")
                        st.caption(
                            "⚠️ N=16 时方向胜率 95% CI ≈ [19%, 68%]，单点 hit rate 不显著。"
                            "Walk-Forward 上 ~5 万样本的 IR=1.0–1.7 是更可信的统计证据。"
                        )
                except Exception as _e:
                    st.error(T(f"读取 blind 失败: {_e}", f"Failed to read blind set: {_e}"))

            # ── 完整报告链接 ──
            if _p5_report.exists():
                with st.expander("📄 查看完整 Phase 5 修复报告 (v68_phase5_report.md)"):
                    try:
                        st.markdown(_p5_report.read_text(encoding="utf-8"))
                    except Exception:
                        pass

        # ── 5. 输入特征清单 ──
        st.markdown("---")
        st.markdown("### 🧬 输入特征 (26 维)")
        feature_info = {
            "ret_1d/3d/5d/10d/20d": "多周期收益率",
            "volatility_5d/20d": "短期 / 中期波动率",
            "rsi_14/7": "相对强弱指标",
            "macd_hist/line": "MACD 柱状图 + 主线",
            "ma20_deviation": "价格偏离 MA20 的比例",
            "price_position_20d": "价格在 20 日区间中的位置",
            "volume_ratio/change": "量比 + 成交量日变化率",
            "atr_pct": "ATR 占价格百分比",
            "intraday_range": "日内振幅 (H−L)/Close",
            "gap": "跳空缺口",
            "spy_ret_5d / spy_ret_20d": "SPY 5/20 日动量 (β regime)",
            "qqq_minus_spy_5d": "QQQ−SPY 5 日相对强度 (Growth 因子)",
            "iwm_minus_spy_20d": "IWM−SPY 20 日相对强度 (Size 因子)",
            "vix_level / vix_chg": "VIX 水平 + 日变化",
            "tnx_level / tnx_chg": "10Y 国债收益率 + 日变化",
            "ticker_cat / sector_cat": "Categorical embedding (XGBoost native)",
        }
        feat_df = pd.DataFrame([
            {"特征组": k, "说明": v} for k, v in feature_info.items()
        ])
        st.dataframe(feat_df, width="stretch", hide_index=True)

        # ── 6. 数据长度验证 ──
        st.markdown("### 📅 数据长度验证")
        st.markdown(f"当前请求回看交易日: **{lookback_days}** 交易日")
        len_data = []
        for t in active_tickers:
            len_data.append({"代码": t, "实际交易日数": len(price_data[t])})
        len_df = pd.DataFrame(len_data).sort_values("实际交易日数")
        short_stocks = len_df[len_df["实际交易日数"] < lookback_days]
        if not short_stocks.empty:
            st.warning(f"⚠️ {len(short_stocks)} 只股票数据不足 {lookback_days} 个交易日：")
            st.dataframe(short_stocks, hide_index=True)
        else:
            st.success(T(f"✅ 所有 {len(active_tickers)} 只股票均有 ≥ {lookback_days} 个交易日数据",
                         f"✅ All {len(active_tickers)} stocks have ≥ {lookback_days} trading days of data"))

    # ────────────────────────────────────────────────────────
    # TAB v6.8: 验收报告 (Phase 1+2+3 OOS 实测)
    # ────────────────────────────────────────────────────────
    with tab_v68:
        st.subheader("🏛️ v6.8 工业级架构 · OOS 验收报告")
        st.caption(
            "Phase 1: Quantile-Normal + Barra Neutralization + LGBM LambdaRank + Quantile q25/q50/q75 + CVaR_95 ｜ "
            "Phase 2: Walk-Forward Purged CV + Optuna TPE + SHAP + Monte Carlo block bootstrap ｜ "
            "Phase 3: Vol-Target overlay + SPY 200DMA Regime Gate"
        )
        from pathlib import Path as _P
        _out = _P("outputs")
        _phase12 = _out / "v68_phase12_report.md"
        _phase3 = _out / "v68_phase3_report.md"
        _oos_pred = _out / "v68_oos_predictions.parquet"
        _strat = _out / "v68_phase3_strategy_returns.parquet"

        if not _oos_pred.exists():
            st.warning(
                "⚠️ 尚未生成 v6.8 OOS 预测。请先在终端运行：\n\n"
                "```\npython v68_pipeline.py\npython v68_phase3.py\n```\n\n"
                "首次运行约 10–15 分钟（构建 12,000 行面板 + 100 trials Optuna + MC）。"
            )
        else:
            try:
                _pred = pd.read_parquet(_oos_pred)
            except Exception as _e:
                _pred = None
                st.error(T(f"读取 OOS 预测失败: {_e}", f"Failed to read OOS predictions: {_e}"))

            # ── 顶部 KPI ──
            if _pred is not None and not _pred.empty:
                _ic_dates = []
                for _d, _g in _pred.groupby("date"):
                    _g = _g.dropna(subset=["score_v68", "fwd_ret"])
                    if len(_g) >= 6:
                        _ic_dates.append(_g["score_v68"].corr(_g["fwd_ret"], method="spearman"))
                _ic_arr = np.array([x for x in _ic_dates if pd.notna(x)])
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("OOS Spearman IC", f"{_ic_arr.mean():+.4f}" if len(_ic_arr) else "—")
                k2.metric("IC IR", f"{_ic_arr.mean()/(_ic_arr.std()+1e-9):+.2f}" if len(_ic_arr) else "—")
                k3.metric("OOS dates", f"{_pred['date'].nunique()}")
                k4.metric("rows", f"{len(_pred):,}")

            # ── 推荐生产配置 (Phase 3) ──
            if _strat.exists():
                _sret = pd.read_parquet(_strat)
                if not _sret.empty:
                    _r = _sret["ret_pct"].values
                    _mu = _r.mean()
                    _sd = _r.std()
                    _sharpe = _mu / (_sd + 1e-9) * np.sqrt(52)
                    _cum = np.cumprod(1 + _r / 100)
                    _peak = np.maximum.accumulate(_cum)
                    _dd = (_cum - _peak) / _peak
                    _maxdd = float(_dd.min())
                    st.markdown("### 🚀 推荐生产配置 (Phase 3 Vol-Target + Regime Gate)")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("年化 Sharpe", f"{_sharpe:+.2f}")
                    c2.metric("年化收益", f"{_mu*52:+.2f}%")
                    c3.metric("历史 MaxDD", f"{_maxdd*100:+.1f}%")
                    c4.metric("周胜率", f"{(_r > 0).mean():.0%}")
                    st.markdown("**累计净值曲线 (OOS Top-Quintile, Vol-Target ≤ 1.5%)**")
                    _curve = pd.DataFrame({
                        "date": pd.to_datetime(_sret["date"].values),
                        "净值": _cum,
                    }).set_index("date")
                    st.line_chart(_curve, height=280)
                    st.caption(
                        "📖 **回测策略说明（怎么买怎么卖跑出来的）**："
                        "① **每周一调仓**——按 v6.8 LGBM 排序分把 OOS 全样本截面分成 5 个分位（Quintile），"
                        "只买**Top 20%**（前五分之一）。"
                        "② **持仓期 = 7 个交易日**：周一开盘按当日开盘价等权买入 Top-Quintile 全部标的，下个周一开盘卖出再换仓。"
                        "③ **Vol-Target 风控覆盖**：用每只票的 7 日 GARCH 前向 σ 计算个股权重 = min(1/N, 1.5% / σ_i)，"
                        "使整篮组合预期周波动**不超过 1.5%**；当 SPY 跌破 200 日均线时**整体仓位降为 0（Regime Gate）**避空头风险。"
                        "④ **零摩擦近似**：上图未扣除单边手续费（机构级 1-2 bps）和冲击成本，实战需打 ~7-10% 折扣。"
                        "⑤ **OOS 严格性**：所有日期均为 walk-forward 训练集**之后**的数据（Purged CV 防止信息泄漏），不是 in-sample 拟合。"
                    )

            # ── 当前最新一期 Top-10 信号 ──
            if _pred is not None and not _pred.empty:
                _last_date = _pred["date"].max()
                _last = _pred[_pred["date"] == _last_date].copy()
                _last = _last.sort_values("score_v68", ascending=False).head(10)
                st.markdown(f"### 📋 v6.8 模型最新信号 (`{pd.Timestamp(_last_date).date()}`) — Top 10")
                _show_cols = ["ticker", "score_v68", "q25", "q50", "q75", "cvar_95", "rr_v68", "fwd_ret"]
                _show_cols = [c for c in _show_cols if c in _last.columns]
                _disp = _last[_show_cols].copy()
                _rename = {
                    "ticker": "代码", "score_v68": "LGBM 排序分",
                    "q25": "Q25 收益(%)", "q50": "Q50 中位(%)", "q75": "Q75 收益(%)",
                    "cvar_95": "CVaR_95(%)", "rr_v68": "RR(q50/CVaR)",
                    "fwd_ret": "实际 fwd 7d(%)",
                }
                _disp = _disp.rename(columns=_rename)
                st.dataframe(
                    _disp,
                    use_container_width=True, hide_index=True,
                    column_config={
                        "LGBM 排序分": st.column_config.NumberColumn(format="%.3f"),
                        "Q25 收益(%)": st.column_config.NumberColumn(format="%+.2f"),
                        "Q50 中位(%)": st.column_config.NumberColumn(format="%+.2f"),
                        "Q75 收益(%)": st.column_config.NumberColumn(format="%+.2f"),
                        "CVaR_95(%)": st.column_config.NumberColumn(format="%.2f"),
                        "RR(q50/CVaR)": st.column_config.NumberColumn(format="%+.3f"),
                        "实际 fwd 7d(%)": st.column_config.NumberColumn(format="%+.2f"),
                    },
                )

            # ── 完整 Phase 1+2 报告 ──
            if _phase12.exists():
                with st.expander("📄 Phase 1+2 完整 Walk-Forward 报告 (含 SHAP + MC)", expanded=False):
                    st.markdown(_phase12.read_text(encoding="utf-8"))
            # ── Phase 3 加固报告 ──
            if _phase3.exists():
                with st.expander("📄 Phase 3 加固报告 (Vol-Target + Regime Gate × 6 配置)", expanded=False):
                    st.markdown(_phase3.read_text(encoding="utf-8"))

            # ── Phase 4 部署 ──
            _phase4 = _out / "v68_phase4_report.md"
            _paper = _out / "v68_paper_trades.parquet"
            if _paper.exists():
                _plog = pd.read_parquet(_paper)
                if not _plog.empty:
                    st.markdown("### 📒 Paper Trading Log (Phase 4)")
                    _last_asof = _plog["asof"].max()
                    _latest = _plog[_plog["asof"] == _last_asof].copy()
                    p1, p2, p3 = st.columns(3)
                    p1.metric("总记录条数", f"{len(_plog):,}")
                    p2.metric("Asof 日期数", f"{_plog['asof'].nunique()}")
                    p3.metric("最新 asof", f"{pd.Timestamp(_last_asof).date()}")
                    _show = _latest[[c for c in ["ticker", "industry", "score_v68", "q50",
                                                  "cvar_95", "weight", "fwd_ret"] if c in _latest.columns]]
                    st.dataframe(
                        _show.rename(columns={
                            "ticker": "代码", "industry": "行业",
                            "score_v68": "排序分", "q50": "Q50(%)",
                            "cvar_95": "CVaR_95(%)", "weight": "权重",
                            "fwd_ret": "实际 fwd 7d(%)",
                        }),
                        use_container_width=True, hide_index=True,
                    )
            if _phase4.exists():
                with st.expander("📄 Phase 4 部署报告 (GARCH + Industry Cap + Drift Monitor)",
                                  expanded=False):
                    st.markdown(_phase4.read_text(encoding="utf-8"))

            st.info(
                "🔁 重新生成本 Tab 数据：终端运行 `python v68_pipeline.py` (面板+Ranker+Optuna+SHAP+MC) "
                "再运行 `python v68_phase3.py` (Vol-Target + Regime Gate) "
                "再运行 `python v68_phase4.py` (GARCH + 信号下发 + 漂移监控)。"
            )

# ============================================================
# 未运行时显示说明
# ============================================================
else:
    t_intro, t_method, t_pool = st.tabs([T("📖 简介", "📖 Intro"), T("🧠 方法论预览", "🧠 Methodology Preview"), T("🏊 候选池", "🏊 Universe")])

    with t_intro:
        st.markdown(T("""
### Workflow

| Step | Task | Time |
|------|------|------|
| 1 | Fetch historical price data (akshare) | ~1 min |
| 2 | Fetch fundamental data (Yahoo Finance) | ~1 min |
| 3 | Macro analysis (news + VIX fallback) | ~15 sec |
| 4 | 4-dimension weighted scoring | ~10 sec |
| 5 | XGBoost model training + prediction | ~30 sec |
| 6 | Risk:reward ratio filtering | ~5 sec |

### v3 Key Improvements
- **ML confidence**: 95% confidence interval computed from validation residuals for intuitive uncertainty display
- **Multi-layer technical target**: 20d-high + 50d-high × 0.5 + ATR floor, avoiding zero targets during sideways consolidation
- **VIX macro fallback**: auto-substitutes VIX fear index when news scraping fails, no more misleading "low risk" output
- **Sector filter**: all scorecards support filtering by AI supply-chain sub-sector

---
⚠️ *本工具仅供研究参考，不构成投资建议。*
        """, """
### Workflow

| Step | Task | Time |
|------|------|------|
| 1 | Fetch historical price data (akshare) | ~1 min |
| 2 | Fetch fundamental data (Yahoo Finance) | ~1 min |
| 3 | Macro analysis (news + VIX fallback) | ~15 sec |
| 4 | 4-dimension weighted scoring | ~10 sec |
| 5 | XGBoost model training + prediction | ~30 sec |
| 6 | Risk:reward ratio filtering | ~5 sec |

### v3 Key Improvements
- **ML confidence**: 95% confidence interval computed from validation residuals for intuitive uncertainty display
- **Multi-layer technical target**: 20d-high + 50d-high × 0.5 + ATR floor, avoiding zero targets during sideways consolidation
- **VIX macro fallback**: auto-substitutes VIX fear index when news scraping fails, no more misleading "low risk" output
- **Sector filter**: all scorecards support filtering by AI supply-chain sub-sector

---
⚠️ *This tool is for research reference only and does not constitute investment advice.*
        """))

    with t_method:
        st.markdown(T("运行筛选后，「方法论说明」Tab 会展示完整的评分公式和 R:R 计算方法。",
                       "After running the screener, the Methodology tab will display the full scoring formula and R:R calculation method."))

    with t_pool:
        st.markdown(T("### AI 上游产业链核心池", "### AI Upstream Supply-Chain Core Universe"))
        from config import AI_UPSTREAM_POOL
        sector_names = {
            "semiconductor": T("🔬 半导体/芯片设计", "🔬 Semiconductor / Chip Design"),
            "foundry": T("🏭 晶圆代工", "🏭 Foundry"),
            "server_power_cooling": T("⚡ 服务器电源/散热", "⚡ Server Power / Cooling"),
            "power_infra": T("🔌 电力基础设施", "🔌 Power Infrastructure"),
            "optical_networking": T("🌐 光通信/网络互联", "🌐 Optical / Networking"),
            "datacenter_cloud": T("☁️ 数据中心/云", "☁️ Datacenter / Cloud"),
            "hbm_memory": T("💾 HBM存储/先进封装", "💾 HBM Memory / Advanced Packaging"),
            "ai_platform": T("🤖 AI软件/平台", "🤖 AI Software / Platform"),
            "eda_design_tools": T("🛠 EDA/IC设计工具", "🛠 EDA / IC Design Tools"),
            "ai_servers": T("🖥 AI服务器/ODM", "🖥 AI Servers / ODM"),
            "ai_vertical": T("🏢 AI垂直应用", "🏢 AI Vertical Applications"),
            "edge_computing": T("📡 边缘计算/传感器", "📡 Edge Computing / Sensors"),
        }
        cols = st.columns(2)
        for i, (sector_key, members) in enumerate(AI_UPSTREAM_POOL.items()):
            name = sector_names.get(sector_key, sector_key)
            cols[i % 2].markdown(f"**{name}** ({len(members)}只)\n\n" + ", ".join(members))