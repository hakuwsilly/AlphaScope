import pathlib

app = pathlib.Path(__file__).resolve().parent.parent / "streamlit_app.py"
lines = app.read_text(encoding="utf-8").splitlines(keepends=True)

start_idx = None
end_idx = None
for i, line in enumerate(lines):
    if start_idx is None and line.strip().startswith('st.markdown("**\u7a81\u7834\u578b**'):
        start_idx = i
    if '\u0037\ufe0f\u20e3 ML' in line:
        end_idx = i
        break

print(f"Replacing lines {start_idx+1} through {end_idx} (before line {end_idx+1})")

replacement_lines = [
    '        st.markdown("**\u7a81\u7834\u578b**\uff08\u65b0\u9ad8\u9644\u8fd1\uff09\uff1a")\n',
    '        st.latex(\n',
    '            r"\\text{breakout} = \\frac{k_{\\text{stock}} \\times ATR}{P}"\n',
    '            r"\\quad k \\in [1.2,\\; 3.5]"\n',
    '        )\n',
    '        st.markdown(f"""\n',
    '- **k(stock)**\uff1a\u8be5\u80a1\u5386\u53f2 |5\u65e5\u6536\u76ca\u7387| / ATR% \u5206\u5e03\u7684 65 \u5206\u4f4d\u6570\uff0c\u88c1\u526a\u5230 [1.2, 3.5]\n',
    '- **Sigmoid \u6e29\u5ea6** = 0.02: ratio < 0.98 \u504f\u7ed3\u6784 | ratio > 1.02 \u504f\u7a81\u7834 | \u4e2d\u95f4\u5e73\u6ed1\u8fc7\u6e21\n',
    '        """)\n',
    '        st.markdown("**\u7f6e\u4fe1\u5ea6\u52a0\u6743\u878d\u5408\uff08\u66ff\u4ee3\u65e7\u7248 max \u4e50\u89c2\u504f\u8bef\uff09\uff1a**")\n',
    '        st.latex(\n',
    '            r"w_{ML} = \\min\\!\\left(\\frac{\\text{conf}}{100},\\; 0.6\\right)"\n',
    '        )\n',
    '        st.latex(\n',
    '            r"\\text{effective} = w_{ML} \\cdot \\text{ML} + (1 - w_{ML}) \\cdot \\text{tech}"\n',
    '        )\n',
    '        st.markdown("""\n',
    '- **\u5206\u6b67\u60e9\u7f5a**: \u82e5 |ML - tech| / tech > 1.5, \u989d\u5916\u6298\u6263 min(\u5206\u6b67 x 0.1, 30%)\n',
    '- **ML \u504f\u7a7a**: -1.5% \u5185\u65e0\u6298\u6263 | -4% \u5185\u6280\u672f x 0.7 | \u66f4\u4f4e x 0.5\n',
    '        """)\n',
    '        st.markdown("**\u98ce\u9669\u56de\u62a5\u6bd4\uff1a**")\n',
    '        st.latex(\n',
    '            r"R\\!:\\!R = \\frac{\\text{target\\_pct}}{\\text{stop\\_pct}}"\n',
    '        )\n',
    '        st.markdown(f"""\n',
    '- **ATR\u6b62\u635f** = 14\u65e5ATR x \u4e58\u6570\uff081\u5929=1x, 1\u5468=2x\uff09\n',
    '- **\u4ef7\u683c\u70b9\u4f4d**: \u5165\u573a\u4ef7(\u5f53\u524d\u6536\u76d8) | \u76ee\u6807\u4ef7 = \u5165\u573a x (1+\u76ee\u6807%) | \u6b62\u635f\u4ef7 = \u5165\u573a x (1-\u6b62\u635f%)\n',
    '- **\u64cd\u4f5c\u5efa\u8bae**: 1\u5929\u6301\u4ed3 -> \u5f00\u76d830min\u786e\u8ba4+\u5c3e\u76d8\u9000\u51fa | 1\u5468 -> ATR\u79fb\u52a8\u6b62\u635f\n',
    '- \u9608\u503c: **R:R >= {min_rr}**\n',
    '        """)\n',
    '\n',
]

lines[start_idx:end_idx] = replacement_lines
app.write_text("".join(lines), encoding="utf-8")
print(f"OK - wrote {len(replacement_lines)} replacement lines")
import pathlib: replace ALL corrupted content between breakout section and ML section."""
import pathlib

app = pathlib.Path(__file__).resolve().parent.parent / "streamlit_app.py"
lines = app.read_text(encoding="utf-8").splitlines(keepends=True)

# Find the FIRST occurrence of breakout marker (line 895 area)
start_idx = None
end_idx = None
for i, line in enumerate(lines):
    if start_idx is None and '**突破型**' in line and 'st.markdown' in line:
        start_idx = i
    if '7️⃣ ML 置信度计算' in line:
        end_idx = i
        break

if start_idx is None or end_idx is None:
    print(f"ERROR: Could not find markers. start={start_idx}, end={end_idx}")
    raise SystemExit(1)

print(f"Replacing lines {start_idx+1} through {end_idx} (before line {end_idx+1})")

replacement_lines = [
    '        st.markdown("**突破型**（新高附近）：")\n',
    '        st.latex(\n',
    '            r"\\text{breakout} = \\frac{k_{\\text{stock}} \\times ATR}{P}"\n',
    '            r"\\quad k \\in [1.2,\\; 3.5]"\n',
    '        )\n',
    '        st.markdown(f"""\n',
    '- **k(stock)**：该股历史 |5日收益率| / ATR% 分布的 65 分位数，裁剪到 [1.2, 3.5]\n',
    '- **Sigmoid 温度** = 0.02: ratio < 0.98 偏结构 | ratio > 1.02 偏突破 | 中间平滑过渡\n',
    '        """)\n',
    '        st.markdown("**置信度加权融合（替代旧版 max 乐观偏误）：**")\n',
    '        st.latex(\n',
    '            r"w_{ML} = \\min\\!\\left(\\frac{\\text{conf}}{100},\\; 0.6\\right)"\n',
    '        )\n',
    '        st.latex(\n',
    '            r"\\text{effective} = w_{ML} \\cdot \\text{ML} + (1 - w_{ML}) \\cdot \\text{tech}"\n',
    '        )\n',
    '        st.markdown("""\n',
    '- **分歧惩罚**: 若 |ML - tech| / tech > 1.5, 额外折扣 min(分歧 x 0.1, 30%)\n',
    '- **ML 偏空**: -1.5% 内无折扣 | -4% 内技术 x 0.7 | 更低 x 0.5\n',
    '        """)\n',
    '        st.markdown("**风险回报比：**")\n',
    '        st.latex(\n',
    '            r"R\\!:\\!R = \\frac{\\text{target\\_pct}}{\\text{stop\\_pct}}"\n',
    '        )\n',
    '        st.markdown(f"""\n',
    '- **ATR止损** = 14日ATR x 乘数（1天=1x, 1周=2x）\n',
    '- **价格点位**: 入场价(当前收盘) | 目标价 = 入场 x (1+目标%) | 止损价 = 入场 x (1-止损%)\n',
    '- **操作建议**: 1天持仓 -> 开盘30min确认+尾盘退出 | 1周 -> ATR移动止损\n',
    '- 阈值: **R:R >= {min_rr}**\n',
    '        """)\n',
    '\n',
]

lines[start_idx:end_idx] = replacement_lines
app.write_text("".join(lines), encoding="utf-8")
print(f"OK - wrote {len(replacement_lines)} replacement lines")

lines[start_idx:end_idx] = RL
with open(str(app), 'w', encoding='utf-8') as f:
    f.writelines(lines)
print(f"OK - wrote {len(RL)} replacement lines")
