"""
生成汇报PPT：不平组织表面双层自动对焦改造方案
对比原有论文方案的局限性，详细说明改造思路
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os

# ============================================================
# 颜色主题
# ============================================================
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x00, 0x00, 0x00)
DARK_BLUE = RGBColor(0x1B, 0x3A, 0x5C)
MEDIUM_BLUE = RGBColor(0x2C, 0x5F, 0x8A)
LIGHT_BLUE = RGBColor(0x4A, 0x90, 0xD9)
ACCENT_ORANGE = RGBColor(0xE8, 0x6C, 0x00)
ACCENT_GREEN = RGBColor(0x27, 0xAE, 0x60)
ACCENT_RED = RGBColor(0xC0, 0x39, 0x2B)
LIGHT_GRAY = RGBColor(0xF0, 0xF0, 0xF0)
MEDIUM_GRAY = RGBColor(0x95, 0xA5, 0xA6)
DARK_GRAY = RGBColor(0x4A, 0x4A, 0x4A)
BG_GRADIENT_TOP = RGBColor(0xF8, 0xF9, 0xFA)


# ============================================================
# 工具函数
# ============================================================
def set_slide_bg(slide, color=WHITE):
    """设置幻灯片背景色"""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_title_bar(slide, text, left=0, top=0,
                  width=Inches(13.33), height=Inches(1.2),
                  bg_color=DARK_BLUE, font_color=WHITE, font_size=32):
    """添加标题栏"""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = bg_color
    shape.line.fill.background()

    tf = shape.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = font_color
    p.font.bold = True
    p.alignment = PP_ALIGN.LEFT
    # 左边距
    tf.margin_left = Inches(0.6)
    tf.margin_top = Inches(0.15)
    return shape


def add_subtitle_bar(slide, text, top=Inches(1.2)):
    """添加副标题条"""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, top, Inches(13.33), Inches(0.5)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = MEDIUM_BLUE
    shape.line.fill.background()

    tf = shape.text_frame
    tf.margin_left = Inches(0.6)
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(16)
    p.font.color.rgb = WHITE
    p.font.bold = False
    return shape


def add_text_box(slide, text, left, top, width, height,
                 font_size=14, bold=False, color=DARK_GRAY,
                 alignment=PP_ALIGN.LEFT, line_spacing=1.3):
    """添加文本框"""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True

    lines = text.split('\n')
    for i, line in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(font_size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.alignment = alignment
        p.space_after = Pt(font_size * (line_spacing - 1))
    return txBox


def add_bullet_list(slide, items, left, top, width, height,
                    font_size=14, color=DARK_GRAY, bullet_color=LIGHT_BLUE,
                    line_spacing=1.4):
    """添加带符号的列表"""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True

    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()

        # 使用圆点作为项目符号
        if item.startswith('  '):
            # 二级项目
            p.text = "    " + item.strip()
            p.font.size = Pt(font_size - 1)
        else:
            p.text = item
            p.font.size = Pt(font_size)

        p.font.color.rgb = color
        p.space_after = Pt(font_size * 0.4)
    return txBox


def add_box_with_border(slide, left, top, width, height,
                        fill_color=WHITE, border_color=LIGHT_BLUE,
                        border_width=Pt(1.5)):
    """添加带边框的矩形"""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = border_color
    shape.line.width = border_width
    return shape


def add_comparison_columns(slide, left_title, left_items, right_title, right_items,
                           top=Inches(2.0), left_color=ACCENT_RED, right_color=ACCENT_GREEN):
    """添加左右对比两栏"""
    col_width = Inches(5.8)
    gap = Inches(0.4)
    left_x = Inches(0.6)
    right_x = left_x + col_width + gap

    # 左栏标题
    box_l = add_box_with_border(slide, left_x, top, col_width, Inches(0.5),
                                fill_color=left_color, border_color=left_color)
    tf_l = box_l.text_frame
    tf_l.paragraphs[0].text = left_title
    tf_l.paragraphs[0].font.size = Pt(16)
    tf_l.paragraphs[0].font.color.rgb = WHITE
    tf_l.paragraphs[0].font.bold = True
    tf_l.paragraphs[0].alignment = PP_ALIGN.CENTER

    # 右栏标题
    box_r = add_box_with_border(slide, right_x, top, col_width, Inches(0.5),
                                fill_color=right_color, border_color=right_color)
    tf_r = box_r.text_frame
    tf_r.paragraphs[0].text = right_title
    tf_r.paragraphs[0].font.size = Pt(16)
    tf_r.paragraphs[0].font.color.rgb = WHITE
    tf_r.paragraphs[0].font.bold = True
    tf_r.paragraphs[0].alignment = PP_ALIGN.CENTER

    # 左栏内容
    add_bullet_list(slide, left_items, left_x + Inches(0.15), top + Inches(0.6),
                    col_width - Inches(0.3), Inches(4.0), font_size=13)
    # 右栏内容
    add_bullet_list(slide, right_items, right_x + Inches(0.15), top + Inches(0.6),
                    col_width - Inches(0.3), Inches(4.0), font_size=13)


def add_table(slide, data, left, top, col_widths, row_height=Inches(0.4),
              header_color=DARK_BLUE, font_size=11):
    """添加表格"""
    rows = len(data)
    cols = len(data[0])
    table_width = sum(col_widths)
    table_height = row_height * rows

    table_shape = slide.shapes.add_table(rows, cols, left, top,
                                          table_width, table_height)
    table = table_shape.table

    for i, row_data in enumerate(data):
        for j, cell_text in enumerate(row_data):
            cell = table.cell(i, j)
            cell.text = str(cell_text)

            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = Pt(font_size)
                if i == 0:
                    paragraph.font.bold = True
                    paragraph.font.color.rgb = WHITE
                else:
                    paragraph.font.color.rgb = DARK_GRAY
                paragraph.alignment = PP_ALIGN.CENTER

            if i == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_color
            elif i % 2 == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(0xF0, 0xF4, 0xF8)

    # 设置列宽
    for j, w in enumerate(col_widths):
        table.columns[j].width = w

    return table_shape


def add_arrow(slide, left, top, width, height, color=ACCENT_ORANGE):
    """添加箭头"""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RIGHT_ARROW, left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def add_section_number(slide, number, left, top):
    """添加章节编号圆圈"""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, left, top, Inches(0.5), Inches(0.5)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = ACCENT_ORANGE
    shape.line.fill.background()
    tf = shape.text_frame
    tf.paragraphs[0].text = str(number)
    tf.paragraphs[0].font.size = Pt(18)
    tf.paragraphs[0].font.color.rgb = WHITE
    tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return shape


# ============================================================
# 创建PPT
# ============================================================
prs = Presentation()
prs.slide_width = Inches(13.33)
prs.slide_height = Inches(7.5)

# ============================================================
# SLIDE 1: 封面
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])  # 空白
set_slide_bg(slide, DARK_BLUE)

# 主标题
add_text_box(slide, "不平组织表面双层自动对焦系统",
             Inches(1), Inches(1.8), Inches(11.33), Inches(1.2),
             font_size=40, bold=True, color=WHITE, alignment=PP_ALIGN.CENTER)

# 副标题
add_text_box(slide, "面向显微镜细胞微灌注场景的 PI-CL + Mamba RL 系统改造方案",
             Inches(1), Inches(3.0), Inches(11.33), Inches(0.8),
             font_size=20, color=RGBColor(0xBB, 0xDE, 0xFB), alignment=PP_ALIGN.CENTER)

# 分隔线
line = slide.shapes.add_shape(
    MSO_SHAPE.RECTANGLE, Inches(4), Inches(4.0), Inches(5.33), Inches(0.04)
)
line.fill.solid()
line.fill.fore_color.rgb = ACCENT_ORANGE
line.line.fill.background()

# 信息
add_text_box(slide,
             "核心问题：现有系统假设单一焦面，无法处理不平组织\n"
             "解决方案：双层目标检测 (Z_top + Z_flat) + 清晰度空间方差 (SSV)\n"
             "技术路径：路径A（两阶段后处理）+ 路径B（端到端双目标RL）",
             Inches(2), Inches(4.5), Inches(9.33), Inches(2.0),
             font_size=16, color=RGBColor(0xCC, 0xCC, 0xCC), alignment=PP_ALIGN.CENTER,
             line_spacing=1.6)


# ============================================================
# SLIDE 2: 目录
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "汇报目录")

items_data = [
    ("1", "实际应用场景与需求分析", "同事反馈 → 技术需求映射"),
    ("2", "现有方案的三大核心局限", "单一焦面假设为何不适用于不平组织"),
    ("3", "问题本质：Z_top vs Z_flat", "两个关键Z层的物理含义与信号特征"),
    ("4", "核心新概念：清晰度空间方差 (SSV)", "区分'部分清晰'与'完全清晰'的关键指标"),
    ("5", "改造方案对比", "路径A（两阶段后处理）vs 路径B（端到端双目标）"),
    ("6", "路径A 详细设计", "RL找Z_flat + SSV扫描找Z_top"),
    ("7", "路径B 详细设计", "端到端双目标Mamba RL"),
    ("8", "数据与训练策略", "不平表面合成数据 + 课程学习"),
    ("9", "评估体系与消融实验", "双目标指标 + 消融设计"),
    ("10", "实施计划与风险评估", "4周时间线 + 对论文影响"),
]

for i, (num, title, desc) in enumerate(items_data):
    y = Inches(1.9) + i * Inches(0.52)
    add_section_number(slide, num, Inches(0.8), y)
    add_text_box(slide, title, Inches(1.5), y, Inches(5), Inches(0.45),
                 font_size=15, bold=True, color=DARK_BLUE)
    add_text_box(slide, desc, Inches(6.8), y + Inches(0.05), Inches(5.5), Inches(0.4),
                 font_size=12, color=MEDIUM_GRAY)


# ============================================================
# SLIDE 3: 实际应用场景
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "1. 实际应用场景与需求分析")
add_subtitle_bar(slide, "显微镜下细胞微灌注 (Microinjection) 场景")

# 左侧：操作流程
add_text_box(slide, "操作流程", Inches(0.6), Inches(1.9), Inches(4), Inches(0.4),
             font_size=18, bold=True, color=DARK_BLUE)

flow_items = [
    "1. 找到组织表面 → 确定安全高度",
    "   防止灌注针扎入组织造成损伤",
    "",
    "2. 找到完全清晰焦面 → 灌注深度参考",
    "   目标细胞在此面以下约20\u03bcm",
    "",
    "3. 执行灌注 → 在安全范围内操作",
    "   针的Z位置必须在安全区间内",
]
add_bullet_list(slide, flow_items, Inches(0.6), Inches(2.4),
                Inches(5), Inches(3.5), font_size=14)

# 右侧：同事反馈
box = add_box_with_border(slide, Inches(6.5), Inches(1.9),
                          Inches(6.2), Inches(4.5),
                          fill_color=RGBColor(0xFE, 0xF9, 0xE7),
                          border_color=ACCENT_ORANGE)

add_text_box(slide, "同事反馈（原文）", Inches(6.8), Inches(2.0),
             Inches(5.6), Inches(0.4),
             font_size=16, bold=True, color=ACCENT_ORANGE)

feedback_text = (
    '"目前找表面用梯度法，找的一般是整个屏幕都\n'
    '清晰的那一层。需要解决：\n\n'
    '1/ 找表面速度快并且准确，抗干扰能力强\n\n'
    '2/ 组织不平的情况下尽量可以将部分清晰部分\n'
    '   模糊的那一层，和完全清晰的那一层都找到，\n'
    '   前者用于组织表面高度估计来确保针不会扎到\n'
    '   组织中，后者用于实际灌注细胞时判断深度"'
)
add_text_box(slide, feedback_text, Inches(6.8), Inches(2.5),
             Inches(5.6), Inches(3.8),
             font_size=13, color=DARK_GRAY, line_spacing=1.3)


# ============================================================
# SLIDE 4: 需求映射表
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "1. 需求到技术目标的映射")
add_subtitle_bar(slide, "从'同事的两句话'到'精确的技术指标'")

table_data = [
    ["实际需求", "对应Z层", "图像特征", "技术指标", "用途"],
    ["组织最高点\n(安全边界)", "Z_top", "部分区域清晰\n部分区域模糊",
     "局部清晰度\n方差最大 (SSV峰值)", "针不能低于此高度\n防止扎入组织"],
    ["完全清晰层\n(灌注参考面)", "Z_flat", "整个视野\n均匀清晰",
     "全局清晰度最大\n方差最小", "灌注深度 =\nZ_flat - 20\u03bcm"],
]

add_table(slide, table_data,
          Inches(0.6), Inches(2.0),
          [Inches(2.2), Inches(1.2), Inches(2.5), Inches(3.0), Inches(3.5)],
          row_height=Inches(0.8), font_size=12)

# Z轴示意图（文本版）
diagram_box = add_box_with_border(slide, Inches(0.6), Inches(4.8),
                                  Inches(12), Inches(2.2),
                                  border_color=MEDIUM_BLUE)
diagram_text = (
    "Z轴方向示意（从上往下）\n\n"
    "  \u2191 Z高          Z_top: 组织最高点 \u2500\u2500 部分清晰部分模糊 \u2500\u2500 安全边界（针不低于此）\n"
    "  \u2502                   \u2502  不平组织表面：高处已清晰，低处仍模糊  \u2502\n"
    "  \u2502              Z_flat: 完全清晰层 \u2500\u2500 整个视野都清晰 \u2500\u2500 灌注深度参考面\n"
    "  \u2502              Z_flat - 20\u03bcm: \u2500\u2500 目标灌注细胞所在深度\n"
    "  \u2193 Z低"
)
add_text_box(slide, diagram_text, Inches(0.9), Inches(4.9),
             Inches(11.4), Inches(2.0),
             font_size=13, color=DARK_BLUE, line_spacing=1.3)


# ============================================================
# SLIDE 5: 现有方案的核心局限 — 总览
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "2. 现有方案（PI-CL + Mamba RL）的三大核心局限")
add_subtitle_bar(slide, "为什么原有设计无法处理不平组织表面？")

# 三个问题卡片
problems = [
    ("局限一：单一焦面假设", ACCENT_RED,
     "整个系统围绕一个 focus_index 设计，\n"
     "假设存在唯一最优焦面。\n\n"
     "不平组织没有'唯一正确答案'——\n"
     "不同区域的最佳焦面不同。"),
    ("局限二：全局PSF模糊", ACCENT_RED,
     "合成数据对整张图使用同一个PSF，\n"
     "即同一个离焦量应用于所有像素。\n\n"
     "现实中不平表面导致同一图像的\n"
     "不同区域有不同的离焦量。"),
    ("局限三：全局清晰度指标", ACCENT_RED,
     "Brenner梯度等指标对整张图计算，\n"
     "无法区分'部分清晰'与'全部清晰'。\n\n"
     "这两种状态的全局清晰度可能\n"
     "非常接近，但含义完全不同。"),
]

for i, (title, color, desc) in enumerate(problems):
    x = Inches(0.5) + i * Inches(4.2)
    y = Inches(2.0)

    # 卡片背景
    card = add_box_with_border(slide, x, y, Inches(3.9), Inches(4.5),
                               border_color=color)

    # 标题
    title_box = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, x, y, Inches(3.9), Inches(0.55)
    )
    title_box.fill.solid()
    title_box.fill.fore_color.rgb = color
    title_box.line.fill.background()
    tf = title_box.text_frame
    tf.paragraphs[0].text = title
    tf.paragraphs[0].font.size = Pt(15)
    tf.paragraphs[0].font.color.rgb = WHITE
    tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER

    # 描述
    add_text_box(slide, desc, x + Inches(0.2), y + Inches(0.8),
                 Inches(3.5), Inches(3.5),
                 font_size=13, color=DARK_GRAY, line_spacing=1.4)


# ============================================================
# SLIDE 6: 局限一详解 — 单一焦面假设
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "2.1 局限详解：单一焦面假设")
add_subtitle_bar(slide, "代码层面的具体体现 \u2014 环境、奖励、数据全部围绕 focus_index 设计")

# 代码对比
code_items = [
    ("autofocus_env.py", "环境设计",
     "self.focus_index = focus_index  # 单一索引\n"
     "self.focus_z = z_positions[focus_index]  # 单一z位置\n"
     "self.focus_feature = encoder(z_stack[focus_index])"),
    ("奖励函数", "收敛目标",
     "r_feature = (d_prev - d_curr) / d_prev\n"
     "# d = ||feat(z) - feat(z_focus)||\n"
     "# 只向一个目标特征收敛"),
    ("成功判据", "停止条件",
     "success = |z_current - z_focus| < 2.0\u03bcm\n"
     "# 只有一个判定目标\n"
     "# 无法表达'找到两个Z层'"),
]

for i, (file, aspect, code) in enumerate(code_items):
    y = Inches(2.0) + i * Inches(1.7)

    # 标签
    label = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), y, Inches(2.2), Inches(0.4)
    )
    label.fill.solid()
    label.fill.fore_color.rgb = MEDIUM_BLUE
    label.line.fill.background()
    tf = label.text_frame
    tf.paragraphs[0].text = f"{file} \u2014 {aspect}"
    tf.paragraphs[0].font.size = Pt(12)
    tf.paragraphs[0].font.color.rgb = WHITE
    tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER

    # 代码
    add_text_box(slide, code, Inches(3.0), y, Inches(5.5), Inches(1.5),
                 font_size=12, color=DARK_GRAY)

    # 问题标注
    add_text_box(slide, "\u274c 仅支持单一目标", Inches(9.0), y + Inches(0.2),
                 Inches(3.5), Inches(0.4),
                 font_size=13, bold=True, color=ACCENT_RED)

# 底部结论
conclusion_box = add_box_with_border(slide, Inches(0.6), Inches(6.3),
                                     Inches(12), Inches(0.8),
                                     fill_color=RGBColor(0xFD, 0xED, 0xED),
                                     border_color=ACCENT_RED)
add_text_box(slide, "\u26a0 结论：从环境、奖励到停止判据，整个RL系统的设计前提就是'存在唯一最优焦面'。"
             "对于不平组织需要找两个Z层（Z_top + Z_flat），当前架构从根本上不支持。",
             Inches(0.9), Inches(6.35), Inches(11.5), Inches(0.7),
             font_size=13, bold=True, color=ACCENT_RED)


# ============================================================
# SLIDE 7: 局限二详解 — 全局PSF模糊
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "2.2 局限详解：合成数据的全局PSF假设")
add_subtitle_bar(slide, "训练数据无法体现'空间变化的离焦' \u2014 模型从未见过不平表面图像")

add_comparison_columns(
    slide,
    "\u274c 现有方案：全局均匀PSF",
    [
        "\u2022 一张清晰图 + 一个离焦量 dz",
        "\u2022 整张图用同一个PSF卷积",
        "",
        "\u2022 synthetic_generator.py:",
        "  blurred = apply_psf_blur(sharp, dz)",
        "  # 所有像素用同一个dz",
        "",
        "\u2022 结果：所有区域模糊程度完全相同",
        "\u2022 无法生成'部分清晰部分模糊'",
        "\u2022 训练数据中不存在不平表面样本",
    ],
    "\u2714 改造方案：分块空间变化PSF",
    [
        "\u2022 一张清晰图 + 高度图 h(x,y)",
        "\u2022 每个块用局部离焦量 dz = z - h(x,y)",
        "",
        "\u2022 generate_uneven_surface_sample():",
        "  for block in grid:",
        "    local_dz = z - height_map[block]",
        "    block_blur = apply_psf_blur(block, local_dz)",
        "",
        "\u2022 结果：高处区域先清晰，低处仍模糊",
        "\u2022 真实模拟不平组织的离焦特性",
        "\u2022 50%平坦 + 50%不平的混合训练数据",
    ],
    top=Inches(1.9)
)


# ============================================================
# SLIDE 8: 局限三详解 — 全局清晰度指标
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "2.3 局限详解：全局清晰度指标无法区分两种状态")
add_subtitle_bar(slide, "Brenner梯度等指标的致命盲点")

# 信号图示（文本版）
diagram_text = (
    "          全局清晰度 G(z)                    清晰度空间方差 SSV(z)  \u2190 新增指标\n\n"
    "               \u2502                                  \u2502\n"
    "               \u2502       \u256d\u2500\u2500\u256e                      \u2502    \u256d\u2500\u2500\u256e\n"
    "               \u2502      \u2571    \u2572                     \u2502   \u2571    \u2572\n"
    "               \u2502     \u2571      \u2572                    \u2502  \u2571      \u2572\n"
    "               \u2502    \u2571        \u2572                   \u2502 \u2571        \u2572\n"
    "               \u2502\u2500\u2500\u2500\u2571\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2572\u2500\u2500\u2500       \u2502\u2571\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2572\u2500\u2500\u2500\n"
    "               \u2514\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2192 Z       \u2514\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2192 Z\n"
    "                    Z_flat                            Z_top\n"
    "                  (\u5168\u5c40\u5cf0\u503c)                        (\u65b9\u5dee\u5cf0\u503c)"
)
add_text_box(slide, diagram_text, Inches(0.6), Inches(1.85),
             Inches(12), Inches(3.5),
             font_size=13, color=DARK_BLUE)

# 关键问题
problem_box = add_box_with_border(slide, Inches(0.6), Inches(5.0),
                                  Inches(5.8), Inches(2.0),
                                  fill_color=RGBColor(0xFD, 0xED, 0xED),
                                  border_color=ACCENT_RED)
add_text_box(slide, "\u274c 现有指标的问题",
             Inches(0.9), Inches(5.05), Inches(5.2), Inches(0.3),
             font_size=14, bold=True, color=ACCENT_RED)
add_text_box(slide,
             "\u2022 Brenner梯度只给一个全局数值\n"
             "\u2022 Z_top处全局清晰度为'中等偏高'\n"
             "\u2022 Z_flat处全局清晰度为'最高'\n"
             "\u2022 两者差异可能很小，容易混淆\n"
             "\u2022 完全丢失'哪些区域清晰'的空间信息",
             Inches(0.9), Inches(5.4), Inches(5.2), Inches(1.5),
             font_size=12, color=DARK_GRAY, line_spacing=1.4)

# 解决方案
solution_box = add_box_with_border(slide, Inches(6.8), Inches(5.0),
                                   Inches(5.8), Inches(2.0),
                                   fill_color=RGBColor(0xE8, 0xF8, 0xE8),
                                   border_color=ACCENT_GREEN)
add_text_box(slide, "\u2714 SSV（清晰度空间方差）的优势",
             Inches(7.1), Inches(5.05), Inches(5.2), Inches(0.3),
             font_size=14, bold=True, color=ACCENT_GREEN)
add_text_box(slide,
             "\u2022 图像分为4\u00d74网格，逐区域计算清晰度\n"
             "\u2022 Z_top处方差最大（高处清晰、低处模糊）\n"
             "\u2022 Z_flat处方差最小（均匀清晰）\n"
             "\u2022 两者在SSV维度上差异显著\n"
             "\u2022 对平坦样本SSV\u22480，自动退化为单焦面",
             Inches(7.1), Inches(5.4), Inches(5.2), Inches(1.5),
             font_size=12, color=DARK_GRAY, line_spacing=1.4)


# ============================================================
# SLIDE 9: 问题对比总结表
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "2.4 系统性对比：现有方案 vs 不平表面需求")
add_subtitle_bar(slide, "逐维度分析差距")

table_data2 = [
    ["维度", "现有方案设计", "不平组织需求", "差距评估"],
    ["表面模型", "平坦，均匀深度", "组织有高度起伏(3-15\u03bcm)", "\u274c 根本不支持"],
    ["对焦目标", "单一 focus_index", "两个目标: Z_top + Z_flat", "\u274c 架构不支持"],
    ["清晰度指标", "全局Brenner/Laplacian", "需要空间分布信息", "\u274c 缺失空间维度"],
    ["合成数据", "全图同一PSF模糊", "需要空间变化PSF", "\u274c 训练数据不匹配"],
    ["奖励函数", "单目标特征距离", "需要两阶段奖励", "\u274c 需重新设计"],
    ["Patch采样\n(224\u00d7224)", "一定程度缓解", "小patch内高度变化较小", "\u26a0 部分可用"],
    ["PI-CL编码器", "离焦感知特征", "仍然有效（复用）", "\u2714 完全可复用"],
    ["Mamba序列决策", "历史序列建模", "仍然有效（复用）", "\u2714 完全可复用"],
]

add_table(slide, table_data2,
          Inches(0.4), Inches(2.0),
          [Inches(2.0), Inches(3.2), Inches(3.5), Inches(3.5)],
          row_height=Inches(0.55), font_size=11)


# ============================================================
# SLIDE 10: SSV核心概念
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "4. 核心新概念：清晰度空间方差 (SSV)")
add_subtitle_bar(slide, "Sharpness Spatial Variance \u2014 区分Z_top与Z_flat的关键信号")

# SSV定义
add_text_box(slide, "定义",
             Inches(0.6), Inches(1.9), Inches(2), Inches(0.4),
             font_size=18, bold=True, color=DARK_BLUE)

add_text_box(slide,
             "将图像划分为 M\u00d7M 网格（如4\u00d74=16区域），计算每个区域的Brenner梯度，取方差：\n\n"
             "SSV(I) = Var({ F_m(I) })\n\n"
             "其中 F_m(I) 为第m个网格区域的清晰度分数",
             Inches(0.6), Inches(2.3), Inches(5.5), Inches(2.0),
             font_size=14, color=DARK_GRAY, line_spacing=1.4)

# Z扫描时各指标变化
table_ssv = [
    ["Z位置", "组织高处", "组织低处", "全局清晰度", "SSV"],
    ["远离焦面", "模糊", "模糊", "低", "低（均匀模糊）"],
    ["Z_top", "清晰 \u2714", "模糊 \u274c", "中等", "高 \u2605（最大）"],
    ["过渡区", "清晰", "部分清晰", "较高", "中（逐渐均匀）"],
    ["Z_flat", "清晰 \u2714", "清晰 \u2714", "最高 \u2605", "低（均匀清晰）"],
    ["低于Z_flat", "开始模糊", "清晰", "较高", "中（反向不均）"],
]

add_table(slide, table_ssv,
          Inches(0.4), Inches(4.5),
          [Inches(2.0), Inches(2.0), Inches(2.0), Inches(2.5), Inches(3.5)],
          row_height=Inches(0.42), font_size=11)

# SSV性质
add_text_box(slide, "SSV的关键性质",
             Inches(6.6), Inches(1.9), Inches(6), Inches(0.4),
             font_size=16, bold=True, color=DARK_BLUE)

ssv_props = [
    "\u2022 平坦样本：SSV \u2248 0，自动退化为单焦面问题",
    "\u2022 不平表面：SSV在Z_top处出现明显峰值",
    "\u2022 SSV峰值高度反映组织不平程度",
    "\u2022 Z_top - Z_flat = 组织表面高度落差",
    "",
    "\u2022 抗干扰特性：",
    "  - 亮度不均：逐区域归一化消除",
    "  - 噪声：网格足够大时(>50\u00d750像素)鲁棒",
    "  - 空白区：亮度阈值自动过滤",
]
add_bullet_list(slide, ssv_props, Inches(6.6), Inches(2.4),
                Inches(6), Inches(2.0), font_size=13)


# ============================================================
# SLIDE 11: 两条路径对比
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "5. 改造方案对比：路径A vs 路径B")
add_subtitle_bar(slide, "两条技术路线的权衡")

table_compare = [
    ["对比维度", "路径A：两阶段后处理", "路径B：端到端双目标RL"],
    ["核心思路", "现有RL找Z_flat\n+ SSV扫描找Z_top", "训练一个Agent\n同时定位两个目标"],
    ["改动量", "小（~200行新增）", "中等（~600行新增+修改）"],
    ["是否改RL", "否，RL部分不动", "是，新环境+新奖励"],
    ["Z_flat速度", "快（RL \u22643步）", "快（RL \u22643步）"],
    ["Z_top速度", "慢（需额外扫描~10步）", "快（与Z_flat串行~5步）"],
    ["总步数", "~13步", "~8步"],
    ["Z_flat精度", "高（现有系统已验证）", "高（复用PI-CL特征）"],
    ["Z_top精度", "一般（逐层SSV计算）", "高（RL学习最优策略）"],
    ["适合场景", "快速验证、原型阶段", "正式系统、论文扩展"],
]

add_table(slide, table_compare,
          Inches(0.4), Inches(2.0),
          [Inches(2.2), Inches(4.8), Inches(5.2)],
          row_height=Inches(0.48), font_size=11)

# 建议
rec_box = add_box_with_border(slide, Inches(0.6), Inches(6.5),
                              Inches(12), Inches(0.7),
                              fill_color=RGBColor(0xE8, 0xF0, 0xFE),
                              border_color=MEDIUM_BLUE)
add_text_box(slide, "\u2728 建议策略：先实现路径A快速验证SSV可行性（1-2周），再实现路径B作为正式方案（2周）",
             Inches(0.9), Inches(6.55), Inches(11.5), Inches(0.5),
             font_size=14, bold=True, color=DARK_BLUE)


# ============================================================
# SLIDE 12: 路径A详细设计
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "6. 路径A 详细设计：两阶段后处理")
add_subtitle_bar(slide, "RL找Z_flat \u2192 SSV扫描找Z_top \u2014 最小改动，快速验证")

# 流程图文本
flow_text = (
    "阶段1\u20e3  找 Z_flat（使用现有Mamba RL系统）\n"
    "  \u251c\u2500 现有 Mamba RL Agent 执行对焦（\u22643步）\n"
    "  \u251c\u2500 输出: Z_flat（全清晰焦面位置）\n"
    "  \u2514\u2500 \u2714 当前系统已可完成，无需修改\n\n"
    "阶段2\u20e3  找 Z_top（向上扫描SSV）\n"
    "  \u251c\u2500 从 Z_flat 向上粗扫（步长10\u03bcm），找SSV大致峰值区间\n"
    "  \u251c\u2500 在峰值区间内细扫（步长2\u03bcm），精确定位 Z_top\n"
    "  \u2514\u2500 如果 max(SSV) < \u03b8 \u2192 判定为平坦表面，Z_top \u2248 Z_flat\n\n"
    "输出\u20e3\n"
    "  \u2022 Z_flat: 完全清晰层（灌注参考面）\n"
    "  \u2022 Z_top: 组织最高点（安全边界）\n"
    "  \u2022 Z_inject = Z_flat - 20\u03bcm: 建议灌注深度\n"
    "  \u2022 \u0394Z = Z_top - Z_flat: 组织表面高度落差"
)
add_text_box(slide, flow_text, Inches(0.6), Inches(2.0),
             Inches(7), Inches(5.0),
             font_size=13, color=DARK_GRAY, line_spacing=1.35)

# 新增代码
add_text_box(slide, "需要新增的代码",
             Inches(8), Inches(2.0), Inches(4.5), Inches(0.4),
             font_size=16, bold=True, color=DARK_BLUE)

code_items = [
    "\u2022 local_sharpness_map()",
    "  图像\u21924\u00d74网格，逐区域Brenner梯度",
    "",
    "\u2022 sharpness_spatial_variance()",
    "  SSV = Var(各区域清晰度)",
    "  含低亮度区域过滤",
    "",
    "\u2022 find_dual_focus_planes()",
    "  Z_flat = argmax G(z)  全局峰值",
    "  Z_top = argmax SSV(z), z > Z_flat",
    "",
    "\u2022 总新增: ~80行Python代码",
    "\u2022 不修改任何现有模块",
]
add_bullet_list(slide, code_items, Inches(8), Inches(2.5),
                Inches(4.5), Inches(4.5), font_size=12)


# ============================================================
# SLIDE 13: 路径B详细设计 — 架构
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "7. 路径B 详细设计：端到端双目标Mamba RL")
add_subtitle_bar(slide, "编码器扩展 + 双阶段Episode + 双目标奖励")

# 架构图
arch_text = (
    "编码器架构扩展:\n\n"
    "  输入图像 (1, 224, 224)\n"
    "        \u2502\n"
    "        \u25bc\n"
    "   ResNet-18 骨干\uff08冻结\uff0c来自PI-CL预训练\uff09\n"
    "        \u2502\n"
    "        \u25bc (512维特征)\n"
    "   \u250c\u2500\u2500\u2500\u2500\u2534\u2500\u2500\u2500\u2500\u2510\n"
    "   \u2502         \u2502\n"
    "   \u25bc         \u25bc\n"
    " 原有特征   均匀性头 (\u65b0\u589e)\n"
    " (512d)     MLP: 512\u2192128\u21921\n"
    "   \u2502         \u2502\n"
    "   \u2502         \u25bc\n"
    "   \u2502     \u03c3(\u00b7) \u2192 uniformity \u2208 [0,1]\n"
    "   \u2502     1 = \u5747\u5300\u6e05\u6670  0 = \u4e0d\u5747\u5300\n"
    "   \u2502\n"
    "   \u25bc\n"
    " \u62fc\u63a5: [feature(512), uniformity(1), phase_flag(1)] = 514\u7ef4"
)
add_text_box(slide, arch_text, Inches(0.6), Inches(1.8),
             Inches(5.5), Inches(5.5),
             font_size=12, color=DARK_BLUE, line_spacing=1.15)

# Episode流程
add_text_box(slide, "两阶段 Episode 流程",
             Inches(6.8), Inches(1.9), Inches(5.5), Inches(0.4),
             font_size=16, bold=True, color=DARK_BLUE)

episode_text = (
    "Phase 1: 找 Z_flat\n"
    "  \u2022 观测: [特征(512) + uniformity(1) + phase=0(1)]\n"
    "  \u2022 奖励: 与原环境相同（特征距离改善）\n"
    "  \u2022 停止: STOP \u2192 记录Z_flat，自动切换Phase 2\n\n"
    "Phase 2: 找 Z_top\n"
    "  \u2022 观测: [特征(512) + uniformity(1) + phase=1(1)]\n"
    "  \u2022 奖励: SSV变化 + 向上移动引导\n"
    "  \u2022 停止: STOP \u2192 记录Z_top，Episode结束\n\n"
    "关键设计:\n"
    "  \u2022 phase_flag告诉Agent当前处于哪个阶段\n"
    "  \u2022 Agent自动学会在Phase 1用PI-CL特征\n"
    "     在Phase 2用uniformity和SSV信号\n"
    "  \u2022 Mamba的序列记忆跨越两个Phase"
)
add_text_box(slide, episode_text, Inches(6.8), Inches(2.4),
             Inches(5.8), Inches(5.0),
             font_size=13, color=DARK_GRAY, line_spacing=1.3)


# ============================================================
# SLIDE 14: 路径B — 奖励函数
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "7.2 路径B：双阶段奖励函数设计")
add_subtitle_bar(slide, "Phase 1 复用现有设计 / Phase 2 基于SSV引导")

# Phase 1
p1_box = add_box_with_border(slide, Inches(0.4), Inches(2.0),
                             Inches(6.2), Inches(4.8),
                             border_color=MEDIUM_BLUE)
add_text_box(slide, "Phase 1 奖励（找Z_flat \u2014 复用现有设计）",
             Inches(0.6), Inches(2.05), Inches(5.8), Inches(0.4),
             font_size=15, bold=True, color=MEDIUM_BLUE)

p1_text = (
    "r = w_feature \u00b7 r_feature\n"
    "  + w_step \u00b7 (-0.1)\n"
    "  + w_stop \u00b7 [+10 if \u6210\u529f, -5 if \u5931\u8d25]\n\n"
    "r_feature = (d_prev - d_curr) / (d_prev + \u03b5)\n"
    "  d = ||feat(z) - feat(z_flat*)||\n\n"
    "特点:\n"
    "\u2022 z_flat* = Episode-specific target\n"
    "\u2022 \u5b8c\u5168\u590d\u7528PI-CL\u7279\u5f81\u7a7a\u95f4\n"
    "\u2022 \u4e0e\u539f\u7cfb\u7edf\u4e00\u81f4\uff0c\u5df2\u9a8c\u8bc1\u6709\u6548"
)
add_text_box(slide, p1_text, Inches(0.6), Inches(2.5),
             Inches(5.8), Inches(4.0),
             font_size=13, color=DARK_GRAY, line_spacing=1.35)

# Phase 2
p2_box = add_box_with_border(slide, Inches(6.9), Inches(2.0),
                             Inches(6.2), Inches(4.8),
                             border_color=ACCENT_GREEN)
add_text_box(slide, "Phase 2 奖励（找Z_top \u2014 \u65b0\u8bbe\u8ba1）",
             Inches(7.1), Inches(2.05), Inches(5.8), Inches(0.4),
             font_size=15, bold=True, color=ACCENT_GREEN)

p2_text = (
    "r = w_ssv \u00b7 \u0394SSV\n"
    "  + w_direction \u00b7 sign(\u0394z)\n"
    "  + w_step \u00b7 (-0.1)\n"
    "  + w_stop_top \u00b7 [+8 if \u6210\u529f, -2.4 if \u5931\u8d25]\n\n"
    "\u0394SSV = (SSV(z_new) - SSV(z_old)) / (SSV_max + \u03b5)\n\n"
    "停止判据:\n"
    "\u2022 SSV(z_new) < SSV(z_old) \u4e14 z > Z_flat\n"
    "\u2022 \u8bf4\u660e\u5df2\u8fc7SSV\u5cf0\u503c\uff0c\u5f53\u524d\u4f4d\u7f6e\u9644\u8fd1\u5c31\u662fZ_top\n\n"
    "方向引导:\n"
    "\u2022 \u5411\u4e0a\u79fb\u52a8(+\u0394z) \u2192 +0.3 \u5956\u52b1\n"
    "\u2022 \u5411\u4e0b\u79fb\u52a8(-\u0394z) \u2192 -0.15 \u60e9\u7f5a"
)
add_text_box(slide, p2_text, Inches(7.1), Inches(2.5),
             Inches(5.8), Inches(4.0),
             font_size=13, color=DARK_GRAY, line_spacing=1.35)


# ============================================================
# SLIDE 15: 数据与训练策略
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "8. 数据生成与训练策略")
add_subtitle_bar(slide, "混合数据 + 三阶段训练")

# 数据
add_text_box(slide, "合成数据改造",
             Inches(0.6), Inches(1.9), Inches(5), Inches(0.4),
             font_size=18, bold=True, color=DARK_BLUE)

data_items = [
    "\u2022 新增 generate_height_map():",
    "  \u2500 多个高斯凸起叠加模拟不平组织",
    "  \u2500 高度范围: 3~15\u03bcm，凸起数: 3~8",
    "",
    "\u2022 新增 generate_uneven_surface_sample():",
    "  \u2500 分块PSF卷积（8\u00d78=64块）",
    "  \u2500 每块用局部离焦量 dz = z - h(block)",
    "  \u2500 块边界16px padding平滑过渡",
    "",
    "\u2022 混合数据集: generate_mixed_dataset()",
    "  \u2500 50% 平坦样本（现有生成器）",
    "  \u2500 50% 不平表面样本（新生成器）",
    "  \u2500 每个样本自动计算SSV曲线作为GT",
]
add_bullet_list(slide, data_items, Inches(0.6), Inches(2.4),
                Inches(5.5), Inches(5.0), font_size=13)

# 训练流程
add_text_box(slide, "三阶段训练流程",
             Inches(6.8), Inches(1.9), Inches(5.5), Inches(0.4),
             font_size=18, bold=True, color=DARK_BLUE)

train_items = [
    "\u2780 阶段一: PI-CL预训练（不变）",
    "  \u2500 使用混合数据训练编码器",
    "  \u2500 200 epochs, AdamW, 余弦退火",
    "  \u2500 输出: 冻结的PI-CL编码器",
    "",
    "\u2781 阶段一.五: 均匀性头训练（新增）",
    "  \u2500 冻结编码器骨干",
    "  \u2500 标签: 1 - normalize(SSV)",
    "  \u2500 快速: ~20 epochs, MSE Loss",
    "",
    "\u2782 阶段二: 双目标Mamba RL（新增）",
    "  \u2500 DualAutoFocusEnv",
    "  \u2500 课程学习:",
    "    S1: 仅平坦样本（学Z_flat）",
    "    S2: 轻微不平(\u0394Z\u22645\u03bcm)",
    "    S3: 完整不平(\u0394Z\u226415\u03bcm)",
]
add_bullet_list(slide, train_items, Inches(6.8), Inches(2.4),
                Inches(5.5), Inches(5.0), font_size=13)


# ============================================================
# SLIDE 16: 评估体系
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "9. 评估体系与消融实验")
add_subtitle_bar(slide, "双目标指标 + 5组消融实验")

# 指标表
eval_table = [
    ["指标", "定义", "说明"],
    ["SR_flat", "Z_flat误差 < 2\u03bcm 的成功率", "与现有SR相同"],
    ["SR_top", "Z_top误差 < 3\u03bcm 的成功率", "Z_top精度可稍宽松"],
    ["SR_dual", "Z_flat和Z_top同时成功", "核心指标"],
    ["AS_total", "找到两个目标的总步数", "效率指标"],
    ["RMSE_flat", "Z_flat均方根误差", "精度"],
    ["RMSE_top", "Z_top均方根误差", "精度"],
    ["\u0394Z_error", "|估计高度落差-真实落差|", "形貌精度"],
    ["FPR", "平坦表面误判为不平的比率", "鲁棒性"],
]

add_table(slide, eval_table,
          Inches(0.4), Inches(1.9),
          [Inches(1.8), Inches(5.0), Inches(5.5)],
          row_height=Inches(0.42), font_size=11)

# 消融表
ablation_table = [
    ["编号", "配置", "验证目标"],
    ["D1", "传统梯度法（当前同事用的方法）", "基线"],
    ["D2", "RL找Z_flat + SSV后处理（路径A）", "两阶段方案"],
    ["D3", "双目标RL，无均匀性头", "均匀性头是否必要"],
    ["D4", "双目标RL，仅平坦数据训练", "不平数据是否必要"],
    ["D5", "完整双目标RL（路径B）", "完整方案"],
]

add_table(slide, ablation_table,
          Inches(0.4), Inches(5.5),
          [Inches(1.0), Inches(5.5), Inches(5.8)],
          row_height=Inches(0.32), font_size=11)


# ============================================================
# SLIDE 17: 实施计划
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "10. 实施计划")
add_subtitle_bar(slide, "4周时间线 + 对论文工作的影响评估")

# 时间线
timeline_data = [
    ["阶段", "时间", "内容", "产出"],
    ["Week 1", "Day 1-5", "路径A: SSV指标实现\n+ 不平表面数据生成器", "SSV可行性验证报告"],
    ["Week 2", "Day 6-10", "路径A: 两阶段端到端流程\n+ evaluate_dual.py评估", "两阶段系统基线数据"],
    ["Week 3", "Day 11-15", "路径B: 均匀性头训练\n+ DualAutoFocusEnv实现", "双目标环境通过测试"],
    ["Week 4", "Day 16-20", "路径B: train_dual.py + RL训练\n+ A vs B对比评估", "完整双目标系统\n+ 对比数据"],
]

add_table(slide, timeline_data,
          Inches(0.4), Inches(2.0),
          [Inches(1.5), Inches(1.8), Inches(5.0), Inches(4.0)],
          row_height=Inches(0.7), font_size=11)

# 对论文影响
add_text_box(slide, "对原研究方案的影响",
             Inches(0.6), Inches(5.8), Inches(12), Inches(0.4),
             font_size=16, bold=True, color=DARK_BLUE)

impact_items = [
    "\u2714 PI-CL物理信息对比学习 \u2014 完全不受影响，编码器复用",
    "\u2714 Mamba序列决策 \u2014 完全不受影响，Mamba模块复用",
    "\u2714 有序损失设计 \u2014 完全不受影响，损失函数不变",
    "\u26a0 课程强化学习 \u2014 扩展，新增不平表面课程阶段",
    "\u2728 潜在论文扩展：\"面向不平生物组织的双层自动对焦\" 可作为应用扩展实验或独立short paper",
]
add_bullet_list(slide, impact_items, Inches(0.6), Inches(6.2),
                Inches(12), Inches(1.0), font_size=12)


# ============================================================
# SLIDE 18: 文件修改清单
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, WHITE)
add_title_bar(slide, "10.2 代码文件修改/新增清单")
add_subtitle_bar(slide, "已全部实现并通过测试")

# 修改文件
mod_table = [
    ["类型", "文件", "改动内容", "行数变化"],
    ["修改", "utils/metrics.py", "+local_sharpness_map, +SSV, +find_dual_focus_planes", "+143行"],
    ["修改", "data/synthetic_generator.py", "+generate_height_map, +uneven_surface, +mixed_dataset", "+257行"],
    ["修改", "config/default.yaml", "+dual_focus配置段", "+39行"],
    ["修改", "visualize.py", "+ssv_curve可视化模式", "+82行"],
    ["新增", "models/uniformity_head.py", "均匀性预测MLP头", "51行"],
    ["新增", "envs/dual_autofocus_env.py", "双目标两阶段RL环境", "326行"],
    ["新增", "train_uniformity.py", "均匀性头训练脚本", "208行"],
    ["新增", "train_dual.py", "双目标Mamba RL训练", "284行"],
    ["新增", "evaluate_dual.py", "双目标评估（路径A+B）", "303行"],
]

add_table(slide, mod_table,
          Inches(0.3), Inches(2.0),
          [Inches(0.9), Inches(3.5), Inches(5.5), Inches(1.8)],
          row_height=Inches(0.45), font_size=11)

# 复用文件
add_text_box(slide, "完全复用、无需修改的核心模块:",
             Inches(0.6), Inches(6.5), Inches(12), Inches(0.4),
             font_size=13, bold=True, color=ACCENT_GREEN)
add_text_box(slide,
             "encoder.py / mamba_ssm.py / q_network.py / residual_net.py / "
             "losses/*.py / replay_buffer.py / dqn_agent.py / autofocus_env.py / "
             "train_picl.py / train_rl.py",
             Inches(0.6), Inches(6.85), Inches(12), Inches(0.4),
             font_size=12, color=MEDIUM_GRAY)


# ============================================================
# SLIDE 19: 总结
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, DARK_BLUE)

add_text_box(slide, "总结",
             Inches(1), Inches(0.8), Inches(11.33), Inches(0.8),
             font_size=36, bold=True, color=WHITE, alignment=PP_ALIGN.CENTER)

summary_items = [
    ("问题", "现有PI-CL + Mamba RL系统假设单一焦面，\n无法处理不平组织表面的双层对焦需求"),
    ("核心洞察", "清晰度空间方差(SSV)可以区分Z_top（部分清晰=方差最大）\n和Z_flat（完全清晰=方差最小），且对平坦表面自动退化"),
    ("解决方案", "路径A（两阶段后处理）用于快速验证；\n路径B（端到端双目标RL）作为正式方案"),
    ("实现状态", "全部代码已实现（9个文件，~1700行新增代码），\n所有模块通过导入和功能测试"),
    ("下一步", "生成混合合成数据 \u2192 验证SSV曲线 \u2192 训练双目标系统 \u2192 评估"),
]

for i, (label, desc) in enumerate(summary_items):
    y = Inches(1.8) + i * Inches(1.05)

    # 标签
    lbl_shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), y, Inches(1.8), Inches(0.4)
    )
    lbl_shape.fill.solid()
    lbl_shape.fill.fore_color.rgb = ACCENT_ORANGE
    lbl_shape.line.fill.background()
    tf = lbl_shape.text_frame
    tf.paragraphs[0].text = label
    tf.paragraphs[0].font.size = Pt(14)
    tf.paragraphs[0].font.color.rgb = WHITE
    tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER

    # 内容
    add_text_box(slide, desc, Inches(3.0), y - Inches(0.05),
                 Inches(9.5), Inches(0.9),
                 font_size=14, color=RGBColor(0xDD, 0xDD, 0xDD), line_spacing=1.3)


# ============================================================
# 保存
# ============================================================
output_path = r"C:\Users\dengyu\Desktop\科研\不平组织表面双层自动对焦方案汇报.pptx"
prs.save(output_path)
print(f"PPT已保存至: {output_path}")
print(f"共 {len(prs.slides)} 页")
