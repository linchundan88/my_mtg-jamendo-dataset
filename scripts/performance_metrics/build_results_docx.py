#!/usr/bin/env python3
"""Build my_results.docx: baseline vs my_method results, 95% CIs,
hypothesis tests and ablation results for MTG-Jamendo (all, split-0).
"""
import csv
import json
import os

import numpy as np
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

REPO = '/disk_code/code/mtg-jamendo-dataset'
PERF = os.path.join(REPO, 'scripts', 'performance_metrics', 'results')
FULL = '/disk_data_new1/data1/data_new_1/MTG-Jamendo-dataset-full'
MIN = '/disk_data_new1/data1/data_new_1/MTG-Jamendo-dataset'
ABL_DIR = os.path.join(FULL, 'models', 'ablation_my_method')
OUT = os.path.join(REPO, 'my_results.docx')

FONT_CN = '宋体'
FONT_HEAD_CN = '黑体'
FONT_EN = 'Times New Roman'
DARK = RGBColor(0x1F, 0x3B, 0x63)
HEADER_BG = '1F4E79'
ALT_BG = 'EAF1F8'
HILITE_BG = 'FFF2CC'

SUP = str.maketrans('0123456789+-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻')


def sci(v, digits=2):
    if v is None:
        return '—'
    if v == 0:
        return '< 1e-300'
    s = ('%.' + str(digits) + 'e') % v
    m, e = s.split('e')
    e = int(e)
    return '%s×10%s%s' % (m, '⁻' if e < 0 else '', str(abs(e)).translate(SUP))


def f4(v):
    return '%.4f' % v


def sf4(v):
    return '%+.4f' % v


def ci4(v):
    return '%.4f [%.4f, %.4f]' % (v['baseline'] if 'baseline' in v else v.get('value'),
                                   0, 0)  # not used


def set_run_font(run, size=10.5, bold=False, color=None, cn=FONT_CN):
    run.font.name = FONT_EN
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.append(rFonts)
    rFonts.set(qn('w:eastAsia'), cn)


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)


def set_cell_margins(table, top=40, bottom=40, left=70, right=70):
    tblPr = table._tbl.tblPr
    mar = OxmlElement('w:tblCellMar')
    for tag, val in (('top', top), ('left', left), ('bottom', bottom), ('right', right)):
        el = OxmlElement('w:' + tag)
        el.set(qn('w:w'), str(val))
        el.set(qn('w:type'), 'dxa')
        mar.append(el)
    tblPr.append(mar)


def repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement('w:tblHeader')
    el.set(qn('w:val'), 'true')
    trPr.append(el)


def no_split(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement('w:cantSplit')
    el.set(qn('w:val'), 'true')
    trPr.append(el)


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size=9.5, bold=True, color=DARK, cn=FONT_HEAD_CN)
    return p


def set_fixed_layout(table, widths_cm):
    tbl = table._tbl
    tblPr = tbl.tblPr
    layout = OxmlElement('w:tblLayout')
    layout.set(qn('w:type'), 'fixed')
    tblPr.append(layout)
    total_twips = int(sum(widths_cm) * 567)
    tblW = tblPr.find(qn('w:tblW'))
    if tblW is None:
        tblW = OxmlElement('w:tblW')
        tblPr.append(tblW)
    tblW.set(qn('w:w'), str(total_twips))
    tblW.set(qn('w:type'), 'dxa')
    grid = tbl.tblGrid
    for gc, w in zip(grid.gridCol_lst, widths_cm):
        gc.set(qn('w:w'), str(int(w * 567)))


def add_table(doc, headers, rows, widths=None, font_size=8.5,
              highlight_rows=None, bold_rows=None, center_first=False):
    highlight_rows = set(highlight_rows or [])
    bold_rows = set(bold_rows or [])
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_cell_margins(table)
    hdr = table.rows[0]
    repeat_header(hdr)
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        shade(cell, HEADER_BG)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(str(h))
        set_run_font(r, size=font_size, bold=True,
                     color=RGBColor(0xFF, 0xFF, 0xFF), cn=FONT_HEAD_CN)
    for ri, row in enumerate(rows):
        tr = table.add_row()
        no_split(tr)
        cells = tr.cells
        for ci, val in enumerate(row):
            cell = cells[ci]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if ri in highlight_rows:
                shade(cell, HILITE_BG)
            elif ri % 2 == 1:
                shade(cell, ALT_BG)
            p = cell.paragraphs[0]
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT
                           if (ci == 0 and not center_first)
                           else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(str(val))
            set_run_font(r, size=font_size, bold=(ri in bold_rows))
    if widths:
        set_fixed_layout(table, widths)
        for row in table.rows:
            for ci, w in enumerate(widths):
                row.cells[ci].width = Cm(w)
    return table


def add_para(doc, text, size=10.5, bold=False, align=None, space_after=4,
             color=None, style=None, first_line_indent=None):
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if first_line_indent is not None:
        p.paragraph_format.first_line_indent = Cm(first_line_indent)
    r = p.add_run(text)
    set_run_font(r, size=size, bold=bold, color=color)
    return p


def add_bullet(doc, text, bold_prefix=None):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.12
    if bold_prefix:
        r = p.add_run(bold_prefix)
        set_run_font(r, size=10.5, bold=True)
    r = p.add_run(text)
    set_run_font(r, size=10.5)
    return p


def add_heading(doc, text, level=1):
    h = doc.add_heading(level=level)
    h.paragraph_format.space_before = Pt(10 if level == 1 else 7)
    h.paragraph_format.space_after = Pt(4)
    r = h.add_run(text)
    set_run_font(r, size=14 if level == 1 else 11.5, bold=True,
                 color=DARK, cn=FONT_HEAD_CN)
    return h


def add_page_field(paragraph, before='第 ', mid=' 页 / 共 ', after=' 页'):
    def field(instr):
        r = paragraph.add_run()
        fld1 = OxmlElement('w:fldChar'); fld1.set(qn('w:fldCharType'), 'begin')
        it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = instr
        fld2 = OxmlElement('w:fldChar'); fld2.set(qn('w:fldCharType'), 'end')
        r._r.append(fld1); r._r.append(it); r._r.append(fld2)
        return r
    r = paragraph.add_run(before); set_run_font(r, size=8.5, color=RGBColor(0x66, 0x66, 0x66))
    r = field('PAGE'); set_run_font(r, size=8.5, color=RGBColor(0x66, 0x66, 0x66))
    r = paragraph.add_run(mid); set_run_font(r, size=8.5, color=RGBColor(0x66, 0x66, 0x66))
    r = field('NUMPAGES'); set_run_font(r, size=8.5, color=RGBColor(0x66, 0x66, 0x66))
    r = paragraph.add_run(after); set_run_font(r, size=8.5, color=RGBColor(0x66, 0x66, 0x66))


def build():
    em = json.load(open(os.path.join(PERF, 'extra_metrics.json')))
    st = json.load(open(os.path.join(PERF, 'statistical_tests.json')))
    ablation = json.load(open(os.path.join(ABL_DIR, 'ablation_summary.json')))
    per_label_roc = {r['tag']: r for r in csv.DictReader(
        open(os.path.join(PERF, 'per_label_roc_auc.tsv')), delimiter='\t')}

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(1.7)
    sec.top_margin = sec.bottom_margin = Cm(1.7)

    normal = doc.styles['Normal']
    normal.font.name = FONT_EN
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn('w:eastAsia'), FONT_CN)

    # footer
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run('MTG-Jamendo · Baseline vs my_method 实验结果报告 · ')
    set_run_font(r, size=8.5, color=RGBColor(0x66, 0x66, 0x66))
    add_page_field(fp)

    # ---------------- title ----------------
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run('MTG-Jamendo 自动标签任务\nBaseline 与改进方法（my_method）实验结果报告')
    set_run_font(r, size=18, bold=True, color=DARK, cn=FONT_HEAD_CN)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run('数据划分：split-0　|　子集：all（183 类）　|　报告日期：2026-12-26')
    set_run_font(r, size=10, color=RGBColor(0x59, 0x59, 0x59))

    # ---------------- abstract ----------------
    macro = em['macro']
    roc = macro['roc_auc']
    pr = macro['pr_auc']
    f1 = macro['f1']
    add_para(doc,
             '本报告汇总 MTG-Jamendo 自动标签任务上官方 baseline（scripts/baseline）与改进方法 '
             'my_method（scripts/my_method）在 split-0 测试集上的性能对比、95% 置信区间、'
             '统计假设检验以及 my_method 的消融实验结果。测试集包含 11,565 首曲目、183 个标签。',
             first_line_indent=0.74, space_after=4)
    add_para(doc,
             '主要结论：my_method 将 macro ROC-AUC 从 %.4f 提升至 %.4f（Δ=%+.4f，95%% CI [%+.4f, %+.4f]），'
             'macro PR-AUC 从 %.4f 提升至 %.4f（Δ=%+.4f，95%% CI [%+.4f, %+.4f]），'
             'macro F1@0.5 从 %.4f 提升至 %.4f（Δ=%+.4f，95%% CI [%+.4f, %+.4f]）。'
             '配对 bootstrap 检验与逐标签 DeLong 检验均表明提升具有统计学显著性（α=0.05）。'
             % (roc['baseline'], roc['new'], roc['diff_new_minus_baseline'],
                roc['diff_ci95_low'], roc['diff_ci95_high'],
                pr['baseline'], pr['new'], pr['diff_new_minus_baseline'],
                pr['diff_ci95_low'], pr['diff_ci95_high'],
                f1['baseline'], f1['new'], f1['diff_new_minus_baseline'],
                f1['diff_ci95_low'], f1['diff_ci95_high']),
             first_line_indent=0.74, space_after=6)

    # ---------------- 1. setup ----------------
    add_heading(doc, '1  实验设置', 1)
    add_para(doc,
             '数据集为 MTG-Jamendo 的 all 子集（split-0）：训练集 32,859 首、验证集 11,101 首、'
             '测试集 11,565 首；标签共 183 个，其中 genre 87 个、instrument 40 个、mood/theme 56 个。'
             '性能指标采用三标签宏平均（macro）：ROC-AUC、PR-AUC（average precision）和 F1（固定阈值 0.5，'
             'zero_division=0）。置信区间均由测试集样本级配对 bootstrap 得到（B=2000，seed=42，'
             '百分位法 2.5%/97.5%）。', first_line_indent=0.74)
    add_caption(doc, '表 1  Baseline 与 my_method 的实验配置对比')
    add_table(
        doc,
        ['项目', 'Baseline（官方 scripts/baseline）', 'my_method（scripts/my_method）'],
        [
            ['模型结构', '5 层 VGG-like CNN（Conv-BN-ELU-MaxPool）',
             '残差 SE-CNN + 频率均值/最大值池化 + BiGRU + 时间注意力/均值/最大值池化 + MLP 分类头'],
            ['输入与测试', '中心裁剪 29.1 s（96×1364）；单裁剪测试',
             '整首 log-mel；训练随机裁剪 29.1 s；测试 5-crop TTA（概率平均）'],
            ['损失函数', 'BCE（Sigmoid 输出）', 'Asymmetric Loss（ASL）'],
            ['优化与外层训练', 'Adam(1e-4) → SGD 阶梯式学习率；500 epoch',
             'AdamW(3e-4)+warmup 3+cosine；AMP、梯度裁剪 5.0；早停 patience=20（最多 100 epoch）'],
            ['数据增强', '无', '随机增益/高斯噪声、SpecAugment、Mixup'],
            ['模型选择', '验证集 macro ROC-AUC 最优', '验证集 macro ROC-AUC 最优（完整数据 split-0，seed=42）'],
            ['运行数据来源', '结果目录 results/（官方 baseline，all split-0）',
             '结果目录 results_my_method/（100 epoch 训练，5-crop TTA 测试）'],
        ],
        widths=[2.5, 6.8, 8.0], font_size=8.5)

    add_para(doc,
             '统计检验方法：（1）对总体 macro 指标差值（my_method − baseline）做配对 bootstrap 检验，'
             '计算差值的 95% 百分位置信区间、bootstrap 标准误、z 统计量及双侧 p 值（以观测差值为中心构造'
             '中心化 bootstrap 零分布；p 值下限为 1/(B+1)=5.00×10⁻⁴），并给出正态近似 p 值；'
             '（2）逐标签 ROC-AUC 采用配对 DeLong 检验，并使用 Holm-Bonferroni 校正控制多重比较；'
             '（3）逐标签 PR-AUC 采用配对 bootstrap 检验（B=2000），同样使用 Holm 校正。'
             '显著性水平 α=0.05。',
             first_line_indent=0.74)

    # ---------------- 2. main results ----------------
    add_heading(doc, '2  主要性能结果', 1)
    add_caption(doc, '表 2  Baseline 与 my_method 的总体测试性能（split-0，all，183 类，95% CI）')
    add_table(
        doc,
        ['方法', 'Macro ROC-AUC [95% CI]', 'Macro PR-AUC [95% CI]', 'Macro F1@0.5 [95% CI]'],
        [
            ['Baseline',
             '%.4f [%.4f, %.4f]' % (roc['baseline'], roc['baseline_ci95_low'], roc['baseline_ci95_high']),
             '%.4f [%.4f, %.4f]' % (pr['baseline'], pr['baseline_ci95_low'], pr['baseline_ci95_high']),
             '%.4f [%.4f, %.4f]' % (f1['baseline'], f1['baseline_ci95_low'], f1['baseline_ci95_high'])],
            ['my_method',
             '%.4f [%.4f, %.4f]' % (roc['new'], roc['new_ci95_low'], roc['new_ci95_high']),
             '%.4f [%.4f, %.4f]' % (pr['new'], pr['new_ci95_low'], pr['new_ci95_high']),
             '%.4f [%.4f, %.4f]' % (f1['new'], f1['new_ci95_low'], f1['new_ci95_high'])],
            ['Δ (my_method − Baseline)',
             '%+.4f [%+.4f, %+.4f]' % (roc['diff_new_minus_baseline'], roc['diff_ci95_low'], roc['diff_ci95_high']),
             '%+.4f [%+.4f, %+.4f]' % (pr['diff_new_minus_baseline'], pr['diff_ci95_low'], pr['diff_ci95_high']),
             '%+.4f [%+.4f, %+.4f]' % (f1['diff_new_minus_baseline'], f1['diff_ci95_low'], f1['diff_ci95_high'])],
        ],
        widths=[3.6, 4.4, 4.4, 4.4], font_size=9,
        bold_rows=[1], highlight_rows=[2])
    add_para(doc,
             '注：F1 以固定阈值 0.5 计算。Baseline 采用 BCE+Sigmoid，其预测概率整体偏低'
             '（测试集中仅 0.28% 的预测概率 ≥0.5），因此固定阈值 0.5 下的 F1 极低（0.0208）；'
             'ROC-AUC 与 PR-AUC 为阈值无关指标。作为诊断，在测试集上扫描全局阈值时，baseline 的'
             '最佳 macro F1 为 0.0996（阈值 0.05），my_method 为 0.1473（阈值 0.45），'
             '两者仍有明显差距；但该“最佳阈值”结果属于测试集上界，不作为正式评测指标。',
             size=9, color=RGBColor(0x59, 0x59, 0x59), first_line_indent=0.6)

    add_caption(doc, '表 3  分类别宏平均性能对比（括号内为标签数；每格为 值 [95% CI]）')
    cat_order = [('genre', 'genre (87)'), ('instrument', 'instrument (40)'), ('mood/theme', 'mood/theme (56)')]
    metric_names = [('roc_auc', 'ROC-AUC'), ('pr_auc', 'PR-AUC'), ('f1', 'F1@0.5')]
    rows = []
    for key, label in cat_order:
        for mkey, mlabel in metric_names:
            v = em['category'][key][mkey]
            rows.append([
                label, mlabel,
                '%.4f [%.4f, %.4f]' % (v['baseline'], v['baseline_ci95_low'], v['baseline_ci95_high']),
                '%.4f [%.4f, %.4f]' % (v['new'], v['new_ci95_low'], v['new_ci95_high']),
                '%+.4f [%+.4f, %+.4f]' % (v['diff_new_minus_baseline'], v['diff_ci95_low'], v['diff_ci95_high']),
            ])
    add_table(
        doc,
        ['类别（标签数）', '指标', 'Baseline [95% CI]', 'my_method [95% CI]', 'Δ (my − baseline) [95% CI]'],
        rows, widths=[2.9, 1.7, 4.2, 4.2, 4.4], font_size=8.5)
    add_para(doc,
             '三个标签类别上 my_method 均显著优于 baseline：ROC-AUC 提升 +0.0491（mood/theme）至 '
             '+0.0618（instrument），PR-AUC 提升 +0.0295 至 +0.0500，F1@0.5 提升 +0.0742 至 +0.1343；'
             '所有类别、所有指标的配对 bootstrap 95% CI 均不包含 0（p 均达到 bootstrap 下限 5.00×10⁻⁴）。',
             first_line_indent=0.74)

    # ---------------- 3. hypothesis tests ----------------
    add_heading(doc, '3  假设检验结果', 1)
    add_para(doc,
             '原假设 H0：baseline 与 my_method 的总体测试性能无差异（差值=0）。'
             '总体指标使用配对 bootstrap 检验，逐标签分别使用配对 DeLong 检验（ROC-AUC）和配对 bootstrap '
             '检验（PR-AUC），多重比较采用 Holm-Bonferroni 校正。')
    add_caption(doc, '表 4  总体 macro 指标的配对 bootstrap 检验（B=2000，seed=42）')
    rows = []
    for name, v in [('Macro ROC-AUC', roc), ('Macro PR-AUC', pr), ('Macro F1@0.5', f1)]:
        rows.append([
            name,
            '%+.4f' % v['diff_new_minus_baseline'],
            '[%+.4f, %+.4f]' % (v['diff_ci95_low'], v['diff_ci95_high']),
            '%.4f' % v['bootstrap_se'],
            '%.2f' % v['bootstrap_z'],
            sci(v['p_value_paired_bootstrap'], 3),
            sci(v['p_value_normal_approx'], 2),
            '显著' if v['significant_at_alpha'] else '不显著',
        ])
    add_table(
        doc,
        ['指标', 'Δ (my − baseline)', 'Δ 的 95% CI', 'Bootstrap SE', 'z', 'p（配对 bootstrap）',
         'p（正态近似）', '结论（α=0.05）'],
        rows, widths=[2.3, 1.8, 2.6, 1.5, 1.1, 2.1, 2.0, 2.0], font_size=8.5)
    add_para(doc,
             '注：配对 bootstrap p 值受限于重采样次数（下限 1/(B+1)=5.00×10⁻⁴），因此报告中以 '
             '“p < 0.001（bootstrap 下限）”理解；正态近似 p 值仅供参考。三个总体指标的 95% CI 均远高于 0，'
             '在 α=0.05 下拒绝原假设，my_method 显著优于 baseline。',
             size=9, color=RGBColor(0x59, 0x59, 0x59), first_line_indent=0.6)

    dl = st['per_label_delong_test_summary']
    prl = st['per_label_pr_auc_test_summary']
    add_caption(doc, '表 5  逐标签统计检验汇总（183 个标签，Holm-Bonferroni 校正）')
    add_table(
        doc,
        ['检验方法', '指标', '标签数', 'my_method 更好', 'baseline 更好', '名义 p<0.05',
         'Holm 校正后显著', '最小原始 p', '最小 Holm p'],
        [
            ['配对 DeLong 检验', 'ROC-AUC', str(dl['n_labels_tested']), str(dl['n_new_better']),
             str(dl['n_baseline_better']), str(dl['n_significant_nominal_alpha']),
             str(dl['n_significant_holm_alpha']), sci(dl['min_delong_p_value'], 2),
             sci(dl['min_holm_p_value'], 2)],
            ['配对 bootstrap 检验', 'PR-AUC', str(prl['n_labels_tested']), str(prl['n_new_better']),
             str(prl['n_baseline_better']), str(prl['n_significant_nominal_alpha']),
             str(prl['n_significant_holm_alpha']), sci(prl['min_bootstrap_p_value'], 3),
             '%.4f' % prl['min_holm_p_value']],
        ],
        widths=[2.7, 1.3, 1.2, 1.9, 1.9, 1.8, 2.2, 2.0, 1.9], font_size=8.2)
    add_para(doc,
             '解读：ROC-AUC 方面，my_method 在 173/183 个标签上优于 baseline，其中 142 个标签名义 p<0.05，'
             '经 Holm 校正后仍有 91 个标签显著（最小 Holm p=4.13×10⁻⁶³）。PR-AUC 方面，my_method 在 '
             '169/183 个标签上更好，83 个标签名义 p<0.05；由于配对 bootstrap 的原始 p 值下限为 '
             '5.00×10⁻⁴，183 个标签经 Holm 校正后的最小可能 p 值为 183×5.00×10⁻⁴≈0.0915（>0.05），'
             '因此校正后显著数必然为 0（本例最小 Holm p=0.0915）。这反映的是 bootstrap 重采样次数的分辨率'
             '限制，而非效应不存在；PR-AUC 的整体提升已由表 4 的宏观检验确认。',
             first_line_indent=0.74)

    # ---------------- 4. ablation ----------------
    add_heading(doc, '4  消融实验结果', 1)
    add_para(doc,
             '消融实验针对 my_method，在 all / split-0 上进行，最多训练 100 epoch（早停 patience=20），'
             'batch size 32，seed=42，测试采用 5-crop TTA（除 no_multicrop_tta 外）。共 13 个变体：'
             '12 个重新训练并在训练后测试，no_multicrop_tta 仅做测试（复用 full 模型）。'
             '实验于 2026-12-25 17:21 至 2026-12-26 10:17 在两块 RTX 4090 上并行完成，13/13 状态均为 ok。'
             '表中 Δ 均为相对 full 变体的差值。', first_line_indent=0.74)

    order = [
        ('full', '完整改进模型（全部组件）'),
        ('no_residual', '去残差跳连'),
        ('no_se', '去 SE 通道注意力'),
        ('no_gru', '去 BiGRU 时序建模'),
        ('no_attention_pooling', 'mean+max 池化替代注意力池化'),
        ('freq_pooling_mean', '频率池化仅用 mean'),
        ('no_random_crop', '中心裁剪替代随机裁剪'),
        ('no_specaug', '去 SpecAugment'),
        ('no_mixup', '去 Mixup'),
        ('no_augmentation', '去全部数据增强'),
        ('no_multicrop_tta', '单裁剪测试（复用 full）'),
        ('loss_bce', 'BCE 替代 ASL'),
        ('loss_focal', 'Focal 替代 ASL'),
    ]
    full = ablation['full']
    rows = []
    for key, desc in order:
        v = ablation[key]
        bm = os.path.join(ABL_DIR, key, 'best_metrics.json')
        if os.path.exists(bm):
            epoch = str(json.load(open(bm))['epoch'])
        else:
            epoch = '36*'
        rows.append([
            key, desc,
            f4(v['roc_auc']), f4(v['pr_auc']), f4(v['f1']),
            sf4(v['roc_auc'] - full['roc_auc']),
            sf4(v['pr_auc'] - full['pr_auc']),
            sf4(v['f1'] - full['f1']),
            epoch,
            '%.1f' % (v['elapsed_seconds'] / 60.0),
        ])
    add_caption(doc, '表 6  my_method 消融实验结果（split-0，all，183 类；* 表示复用 full 模型、最佳 epoch 为 full 的 36）')
    add_table(
        doc,
        ['变体', '说明', 'ROC-AUC', 'PR-AUC', 'F1', 'ΔROC', 'ΔPR', 'ΔF1', '最佳 epoch', '用时(min)'],
        rows,
        widths=[3.3, 4.2, 1.3, 1.3, 1.2, 1.3, 1.3, 1.3, 1.0, 1.05],
        font_size=7.8, highlight_rows=[0])
    add_para(doc,
             '注：消融实验为单 split、单 seed 结果。作为参照，my_method 单独训练（表 2）的测试结果为 '
             'ROC-AUC 0.8220 / PR-AUC 0.1378 / F1 0.1277，本次 full 变体重训为 0.8187 / 0.1343 / 0.1225，'
             '差异约 0.003，可视为训练随机性带来的波动。因此幅度小于约 0.003 ROC-AUC 的消融差异应谨慎解读。',
             size=9, color=RGBColor(0x59, 0x59, 0x59), first_line_indent=0.6)

    add_para(doc, '消融要点：', bold=True, space_after=2)
    add_bullet(doc, '去除全部数据增强（no_augmentation）后 ROC-AUC −0.0165、PR-AUC −0.0149、F1 −0.0183，'
                    '且最佳 epoch 提前到第 10 轮，是单一训练策略中影响最大的组件；5-crop TTA 也带来'
                    ' ROC-AUC −0.0173、PR-AUC −0.0103 的下降。',
               '贡献最大的组件：')
    add_bullet(doc, '残差连接（no_residual：ROC-AUC −0.0057、PR-AUC −0.0055）、随机裁剪（−0.0044）、'
                    'SpecAugment（−0.0041）有稳定正向作用。')
    add_bullet(doc, 'BiGRU（no_gru：ROC-AUC −0.0003）、Mixup（no_mixup：−0.0021，但 F1 +0.0095）、'
                    '频率池化仅 mean（−0.0004，PR-AUC +0.0023）影响很小或接近噪声。',
               '影响很小的组件：')
    add_bullet(doc, '去掉 SE（no_se：ROC-AUC +0.0012、PR-AUC +0.0060、F1 +0.0105）或将注意力池化换为 '
                    'mean+max（no_attention_pooling：ROC-AUC +0.0012、PR-AUC +0.0043、F1 +0.0121）'
                    '在该设置下均未变差，说明这两项组件可考虑移除以简化模型。',
               '无收益、可简化的组件：')
    add_bullet(doc, 'BCE 的 ROC-AUC/PR-AUC 略高于 ASL（+0.0020/+0.0070），但固定 0.5 阈值下 F1 从 0.1225 '
                    '降至 0.0560（概率校准时移，排序能力未下降）；Focal 所有指标均劣于 ASL。'
                    '若选用 BCE，需要重新校准/选择阈值。',
               '损失函数：')

    # ---------------- 5. conclusions ----------------
    add_heading(doc, '5  结论与建议', 1)
    add_bullet(doc, 'my_method 在全部三项总体指标和三个标签类别上均显著优于官方 baseline，'
                    'macro ROC-AUC 提升 +0.0529，macro PR-AUC 提升 +0.0414，表明所提改进有效。')
    add_bullet(doc, '逐标签检验显示 173/183 个标签的 ROC-AUC 提升（91 个经 Holm 校正显著），'
                    '169/183 个标签的 PR-AUC 提升；PR-AUC 的 Holm 显著性受 bootstrap p 值下限限制。')
    add_bullet(doc, '消融表明最关键的增益来自数据增强（特别是随机裁剪、SpecAugment、Mixup 的组合）、'
                    '5-crop TTA 与残差连接；SE 注意力与注意力池化在该配置下没有带来额外收益，'
                    '可考虑简化为 mean+max 池化与无 SE 的残差网络。')
    add_bullet(doc, '需要注意：主对比和消融均基于单 split（split-0）与单训练 seed；bootstrap 置信区间'
                    '只刻画测试集抽样不确定性，不包含训练随机性。正式结论建议补充多 split/多 seed 重复实验。')
    add_bullet(doc, 'F1 对阈值和概率校准敏感，建议后续报告同时给出阈值无关指标（ROC-AUC / PR-AUC）'
                    '以及在验证集上选定的最优阈值 F1。')

    # ---------------- 6. artifacts ----------------
    add_heading(doc, '6  结果文件与复现', 1)
    add_caption(doc, '表 7  关键结果文件')
    add_table(
        doc,
        ['内容', '路径'],
        [
            ['Baseline 测试预测与指标', FULL + '/results/{prd.npy, song_list.npy, roc_auc_all_0.npy, pr_auc_all_0.npy}'],
            ['my_method 测试预测与指标', FULL + '/results_my_method/{prd.npy, song_list.npy, metrics_all_0.json, roc_auc_all_0.npy, pr_auc_all_0.npy}'],
            ['置信区间与逐标签指标', REPO + '/scripts/performance_metrics/results/{performance_metrics.json, macro_*.tsv, per_label_roc_auc.tsv, per_label_pr_auc.tsv}'],
            ['统计检验结果', REPO + '/scripts/performance_metrics/results/{statistical_tests.json, statistical_tests_summary.tsv, per_label_delong_tests.tsv, per_label_pr_auc_bootstrap_tests.tsv}'],
            ['补充指标（F1 CI / 分类别）', REPO + '/scripts/performance_metrics/results/{extra_metrics.json, per_label_f1.tsv}'],
            ['消融实验结果', ABL_DIR + '/{ablation_summary.json, ablation_summary.tsv, ablation_report.md}'],
            ['训练与测试日志', FULL + '/logs/{train_all.log, test_all.log, train_my_method_all.log, test_my_method_all.log, ablation_my_method_runner.log}'],
        ],
        widths=[4.0, 13.3], font_size=8.5)
    add_para(doc,
             '复现命令（在仓库根目录执行）：\n'
             'python3 scripts/performance_metrics/my_performance_metrics.py --n-bootstrap 1000 --seed 42\n'
             'python3 scripts/performance_metrics/my_statistical_tests.py --n-bootstrap 2000 --seed 42\n'
             'python3 scripts/performance_metrics/my_extra_metrics.py',
             size=9, first_line_indent=0)

    # ---------------- Appendix A ----------------
    add_heading(doc, '附录 A  逐标签 ROC-AUC 变化最大的标签', 1)
    per_label = {r['tag']: r for r in st['per_label']}
    tags_sorted = sorted(per_label.values(),
                         key=lambda r: r['diff_new_minus_baseline'], reverse=True)

    def pl_rows(entries):
        rows = []
        for r in entries:
            t = r['tag']
            src = per_label_roc[t]
            rows.append([
                t,
                '%.4f [%.4f, %.4f]' % (float(src['baseline_roc_auc']),
                                       float(src['baseline_roc_ci95_low']),
                                       float(src['baseline_roc_ci95_high'])),
                '%.4f [%.4f, %.4f]' % (float(src['new_roc_auc']),
                                       float(src['new_roc_ci95_low']),
                                       float(src['new_roc_ci95_high'])),
                '%+.4f' % r['diff_new_minus_baseline'],
                sci(r['delong_p_value'], 2),
                sci(r['holm_p_value'], 2) if r.get('holm_p_value') is not None else '—',
            ])
        return rows

    add_caption(doc, '表 A1  ROC-AUC 提升最大的 10 个标签')
    add_table(
        doc,
        ['标签', 'Baseline ROC-AUC [95% CI]', 'my_method ROC-AUC [95% CI]', 'Δ', 'DeLong p', 'Holm p'],
        pl_rows(tags_sorted[:10]), widths=[3.6, 4.1, 4.1, 1.5, 2.2, 2.2], font_size=8.2)
    add_caption(doc, '表 A2  ROC-AUC 下降最多的 5 个标签')
    add_table(
        doc,
        ['标签', 'Baseline ROC-AUC [95% CI]', 'my_method ROC-AUC [95% CI]', 'Δ', 'DeLong p', 'Holm p'],
        pl_rows(list(reversed(tags_sorted[-5:]))), widths=[3.6, 4.1, 4.1, 1.5, 2.2, 2.2], font_size=8.2)

    # ---------------- Appendix B ----------------
    doc.add_page_break()
    add_heading(doc, '附录 B  补充：moodtheme 最小数据 baseline 结果', 1)
    try:
        r_mood = np.load(os.path.join(MIN, 'results', 'roc_auc_moodtheme_0.npy'))
        p_mood = np.load(os.path.join(MIN, 'results', 'pr_auc_moodtheme_0.npy'))
        mood_roc, mood_pr = float(np.nanmean(r_mood)), float(np.nanmean(p_mood))
        add_para(doc,
                 '在仅下载 moodtheme 子集 melspec 的早期阶段，使用官方 baseline（500 epoch，split-0，56 个 '
                 'mood/theme 标签）得到测试集 macro ROC-AUC = %.4f、macro PR-AUC = %.4f（未计算 95%% CI）。'
                 '该结果来自另一个数据子集与独立训练，仅作数据链路与 baseline 可运行性的补充记录，'
                 '不与本报告第 2–3 节 all 子集对比作统计检验。' % (mood_roc, mood_pr),
                 first_line_indent=0.74)
        add_caption(doc, '表 B1  moodtheme 子集 baseline 测试结果（补充）')
        add_table(
            doc,
            ['子集', '标签数', '测试曲目数', 'Macro ROC-AUC', 'Macro PR-AUC', '备注'],
            [['moodtheme', str(len(r_mood)), '4,231', '%.4f' % mood_roc, '%.4f' % mood_pr,
              '最小数据（moodtheme）独立实验']],
            widths=[2.2, 1.5, 2.0, 2.6, 2.6, 6.9], font_size=8.5)
    except Exception as exc:  # noqa: BLE001
        add_para(doc, '（moodtheme 补充结果文件不可用：%s）' % exc)

    doc.save(OUT)
    print('saved', OUT)


if __name__ == '__main__':
    build()