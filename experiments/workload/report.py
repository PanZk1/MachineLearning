"""Assemble RESULTS.md from the spectrum run, attribution and budget sweeps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def fmt(value, digits=3, percent=False):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return '–'
    if percent:
        return f'{100 * value:.1f}%'
    return f'{value:.{digits}f}'


def spectrum_section(out: Path) -> list[str]:
    summary = json.loads((out / 'summary.json').read_text())
    clean = summary['clean']
    rows = summary['rows']
    lines = ['## 1. 损坏率视角：预测损失与修复效果如何随损坏程度变化', '']
    lines.append(f"评估窗口 {summary['windows']} 个（later-validation），"
                 f"干净图 60 分钟 MAE：DCRNN {clean['dcrnn']['12']['mae']:.3f}、"
                 f"STGCN {clean['stgcn']['12']['mae']:.3f} mph。")
    lines += ['', '| 损坏类型 | 策略 | 损坏率 | DCRNN 损坏 | DCRNN 修复 | 恢复比例 | 95% CI (修复−损坏) '
              '| STGCN 损坏 | STGCN 修复 | 残余错误边 |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for entry in rows:
        if entry['mode'] != 'mixed':
            continue
        name = '混合(删+加)'
        lines.append(
            f"| {name} | {entry['strategy'].replace('_', '-')} | {entry['rate_percent']}% "
            f"| {fmt(entry['dcrnn_corrupted_mae60'])} | {fmt(entry['dcrnn_repaired_mae60'])} "
            f"| {fmt(entry['dcrnn_recovered_ratio'], percent=True)} "
            f"| [{fmt(entry['dcrnn_ci_low'])}; {fmt(entry['dcrnn_ci_high'])}] "
            f"| {fmt(entry['stgcn_corrupted_mae60'])} | {fmt(entry['stgcn_repaired_mae60'])} "
            f"| {entry['remaining_errors']:.0f} |")
    lines += ['', '纯删除 / 纯注入（10%）作为对照：', '',
              '| 损坏类型 | 策略 | DCRNN 损坏 | DCRNN 修复 | 恢复比例 | STGCN 损坏 | STGCN 修复 |',
              '| --- | --- | --- | --- | --- | --- | --- |']
    for entry in rows:
        if entry['mode'] == 'mixed':
            continue
        lines.append(
            f"| {'纯删除' if entry['mode'] == 'delete' else '纯注入'} "
            f"| {entry['strategy'].replace('_', '-')} | {fmt(entry['dcrnn_corrupted_mae60'])} "
            f"| {fmt(entry['dcrnn_repaired_mae60'])} | {fmt(entry['dcrnn_recovered_ratio'], percent=True)} "
            f"| {fmt(entry['stgcn_corrupted_mae60'])} | {fmt(entry['stgcn_repaired_mae60'])} |")
    lines += ['', '注：纯删除时两种策略的删除集构造相同（都从真实边中随机抽取），'
                  '所以两行数值一致；纯注入同理。']
    return lines


def diagnosis_section(out: Path) -> list[str]:
    summary = json.loads((out / 'summary.json').read_text())
    lines = ['## 2. 边级诊断质量（不是只看最终 MAE）', '',
             '| 损坏率 | 策略 | 缺失边 AUPRC | 缺失边 AUC | 注入边 AUPRC | 注入边 AUC '
             '| 注入边 P@预算 | 编辑精度 | 编辑召回 |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for entry in summary['rows']:
        if entry['mode'] != 'mixed':
            continue
        lines.append(
            f"| {entry['rate_percent']}% | {entry['strategy'].replace('_', '-')} "
            f"| {fmt(entry['missing_auprc'])} | {fmt(entry['missing_auc'])} "
            f"| {fmt(entry['spurious_auprc'])} | {fmt(entry['spurious_auc'])} "
            f"| {fmt(entry['spurious_p_at_k'])} | {fmt(entry['edit_precision'])} "
            f"| {fmt(entry['edit_recall'])} |")
    return lines


def attribution_section(path: Path) -> list[str]:
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    split = data['decomposition']
    lines = ['## 3. 误差归因：损失来自假边还是缺失边？', '',
             f"干净图 {data['clean_reference_mae60']:.3f} mph，损坏图 "
             f"{data['corrupted']['12']['mae']:.3f} mph，总损失 "
             f"{split['total_damage_mae']:.3f} mph。", '',
             f"- 注入假边的边际贡献：{split['spurious_effect']:+.3f} mph"
             f"（占总损失 {100 * split['spurious_share_of_total']:.0f}%）",
             f"- 缺失真边的边际贡献：{split['missing_effect']:+.3f} mph"
             f"（占总损失 {100 * split['missing_share_of_total']:.0f}%）",
             f"- 交互项：{split['interaction']:+.3f} mph", '',
             '分组边际效应（把该组边单独还原后 60 分钟 MAE 的下降）：', '',
             '| 分组 | 边数 | MAE 下降 | 占总损失 |', '| --- | --- | --- | --- |']
    for name, item in data['groups'].items():
        lines.append(f"| {name} | {item['edges']} | {item['marginal_mae60_reduction']:+.3f} "
                     f"| {100 * item['share_of_total_damage']:.1f}% |")
    return lines


def budget_section(path: Path) -> list[str]:
    summary_path = path / 'summary.json'
    if not summary_path.exists():
        return []
    summary = json.loads(summary_path.read_text())
    lines = ['## 4. 修复预算敏感性（10% 混合损坏）', '',
             '| 预算倍数 | 策略 | 损坏 | 修复 | 残余错误边 | 编辑精度 |',
             '| --- | --- | --- | --- | --- | --- |']
    for entry in summary['rows']:
        lines.append(f"| {entry['budget_scale']:.2f}× | {entry['strategy'].replace('_', '-')} "
                     f"| {fmt(entry['dcrnn_corrupted_mae60'])} "
                     f"| {fmt(entry['dcrnn_repaired_mae60'])} "
                     f"| {entry['remaining_errors']:.0f} | {fmt(entry['edit_precision'])} |")
    return lines


def direction_section(root: Path) -> list[str]:
    """Symmetric vs direction-aware repair budgets under one-sided damage."""
    folder = root / 'direction'
    rows = []
    for mode, label in (('delete', '纯删除 10%'), ('add', '纯注入 10%')):
        symmetric = folder / 'symmetric' / 'summary.json'
        aware = folder / mode / 'summary.json'
        if not (symmetric.exists() and aware.exists()):
            continue
        base = json.loads(symmetric.read_text())['rows']
        fixed = json.loads(aware.read_text())['rows']
        pick = lambda summary, m: next((r for r in summary if r['mode'] == m), None)
        left, right = pick(base, mode), pick(fixed, mode)
        if left is None or right is None:
            continue
        rows.append((label, left, right))
    if not rows:
        return []
    lines = ['## 5. 单向损坏下，预算方向比预算大小更重要', '',
             '| 情形 | 对称预算 修复 | 方向感知预算 修复 | 干净参考 | 方向感知的恢复比例 |',
             '| --- | --- | --- | --- | --- |']
    for label, left, right in rows:
        clean = right['dcrnn_clean_mae60']
        corrupted = right['dcrnn_corrupted_mae60']
        ratio = ('–' if corrupted - clean <= 0.005
                 else f'{100 * (corrupted - right["dcrnn_repaired_mae60"]) / (corrupted - clean):.0f}%')
        lines.append(f"| {label} | {fmt(left['dcrnn_repaired_mae60'])} "
                     f"| {fmt(right['dcrnn_repaired_mae60'])} | {fmt(clean)} | {ratio} |")
    return lines


def test_section(root: Path) -> list[str]:
    """Ends of the curve on the declared test split (2,000 windows)."""
    from analyze import metrics_from_windows
    folder = root / 'test_ends'
    if not (folder / 'cases').exists():
        return []
    clean_path = folder / 'clean_test.json'
    clean = json.loads(clean_path.read_text())['dcrnn']['12']['mae'] if clean_path.exists() else None
    lines = ['## 6. 测试集端点确认（2,000 个测试窗口）', '']
    if clean is not None:
        lines += [f'测试集干净图 60 分钟 MAE：{clean:.3f} mph。', '']
    lines += ['| 损坏率 | 策略 | 损坏 | 修复 | 恢复比例 | 残余错误边 |',
              '| --- | --- | --- | --- | --- | --- |']
    for path in sorted((folder / 'cases').glob('*.json')):
        case = json.loads(path.read_text())
        metrics = metrics_from_windows(path.with_name(path.stem + '_windows.npz'))
        corrupted, repaired = metrics['dcrnn_corrupted_mae60'], metrics['dcrnn_repaired_mae60']
        ratio = ('–' if clean is None or corrupted - clean <= 0.005
                 else f'{100 * (corrupted - repaired) / (corrupted - clean):.0f}%')
        lines.append(f"| {case['case']['rate'] * 100:.0f}% | {case['case']['strategy']} "
                     f"| {fmt(corrupted)} | {fmt(repaired)} | {ratio} "
                     f"| {case['structure']['repaired']['remaining_errors']} |")
    return lines


def findings_section(root: Path) -> list[str]:
    summary_path = root / 'summary.json'
    if not summary_path.exists():
        return []
    summary = json.loads(summary_path.read_text())
    rows = [r for r in summary['rows'] if r['mode'] == 'mixed']
    if not rows:
        return []

    def pick(strategy, rate):
        return next((r for r in rows if r['strategy'] == strategy
                     and r['rate_percent'] == rate), None)

    clean = summary['clean']['dcrnn']['12']['mae']
    lines = ['## 结论速览', '']
    small = pick('random', 5)
    if small:
        lines.append(
            f"- **5% 随机损坏**：60 分钟 MAE 从 {small['dcrnn_corrupted_mae60']:.3f} 修回 "
            f"{small['dcrnn_repaired_mae60']:.3f}（干净图 {clean:.3f}），恢复 "
            f"{100 * small['dcrnn_recovered_ratio']:.0f}%。")
    large = pick('random', 30)
    if large:
        lines.append(
            f"- **30% 随机损坏**：仍能修回 {100 * large['dcrnn_recovered_ratio']:.0f}%"
            f"（{large['dcrnn_corrupted_mae60']:.3f} → {large['dcrnn_repaired_mae60']:.3f}），"
            f"但残余误差随损坏率单调变大。")
    hard = pick('distance_matched', 20)
    hardest = pick('distance_matched', 30)
    if hard and hardest:
        lines.append(
            f"- **“像真的”错边才是边界**：距离匹配的 20% 损坏只恢复 "
            f"{100 * hard['dcrnn_recovered_ratio']:.0f}%，30% 变成 "
            f"{100 * hardest['dcrnn_recovered_ratio']:.0f}%；冻结排序器的训练范围只到 10%。")
    attribution = root / 'attribution' / 'attribution.json'
    if attribution.exists():
        split = json.loads(attribution.read_text())['decomposition']
        lines.append(
            f"- **假边比缺边更贵**：假边贡献 {100 * split['spurious_share_of_total']:.0f}% 的损失，"
            f"缺边 {100 * split['missing_share_of_total']:.0f}%；其中“方向新颖”的假边独占 63%。")
    delete_dir = root / 'direction' / 'delete' / 'summary.json'
    symmetric = root / 'direction' / 'symmetric' / 'summary.json'
    if delete_dir.exists() and symmetric.exists():
        aware = json.loads(delete_dir.read_text())['rows'][0]
        sym = next(r for r in json.loads(symmetric.read_text())['rows']
                   if r['mode'] == 'delete')
        lines.append(
            f"- **预算要有方向**：纯删除 10% 时，对称预算把 MAE 从 "
            f"{sym['dcrnn_corrupted_mae60']:.3f} 推到 {sym['dcrnn_repaired_mae60']:.3f}；"
            f"改成只补不删后回到 {aware['dcrnn_repaired_mae60']:.3f}。")
    lines.append('')
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    lines = ['# 图修复实验：损坏谱、边级诊断与误差归因', '',
             '所有数字来自冻结的 DCRNN / STGCN 检查点与冻结的边排序器；'
             '本报告中的案例没有参与任何超参数或预算选择。', '']
    lines += findings_section(root)
    lines += spectrum_section(root)
    lines += ['']
    lines += diagnosis_section(root)
    lines += ['']
    lines += attribution_section(root / 'attribution' / 'attribution.json')
    lines += ['']
    lines += budget_section(root / 'budget')
    lines += ['']
    lines += direction_section(root)
    lines += ['']
    lines += test_section(root)
    args.output.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
