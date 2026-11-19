#!/usr/bin/env python3
"""Create one SVG plot of cropping area removed versus actual TrustMark recovery rate.

Inspired by WAVES's performance-versus-distortion visualization. NOT the WAVES normalized
quality metric, and no claims of full WAVES benchmarking or model accuracy.
"""
import argparse
import csv
import html
import statistics
from collections import defaultdict
from pathlib import Path


def svg_circle(x, y, r, color):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="white" stroke-width="2"/>'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('trials', type=Path, help='watermark_trials.csv from TrustMark decode')
    p.add_argument('--output', type=Path, default=None)
    args = p.parse_args()
    with args.trials.open(newline='', encoding='utf-8') as f:
        data = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in data:
        if row['operation'] == 'crop' and row['actual_area_removed_percent']:
            groups[row['condition']].append(row)
    if not groups:
        raise SystemExit('No cropping watermark trials to plot')
    output = args.output or args.trials.with_name('crop_recovery_waves_inspired.svg')
    w, h = 900, 560
    L, R, T, B = 95, 55, 75, 100
    px = lambda v: L + (float(v) / 55.0) * (w - L - R)
    py = lambda v: h - B - (float(v) / 100.0) * (h - B - T)
    shapes = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
              '<rect width="100%" height="100%" fill="white"/>',
              '<text x="95" y="38" font-size="22" font-family="Arial" fill="#1E293B" font-weight="bold">TrustMark Q — exact payload recovery after cropping</text>',
              '<text x="95" y="59" font-size="12" font-family="Arial" fill="#64748B">Observed pilot measurements · WAVES-inspired · not WAVES normalized quality score</text>']
    for value in range(0, 101, 20):
        y = py(value)
        shapes.extend([f'<line x1="{L}" y1="{y:.1f}" x2="{w-R}" y2="{y:.1f}" stroke="#E2E8F0"/>',
                       f'<text x="{L-12}" y="{y+5:.1f}" text-anchor="end" font-family="Arial" font-size="12" fill="#475569">{value}%</text>'])
    for value in range(0, 56, 10):
        x = px(value)
        shapes.extend([f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{h-B}" stroke="#F1F5F9"/>',
                       f'<text x="{x:.1f}" y="{h-B+26}" text-anchor="middle" font-family="Arial" font-size="12" fill="#475569">{value}</text>'])
    shapes.append(f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="#64748B"/>')
    shapes.append(f'<text x="{(w+L-R)/2}" y="{h-46}" text-anchor="middle" font-family="Arial" font-size="15">Actual image area removed (%)</text>')
    shapes.append(f'<text transform="translate(28,{(h-B+T)/2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="15">Exact payload recovery rate (%)</text>')
    pts_center, pts_offset = [], []
    for cond, subset in sorted(groups.items()):
        area = statistics.mean(float(r['actual_area_removed_percent']) for r in subset)
        recovery = 100 * sum(int(r['exact_payload_recovered']) for r in subset) / len(subset)
        point = (area, recovery, cond, len(subset))
        (pts_offset if 'offset' in cond else pts_center).append(point)
    pts_center.sort()
    if len(pts_center) >= 2:
        points = ' '.join(f'{px(x):.1f},{py(y):.1f}' for x, y, *_ in pts_center)
        shapes.append(f'<polyline points="{points}" fill="none" stroke="#2563EB" stroke-width="3"/>')
    for area, recovery, cond, n in pts_center:
        shapes.append(svg_circle(px(area), py(recovery), 7, '#2563EB'))
        label = f'{area:.1f}% · {recovery:.0f}% (n={n})'
        shapes.append(f'<text x="{px(area)+11:.1f}" y="{py(recovery)-12:.1f}" font-family="Arial" font-size="12" fill="#1E3A8A">{html.escape(label)}</text>')
    for area, recovery, cond, n in pts_offset:
        x, y = px(area), py(recovery)
        shapes.append(f'<rect x="{x-6:.1f}" y="{y-6:.1f}" width="12" height="12" fill="#D97706" stroke="white" stroke-width="2"/>')
        shapes.append(f'<text x="{x+12:.1f}" y="{y+15:.1f}" font-family="Arial" font-size="12" fill="#92400E">offset crop · {recovery:.0f}% (n={n})</text>')
    shapes.append(f'<text x="{L}" y="{h-14}" font-size="11" font-family="Arial" fill="#64748B">Center crops (blue); offset crop (orange). Results reflect the sample size shown, not generalizable accuracy.</text>')
    shapes.append('</svg>')
    output.write_text('\n'.join(shapes), encoding='utf-8')
    print('Wrote:', output)


if __name__ == '__main__':
    main()
