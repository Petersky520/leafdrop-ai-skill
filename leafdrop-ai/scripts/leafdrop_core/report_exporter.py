"""Self-contained scientific reports from a shared, escaped tabular representation."""
import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path
import re

from .contact_angle import render_annotated_image
from .formulation_db import DATA_DISCLAIMER, write_table
from .workspace import analyze, compute_pair_statistics

WARNING = "几何合成靶标误差不能代表真实叶面上的仪器误差。内置配对仅为示例，不能作为实体对照证据。"
STYLE = """
body{margin:auto;padding:3% 5%;max-width:1080px;color:#163831;background:#f5f8f6;font:16px/1.65 system-ui}
h1,h2{color:#14583e}h2{border-bottom:2px solid #9ccab3}img,svg{display:block;max-width:100%;margin:1em auto}
section{background:white;padding:1em 1.4em;margin:1em 0;overflow:auto;border:1px solid #cee0d6;border-radius:12px}
th,td{padding:.4em .7em;border-bottom:1px solid #e0ece3;text-align:left;vertical-align:top;overflow-wrap:anywhere}
th{background:#edf5ef}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
aside{border-left:4px solid #be7820;padding:.6em;background:#fff7e6}svg{min-width:360px}text{fill:#25453a}
@media print{section{overflow:visible}body{padding:0;font-size:11px}tr,svg,img{break-inside:avoid}}
"""


def _clean(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False, allow_nan=False)
    return re.sub(r"[\x00-\x1f\x7f\u2028\u2029]+", " ", str(value))


def _html(value):
    return escape(_clean(value), quote=True)


def _md(value):
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9]*(?:_[a-zA-Z0-9]+)*", value):
        return value
    return re.sub(r"([\\|*_\[\]#!~\x60])", r"\\\1", _html(value))


def annotated_base64(result):
    buffer = BytesIO()
    render_annotated_image(result).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _plot(points, xlabel, ylabel, lines=(), connect=False, diagonal=False):
    if not points:
        return ""
    xs, ys = zip(*points)
    low, high = min(xs), max(xs)
    bottom, top = min((*ys, *lines)), max((*ys, *lines))
    if diagonal:
        low = bottom = min(low, bottom)
        high = top = max(high, top)
    if high == low:
        high += 1
    if bottom == top:
        top += 1

    def x(v):
        return 82+542*(v-low)/(high-low)

    def y(v):
        return 237-201*(v-bottom)/(top-bottom)

    content = ['<svg viewBox="0 0 690 302" role="img" xmlns="http://www.w3.org/2000/svg">',
               f'<title>{_html(xlabel)} / {_html(ylabel)}</title>',
               '<path d="M82 28V237H632" stroke="#597565" fill="none"/>',
               f'<text x="82" y="18">{_html(ylabel)}</text><text x="275" y="291">{_html(xlabel)}</text>']
    for i in range(5):
        a, b = low+i*(high-low)/4, bottom+i*(top-bottom)/4
        content.append(f'<text text-anchor="middle" x="{x(a)}" y="261">{a:.3g}</text>'
                       f'<text text-anchor="end" x="74" y="{y(b)+5}">{b:.3g}</text>')
    if diagonal:
        content.append('<path d="M82 237L624 36" stroke="#859c98" stroke-dasharray="5,5"/>')
    for v in lines:
        content.append(f'<path d="M82 {y(v)}H624" stroke="#b77731" stroke-dasharray="6,3"/>')
    if connect:
        coords = " ".join(f"{x(a):.2f},{y(b):.2f}" for a, b in points)
        content.append(f'<polyline fill="none" stroke="#158164" stroke-width="2" points="{coords}"/>')
    content.extend(f'<circle cx="{x(a)}" cy="{y(b)}" r="4" fill="#087962"/>' for a, b in points)
    return "".join(content)+"</svg>"


def _kv(values):
    return [{"指标": k, "值": v} for k, v in values.items()]


def _wetting(result, png):
    if not result:
        raise ValueError("无测角记录，请提供 --input 或先保存测量。")
    image = png or result.get("annotated_png")
    if image and not re.fullmatch(r"[a-zA-Z0-9+/=]+", image):
        raise ValueError("标注图编码无效。")
    visual = f'<img alt="液滴标注" src="data:image/png;base64,{_html(image)}">' if image else ""
    frames = result.get("frames", [])
    summary = {k: v for k, v in result.items() if k not in ("frames", "warnings", "annotated_png")}
    yield "液滴测量", _kv(summary), visual
    methods = frames[-1] if frames else result
    if methods.get("theta_avg") is not None:
        yield "拟合方法对比（°，斜拍各分法为表观值）", _kv(
            {k: methods.get(k) for k in ("theta_circle", "theta_ellipse_avg", "theta_height_width", "theta_poly_avg")}), ""
    if frames:
        points = [(f["t_s"], f["theta_avg"]) for f in frames if f["theta_avg"] is not None]
        plot = _plot(points, "时间 (s)", "接触角 (°)", connect=True) if len(points) == len(frames) else ""
        cols = ("t_s", "perspective_mode", "theta_avg", "theta_left", "theta_right", "base_width_px", "drop_height_px")
        yield "动态铺展", [{k: r.get(k) for k in cols} for r in frames], plot
    if result.get("warnings"):
        yield "预警", [{"请复核": warning} for warning in result["warnings"]], ""


def _calibration(geometric, pairs):
    if geometric:
        yield "Layer 1 · 几何合成靶标", _kv({k: v for k, v in geometric.items() if k != "records"}), ""
        yield "逐靶误差（°）", geometric["records"], ""
    else:
        yield "Layer 1 · 几何合成靶标", [{"状态": "尚未运行"}], ""
    stats = compute_pair_statistics(pairs)
    points = [(p["reference_angle_deg"], p["leafdrop_angle_deg"]) for p in pairs]
    loa = [stats.bias_deg, stats.loa_lower_deg, stats.loa_upper_deg] if len(points) >= 2 else []
    yield "Layer 2 · 商用仪器实体对照", _kv(stats), _plot(points, "商用仪器 (°)", "LeafDrop (°)", diagonal=True)
    yield "Bland–Altman · Bias 与 95% LoA", pairs, _plot(
        [((a+b)/2, b-a) for a, b in points], "配对均值 (°)", "LeafDrop − 商用仪器 (°)", loa)


def _comprehensive(state, key):
    data = state["datasets"][key]
    yield data["meta"]["title"], _kv(analyze({key: data})[0]), ""
    revised = [{"run_id": r["run_id"], "contact_angle_deg": r["contact_angle_deg"],
                "measurement_source": r["measurement_source"]} for r in data["rows"]
               if r["measurement_source"] != "内置演示数据"]
    if revised:
        yield "试验来源与修订记录", revised, ""
    if state.get("latest_measurement"):
        yield from _wetting(state["latest_measurement"], None)
    else:
        yield "液滴测量", [{"状态": "尚未保存"}], ""
    for name, label in [("optimization", "最新寻优推荐"), ("backtest", "序贯回测"), ("ledger", "田间减施账本")]:
        cached = data["results"].get(name)
        if not cached:
            yield label, [{"状态": "尚未保存"}], ""
        elif name == "optimization":
            yield label, cached["recommendations"], ""
            yield "特征重要度", _kv(cached["feature_importance"]), ""
        elif name == "backtest":
            yield label, [dict(strategy=k, **v) for k, v in cached["summary"].items()], ""
        else:
            yield label, _kv(cached), ""
    yield from _calibration(state.get("geometric"), state["pairs"])


def _export(title, sections, path, fmt):
    sections = list(sections)
    sections.append(("数据与证据声明", [{"说明": WARNING}, {"说明": DATA_DISCLAIMER}], ""))
    if fmt == "csv":
        grid = [["section", "record", "field", "value"]]
        for heading, rows, _ in sections:
            for i, row in enumerate(rows, 1):
                for k, value in row.items():
                    cell = _clean(value) if isinstance(value, (dict, list, tuple)) else value
                    grid.append([heading, i, k, cell])
        write_table(path, grid)
        return
    if fmt == "html":
        chunks = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
                  '<meta name="viewport" content="width=device-width,initial-scale=1">',
                  f'<title>{_html(title)}</title><style>{STYLE}</style><body><h1>{_html(title)}</h1>',
                  f'<aside>{_html(WARNING)}</aside>']
        for heading, rows, visual in sections:
            chunks.append(f"<section><h2>{_html(heading)}</h2>{visual}")
            if rows:
                keys = list(dict.fromkeys(k for row in rows for k in row))
                chunks.append("<table><thead><tr>"+"".join(f"<th>{_html(k)}</th>" for k in keys)+"</tr></thead><tbody>")
                for row in rows:
                    chunks.append("<tr>"+"".join(f"<td>{_html(row.get(k))}</td>" for k in keys)+"</tr>")
                chunks.append("</tbody></table>")
            chunks.append("</section>")
        chunks.append("</body></html>")
    elif fmt == "markdown":
        chunks = ["# "+_md(title), "", "> "+_md(WARNING)]
        for heading, rows, _ in sections:
            chunks.extend(["", "## "+_md(heading), ""])
            if rows:
                keys = list(dict.fromkeys(k for row in rows for k in row))
                chunks.extend(["| "+" | ".join(map(_md, keys))+" |", "|"+"---|"*len(keys)])
                chunks.extend("| "+" | ".join(_md(row.get(k)) for k in keys)+" |" for row in rows)
    else:
        raise ValueError("未知报告格式。")
    Path(path).write_text("\n".join(chunks)+"\n", encoding="utf-8" if fmt == "html" else "utf-8-sig")


def export_wetting_report_html(result, path, png=None, fmt="html"):
    if fmt == "html" and not png and (hasattr(result, "last") or hasattr(result, "rotated_image")):
        png = annotated_base64(result)
    _export("LeafDrop AI · 液滴润湿", _wetting(result, png), path, fmt)


def export_calibration_report_html(geometric, pairs, path, fmt="html"):
    _export("LeafDrop AI · 双层标定", _calibration(geometric, pairs), path, fmt)


def export_comprehensive_report_html(state, path, case_key=None, fmt="html"):
    _export("LeafDrop AI · 综合研究纪要", _comprehensive(state, case_key or state["active_case"]), path, fmt)
