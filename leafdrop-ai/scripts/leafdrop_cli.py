#!/usr/bin/env python3
"""Offline LeafDrop AI command interface. stdout is one UTF-8 JSON document."""
import argparse
from copy import deepcopy
import importlib
from importlib.util import find_spec
import json
import math
from pathlib import Path
import platform
import sys

sys.dont_write_bytecode = True

from leafdrop_core import __version__

PRESETS = ("control_hydrophobic", "optimized_wetting", "tilted_auto_level", "dynamic_spreading")
FITS = ("ellipse", "circle", "height_width", "polynomial")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parser():
    root = Parser(allow_abbrev=False)
    root.add_argument("--workspace", type=Path)
    root.add_argument("--expected-revision")
    root.add_argument("--pretty", action="store_true")
    commands = root.add_subparsers(dest="command", required=True)

    def command(name):
        return commands.add_parser(name, allow_abbrev=False)

    def actions(name, names):
        sub = command(name).add_subparsers(dest="action", required=True)
        return {n: sub.add_parser(n, allow_abbrev=False) for n in names.split()}

    def flag(p, *names):
        for name in names:
            p.add_argument("--"+name, action="store_true")

    def page(p):
        p.add_argument("--limit", type=int, default=50)
        p.add_argument("--offset", type=int, default=0)

    def fit(p):
        p.add_argument("--fit-method", choices=FITS, default="ellipse")

    def save(p):
        flag(p, "save-workspace", "confirm")

    command("doctor")
    d = command("demo")
    d.add_argument("--preset", choices=PRESETS, default=PRESETS[0])
    d.add_argument("--out-dir", type=Path)
    flag(d, "measure")
    m = command("measure")
    inputs = m.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, nargs="+")
    inputs.add_argument("--demo", choices=PRESETS)
    for p in (d, m):
        fit(p)
        p.add_argument("--out-annotated", type=Path)
    m.add_argument("--polarity", choices=("backlight_dark_drop", "bright_drop"), default="backlight_dark_drop")
    m.add_argument("--roi")
    m.add_argument("--manual-baseline")
    m.add_argument("--baseline-y-offset", type=float, default=0)
    m.add_argument("--baseline-tilt-offset", type=float, default=0)
    m.add_argument("--camera-pitch-deg", type=float)
    m.add_argument("--interval-s", type=float, default=1)
    m.add_argument("--timestamps")
    m.add_argument("--sample-fps", type=float, default=2)
    m.add_argument("--max-frames", type=int, default=120)
    m.add_argument("--out-html", type=Path)
    flag(m, "disallow-top-down-fallback")
    save(m)
    for p in actions("adjuvants", "list search recommend").values():
        page(p)
        for name in ("category", "keyword", "replace"):
            p.add_argument("--"+name)
        p.add_argument("--crop", default="wheat_wax")
        p.add_argument("--max-eco-score", type=float)
        p.add_argument("--top-k", type=int, default=6)
        flag(p, "no-silicone")
    ds = actions("dataset", "cases query analyze template import export switch-case append-measurement edit-trials reset")
    for name, p in ds.items():
        if name != "cases":
            p.add_argument("--case", required=name == "switch-case")
        if name in ("query", "analyze"):
            page(p)
        if name in ("template", "export"):
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--format", choices=("csv", "xlsx"))
        if name in ("import", "switch-case", "append-measurement", "edit-trials", "reset"):
            flag(p, "confirm")
    q = ds["query"]
    q.add_argument("--run-id", type=int)
    for name in ("source", "adjuvant-key", "sort-by"):
        q.add_argument("--"+name)
    q.add_argument("--max-angle-deg", type=float)
    q.add_argument("--min-retention", type=float)
    flag(q, "descending")
    ds["analyze"].add_argument("--group-by", choices=("case", "material", "source"), default="case")
    ds["import"].add_argument("--file", type=Path, required=True)
    a = ds["append-measurement"]
    a.add_argument("--params-json", required=True)
    a.add_argument("--angle-deg", type=float)
    a.add_argument("--measured-retention", type=float)
    a.add_argument("--source-note", default="")
    ds["edit-trials"].add_argument("--changes-json", required=True)
    o, b, l = (command(k) for k in ("optimize", "backtest", "ledger"))
    for p in (o, b, l):
        save(p)
        p.add_argument("--case")
    o.add_argument("--acquisition", choices=("ehvi_mc", "parego"), default="ehvi_mc")
    o.add_argument("--batch-size", type=int, default=3)
    flag(o, "no-primary", "no-eco-cost", "keep-high-risk", "no-silicone")
    o.add_argument("--exclude")
    o.add_argument("--surface")
    o.add_argument("--export-csv", type=Path)
    b.add_argument("--n-seeds", type=int, default=8)
    b.add_argument("--n-budget", type=int, default=16)
    flag(b, "include-traces")
    for name in ("baseline-run-id", "optimized-run-id"):
        l.add_argument("--"+name, type=int)
    for name, default in (("area-mu", 10000), ("baseline-ai-g-per-mu", 20), ("baseline-retention-pct", None),
                          ("optimized-retention-pct", None), ("ai-price-cny-per-kg", 300),
                          ("baseline-adjuvant-cost", 2.5), ("optimized-adjuvant-cost", 3.2)):
        l.add_argument("--"+name, default=default, type=float)
    l.add_argument("--sprays-per-year", type=int, default=3)
    c = actions("calibrate", "geometric pairs-list pair-add pair-edit stats export-csv")
    fit(c["geometric"])
    save(c["geometric"])
    for name in ("angles", "tilts"):
        c["geometric"].add_argument("--"+name, nargs="+")
    for name in ("pair-add", "pair-edit"):
        p = c[name]
        p.add_argument("--surface")
        p.add_argument("--notes")
        p.add_argument("--reference-angle-deg", type=float)
        p.add_argument("--leafdrop-angle-deg", type=float)
        flag(p, "confirm")
    c["pair-edit"].add_argument("--operation", choices=("update", "delete", "reset"), required=True)
    c["pair-edit"].add_argument("--pair-id", type=int)
    c["export-csv"].add_argument("--out", type=Path, required=True)
    for p in actions("report", "wetting calibration comprehensive").values():
        p.add_argument("--format", choices=("html", "markdown", "csv"), default="html")
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--case")
        p.add_argument("--input", nargs="+", type=Path)
    w = actions("workspace", "overview init")
    flag(w["init"], "confirm")
    dd = command("disease-diagnose")
    dd_inputs = dd.add_mutually_exclusive_group(required=True)
    dd_inputs.add_argument("--input", type=Path)
    dd_inputs.add_argument("--demo", choices=("wheat_stripe_rust_demo", "apple_blotch_demo", "cucumber_powdery_demo", "healthy_leaf_demo"))
    dd.add_argument("--crop", default="auto", choices=("auto", "wheat", "rice", "apple", "cabbage", "tomato", "cucumber", "corn"))
    dd.add_argument("--roi")
    flag(dd, "no-normalize-lighting")
    ds_cmd = command("disease-search")
    ds_cmd.add_argument("--crop", default="auto", choices=("auto", "wheat", "rice", "apple", "cabbage", "tomato", "cucumber", "corn"))
    ds_cmd.add_argument("--keyword", default="")
    ds_cmd.add_argument("--limit", type=int, default=10)
    tm = command("tank-mix")
    tm.add_argument("--tank-volume-l", type=float, required=True)
    tm.add_argument("--spray-volume-l-per-mu", type=float, default=30.0)
    tm.add_argument("--pesticide-name", default="待配药剂")
    tm.add_argument("--formulation-type", default="SC", choices=("WP", "WDG", "SC", "CS", "EW", "ME", "EC", "SL", "BIO"))
    tm.add_argument("--dilution-ratio", type=float)
    tm.add_argument("--dosage-per-mu", type=float)
    tm.add_argument("--adjuvant-key")
    tm.add_argument("--adjuvant-dosage-pct", type=float)
    tm.add_argument("--secondary-agent", default="none",
                    choices=("none", "copper_alkaline", "microbial_bio", "foliar_fertilizer", "organosilicone"))
    return root


def doctor():
    modules = {}
    for name in ("models", "contact_angle", "omni_baseline", "formulation_db", "mobo",
                 "benchmark_ledger", "report_exporter", "workspace", "crop_disease", "tank_mix"):
        try:
            importlib.import_module("leafdrop_core."+name)
            modules[name] = True
        except Exception as exc:
            modules[name] = str(exc)
    deps = {key: find_spec(mod) is not None for key, mod in
            (("numpy", "numpy"), ("Pillow", "PIL"), ("cv2", "cv2"), ("openpyxl", "openpyxl"))}
    return dict(python=platform.python_version(), version=__version__, dependencies=deps, modules=modules,
                ready=all(value is True for value in modules.values()))


def numbers(text, kind=float):
    return [kind(x.strip()) for x in text.split(",")] if text is not None else None


def json_arg(text):
    if text.lstrip().startswith(("{", "[")):
        return json.loads(text)
    return json.loads(Path(text).read_text(encoding="utf-8-sig"))


def paginate(rows, args, key="rows"):
    if args.limit <= 0 or args.offset < 0:
        raise ValueError("limit 须为正，offset 须为非负。")
    end = args.offset+args.limit
    return {key: rows[args.offset:end], "total": len(rows), "offset": args.offset,
            "next_offset": end if end < len(rows) else None}


def measure(args):
    from leafdrop_core import contact_angle as ca
    options = {"fit_method": getattr(args, "fit_method", "ellipse")}
    demo = args.command == "demo"
    preset = args.preset if demo else getattr(args, "demo", None)
    interval, times, outputs = 1, None, {}
    if args.command == "measure":
        for key in ("polarity", "baseline_y_offset", "baseline_tilt_offset", "camera_pitch_deg"):
            options[key] = getattr(args, key)
        options.update(roi=numbers(args.roi, int), manual_baseline=numbers(args.manual_baseline),
                       allow_top_down_fallback=not args.disallow_top_down_fallback)
        interval = args.interval_s
        if min(interval, args.sample_fps, args.max_frames) <= 0:
            raise ValueError("间隔、帧率及帧数上限须为正。")
    if preset:
        data = ca.generate_demo_droplet(preset)
        frames = data.get("frames") or [data.image]
        times = data.get("timestamps_s")
        outputs.update(preset=preset, frame_count=len(frames), timestamps_s=times)
        if demo and args.out_dir:
            check_output(args.out_dir, args.workspace)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            outputs["files"] = []
            for i, frame in enumerate(frames):
                dest = args.out_dir/(f"{preset}_{i:02d}.png" if len(frames) > 1 else f"{preset}.png")
                check_output(dest, args.workspace)
                frame.save(dest)
                outputs["files"].append(str(dest))
        if demo and not (args.measure or args.out_annotated):
            return None, outputs
    else:
        frames = args.input
        if len(frames) == 1:
            src = frames[0]
            if not src.exists():
                raise FileNotFoundError(str(src))
            if src.is_dir():
                frames = sorted(p for p in src.iterdir() if p.suffix.lower() in
                                {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".webp", ".bmp"})
            elif src.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
                frames, times = ca.sample_video(src, getattr(args, "sample_fps", 2), getattr(args, "max_frames", 120))
    if getattr(args, "timestamps", None) is not None:
        times = numbers(args.timestamps)
    if len(frames) == 1 and times is None:
        result = ca.measure_contact_angle(frames[0], **options)
    else:
        result = ca.analyze_image_sequence(frames, times, interval, **options)
    if preset:
        result.update(preset=preset, measurement_source="合成演示 "+preset)
        if result.get("delta_theta_30s_source"):
            result["delta_theta_30s_source"] += "（合成演示序列）"
    else:
        result["measurement_source"] = "输入文件 " + ", ".join(p.name for p in args.input)
    if getattr(args, "out_annotated", None):
        ca.render_annotated_image(result).save(args.out_annotated, "PNG")
        outputs["out_annotated"] = str(args.out_annotated)
    if getattr(args, "out_html", None):
        from leafdrop_core.report_exporter import export_wetting_report_html
        export_wetting_report_html(result, args.out_html)
        outputs["out_html"] = str(args.out_html)
    return result, outputs


def adjuvants(args):
    from leafdrop_core import formulation_db as db
    if args.action == "recommend":
        rows = db.recommend_green_adjuvants(args.crop, 4.5 if args.max_eco_score is None else args.max_eco_score,
                                            not args.no_silicone, args.category, args.replace, args.top_k)
    else:
        rows = [r for r in db.ADJUVANT_DB.values() if (not args.category or r["category"] == args.category)
                and (not args.no_silicone or r["key"] != "trisiloxane_silwet")
                and (args.max_eco_score is None or r["eco_score"] <= args.max_eco_score)]
    if args.keyword:
        rows = [r for r in rows if any(db._token(args.keyword) in db._token(v) for v in
                (r["key"], r["name_zh"], r["name_en"], r["category"], *r["aliases"]))]
    return paginate(rows, args, "adjuvants")


def dataset(args, ws, key, data):
    from leafdrop_core import formulation_db as db, workspace as work
    rows, meta = data["rows"], data["meta"]
    action = args.action
    if action == "cases":
        return dict(active_case=ws.state["active_case"], cases=[d["meta"] for d in ws.state["datasets"].values()])
    if action == "analyze":
        selected = {key: data} if args.case else ws.state["datasets"]
        return paginate(work.analyze(selected, args.group_by), args, "groups")
    if action == "query":
        material = (db.get_adjuvant(args.adjuvant_key) or {}).get("key", args.adjuvant_key)
        if args.sort_by and args.sort_by not in set(rows[0]) | {work.FIELD}:
            raise ValueError("未知排序列。")
        selected = [r for r in rows if (args.run_id is None or args.run_id == r["run_id"])
                    and (not args.source or args.source in r["measurement_source"])
                    and (not material or r[meta["categorical_col"]] == material)
                    and (args.max_angle_deg is None or r["contact_angle_deg"] <= args.max_angle_deg)
                    and (args.min_retention is None or r[meta["primary_retention_col"]] >= args.min_retention)]
        selected.sort(key=lambda r: r.get(args.sort_by or "run_id", -1), reverse=args.descending)
        return dict(case_key=key, **paginate(selected, args))
    if action in ("template", "export"):
        fmt = args.format or ("xlsx" if args.out.suffix.lower() == ".xlsx" else "csv")
        db.export_dataset(rows[:1] if action == "template" else rows, meta, args.out, fmt)
        return dict(out=str(args.out), case_key=key, format=fmt)
    if action == "edit-trials":
        return ws.edit(json_arg(args.changes_json), key, args.confirm)
    proposed, count = deepcopy(ws.state), 1
    if action == "switch-case":
        preview = f"激活案例 {ws.state['active_case']} → {key}"
        proposed["active_case"] = key
    elif action == "import":
        imported, new_meta = db.load_user_dataset(args.file, args.case)
        key, count = new_meta["key"], len(imported)
        preview = f"用 {args.file} 替换 {key} 的 {len(ws.dataset(key)['rows'])} 条试验为 {count} 条，清除该案例分析缓存。"
        proposed["datasets"][key] = dict(rows=imported, meta=new_meta, results={})
    elif action == "reset":
        proposed["datasets"][key] = work.builtin(key)
        count = len(rows)
        preview = f"将 {key} 的 {count} 条试验恢复为 {db.BUILTIN_CASES[key]['n_runs']} 条内置演示，清除该案例分析缓存。"
    else:
        if len(args.source_note) > 300:
            raise ValueError("来源备注最长 300 字。")
        latest = ws.state["latest_measurement"]
        if args.angle_deg is None and not latest:
            raise ValueError("请提供 --angle-deg 或先保存有效测角。")
        new = db.append_measured_sample(rows, meta, json_arg(args.params_json), args.angle_deg,
                                        args.measured_retention, measurement=latest, source_note=args.source_note)
        dest = proposed["datasets"][key]
        dest.update(rows=new, results={})
        dest["meta"]["n_runs"] = len(new)
        preview = f"{key} 追加 {new[-1]}，清除该案例分析缓存。"
    return ws.submit(proposed, "dataset "+action, preview, count, args.confirm)


def calibrate(args, ws):
    from leafdrop_core import contact_angle as ca, workspace as work
    from leafdrop_core.formulation_db import write_table
    pairs = ws.state["pairs"]
    if args.action == "geometric":
        options = {k: numbers(",".join(getattr(args, k))) for k in ("angles", "tilts") if getattr(args, k)}
        result = ca.run_benchmark_calibration(fit_method=args.fit_method, **options)
        return save_result(ws, args, "geometric", result)
    if args.action == "pairs-list":
        return dict(pairs=pairs)
    if args.action == "stats":
        return work.compute_pair_statistics(pairs)
    if args.action == "export-csv":
        cols = ["pair_id", "surface", "reference_angle_deg", "leafdrop_angle_deg", "notes", "example"]
        write_table(args.out, [cols]+[[p.get(k) for k in cols] for p in pairs])
        return dict(out=str(args.out), count=len(pairs))
    op = getattr(args, "operation", "add")
    new, preview = work.change_pairs(pairs, op, getattr(args, "pair_id", None), surface=args.surface,
                                     reference_angle_deg=args.reference_angle_deg,
                                     leafdrop_angle_deg=args.leafdrop_angle_deg, notes=args.notes)
    return ws.submit(dict(ws.state, pairs=new), "calibrate "+args.action, preview,
                     len(pairs) if op == "reset" else 1, args.confirm)


def save_result(ws, args, name, result, key=None):
    output = dict(result)
    if args.save_workspace:
        proposed = deepcopy(ws.state)
        saved = dict(result)
        if name == "latest_measurement":
            from leafdrop_core.report_exporter import annotated_base64
            saved["annotated_png"] = annotated_base64(result)
        if key:
            proposed["datasets"][key]["results"][name] = saved
        else:
            proposed[name] = saved
        preview = f"保存或替换 {key or '工作区'} 的 {name} 记录。"
        output.update(ws.submit(proposed, args.command+" save", preview, 1, args.confirm))
    return output


def calculate(args, ws, key, data):
    from leafdrop_core import benchmark_ledger as bl, formulation_db as db, mobo
    rows, meta = data["rows"], data["meta"]
    if args.command == "optimize":
        optimizer = mobo.MultiObjectiveBayesianOptimizer(
            meta, include_primary=not args.no_primary, include_eco_cost=not args.no_eco_cost,
            acquisition=args.acquisition, auto_exclude_high_risk=not args.keep_high_risk,
            allow_silicone=not args.no_silicone, manual_excluded=numbers(args.exclude, str) or ())
        surface = numbers(args.surface, str)
        if surface is not None and len(surface) != 3:
            raise ValueError("响应面参数应为 X,Y,TARGET。")
        result = optimizer.suggest(rows, args.batch_size, surface)
        name = "optimization"
        if args.export_csv:
            grid = []
            for row in result.recommendations:
                flat = dict(row["params"])
                for goal, prediction in row["predictions"].items():
                    flat.update({goal+"_"+k: prediction[k] for k in ("mean", "std")})
                flat.update(expected_gain=row["expected_gain"], nearest_distance=row["nearest_distance"],
                            reason=row["reason"], data_disclaimer=db.DATA_DISCLAIMER)
                grid.append(flat)
            db.write_table(args.export_csv, [list(grid[0])]+[list(r.values()) for r in grid])
            result["export_csv"] = str(args.export_csv)
    elif args.command == "backtest":
        name = "backtest"
        result = bl.run_benchmark(rows, meta, args.n_seeds, args.n_budget)
        if not args.include_traces:
            result.pop("traces")
    else:
        name = "ledger"

        def retention(run_id, value, example):
            if run_id is None:
                return example if value is None else value
            row = next((r for r in rows if r["run_id"] == run_id), None)
            if row is None:
                raise ValueError(f"未找到试验 #{run_id}。")
            if value is None and "field_retention_pct" not in row:
                raise ValueError(f"试验 #{run_id} 缺少 field_retention_pct，请显式提供田间滞留率。")
            return row["field_retention_pct"] if value is None else value

        result = bl.field_reduction_ledger(
            args.area_mu, args.sprays_per_year, args.baseline_ai_g_per_mu,
            retention(args.baseline_run_id, args.baseline_retention_pct, 35),
            retention(args.optimized_run_id, args.optimized_retention_pct, 55), args.ai_price_cny_per_kg,
            args.baseline_adjuvant_cost, args.optimized_adjuvant_cost)
        result.update(baseline_run_id=args.baseline_run_id, optimized_run_id=args.optimized_run_id,
                      note="未提供的参数采用演示假设。环境减量字段沿用原版年度节省克数乘 10 的万亩千克口径。")
    return save_result(ws, args, name, dict(result, case_key=key), key)


def check_output(path, workspace):
    if workspace and path.resolve() == workspace.resolve():
        raise ValueError("导出路径不能覆盖工作区。")
    if path.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("请将输出放在技能包之外的项目目录。")


def dispatch(args):
    if args.command == "doctor":
        return doctor()
    from leafdrop_core import workspace as work, report_exporter as report
    from leafdrop_core.formulation_db import DATA_DISCLAIMER
    for name in ("out", "out_dir", "out_html", "out_annotated", "export_csv"):
        path = getattr(args, name, None)
        if path:
            check_output(path, args.workspace)
    cmd = args.command
    ws = work.Workspace(args.workspace, args.expected_revision)
    if getattr(args, "save_workspace", False) and ws.path is None:
        raise ValueError("--save-workspace 须指定 --workspace。")
    if cmd == "workspace":
        if args.action == "overview":
            return ws.overview()
        preview = "新建工作区" if ws.revision == "new" else "覆盖已有工作区并恢复全部默认值"
        return ws.submit(work.initial_state(), "workspace init", preview, 1, args.confirm)
    if cmd in ("demo", "measure"):
        result, outputs = measure(args)
        if result is not None:
            outputs.update(result if cmd == "demo" else save_result(ws, args, "latest_measurement", result))
        return outputs
    if cmd == "adjuvants":
        return adjuvants(args)
    if cmd == "disease-diagnose":
        import numpy as np
        from PIL import Image, ImageOps
        from leafdrop_core import crop_disease as cd

        if args.demo:
            _, rgb = cd.generate_demo_disease_leaf(args.demo)
        else:
            if not args.input.is_file():
                raise ValueError(f"找不到叶片图像文件：{args.input}")
            with Image.open(args.input) as img:
                rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
        roi = numbers(args.roi, float) if args.roi else None
        return cd.analyze_leaf_disease(
            rgb,
            crop_hint=args.crop,
            normalize_lighting=not args.no_normalize_lighting,
            roi_box=roi,
        )
    if cmd == "disease-search":
        from leafdrop_core import crop_disease as cd

        records = cd.search_disease_knowledge(crop=args.crop, keyword=args.keyword, limit=args.limit)
        return dict(count=len(records), diseases=records, disclaimer=cd.DISEASE_DISCLAIMER)
    if cmd == "tank-mix":
        from leafdrop_core import tank_mix as tm

        return tm.calculate_tank_mix(
            tank_volume_l=args.tank_volume_l,
            spray_volume_l_per_mu=args.spray_volume_l_per_mu,
            pesticide_name=args.pesticide_name,
            formulation_type=args.formulation_type,
            dilution_ratio=args.dilution_ratio,
            dosage_per_mu=args.dosage_per_mu,
            adjuvant_key=args.adjuvant_key,
            adjuvant_dosage_pct=args.adjuvant_dosage_pct,
            secondary_agent=args.secondary_agent,
        )
    if cmd == "calibrate":
        return calibrate(args, ws)
    key = getattr(args, "case", None) or ws.state["active_case"]
    data = ws.dataset(key)
    if cmd == "dataset":
        result = dataset(args, ws, key, data)
    elif cmd == "report":
        if args.input and args.action != "wetting":
            raise ValueError("--input 只适用于 wetting 报告。")
        if args.action == "wetting":
            m = measure(args)[0] if args.input else ws.state["latest_measurement"]
            report.export_wetting_report_html(m, args.out, fmt=args.format)
        elif args.action == "calibration":
            from leafdrop_core.contact_angle import run_benchmark_calibration
            geo = ws.state.get("geometric") or run_benchmark_calibration()
            report.export_calibration_report_html(geo, ws.state["pairs"], args.out, args.format)
        else:
            report.export_comprehensive_report_html(ws.state, args.out, key, args.format)
        result = dict(out=str(args.out), format=args.format)
    else:
        result = calculate(args, ws, key, data)
    return dict(data_disclaimer=DATA_DISCLAIMER, **result)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        args = parser().parse_args()
        if any(isinstance(v, float) and not math.isfinite(v) for v in vars(args).values()):
            raise ValueError("数值参数须为有限值。")
        response = dict(ok=True, **dispatch(args))
        print(json.dumps(response, ensure_ascii=False, allow_nan=False, indent=2 if args.pretty else None))
        return 0
    except Exception as exc:
        print(json.dumps(dict(ok=False, error_type=type(exc).__name__, message=str(exc)), ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
