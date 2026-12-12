"""Transactional project state, trial validation and paired instrument evidence."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .formulation_db import (BUILTIN_CASES, DATA_DISCLAIMER, is_high_risk_adjuvant,
                             load_builtin_dataset, validate_trial)
from .models import Result, TOP_DOWN_FALLBACK, bounded

FIELD = "field_retention_pct"


def example_pairs():
    return [dict(pair_id=i, surface=s, reference_angle_deg=a, leafdrop_angle_deg=b, notes=n, example=True)
            for i, (s, a, b, n) in enumerate([
                ("洁净载玻片", 28., 28.7, "亲水表面示例"), ("PMMA 标片", 71., 70.1, "聚合物表面示例"),
                ("水稻叶对照", 118., 118.6, "蜡质叶面示例"), ("Parafilm 石蜡膜", 106., 105.1, "疏水表面示例"),
                ("PTFE 标片", 115., 116.1, "疏水标片示例"), ("助剂处理叶", 42., 41.6, "润湿铺展示例")
            ], 1)]


def compute_pair_statistics(pairs):
    count = len(pairs)
    result = Result(count=count, example_count=sum(bool(p.get("example")) for p in pairs),
                    mae_deg=None, rmse_deg=None, r2=None, bias_deg=None, loa_lower_deg=None,
                    loa_upper_deg=None, slope=None, intercept=None)
    if not count:
        return result
    x, y = [np.array([bounded(p[key], 0, 180, key) for p in pairs], float)
            for key in ("reference_angle_deg", "leafdrop_angle_deg")]
    diff = y-x
    bias = float(diff.mean())
    result.update(mae_deg=float(abs(diff).mean()), rmse_deg=float(np.sqrt((diff**2).mean())), bias_deg=bias)
    if count > 1:
        half = 1.96*float(diff.std(ddof=1))
        result.update(loa_lower_deg=bias-half, loa_upper_deg=bias+half)
        if np.ptp(x):
            slope = float((x-x.mean()) @ (y-y.mean()) / ((x-x.mean()) @ (x-x.mean())))
            result.update(slope=slope, intercept=float(y.mean()-slope*x.mean()))
            if np.ptp(y):
                result["r2"] = float(np.corrcoef(x, y)[0, 1]**2)
    return result


def change_pairs(pairs, operation, pair_id=None, **values):
    updated = deepcopy(pairs)
    values = {k: v for k, v in values.items() if v is not None}
    if operation == "reset":
        if values or pair_id is not None:
            raise ValueError("重置不接受配对参数。")
        return example_pairs(), f"将全部 {len(pairs)} 条配对恢复为 6 条示例。"
    if operation == "add":
        record = dict(notes="", example=False)
        pair_id = len(updated)+1
        updated.append(record)
        before = "新增"
    else:
        if type(pair_id) is not int or not 1 <= pair_id <= len(updated):
            raise ValueError("配对编号不存在。")
        record = updated[pair_id-1]
        before = str(record)
    if operation == "delete":
        if values:
            raise ValueError("删除只接受配对编号。")
        updated.pop(pair_id-1)
        for i, row in enumerate(updated, 1):
            row["pair_id"] = i
        return updated, f"删除 {before}，后续配对顺次重编号。"
    if operation not in ("update", "add") or not values:
        raise ValueError("请提供有效的配对变更。")
    record.update(values, pair_id=pair_id)
    if not record.get("surface", "").strip() or not {"reference_angle_deg", "leafdrop_angle_deg"} <= record.keys():
        raise ValueError("配对须包含表面名称、商用仪器角度与 LeafDrop 角度。")
    compute_pair_statistics(updated)
    if updated == pairs:
        raise ValueError("配对记录没有变化。")
    return updated, f"{before} → {record}"


def edit_trials(rows, meta, changes, top_down=False):
    if not isinstance(changes, list) or not 1 <= len(changes) <= 20:
        raise ValueError("一次可修改 1–20 条试验。")
    table = {r["run_id"]: r for r in rows}
    next_id = max(table)+1
    lines, seen = [], set()
    for change in changes:
        if not isinstance(change, dict) or change.get("operation") not in ("add", "update", "delete"):
            raise ValueError("须逐条指定 add、update 或 delete。")
        op = change["operation"]
        allowed = {"operation", "run_id"}
        if op != "delete":
            allowed.update(("params", "objectives", "note", "clear_field_retention"))
        if set(change)-allowed:
            raise ValueError("试验变更含未知字段。")
        rid = change.get("run_id")
        if op == "add":
            if rid is not None:
                raise ValueError("新增试验自动编号。")
            rid, next_id = next_id, next_id+1
        elif type(rid) is not int or rid not in table:
            raise ValueError("试验编号不存在。")
        if rid in seen:
            raise ValueError(f"试验 #{rid} 重复变更。")
        seen.add(rid)
        if op == "delete":
            lines.append(f"删除 #{rid} {table.pop(rid)}")
            continue
        params, goals = change.get("params", {}), change.get("objectives", {})
        if not isinstance(params, dict) or not isinstance(goals, dict) or set(params)-set(meta["feature_cols"]) or (
            set(goals)-set(meta["all_objectives"])-{FIELD}
        ):
            raise ValueError("试验参数或目标字段不合法。")
        if top_down and "contact_angle_deg" in goals:
            raise ValueError("TOP_DOWN_FALLBACK 不能写入接触角。")
        old = table.get(rid, {})
        new = {**old, **params, **goals, "run_id": rid}
        if set((*meta["feature_cols"], *meta["all_objectives"])) - new.keys():
            raise ValueError("新增试验缺少特征或目标。")
        clear = change.get("clear_field_retention", False)
        if type(clear) is not bool or (FIELD in goals and goals[FIELD] in (None, "")):
            raise ValueError("请使用布尔值 clear_field_retention 控制清除。")
        if clear:
            if FIELD in goals or FIELD not in old:
                raise ValueError("不能同时设置和清除，或田间滞留率不存在。")
            del new[FIELD]
        note = change.get("note", "")
        if not isinstance(note, str) or len(note) > 300:
            raise ValueError("来源备注须为 300 字以内文本。")
        checked = validate_trial(new, meta)
        diff = [f"{k} {old.get(k, '空')} → {checked.get(k, '清除')}"
                for k in (*meta["feature_cols"], *meta["all_objectives"], FIELD)
                if old.get(k) != checked.get(k)]
        if not diff and not note.strip():
            raise ValueError("试验没有变化。")
        source = old["measurement_source"]+" · 手工修订" if old else "手工录入"
        checked["measurement_source"] = source+(" · "+note if note else "")
        table[rid] = checked
        lines.append(f"{'修改' if old else '新增'} #{rid} " + "，".join(diff+[note] if note else diff))
    if not table:
        raise ValueError("至少保留一条试验。")
    return list(table.values()), "\n".join(lines)


def analyze(datasets, group_by="case"):
    result = []
    for key, data in datasets.items():
        meta, rows = data["meta"], data["rows"]
        groups = {}
        for r in rows:
            group = {"case": key, "material": r[meta["categorical_col"]], "source": r["measurement_source"]}[group_by]
            groups.setdefault(group, []).append(r)
        for name, group in groups.items():
            best = min(group, key=lambda r: r["contact_angle_deg"])
            primary = max(group, key=lambda r: r[meta["primary_retention_col"]])
            stats = {}
            for col in (*meta["all_objectives"], FIELD):
                v = np.array([r[col] for r in group if col in r])
                if len(v):
                    stats[col] = dict(count=len(v), min=float(v.min()), max=float(v.max()),
                                      mean=float(v.mean()), std=float(v.std()))
            result.append(dict(case_key=key, group=name, count=len(group), stats=stats,
                               best_wetting_id=best["run_id"], best_wetting_source=best["measurement_source"],
                               best_primary_id=primary["run_id"], best_primary_source=primary["measurement_source"],
                               builtin_count=sum(r["measurement_source"].startswith("内置演示") for r in group),
                               high_risk_count=sum(is_high_risk_adjuvant(r[meta["categorical_col"]]) for r in group)))
    return result


def builtin(key):
    rows, meta = load_builtin_dataset(key)
    return dict(rows=rows, meta=meta, results={})


def initial_state():
    return dict(schema_version=1, active_case=next(iter(BUILTIN_CASES)), data_disclaimer=DATA_DISCLAIMER,
                datasets={key: builtin(key) for key in BUILTIN_CASES}, pairs=example_pairs(),
                settings=dict(fit_method="ellipse", acquisition="ehvi_mc", auto_exclude_high_risk=True),
                latest_measurement=None, geometric=None)


def revision(data):
    return sha256(data).hexdigest() if data is not None else "new"


class Workspace:
    def __init__(self, path=None, expected_revision=None):
        self.path = Path(path).resolve() if path else None
        if self.path and self.path.is_relative_to(Path(__file__).resolve().parents[2]):
            raise ValueError("请将工作区保存在技能包目录之外。")
        raw = self._read()
        self.revision = revision(raw)
        if expected_revision and expected_revision != self.revision:
            raise RuntimeError("工作区已过期，请重新预览。")
        self.state = json.loads(raw.decode("utf-8-sig")) if raw is not None else initial_state()
        if self.state.get("schema_version") != 1 or self.state.get("active_case") not in self.state.get("datasets", {}):
            raise ValueError("工作区 JSON 格式或版本无效。")

    def _read(self):
        return self.path.read_bytes() if self.path and self.path.exists() else None

    def dataset(self, key=None):
        key = key or self.state["active_case"]
        if key not in self.state["datasets"]:
            raise ValueError(f"未知配方案例 {key}")
        return self.state["datasets"][key]

    def overview(self):
        latest = self.state["latest_measurement"]
        summary = None if not latest else {k: v for k, v in latest.items() if k not in ("annotated_png", "frames")}
        if latest:
            summary["frame_count"] = len(latest.get("frames", [])) or 1
        return dict(active_case=self.state["active_case"], revision=self.revision,
                    data_disclaimer=DATA_DISCLAIMER, settings=self.state["settings"],
                    cases=[dict(case_key=k, title=d["meta"]["title"], n_runs=len(d["rows"]),
                                saved_results=list(d["results"])) for k, d in self.state["datasets"].items()],
                    latest_measurement=summary, pair_count=len(self.state["pairs"]))

    def submit(self, proposed, action, preview, count, confirm=False):
        if self.path is None:
            raise ValueError("修改须显式提供 --workspace 项目文件路径。")
        output = Result(action=action, preview=preview, affected_count=count, revision=self.revision)
        if not confirm:
            output.update(status="preview_required", hint="Re-run with --confirm after user approval.")
            return output
        raw = json.dumps(proposed, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = self.path.with_name(self.path.name+".lock")
        try:
            guard = lock.open("x")
        except FileExistsError as exc:
            raise RuntimeError("工作区正在提交，请稍后重新预览。") from exc
        temporary = None
        try:
            if revision(self._read()) != self.revision:
                raise RuntimeError("工作区状态已过期，请重新预览。")
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            guard.close()
            lock.unlink(missing_ok=True)
            if temporary:
                temporary.unlink(missing_ok=True)
        self.state, self.revision = proposed, revision(raw)
        output.update(status="committed", revision=self.revision)
        return output

    def edit(self, changes, key=None, confirm=False):
        key = key or self.state["active_case"]
        data = self.dataset(key)
        latest = self.state.get("latest_measurement") or {}
        rows, preview = edit_trials(data["rows"], data["meta"], changes,
                                    latest.get("perspective_mode") == TOP_DOWN_FALLBACK)
        proposed = deepcopy(self.state)
        dest = proposed["datasets"][key]
        dest.update(rows=rows, results={})
        dest["meta"]["n_runs"] = len(rows)
        return self.submit(proposed, "dataset edit-trials", key+"\n"+preview, len(changes), confirm)
