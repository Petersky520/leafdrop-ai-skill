#!/usr/bin/env python3
"""Install the self-contained skill by staging a sibling directory and swapping it."""
import argparse
import ast
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

NAME = "leafdrop-ai"
SOURCE = Path(__file__).resolve().parent/NAME
ROOTS = {"agents": ".agents", "codex": ".codex", "antigravity": ".gemini/config",
         "deepseek": ".dsh", "claude": ".claude", "gemini": ".gemini", "cursor": ".cursor"}


def validate(directory):
    if not directory.is_dir() or not (directory/"SKILL.md").is_file():
        raise ValueError(f"缺少 SKILL.md · {directory}")
    text = (directory/"SKILL.md").read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not match or not re.search(r"^name: leafdrop-ai\s*$", match[1], re.M):
        raise ValueError("不匹配的技能名称或 frontmatter。")
    description = re.search(r"^description:\s*(.+)$", match[1], re.M)
    if not description or len(description[1]) >= 1024 or any(c in description[1] for c in "<>"):
        raise ValueError("技能描述不合规。")
    for p in SOURCE.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        target = directory/p.relative_to(SOURCE)
        if not target.is_file() or not target.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"缺失或越界文件 {target}")
        if p.suffix == ".py":
            ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
    if not (directory/"scripts"/"leafdrop_cli.py").is_file():
        raise ValueError("缺少 scripts/leafdrop_cli.py。")


def destinations(args):
    if args.dest:
        if args.target or args.scope == "workspace":
            raise ValueError("--dest 不能与 --target 或工作区安装同时指定。")
        return {"custom": args.dest.expanduser()}
    if args.scope == "workspace":
        if not args.workspace_dir or args.target:
            raise ValueError("工作区安装须单独指定 --scope workspace --workspace-dir PATH。")
        return {"workspace": args.workspace_dir.expanduser()/".agents"/"skills"/NAME}
    if args.workspace_dir:
        raise ValueError("--workspace-dir 须搭配 --scope workspace。")
    names = args.target or ["agents"]
    result = {}
    for name in ROOTS if "all" in names else names:
        home = Path.home()/ROOTS[name]
        if name == "codex" and os.environ.get("CODEX_HOME"):
            home = Path(os.environ["CODEX_HOME"]).expanduser()
        result[name] = home/"skills"/NAME
    return result


def perform(dest, args):
    if dest.is_symlink() or getattr(dest, "is_junction", lambda: False)():
        raise ValueError("目标不能是符号链接或目录联接。")
    dest = dest.resolve()
    if dest.is_relative_to(SOURCE) or SOURCE.is_relative_to(dest):
        raise ValueError("安装目录与源目录不能重叠。")
    if args.check:
        validate(dest)
        return "valid"
    exists = dest.exists()
    if exists and (not dest.is_dir() or any(dest.iterdir())):
        # A custom path may be a project folder. Never replace an unrelated tree.
        if not (dest/"SKILL.md").is_file() or not (dest/"scripts"/"leafdrop_cli.py").is_file():
            raise ValueError("拒绝覆盖或移除非 LeafDrop 技能目录。")
        if not re.search(r"^name: leafdrop-ai\s*$", (dest/"SKILL.md").read_text(encoding="utf-8"), re.M):
            raise ValueError("技能名称不匹配。")
        allowed = {p.relative_to(SOURCE) for p in SOURCE.rglob("*")}
        if any(p.relative_to(dest) not in allowed and "__pycache__" not in p.parts and p.suffix != ".pyc"
               for p in dest.rglob("*")):
            raise ValueError("目标含额外文件，请先移出用户文件。")
    if args.uninstall and (not exists or not any(dest.iterdir())):
        return "absent"
    if not args.uninstall:
        validate(SOURCE)
    if args.dry_run:
        return "would_uninstall" if args.uninstall else "would_install"
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".leafdrop-stage-", dir=dest.parent))
    backup, new = stage/"previous", stage/"new"
    try:
        if not args.uninstall:
            shutil.copytree(SOURCE, new, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            validate(new)
        if exists:
            os.replace(dest, backup)
        try:
            if not args.uninstall:
                os.replace(new, dest)
        except BaseException:
            if exists:
                os.replace(backup, dest)
            raise
        if exists:
            shutil.rmtree(backup)
    finally:
        # Preserve a recoverable previous version even if rollback itself failed.
        if not backup.exists():
            shutil.rmtree(stage)
    return "uninstalled" if args.uninstall else "installed"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--target", choices=[*ROOTS, "all"], action="append")
    parser.add_argument("--scope", choices=("user", "workspace"), default="user")
    parser.add_argument("--workspace-dir", type=Path)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--uninstall", action="store_true")
    args = parser.parse_args()
    results = []
    try:
        targets = destinations(args)
    except ValueError as exc:
        results.append(dict(ok=False, message=str(exc)))
        targets = {}
    for name, path in targets.items():
        entry = dict(target=name, path=str(path.absolute()))
        try:
            entry.update(status=perform(path, args), ok=True)
        except Exception as exc:
            entry.update(ok=False, message=str(exc), error_type=type(exc).__name__)
        results.append(entry)
    ok = all(r["ok"] for r in results)
    if args.json:
        print(json.dumps(dict(ok=ok, results=results), ensure_ascii=False))
    else:
        for result in results:
            print(result.get("status", "error"), result.get("path", ""), result.get("message", ""))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
