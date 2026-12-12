# 跨 Harness 安装与发现

在仓库根目录运行安装器。它只复制 `leafdrop-ai/`，不安装解释器或依赖。
安装前在 Harness 使用的 Python 3.10+ 环境准备 `numpy>=1.24` 和 `Pillow>=10.0`。
完全离线环境可使用本地 wheel 目录。视频和 XLSX 另外按需准备 opencv-python-headless 与 openpyxl。

|客户端或用途|选项|用户范围的目标|
|---|---|---|
|通用 Agent Skills / Antigravity|`--target agents`（默认）|`~/.agents/skills/leafdrop-ai`|
|Codex CLI|`--target codex`|`$CODEX_HOME/skills/leafdrop-ai`，未设置时使用 `~/.codex/skills/leafdrop-ai`|
|Antigravity|`--target antigravity`|`~/.gemini/config/skills/leafdrop-ai`|
|DeepSeek Harness|`--target deepseek`|`~/.dsh/skills/leafdrop-ai`|
|Claude Code|`--target claude`|`~/.claude/skills/leafdrop-ai`|
|Gemini CLI|`--target gemini`|`~/.gemini/skills/leafdrop-ai`|
|Cursor|`--target cursor`|`~/.cursor/skills/leafdrop-ai`|

这些是安装器采用的发现路径。不同客户端版本、配置与工作区信任设置可能影响实际加载。
`--check` 只检查包内容、路径、元数据和 Python 语法，不代表客户端已经加载。

```sh
python install_skill.py --target all --dry-run --json
python install_skill.py --target codex --target deepseek
python install_skill.py --target codex --target deepseek --check
python install_skill.py --scope workspace --workspace-dir ./project
python install_skill.py --dest ./staging/leafdrop-ai --json
python install_skill.py --dest ./staging/leafdrop-ai --check --json
python install_skill.py --dest ./staging/leafdrop-ai --uninstall --json
```

- `--target` 可重复，`all` 展开为七项。`--scope workspace --workspace-dir DIR` 安装到项目的
  `.agents/skills/leafdrop-ai`。`--dest` 直接指定最终技能目录。三种选址方式分别使用。
- `--dry-run` 不创建目录。安装时在同一父目录暂存并检查，忽略缓存和字节码。
  覆盖用两次目录重命名，第二次失败则回滚。两个重命名之间可能短暂无目标，避免并发安装。
- `--uninstall` 只针对选定的技能目录，保留独立项目数据。遇到无关目录、额外文件或符号链接时停止。
  安装器成功退出 0，校验或操作失败退出 2。`--json` 输出每一项的路径和状态。
- 重新打开对应 Harness 的会话，确认可找到 LeafDrop AI。Codex 可使用 `$leafdrop-ai`。
  如未被发现，请先核对客户端技能目录，必要时用 `--dest` 指定匹配的目录。
  也可让支持本地文件的客户端读取 `SKILL.md`，按相对路径调用 `scripts/leafdrop_cli.py doctor`。
- 运行过程不依赖网络或 HTTP 服务。用同一项目中的工作区 JSON 在客户端间传递状态。
  导入后先读取 `workspace overview`，确认激活案例与配对来源。
