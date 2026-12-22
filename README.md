# LeafDrop AI Agent Skill

离线处理叶面液滴图像、配方试验表、贝叶斯优化、顺序回测与研究报告。
可分发包在 [leafdrop-ai](leafdrop-ai/SKILL.md)，安装器和测试保留在仓库根目录。

## 从仓库根目录验证

使用 Python 3.10 以上环境。已有 NumPy 和 Pillow 时无需安装。
如需安装，可运行 `python -m pip install -r leafdrop-ai/requirements.txt`，离线环境可指定本地 wheel 源。

```sh
python leafdrop-ai/scripts/leafdrop_cli.py doctor
python leafdrop-ai/scripts/leafdrop_cli.py measure --demo dynamic_spreading --out-html wetting.html
python leafdrop-ai/scripts/leafdrop_cli.py calibrate geometric
python leafdrop-ai/scripts/leafdrop_cli.py optimize --no-silicone --batch-size 2
python leafdrop-ai/scripts/leafdrop_cli.py backtest --n-budget 10 --n-seeds 3
python leafdrop-ai/scripts/leafdrop_cli.py disease-diagnose --demo wheat_stripe_rust_demo --crop wheat
python leafdrop-ai/scripts/leafdrop_cli.py disease-search --crop wheat --keyword 锈
python leafdrop-ai/scripts/leafdrop_cli.py tank-mix --tank-volume-l 15 --formulation-type SC --dilution-ratio 1500 --adjuvant-key apg_0810
python -m unittest discover -s tests -v
python install_skill.py --target all --dry-run --json
```

已提供 Codex skill-creator 时，可在相应环境运行
`python ~/.codex/skills/.system/skill-creator/scripts/quick_validate.py leafdrop-ai`。
该外部校验器依赖 PyYAML，运行技能无需 PyYAML。

## 在项目中保存与复核

```sh
python leafdrop-ai/scripts/leafdrop_cli.py --workspace project.json measure --demo control_hydrophobic --save-workspace
```

先检查预览。获同意后以相同参数追加 `--confirm`，再运行

```sh
python leafdrop-ai/scripts/leafdrop_cli.py --workspace project.json report wetting --out review.html
```

顶视图只作尺寸参考。内置数据与默认配对均为示例，几何标定结果不证明实物测角精度。
推荐配方和等效沉积账本仅供研究验证。安装、参数与科学边界见
[接入说明](leafdrop-ai/references/harness-integration.md)、
[命令参考](leafdrop-ai/references/cli-reference.md) 和
[科学方法](leafdrop-ai/references/scientific-methods.md)。
