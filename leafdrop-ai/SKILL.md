---
name: leafdrop-ai
description: "LeafDrop AI 用于叶面接触角、液滴润湿与动态铺展测量，农药助剂和壁材绿色替代、配方优化、多目标贝叶斯优化 MOBO、回测、田间减施情景核算与双层标定。Supports leaf contact angle, droplet wetting, green adjuvants and formulation optimization from images, video or trial tables. 适合离线研究分析，不用于凭顶视图测角、农药施用处方、药效认定或仪器认证。"
metadata:
  short-description: "叶面液滴润湿、病害初筛、配药桶混与多目标配方优化"
  version: "1.9.0"
---

# LeafDrop AI

先运行 `python scripts/leafdrop_cli.py doctor`。
检查 `ready`、Python 版本、NumPy 和 Pillow。
只在输入视频时需要 OpenCV，只有 XLSX 读写需要 openpyxl。
缺少可选包时可以改用图像序列或 CSV。

## 五条操作纪律

1. 工作区修改一律先预览，展示逐条差异，获用户同意后再以同一参数加 `--confirm` 提交。
   覆盖 `init`、`import`、`switch-case`、`append-measurement`、`edit-trials`、
   `reset`、`pair-add`、`pair-edit` 以及所有 `--save-workspace`。
   预览和提交之间输入、文件或版本有变化时重新预览。
2. 遇到 `TOP_DOWN_FALLBACK` 只报告铺展尺寸。禁止宣称测得真实角度，
   禁止追加、编辑或用手工角度绕过写回限制。含顶视帧的序列不报告衰减率。
3. Layer 1 为 15 组几何合成靶标，Layer 2 为商用仪器配对。
   禁止把合成误差或内置示例当作实体精度。检查 `example_count` 并区分来源。
4. 单次只读计算直接运行。需要多轮状态时，显式用 `--workspace` 指向用户项目，
   例如 `./leafdrop_workspace.json`。数据、报告、工作区都放在技能目录外。
5. 引用脚本和参考资料使用相对路径。下文脚本路径相对技能根目录，
   数据路径相对调用工作目录。跨目录调用时保留项目工作目录并调整脚本相对路径。

## 选择任务

按需查阅 [CLI 参数与数据契约](references/cli-reference.md)。
涉及精度、算法、数据解释时读 [科学方法与适用边界](references/scientific-methods.md)。
需要安装或切换客户端时读 [Harness 接入](references/harness-integration.md)。

### 测角和铺展

- 有实拍图，先看完整叶面基线、两侧接触点、液滴极性和裁剪范围。
- 用 `measure --input drop.png`。默认椭圆法，同次返回圆法、高宽法和局部切线法。
- 读取 `perspective_mode`、`warnings` 和 `baseline_confidence`，优先说明可靠性。
- 侧拍报告左右角、平均角、不对称度和润湿等级。
- 已知俯角时使用 `--camera-pitch-deg`，勿把画面滚转角当作俯角。
- 斜拍同时报告表观角、校正角、俯角来源与球冠假设。
- 无可信基线或触边时建议补拍，不要为得到数值而裁掉接触点。
- 需要可复核证据时输出 `--out-annotated` 和 `--out-html`。
- 多图按输入次序传入，目录按文件名排序。明确时间戳或帧间隔的秒单位。
- 视频按 `--sample-fps` 抽帧。输出动力学参数和 30 秒差值的实测或推算来源。
- 无素材时可用 `demo` 或 `measure --demo`，注明合成演示。

```sh
python scripts/leafdrop_cli.py measure --demo tilted_auto_level
python scripts/leafdrop_cli.py measure --demo dynamic_spreading
```

### 绿色替代

- 用 `adjuvants search` 按中英文名称、编号或别名查询台账。
- 用 `adjuvants recommend` 指定作物类型与待替换项。
- 给出生态分差、表面张力差和配伍备注。高风险材料仅作为对照。
- 核实用户是否要求排除有机硅。不可将匹配分解释为田间安全认证。

```sh
python scripts/leafdrop_cli.py adjuvants recommend --crop wheat_wax --replace np_10 --no-silicone
```

### 配方案例与试验表

- `dataset cases` 给出案例键、特征、区间、目标和单位。
- `dataset query` 做逐条筛选，`dataset analyze` 跨案例比较或按来源、材料分组。
- 不直接合并不同单位的主目标。说明演示、实测、人工修订和估算各占多少。
- 导入前输出 `dataset template` 核对列，检查将被替换的案例和当前行数。
- 写回前确认测角对应的样本、配方参数和时间点。动态序列默认取末帧。
- 未提供实测主目标时必须说明哪些值由模型估算。
- 批量修订每次 1–20 条，以 `run_id` 定位，先展示全部变更。
- 写入后用 `dataset query` 验证。数据变化会清空该案例的旧分析结果。

### 寻优、回测与账本

- `optimize` 默认排除高风险对照，输出一批最多 5 个待验证配方。
- 需要多目标前沿增益时选 `ehvi_mc`，随机标量化选 `parego`。
- 展示参数、目标预测区间、最近试验距离和推荐原因。推荐是模型预测。
- 要解释两个连续因素的影响时请求响应面，说明固定的其他参数。
- `backtest` 对比四策略，说明预算、种子数、达标率及未达标截断规则。
- `ledger` 使用田间滞留率百分数，不可用 mg/cm² 或包封率代替。
- 区分演示假设与用户数据。核算只描述等效沉积情景，禁止据此生成施用处方。

```sh
python scripts/leafdrop_cli.py dataset analyze --group-by case
python scripts/leafdrop_cli.py optimize --batch-size 2 --no-silicone
python scripts/leafdrop_cli.py backtest --n-seeds 3 --n-budget 10
```

### 标定与证据导出

- `calibrate geometric` 运行合成靶标，列出样本数、MAE、RMSE、最大误差和是否通过。
- `calibrate pairs-list` 检查配对来源。`calibrate stats` 计算偏差和一致性界限。
- 默认配对全部为示例。新增实测后若仍有示例，标明混合统计，不能作为独立实测证据。
- `report wetting` 可直接测图或读取已保存的结果。
- `report calibration` 分开呈现两层证据。
- `report comprehensive` 汇总所选案例及工作区已保存的分析，指出缺失项。
- 对明确请求的文件导出可直接指定 `--out`，不要把导出路径指向工作区 JSON。

### 病害诊治与 WALES 桶混配药（v1.9.0）

- `disease-diagnose --input leaf.jpg --crop auto`（支持 `--no-normalize-lighting`、`--roi l,t,r,b` 或 `--demo wheat_stripe_rust_demo`）输出病斑面积占比、严重度 0–5 级、候选病害、FRAC/IRAC 轮换药剂及协同绿色助剂；离线初筛仅作参考。
- `disease-search --crop wheat --keyword 锈` 查询内置 18 种高频农作物病害农药知识库。
- `tank-mix --tank-volume-l 15 --formulation-type SC --dilution-ratio 1500 --adjuvant-key apg_0810` 计算精准加药/助剂量、WALES 二次稀释顺序与铜/生防/有机硅配伍禁忌。

## 处理返回结果

成功时读取标准输出 JSON 的 `ok`。`preview_required` 表示尚未提交。
确认后检查 `committed`，失败时说明 `error_type` 与 `message`。
返回报告路径、证据来源、关键数值和必要预警，保留数据声明。
