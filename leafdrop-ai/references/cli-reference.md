# LeafDrop CLI 参考

用法为 `python scripts/leafdrop_cli.py [--workspace PATH] [--expected-revision HASH] [--pretty] COMMAND ...`。
以调用进程的当前目录解析数据文件。脚本路径相对技能根。命令行帮助可在各层使用 `--help`。
所有读写均离线。标准输出为单个 UTF-8 JSON，字段置于顶层。表中省略了 `ok`。

## 状态与退出码

|返回|含义|
|---|---|
|`{"ok":true,"status":"preview_required","action":"dataset reset","preview":"…","affected_count":32,"revision":"…","hint":"Re-run with --confirm after user approval."}`|退出 0，未写入工作区|
|`{"ok":true,"status":"committed","revision":"…"}`|退出 0，已提交，另含操作、摘要与影响数|
|`{"ok":true,"theta_avg":38.1,"perspective_mode":"SIDE_VIEW"}`|退出 0，普通计算，示意字段|
|`{"ok":false,"error_type":"ValueError","message":"…"}`|退出 2，检查参数、输入、版本或依赖|

`--workspace` 省略时使用内存演示数据。路径不存在时也只初始化内存，首次确认才落盘。
修改命令先省略 `--confirm` 预览，展示变更并取得用户同意后重跑原命令，加 `--confirm`。
可将预览的 `revision` 作为全局 `--expected-revision` 传回，包括新文件的 `new`。
如输入数据变更，须重新预览。显式文件输出不依赖工作区确认，可能直接覆盖同名报告或图像。
下文“保存”代表可选 `--save-workspace [--confirm]`，单独 `--confirm` 不保存计算。
“提交”代表必须指定工作区、支持 `--confirm` 的修改命令。
分页使用 `--offset N --limit N`，默认 0 和 50，返回 `total, offset, next_offset`。

## 环境、工作区与视觉

- `doctor` 返回 `python, version, dependencies, modules, ready`。诊断本身退出 0，核对 ready。
- `workspace overview` 返回案例、设置、配对数、最近测量、数据声明与版本。
- `workspace init` 提交。已有工作区将被完整重置，初次创建也先预览。
- `demo [--preset P] [--out-dir DIR] [--measure] [--out-annotated PNG] [--fit-method F]`。
  默认 control_hydrophobic，返回 `preset, frame_count, timestamps_s`、按需输出的文件清单与测量。
- `measure (--input PATH [PATH ...] | --demo P)` 支持保存。输入为单图、多图、图片目录或单个 MP4/AVI/MOV/MKV。
  单图返回 `theta_left/right/avg/asymmetry`、`theta_circle`、`theta_ellipse_left/right/avg`、
  `theta_height_width`、`theta_poly_left/right/avg`、`base_width_px, drop_height_px, aspect_ratio`、
  `baseline_y_px, baseline_tilt_deg, orientation_correction_deg, baseline_confidence, perspective_mode`、
  `apparent_theta_avg, estimated_pitch_deg, wetting_grade, warnings` 等。角度单位为度。
  顶视仅报告尺寸与预警，`theta_avg` 为空。序列额外返回 `frames, theta0_deg, theta_inf_deg,
  k_decay_s_inv, delta_theta_30s, delta_theta_30s_source`。含顶视帧时禁写，动力学为空。

|measure 参数|约定|
|---|---|
|`--fit-method F`|ellipse（默认）、circle、height_width、polynomial|
|`--polarity`|backlight_dark_drop（默认）或 bright_drop|
|`--roi x,y,w,h`|EXIF 扶正后原图的整数像素，左上角为原点|
|`--manual-baseline x1,y1,x2,y2`|原图坐标，两点均在 ROI 内|
|`--baseline-y-offset`、`--baseline-tilt-offset`|分别为 −30 至 30 px、−10 至 10°|
|`--camera-pitch-deg`|−90 至 90°，正负按绝对值分档，0 强制侧拍|
|`--disallow-top-down-fallback`|顶视时返回错误|
|`--interval-s`、`--timestamps t1,t2,...`|默认每帧 1 秒。时间戳有限且互异，优先于间隔，按时间排序|
|`--sample-fps`、`--max-frames`|视频默认 2 fps、最多 120 帧|
|`--out-annotated PNG`、`--out-html FILE`|保存扶正后的标注图和独立报告，序列标注末帧|

P 可取 `control_hydrophobic`、`optimized_wetting`、`tilted_auto_level` 或 `dynamic_spreading`。
负号开头的逗号列表请写成 `--tilts=-3,0,3` 一类的形式。

## 助剂

`adjuvants list|search|recommend` 支持分页，返回 `adjuvants`。
`--keyword` 匹配编码、名称、别名和分类。`--category` 取绿色表面活性剂、生物基油相溶剂、天然缓释壁材、传统高风险对照。
`--max-eco-score` 限制生态分，`--no-silicone` 排除有机硅。
recommend 可加 `--crop`（默认 wheat_wax，另有 apple_cab_hydrophobic、rice_leaf_microstructure、general_foliar）、
`--replace KEY` 和 `--top-k N`（默认 6）。推荐默认生态分上限 4.5，排除高风险，返回适配分、差值和理由。

## 数据集

`dataset cases` 返回三份元数据。`--case KEY` 默认为激活案例，分析和导入有下列例外。
案例键为 `wheat_wax_nanoemulsion`、`apple_leaf_microcapsule`、`botanical_ew_formulation`。

|dataset 子动作|参数与输出|
|---|---|
|query|`--case --run-id --source --adjuvant-key --max-angle-deg --min-retention --sort-by COLUMN --descending`，可分页，返回 rows。来源按子串筛选，主目标按案例取滞留量或包封率|
|analyze|`--case KEY --group-by case/material/source`，可分页，未选案例则比较全部，返回 groups、统计、最佳编号和来源|
|template、export|`--case KEY --format csv/xlsx --out PATH`，默认按扩展名。模板包含一行示例，导入前替换|
|import|`--file PATH [--case KEY]` 提交，按表头识别或校验指定案例，全量替换该案例|
|switch-case|`--case KEY` 必填，提交|
|append-measurement|`[--case KEY] --params-json JSON_OR_FILE [--angle-deg DEG] [--measured-retention VALUE] [--source-note TEXT]` 提交，省略角度取最近测量|
|edit-trials|`[--case KEY] --changes-json JSON_OR_FILE` 提交，全部校验成功后才替换|
|reset|`[--case KEY]` 提交，仅恢复所选案例|

表格必须包含 `feature_cols` 与 `all_objectives`，允许 `run_id, measurement_source, field_retention_pct, data_disclaimer`。
支持字段键及 `field_labels` 中文表头，编码 UTF-8（可含 BOM）或 GB18030/GBK。
连续参数必须在 `feature_specs` 范围内。已知别名归一化，导入可加入自定义材料。
JSON_OR_FILE 可为内联 JSON 或 UTF-8 文件路径。小麦配方示例为

```json
{"adjuvant_type":"apg_0810","adjuvant_pct":0.4,"oil_phase_pct":7.7,"shear_rpm":7700,"water_hardness_ppm":100}
```

变更数组按出现次序执行，更新可仅传部分参数或目标。新增须包含所有特征与四个目标，不传编号。
删除保留其他试验的原编号。单批不得重复指定同一编号。清除田间滞留率用 `clear_field_retention` 布尔值。
例如

```json
[{"operation":"update","run_id":1,"objectives":{"field_retention_pct":44},"note":"复测"},{"operation":"delete","run_id":2}]
```

## 配方优化、回测与账本

下列三项均接受 `--case KEY` 和保存选项。

- `optimize [--acquisition ehvi_mc|parego] [--batch-size 1..5] [--no-primary] [--no-eco-cost] [--keep-high-risk] [--no-silicone] [--exclude KEY,KEY] [--surface X,Y,TARGET] [--export-csv PATH]`。
  默认 EHVI-MC、3 条。返回 `recommendations`（params、predictions、expected_gain、nearest_distance、reason）、
  `pareto_run_ids, feature_importance`。响应面示例为 `--surface adjuvant_pct,oil_phase_pct,contact_angle_deg`，
  `surface.grid` 按 y 行、x 列，另有 minimum 与 maximum。
- `backtest [--n-seeds 1..30] [--n-budget N] [--include-traces]`，默认 8 个种子，预算 16，范围 2 至池大小。
  返回 `curves, summary, target_fraction, initial_run_ids` 和按需返回的 `traces`，轨迹使用试验编号。
- `ledger` 支持 `--baseline-run-id`、`--optimized-run-id`，只提取对应记录的 `field_retention_pct`。
  显式滞留率优先，指定编号但缺失田间数据时报错。
  未指定编号或数值时采用演示假设。`--area-mu` 10000，`--sprays-per-year` 3，`--baseline-ai-g-per-mu` 20，
  `--baseline-retention-pct` 35，`--optimized-retention-pct` 55，`--ai-price-cny-per-kg` 300，
  `--baseline-adjuvant-cost` 2.5，`--optimized-adjuvant-cost` 3.2。成本为元/亩/次。
  返回全部输入、比例、年节省、净收益及 assumptions。环境字段的单位见科学方法。

## 标定与报告

- `calibrate geometric [--fit-method F] [--angles 30,60,90,120,150] [--tilts 0,3,-3]` 支持保存。也可用空格分隔。返回 records、mae_deg、rmse_deg、max_error_deg、passed。
- `calibrate pairs-list` 返回 pairs。`calibrate stats` 返回 count、example_count、mae_deg、rmse_deg、r2、bias_deg、loa_lower_deg、loa_upper_deg、slope、intercept。
- `calibrate pair-add --surface TEXT --reference-angle-deg DEG --leafdrop-angle-deg DEG [--notes TEXT]` 提交。
- `calibrate pair-edit --operation update|delete|reset` 提交。update 传 `--pair-id N` 和至少一个同新增字段，delete 只传编号，reset 恢复六条示例。删除后从 1 重编号。
- `calibrate export-csv --out PATH` 输出配对表。
- `report wetting|calibration|comprehensive [--format html|markdown|csv] --out PATH [--case KEY]` 返回 out 和 format。
  wetting 可用 `--input PATH [PATH ...]` 指定图像、序列或视频，省略则读取已保存测量。
  calibration 无已存几何数据时现场运行默认靶标。comprehensive 汇总指定或激活案例的已保存结果。
  默认 HTML。CSV 按 section、record、field、value 长表导出，Markdown 与 CSV 均为带 BOM 的 UTF-8。

## 病害初筛、知识库与 WALES 桶混（v1.9.0）

- `disease-diagnose (--input PATH | --demo PRESET) [--crop auto|wheat|rice|apple|cabbage|tomato|cucumber|corn] [--roi l,t,r,b] [--no-normalize-lighting]`
  返回 `primary_key, primary_name, severity_grade, severity_label, lesion_area_pct, breakdown_pct, lighting_adjusted, candidates, recommended_pesticides, adjuvant_recommendations, disclaimer`。
- `disease-search [--crop CROP] [--keyword TEXT] [--limit 1..30]` 离线检索内置 18 种高频病害与 FRAC/IRAC 用药方案。
- `tank-mix --tank-volume-l L [--spray-volume-l-per-mu 30] [--pesticide-name TEXT] [--formulation-type WP|WDG|SC|CS|EW|ME|EC|SL|BIO] [--dilution-ratio R | --dosage-per-mu D] [--adjuvant-key KEY] [--adjuvant-dosage-pct P] [--secondary-agent none|copper_alkaline|microbial_bio|foliar_fertilizer|organosilicone]`
  返回精准加药量、覆盖亩数、助剂用量、WALES 投料步骤与配伍风险提示。
