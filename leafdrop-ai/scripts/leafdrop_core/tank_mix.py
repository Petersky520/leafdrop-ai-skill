"""药液配制、WALES 二次稀释配药顺序与桶混配伍禁忌提示（离线内核）。"""

from __future__ import annotations

import math

from .formulation_db import get_adjuvant, is_high_risk_adjuvant


FORMULATION_TYPES = (
    ("WP", "可湿性粉剂 (WP)"),
    ("WDG", "水分散粒剂 (WDG)"),
    ("SC", "悬浮剂 (SC)"),
    ("CS", "微囊悬浮剂 (CS)"),
    ("EW", "水乳剂 (EW)"),
    ("ME", "纳米乳 / 微乳剂 (ME)"),
    ("EC", "乳油 (EC)"),
    ("SL", "水剂 / 可溶液剂 (SL)"),
    ("BIO", "微生物 / 植物源活体菌剂 (BIO)"),
)
FORMULATION_CODES = tuple(code for code, _ in FORMULATION_TYPES)
_FORMULATION_LABEL_MAP = dict(FORMULATION_TYPES)

SECONDARY_AGENT_TYPES = (
    ("none", "无其他混配剂"),
    ("copper_alkaline", "铜制剂 / 强碱性药剂（如波尔多液、氢氧化铜、石硫合剂）"),
    ("microbial_bio", "微生物菌剂 / 活体生防剂（如枯草芽孢杆菌、寡雄腐霉）"),
    ("foliar_fertilizer", "叶面微肥 / 含钙镁离子营养液"),
    ("organosilicone", "额外复配有机硅扩展助剂"),
)
SECONDARY_AGENT_CODES = tuple(code for code, _ in SECONDARY_AGENT_TYPES)
_SECONDARY_LABEL_MAP = dict(SECONDARY_AGENT_TYPES)


def _finite_positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"{label}须为大于 0 的有限数值。")
    return float(value)


def _finite_nonneg(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) < 0:
        raise ValueError(f"{label}须为非负有限数值。")
    return float(value)


def _contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    low = (text or "").casefold()
    return any(k.casefold() in low for k in keywords)


def calculate_tank_mix(
    *,
    tank_volume_l: float,
    spray_volume_l_per_mu: float = 30.0,
    pesticide_name: str = "待配药剂",
    formulation_type: str = "SC",
    dilution_ratio: float | None = None,
    dosage_per_mu: float | None = None,
    adjuvant_key: str | None = None,
    adjuvant_dosage_pct: float | None = None,
    secondary_agent: str = "none",
) -> dict:
    """按配药水箱体积、剂型与助剂计算称量值、WALES 投料顺序与配伍禁忌。"""
    tank_l = _finite_positive(tank_volume_l, "配药水量 (L)")
    if tank_l > 50000:
        raise ValueError("单箱配药水量不宜超过 50,000 L。")
    spray_mu_l = _finite_positive(spray_volume_l_per_mu, "每亩喷液量 (L/亩)")
    if spray_mu_l > 2000:
        raise ValueError("每亩喷液量数值超出常规植保区间。")

    form_code = (formulation_type or "").strip().upper()
    if form_code not in _FORMULATION_LABEL_MAP:
        raise ValueError(f"不支持的药剂剂型：{formulation_type}")

    sec_code = (secondary_agent or "none").strip()
    if sec_code not in _SECONDARY_LABEL_MAP:
        raise ValueError(f"不支持的混配辅料类型：{secondary_agent}")

    pest_label = (pesticide_name or "").strip() or "待配药剂"
    coverage_mu = tank_l / spray_mu_l

    if dilution_ratio is not None:
        ratio = _finite_positive(dilution_ratio, "稀释倍数")
        if ratio < 10 or ratio > 100000:
            raise ValueError("稀释倍数须位于 10–100,000 倍之间。")
        pesticide_amount = (tank_l * 1000.0) / ratio
        calc_mode = f"按 {ratio:g} 倍液稀释折算"
    elif dosage_per_mu is not None:
        per_mu = _finite_positive(dosage_per_mu, "每亩推荐制剂用量")
        pesticide_amount = per_mu * coverage_mu
        calc_mode = f"按 {per_mu:g} 单位/亩 × {coverage_mu:.2f} 亩折算"
    else:
        raise ValueError("请提供稀释倍数（如 1500）或每亩推荐制剂用量中的至少一项。")

    pesticide_unit = "g" if form_code in ("WP", "WDG") else "mL"

    adjuvant_rec = None
    adj_name = "不添加额外助剂"
    adj_pct = 0.0
    adj_amount = 0.0
    adj_unit = "mL"
    if adjuvant_key and str(adjuvant_key).strip() not in ("", "none", "__none__"):
        adjuvant_rec = get_adjuvant(str(adjuvant_key).strip())
        if adjuvant_rec is None:
            raise ValueError(f"未在助剂库中找到：{adjuvant_key}")
        adj_name = adjuvant_rec["name_zh"]
        raw_pct = adjuvant_rec["recommended_dosage_pct"] if adjuvant_dosage_pct is None else adjuvant_dosage_pct
        adj_pct = _finite_nonneg(raw_pct, "助剂添加比例 (%)")
        if adj_pct > 15.0:
            raise ValueError("桶混助剂添加比例不得超过 15%。")
        adj_amount = tank_l * 1000.0 * (adj_pct / 100.0)
        adj_unit = "g" if adjuvant_rec["category"] == "天然缓释壁材" else "mL"

    pre_fill_l = tank_l * 0.40
    steps = [
        f"1. 预注清水：向洁净喷雾器/配药桶先加入约 40% 清水（{pre_fill_l:.1f} L），避免粉粒或微囊直接沉底结块。",
        f"2. 母液二次稀释：另取小桶加约 1–2 L 清水，先将 {pesticide_amount:.2f} {pesticide_unit}「{pest_label}（{_FORMULATION_LABEL_MAP[form_code]}）」充分搅拌成均匀母液后再缓慢倒入大桶。",
    ]
    step_idx = 3
    if sec_code != "none":
        steps.append(
            f"{step_idx}. 混配辅料二次稀释（WALES 顺序）：按先固态可湿性粉/分散粒剂、次悬浮微囊、再水剂/乳油顺序将「{_SECONDARY_LABEL_MAP[sec_code]}」另桶预混后缓慢加入并持续搅匀。"
        )
        step_idx += 1
    if adjuvant_rec and adj_amount > 0:
        steps.append(
            f"{step_idx}. 后加表面活性助剂防起泡：待主药均匀分散且补水至约 85% 后，再缓慢加入 {adj_amount:.2f} {adj_unit}「{adj_name}（{adj_pct:.2f}%）」并轻柔搅匀，减少泡沫溢出。"
        )
        step_idx += 1
    steps.append(f"{step_idx}. 定容与现配现用：补足清水至 {tank_l:.1f} L，盖紧后现配现用，建议 2–4 小时内喷完。")

    alerts: list[dict] = []
    pest_is_bio = form_code == "BIO" or _contains_any(
        pest_label, ("芽孢", "枯草", "寡雄", "木霉", "春雷", "多抗", "中生", "白僵", "绿僵", "宁南", "生物")
    )
    pest_is_copper_alkali = _contains_any(pest_label, ("铜", "波尔多", "石硫", "氢氧化", "碱", "松脂"))

    if (pest_is_bio and sec_code == "copper_alkaline") or (pest_is_copper_alkali and sec_code == "microbial_bio"):
        alerts.append({
            "level": "danger",
            "title": "严重配伍禁忌：铜制剂/强碱严禁与活体微生物/抗菌素混配",
            "detail": "铜离子与强碱性环境会迅速破坏生物菌剂芽孢活力并使部分发酵抗菌素失活，须分开单喷并间隔 ≥ 5–7 天。",
        })
    if adjuvant_rec and (is_high_risk_adjuvant(adjuvant_rec["key"]) or adjuvant_rec.get("eco_toxicity_tier") == "高生态风险"):
        alerts.append({
            "level": "danger",
            "title": f"高生态风险警示：不建议桶混使用「{adj_name}」",
            "detail": f"该助剂生态分为 {adjuvant_rec['eco_score']}（{adjuvant_rec['eco_toxicity_tier']}），建议替换为 APG 烷基糖苷或鼠李糖脂等低毒绿标材料。",
        })
    if (adjuvant_rec and ("trisiloxane" in adjuvant_rec["key"] or "硅" in adj_name)) or sec_code == "organosilicone":
        alerts.append({
            "level": "warning",
            "title": "有机硅助剂用量与水解窗口提醒",
            "detail": "有机硅类极易水解且过量（> 0.15%–0.20%）可能灼伤嫩梢花果或引起药液快速滑落流失；务必控制在推荐低剂量并现配现喷。",
        })
    if adjuvant_rec and ("tea_saponin" in adjuvant_rec["key"] or "茶皂" in adj_name):
        alerts.append({
            "level": "warning",
            "title": "起泡控制提醒：茶皂素",
            "detail": "茶皂素水溶液机械搅拌易产生持久泡沫，务必在加满约 85% 清水后再缓慢加入并放缓搅拌速度。",
        })
    if sec_code == "foliar_fertilizer":
        alerts.append({
            "level": "warning",
            "title": "二价离子盐析与絮凝小试提醒",
            "detail": "含钙/镁高浓度叶面肥易与部分乳油/悬浮剂形成絮凝沉淀；大桶混配前先做 100 mL 透明瓶 15 分钟小试。",
        })
    if form_code == "EC":
        alerts.append({
            "level": "info",
            "title": "乳油 (EC) 高温药害风险提示",
            "detail": "避免于中午 > 30 ℃ 烈日或作物花期/幼果期混用高浓度渗透助剂。",
        })
    if not alerts:
        alerts.append({
            "level": "ok",
            "title": "常规相容性初判正常",
            "detail": "所选组合未命中已知强配伍禁忌；首次混用陌生商品制剂仍建议先做 100 mL 透明瓶静置 15 分钟小试。",
        })

    return {
        "tank_volume_l": round(tank_l, 2),
        "spray_volume_l_per_mu": round(spray_mu_l, 2),
        "coverage_mu": round(coverage_mu, 2),
        "pesticide_name": pest_label,
        "formulation_type": form_code,
        "formulation_label": _FORMULATION_LABEL_MAP[form_code],
        "calc_mode": calc_mode,
        "pesticide_amount": round(pesticide_amount, 2),
        "pesticide_unit": pesticide_unit,
        "adjuvant_key": adjuvant_rec["key"] if adjuvant_rec else None,
        "adjuvant_name": adj_name,
        "adjuvant_dosage_pct": round(adj_pct, 3),
        "adjuvant_amount": round(adj_amount, 2),
        "adjuvant_unit": adj_unit,
        "secondary_agent": sec_code,
        "wales_steps": steps,
        "alerts": alerts,
        "compliance_note": "本测算仅作制剂工艺与配伍风险参考，实际用药请严格遵循国家农药登记标签与田间植保规范。",
    }
