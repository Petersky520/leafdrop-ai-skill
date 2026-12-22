"""可复现实验设计、配方台账与安全表格交换。"""
from copy import deepcopy
import csv
from io import StringIO
from numbers import Integral
from pathlib import Path
import re
import unicodedata

import numpy as np


ADJUVANT_CATEGORIES = ("绿色表面活性剂", "生物基油相溶剂", "天然缓释壁材", "传统高风险对照")
ECO_TIERS = ("低毒绿标", "中等关注", "高生态风险")
BIODEGRADABILITY_LEVELS = ("易生物降解", "部分降解", "难降解")
ADJUVANT_DESCRIPTORS = ("hlb", "surface_tension_mn_m", "cmc_mg_l", "eco_score")


def _adjuvant(key, zh, en, category, hlb, cmc, tension, tier, biodegradability, score, cost, dose, notes, *aliases):
    return {
        "key": key, "name_zh": zh, "name_en": en, "category": ADJUVANT_CATEGORIES[category],
        "hlb": hlb, "cmc_mg_l": cmc, "surface_tension_mn_m": tension,
        "eco_toxicity_tier": ECO_TIERS[tier], "biodegradability": BIODEGRADABILITY_LEVELS[biodegradability],
        "eco_score": score, "cost_cny_per_kg": cost, "recommended_dosage_pct": dose,
        "compatibility_notes": notes, "aliases": aliases,
    }


# 建模采用代表性的演示描述符。油相和壁材的 HLB 为配伍参考值，CMC 为 0 表示不适用。
ADJUVANT_DB = {record["key"]: record for record in (
    _adjuvant("apg_0810", "烷基糖苷 C8–C10", "Alkyl Polyglucoside C8-C10", 0,
              14.5, 780, 28.5, 0, 0, 1.8, 17, .40, "耐硬水，可与油酸甲酯复配。", "APG-0810", "烷基糖苷0810"),
    _adjuvant("apg_1214", "烷基糖苷 C12–C14", "Alkyl Polyglucoside C12-C14", 0,
              12.8, 170, 27.7, 0, 0, 1.7, 19, .35, "低泡体系需验证消泡兼容性。", "APG-1214", "烷基糖苷1214"),
    _adjuvant("tween_80", "吐温 80", "Tween 80", 0,
              15, 13, 40, 0, 0, 2.6, 19, .55, "适合制备水包油乳液。", "Polysorbate 80", "聚山梨酯80", "T-80"),
    _adjuvant("span_80", "司盘 80", "Span 80", 0,
              4.3, 0, 34, 0, 0, 2.7, 17, .50, "低 HLB，常与高 HLB 乳化剂复配。", "Sorbitan Monooleate", "山梨坦单油酸酯"),
    _adjuvant("rhamnolipid", "鼠李糖脂", "Rhamnolipid", 0,
              12, 85, 26.5, 0, 0, 1.9, 38, .25, "需确认酸度、硬水对溶解性的影响。", "鼠李糖脂类"),
    _adjuvant("sophorolipid", "槐糖脂", "Sophorolipid", 0,
              10.5, 75, 30, 0, 0, 1.9, 35, .30, "内酯型与酸型的水溶性不同。"),
    _adjuvant("tea_saponin", "茶皂素", "Tea Saponin", 0,
              13.0, 430, 33, 0, 0, 2.4, 26, .50, "起泡明显，配制时关注泡沫。", "茶皂苷", "茶籽皂素"),
    _adjuvant("lecithin", "大豆卵磷脂", "Soy Lecithin", 0,
              7.0, 215, 36, 0, 0, 2.0, 24, .55, "可用于油相乳化，避免长期曝气。", "Lecithin", "卵磷脂"),
    _adjuvant("sucrose_ester", "蔗糖脂肪酸酯", "Sucrose Ester", 0,
              14, 90, 32.5, 0, 0, 2.1, 32, .40, "需根据取代度选择合适 HLB 牌号。", "蔗糖酯"),
    _adjuvant("trisiloxane_silwet", "聚醚改性三硅氧烷", "Polyether Trisiloxane", 0,
              12.0, 110, 21.0, 1, 1, 4.1, 42, .15, "有机硅类强铺展助剂，需确认配伍及喷雾边界。", "Silwet", "Silwet L-77", "有机硅", "三硅氧烷"),
    _adjuvant("peg_40_castor", "聚氧乙烯 40 氢化蓖麻油", "PEG-40 Hydrogenated Castor Oil", 0,
              13.0, 100, 36, 1, 1, 3.8, 30, .65, "用于油相增溶，需验证浊点。", "PEG-40 Castor", "PEG-40 HCO"),
    _adjuvant("alkyl_polyglucoside_amide", "烷基多糖苷酰胺", "Alkyl Polyglucoside Amide", 0,
              13.5, 140, 28.8, 0, 0, 2.3, 29, .40, "适合非离子复配，需确认黏度变化。", "APG Amide"),
    _adjuvant("methyl_oleate", "油酸甲酯", "Methyl Oleate", 1,
              2.0, 0, 30.8, 0, 0, 2.0, 13, 6.0, "与非离子乳化剂复配，需关注低温稳定。", "油酸甲醇酯"),
    _adjuvant("epoxidized_soybean_oil", "环氧大豆油", "Epoxidized Soybean Oil", 1,
              2.5, 0, 33, 0, 1, 2.7, 14, 5.0, "油相黏度较高，需校核均质强度。", "ESBO"),
    _adjuvant("d_limonene", "右旋柠檬烯", "D-Limonene", 1,
              1.5, 0, 26.5, 1, 0, 4.0, 32, 3.0, "注意挥发和氧化，对敏感材料需试验。", "Limonene", "柠檬烯"),
    _adjuvant("anisole", "苯甲醚", "Anisole", 1,
              3.5, 0, 34, 1, 1, 4.3, 26, 4.0, "疏水油相载体，需核查原料来源及密封材料。", "茴香醚"),
    _adjuvant("dimethyl_carbonate", "碳酸二甲酯", "Dimethyl Carbonate", 1,
              5.0, 0, 28.6, 1, 0, 3.2, 9, 5.0, "与含水连续相配伍时需核查相分离。", "DMC"),
    _adjuvant("ethyl_lactate", "乳酸乙酯", "Ethyl Lactate", 1,
              6.5, 0, 29.1, 0, 0, 1.8, 16, 5.0, "适合用作可降解共溶剂。"),
    _adjuvant("soybean_methyl_ester", "大豆脂肪酸甲酯", "Soybean Methyl Ester", 1,
              2.2, 0, 31.5, 0, 0, 2.0, 11, 6.0, "需验证低温析出和储存氧化。", "SME", "大豆油甲酯"),
    _adjuvant("chitosan", "壳聚糖", "Chitosan", 2,
              10, 0, 45, 0, 0, 1.5, 55, 1.1, "弱酸条件下溶解，可与阴离子壁材配合。", "几丁聚糖"),
    _adjuvant("sodium_lignosulfonate", "木质素磺酸钠", "Sodium Lignosulfonate", 2,
              12, 0, 44, 0, 0, 2.1, 10, 1.2, "可兼作分散剂，需确认盐浓度影响。", "木钠"),
    _adjuvant("sodium_alginate", "海藻酸钠", "Sodium Alginate", 2,
              13, 0, 48, 0, 0, 1.4, 35, 1.0, "与二价钙离子交联，硬水中注意预凝胶。", "Alginate", "褐藻酸钠"),
    _adjuvant("cmc_na", "羧甲基纤维素钠", "Sodium Carboxymethyl Cellulose", 2,
              14, 0, 52, 0, 0, 1.8, 18, .8, "需充分水合，加入阳离子组分前做配伍试验。", "CMC-Na", "羧甲基纤维素"),
    _adjuvant("gelatin_gum_arabic", "明胶/阿拉伯胶", "Gelatin and Gum Arabic", 2,
              11, 0, 43, 0, 0, 1.9, 31, 1.3, "复凝聚受酸度及复配比例影响。", "明胶阿拉伯胶"),
    _adjuvant("beeswax_stearic", "蜂蜡/硬脂酸", "Beeswax and Stearic Acid", 2,
              4.5, 0, 35, 0, 0, 1.9, 27, 1.7, "疏水缓释壁材，需控制冷却析晶。", "蜂蜡硬脂酸"),
    _adjuvant("pectin", "果胶", "Pectin", 2,
              13.8, 0, 54, 0, 0, 1.6, 38, 1.1, "凝胶条件取决于酯化程度。"),
    _adjuvant("zein", "玉米醇溶蛋白", "Zein", 2,
              6.5, 0, 39, 0, 0, 1.5, 62, 1.1, "可用水醇体系成膜，需关注水相析出。", "玉米蛋白"),
    _adjuvant("np_10", "壬基酚聚氧乙烯醚 10", "Nonylphenol Ethoxylate 10", 3,
              13.3, 50, 31.8, 2, 2, 8.6, 14, .55, "传统对照，替换时应测量乳化和润湿性能。", "NP-10", "壬基酚聚氧乙烯醚"),
    _adjuvant("xylene", "二甲苯", "Xylene", 3,
              1.0, 0, 29, 2, 1, 9.1, 9, 7.0, "传统芳烃油相对照，挥发性较高。", "Mixed Xylene"),
    _adjuvant("dmf", "N,N-二甲基甲酰胺", "N,N-Dimethylformamide", 3,
              9.0, 0, 36.8, 2, 1, 8.8, 10, 5.0, "传统极性溶剂对照，需严格管理接触暴露。", "二甲基甲酰胺"),
    _adjuvant("toluene", "甲苯", "Toluene", 3,
              1.0, 0, 28.4, 2, 1, 9.0, 8, 6.0, "传统挥发性芳烃对照。"),
    _adjuvant("op_10", "辛基酚聚氧乙烯醚 10", "Octylphenol Ethoxylate 10", 3,
              13.5, 145, 32.5, 2, 2, 8.2, 14, .55, "传统乳化对照，可比较非离子绿色替代体系。", "OP-10", "辛基酚聚氧乙烯醚"),
    _adjuvant("tween_20", "吐温 20", "Tween 20", 0,
              16.7, 60, 37.5, 0, 0, 2.5, 20, .50, "亲水性非离子乳化剂，常与低 HLB 司盘复配。", "Polysorbate 20", "聚山梨酯20", "T-20"),
    _adjuvant("tween_60", "吐温 60", "Tween 60", 0,
              14.9, 27, 42.5, 0, 0, 2.6, 21, .50, "适合硬脂酸酯及蜡质油相乳化稳定。", "Polysorbate 60", "聚山梨酯60", "T-60"),
    _adjuvant("span_20", "司盘 20", "Span 20", 0,
              8.6, 0, 31.5, 0, 0, 2.5, 18, .45, "中等亲油性助乳化剂，调节界面 HLB。", "Sorbitan Monolaurate", "山梨坦单月桂酸酯", "S-20"),
    _adjuvant("span_60", "司盘 60", "Span 60", 0,
              4.7, 0, 35.5, 0, 0, 2.6, 18, .50, "亲油固体酯类，适于热熔微囊或膏体乳化。", "Sorbitan Monostearate", "山梨坦单硬脂酸酯", "S-60"),
    _adjuvant("coco_glucoside", "椰油基葡糖苷", "Coco Glucoside", 0,
              13.2, 120, 28.2, 0, 0, 1.6, 20, .35, "温和植物源非离子表活，耐电解质。", "椰油基糖苷", "APG Coco"),
    _adjuvant("poloxamer_188", "泊洛沙姆 188", "Poloxamer 188", 0,
              16.0, 400, 41.0, 0, 1, 2.9, 45, .50, "嵌段聚醚空间位阻稳定剂，防颗粒团聚。", "Pluronic F-68", "F68"),
    _adjuvant("brij_35", "聚氧乙烯十二烷基醚 Brij 35", "Laureth-23", 0,
              16.9, 90, 38.0, 1, 1, 3.6, 34, .40, "高 HLB 非离子表面活性剂，适于难溶物增溶。", "Brij 35", "月桂醇聚氧乙烯醚23"),
    _adjuvant("fatty_alcohol_aeo9", "脂肪醇聚氧乙烯醚 AEO-9", "C12-14 Pareth-9", 0,
              13.3, 70, 29.5, 0, 0, 2.8, 16, .40, "农用乳化润湿常用中性非离子助剂。", "AEO-9", "平平加O-9", "脂肪醇聚氧乙烯醚"),
    _adjuvant("methyl_laurate", "月桂酸甲酯", "Methyl Laurate", 1,
              2.3, 0, 28.9, 0, 0, 1.9, 15, 5.5, "低黏度植物油甲酯共溶剂，铺展性好。", "十二酸甲酯"),
    _adjuvant("ethyl_oleate", "油酸乙酯", "Ethyl Oleate", 1,
              2.1, 0, 31.2, 0, 0, 2.0, 18, 5.5, "可降解长链脂肪酸乙酯，适合高载药油相。", "油酸乙醇酯"),
    _adjuvant("rapeseed_methyl_ester", "菜籽油甲酯", "Rapeseed Methyl Ester", 1,
              2.2, 0, 31.0, 0, 0, 1.9, 12, 6.0, "低成本生物柴油基绿色油相载体，易配合 APG。", "RME", "菜籽脂肪酸甲酯"),
    _adjuvant("gamma_valerolactone", "γ-戊内酯", "Gamma-Valerolactone", 1,
              7.8, 0, 33.5, 0, 0, 2.1, 28, 4.5, "生物质衍生绿色极性共溶剂，需核查密封相容。", "GVL", "戊内酯"),
    _adjuvant("cyrene", "二氢左旋葡聚糖酮 Cyrene", "Dihydrolevoglucosenone", 1,
              8.5, 0, 37.5, 0, 0, 2.2, 48, 4.0, "纤维素衍生偶极非质子溶剂，可对照替代 DMF/NMP。", "Cyrene", "二氢左旋葡聚糖酮"),
    _adjuvant("polylactic_acid", "聚乳酸 PLA", "Polylactic Acid", 2,
              5.5, 0, 40.0, 0, 0, 1.6, 32, 1.2, "可生物降解聚酯缓释微囊壁材。", "PLA", "聚丙交酯"),
    _adjuvant("plga", "聚乳酸-羟基乙酸共聚物 PLGA", "Poly(lactic-co-glycolic acid)", 2,
              6.8, 0, 42.0, 0, 0, 1.7, 120, 1.0, "调控单体比例可精密控制微囊释药速率。", "PLGA"),
    _adjuvant("ethyl_cellulose", "乙基纤维素", "Ethyl Cellulose", 2,
              5.8, 0, 38.5, 0, 1, 2.1, 46, 1.3, "疏水成膜缓释壁材，耐雨水冲刷。", "EC", "乙基纤维素壁材"),
    _adjuvant("gum_arabic", "阿拉伯树胶", "Gum Arabic", 2,
              11.5, 0, 44.5, 0, 0, 1.5, 28, 1.2, "天然多糖乳化壁材，常与明胶复合凝聚。", "阿拉伯胶", "Acacia Gum"),
    _adjuvant("modified_starch", "辛烯基琥珀酸淀粉钠", "OSA Modified Starch", 2,
              12.2, 0, 41.5, 0, 0, 1.5, 16, 1.4, "两亲改性淀粉包埋壁材，低成本高分散稳定。", "OSA淀粉", "改性淀粉", "纯胶"),
    _adjuvant("nmp", "N-甲基吡咯烷酮", "N-Methyl-2-pyrrolidone", 3,
              9.2, 0, 40.7, 2, 1, 8.7, 18, 5.0, "传统极性溶剂高风险对照，建议替换评估。", "NMP", "1-甲基-2-吡咯烷酮"),
    _adjuvant("triton_x100", "曲拉通 X-100", "Triton X-100", 3,
              13.4, 150, 32.0, 2, 2, 8.4, 22, .50, "烷基酚聚氧乙烯醚传统对照，降解性差。", "Triton X-100", "聚乙二醇辛基苯基醚"),
)}


def _token(text):
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold()
                   if not char.isspace() and char not in "-_–—/")


_ADJUVANT_INDEX = {
    _token(name): record["key"] for record in ADJUVANT_DB.values()
    for name in (record["key"], record["name_zh"], record["name_en"], *record["aliases"])
}


def get_adjuvant(name_or_key: str) -> dict | None:
    """按库编号、中英文名称或别名查询助剂，并返回独立记录。"""
    record = ADJUVANT_DB.get(_ADJUVANT_INDEX.get(_token(name_or_key))) if isinstance(name_or_key, str) else None
    return record.copy() if record is not None else None


def is_high_risk_adjuvant(name_or_key: str) -> bool:
    """检查已知助剂是否为高生态风险对照。"""
    record = get_adjuvant(name_or_key)
    return record is not None and record["eco_toxicity_tier"] == ECO_TIERS[-1]


CROP_WETTABILITY_PROFILES = {
    "wheat_wax": {"name": "小麦强蜡质叶面", "hlb": 13.0, "surface_tension_mn_m": 26.0},
    "apple_cab_hydrophobic": {"name": "苹果/甘蓝疏水叶", "hlb": 11.0, "surface_tension_mn_m": 30.0},
    "rice_leaf_microstructure": {"name": "水稻高阻润叶", "hlb": 12.5, "surface_tension_mn_m": 23.0},
    "general_foliar": {"name": "常规叶面", "hlb": 12.0, "surface_tension_mn_m": 33.0},
}


def _finite(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label}必须为有限数值。") from error
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(result):
        raise ValueError(f"{label}必须为有限数值。")
    return result


def recommend_green_adjuvants(
    target_crop_wettability="wheat_wax", max_eco_score=4.5, allow_silicone=True,
    category=None, replace_key=None, top_k=6,
) -> list[dict]:
    """按作物润湿目标、生态分与成本推荐助剂，可附带替代差值。"""
    profile = CROP_WETTABILITY_PROFILES.get(target_crop_wettability)
    if profile is None:
        raise ValueError("未识别目标作物的叶面润湿类型。")
    if category is not None and category not in ADJUVANT_CATEGORIES:
        raise ValueError("未识别助剂类别。")
    if not isinstance(top_k, Integral) or isinstance(top_k, bool) or top_k < 0:
        raise ValueError("推荐条数须为非负整数。")
    limit = _finite(max_eco_score, "生态分上限")
    replacement = get_adjuvant(replace_key)
    if replace_key is not None and replacement is None:
        raise ValueError(f"未识别待替换助剂：{replace_key}")
    candidates = []
    for record in ADJUVANT_DB.values():
        if record["eco_toxicity_tier"] == ECO_TIERS[-1] or record["eco_score"] > limit:
            continue
        if (category is not None and record["category"] != category) or (
            not allow_silicone and record["key"] == "trisiloxane_silwet"
        ):
            continue
        if replacement is not None and record["key"] == replacement["key"]:
            continue
        tension, eco, hlb, cost = (record[k] for k in ("surface_tension_mn_m", "eco_score", "hlb", "cost_cny_per_kg"))
        # Higher-than-target surface tension hurts wetting more than mild over-spreading.
        tension_error = tension - profile["surface_tension_mn_m"]
        score = 100 - 2.6 * max(tension_error, -.25 * tension_error) - 2.0 * abs(hlb - profile["hlb"])
        score -= 4 * eco + .12 * cost
        reason = f"{profile['name']}匹配，表面张力 {tension:g} mN/m，HLB {hlb:g}，生态分 {eco:g}。"
        differences = {}
        if replacement is not None:
            difference = tension - replacement["surface_tension_mn_m"]
            reduction = replacement["eco_score"] - eco
            score -= .75 * abs(difference) + .6 * abs(hlb - replacement["hlb"])
            differences = {"eco_score_reduction": round(reduction, 3), "tension_diff_mn_m": round(difference, 3)}
            reason += f"与 {replacement['name_zh']} 相比，生态分变化 {-reduction:+g}，表面张力差 {difference:+g} mN/m。"
        candidates.append({**record, **differences, "reason": reason, "suitability_score": round(score, 4)})
    return sorted(candidates, key=lambda row: (-row["suitability_score"], row["eco_score"], row["key"]))[:top_k]


DATA_DISCLAIMER = "本内置数据集基于公开农药制剂文献典型工艺窗口构建，仅用于算法演示与功能验证；实际研发与竞赛申报请一键导入课题组真实液滴实测数据，或在 Tab 1 测角后点击「追加写入当前配方表」完成真实干湿闭环迭代。"

_FIELD_LABELS = {
    "run_id": "试验编号", "adjuvant_type": "助剂类型", "adjuvant_pct": "助剂用量 (%)",
    "oil_phase_pct": "油相比例 (%)", "shear_rpm": "剪切转速 (rpm)", "water_hardness_ppm": "水硬度 (ppm)",
    "wall_material": "壁材", "core_wall_ratio": "芯壁质量比", "surfactant_pct": "表面活性剂比例 (%)",
    "crosslink_temp_c": "交联温度 (°C)", "stir_speed_rpm": "搅拌转速 (rpm)",
    "cosolvent_pct": "共溶剂比例 (%)", "homogenize_temp_c": "均质温度 (°C)", "ph_value": "pH",
    "contact_angle_deg": "接触角 (°)", "retention_mg_cm2": "叶面滞留量 (mg/cm²)",
    "emulsion_stability_pct": "乳液稳定性 (%)", "encapsulation_eff_pct": "包封率 (%)",
    "rainfastness_pct": "耐雨水冲刷率 (%)", "eco_cost_index": "生态成本指数", "measurement_source": "数据来源",
}

_WHEAT = "wheat_wax_nanoemulsion"
_APPLE = "apple_leaf_microcapsule"
_BOTANICAL = "botanical_ew_formulation"


def _case(key, title, field, categories, ranges, primary, secondary, runs_per_category, seed):
    features = (field, *ranges)
    objectives = ("contact_angle_deg", primary, secondary, "eco_cost_index")
    specs = [{"name": field, "type": "categorical", "choices": list(categories)}]
    specs.extend({"name": name, "type": "continuous", "low": bounds[0], "high": bounds[1]}
                 for name, bounds in ranges.items())
    return {
        "key": key, "name": title, "title": title, "data_disclaimer": DATA_DISCLAIMER,
        "feature_cols": features, "feature_specs": specs, "categorical_col": field,
        "primary_retention_col": primary, "objective_cols": ("contact_angle_deg", primary, "eco_cost_index"),
        "all_objectives": objectives, "maximize": [False, True, False],
        "objective_directions": dict(zip(objectives, (False, True, True, False))),
        "field_labels": {name: _FIELD_LABELS[name] for name in ("run_id", *features, *objectives, "measurement_source")},
        "n_runs": runs_per_category * len(categories), "runs_per_category": runs_per_category, "seed": seed,
    }


BUILTIN_CASES = {
    _WHEAT: _case(
        _WHEAT, "小麦强蜡质叶面吡唑醚菌酯纳米乳（ME）配方优化", "adjuvant_type",
        ("np_10", "op_10", "tween_80", "apg_0810", "apg_1214", "rhamnolipid", "tea_saponin", "trisiloxane_silwet"),
        {"adjuvant_pct": (.10, .95), "oil_phase_pct": (3.0, 13.0), "shear_rpm": (3500, 10000),
         "water_hardness_ppm": (25, 420)},
        "retention_mg_cm2", "emulsion_stability_pct", 4, 114,
    ),
    _APPLE: _case(
        _APPLE, "苹果/甘蓝疏水叶高效氯氟氰菊酯生物基微囊（CS）优化", "wall_material",
        ("chitosan", "sodium_alginate", "gelatin_gum_arabic", "sodium_lignosulfonate", "beeswax_stearic", "zein"),
        {"core_wall_ratio": (1.2, 4.0), "surfactant_pct": (.08, .85), "crosslink_temp_c": (24, 59),
         "stir_speed_rpm": (500, 1800)},
        "encapsulation_eff_pct", "rainfastness_pct", 5, 286,
    ),
    _BOTANICAL: _case(
        _BOTANICAL, "植物源苦参碱/印楝素绿色水乳剂（EW）润湿增效配方", "adjuvant_type",
        ("np_10", "tween_80", "apg_0810", "sophorolipid", "tea_saponin", "lecithin", "sucrose_ester"),
        {"adjuvant_pct": (.10, .95), "cosolvent_pct": (2.5, 12.0), "homogenize_temp_c": (23, 55),
         "ph_value": (4.8, 7.4)},
        "retention_mg_cm2", "emulsion_stability_pct", 4, 389,
    ),
}


def _within_window(value, optimum, width):
    return max(0.0, 1 - ((value - optimum) / width)**2)


def _eco_index(record, dosage):
    return 1.1 + .53 * record["eco_score"] + dosage * (.015 * record["cost_cny_per_kg"] + .07 * record["eco_score"])


def _simulate_wheat(params, record):
    dose = params["adjuvant_pct"]
    low_tension = (42 - record["surface_tension_mn_m"]) / 21
    dose_fit = _within_window(dose, max(.33, record["recommended_dosage_pct"]), .68)
    oil_fit = _within_window(params["oil_phase_pct"], 7.7, 7)
    shear_fit = _within_window(params["shear_rpm"], 7700, 5600)
    hardness = params["water_hardness_ppm"] / 420
    wetting = .48 * low_tension + .33 * dose_fit + .12 * oil_fit + .10 * shear_fit - .10 * hardness
    return (112 - 86 * wetting, .62 + 1.73 * wetting + .23 * oil_fit,
            69 + 11 * dose_fit + 12 * shear_fit + 8 * oil_fit - 3.0 * hardness, _eco_index(record, dose))


def _simulate_capsules(params, record):
    ratio, dose = params["core_wall_ratio"], params["surfactant_pct"]
    chemistry = {
        "chitosan": .94, "sodium_alginate": .87, "gelatin_gum_arabic": .84,
        "sodium_lignosulfonate": .66, "beeswax_stearic": .49, "zein": .71,
    }[params["wall_material"]]
    surfactant = _within_window(dose, .52, .52)
    wall_fit = _within_window(ratio, 2.3, 1.95)
    cure = _within_window(params["crosslink_temp_c"], 38, 23)
    mixing = _within_window(params["stir_speed_rpm"], 1190, 950)
    performance = .35 * chemistry + .23 * surfactant + .23 * wall_fit + .12 * cure + .07 * mixing
    return (114 - 73 * performance, 55 + 42 * performance, 45 + 48 * performance + 4 * cure,
            _eco_index(record, 2.5 / ratio) + .68 * dose)


def _simulate_botanical(params, record):
    dose = params["adjuvant_pct"]
    tension = (44 - record["surface_tension_mn_m"]) / 21
    dose_fit = _within_window(dose, max(.35, record["recommended_dosage_pct"]), .68)
    solvent = _within_window(params["cosolvent_pct"], 6.8, 6.7)
    temperature = _within_window(params["homogenize_temp_c"], 37, 23)
    ph = _within_window(params["ph_value"], 6.1, 1.65)
    wetting = .43 * tension + .30 * dose_fit + .12 * solvent + .08 * temperature + .10 * ph
    return (110 - 84 * wetting, .53 + 1.79 * wetting + .23 * solvent,
            66 + 10 * dose_fit + 9 * solvent + 7 * temperature + 7 * ph,
            _eco_index(record, dose) + .065 * params["cosolvent_pct"])


_SIMULATORS = {_WHEAT: _simulate_wheat, _APPLE: _simulate_capsules, _BOTANICAL: _simulate_botanical}


def _case_meta(case_key):
    if case_key not in BUILTIN_CASES:
        raise ValueError(f"未知配方案例：{case_key}")
    return deepcopy(BUILTIN_CASES[case_key])


def _generate_case(meta):
    rng = np.random.default_rng(meta["seed"])
    total = meta["n_runs"]
    category_spec, *continuous = meta["feature_specs"]
    repetitions = meta["runs_per_category"]
    columns = {category_spec["name"]: np.repeat(category_spec["choices"], repetitions)}
    for spec in continuous:
        name, lo, hi = spec["name"], spec["low"], spec["high"]
        if name in ("adjuvant_pct", "surfactant_pct"):
            fraction = np.tile(np.linspace(.12, .91, repetitions), len(category_spec["choices"]))
        else:
            fraction = (rng.permutation(total) + rng.uniform(.12, .88, total)) / total
        columns[name] = np.round(lo + fraction * (hi - lo), 0 if name.endswith(("_rpm", "_ppm")) else 3)
    rows = [dict(zip(columns, row)) for row in zip(*(v.tolist() for v in columns.values()))]
    goals = meta["all_objectives"]
    generator = _SIMULATORS[meta["key"]]
    responses = [
        generator(params, ADJUVANT_DB[params[meta["categorical_col"]]])
        for params in rows
    ]
    noisy = np.array(responses) + rng.normal(0, [.8, .55 if meta["key"] == _APPLE else .018, .5, .035], (total, 4))
    for row, values in zip(rows, noisy.round(4).tolist()):
        row.update(zip(goals, values))
    return [dict(run_id=i, **rows[j], measurement_source="内置演示数据")
            for i, j in enumerate(rng.permutation(total), 1)]


def load_builtin_dataset(case_key=_WHEAT):
    meta = _case_meta(case_key)
    return _generate_case(meta), meta


def _identify_case(columns):
    available = set(columns)
    matches = [key for key, case in BUILTIN_CASES.items() if set(case["feature_cols"]).issubset(available)]
    if len(matches) != 1:
        raise ValueError("无法从表头唯一识别案例，请指定案例并核对配方特征列。")
    return matches[0]


def _canonical_category(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("助剂或壁材分类值须为非空文本。")
    record = get_adjuvant(value)
    return record["key"] if record else value.strip()


def _validate_range(values, name, label):
    boundaries = {"contact_angle_deg": (0, 180), "ph_value": (0, 14)}
    lower, upper = boundaries.get(name, (0, 100 if name.endswith("_pct") else np.inf))
    values = np.asarray(values)
    valid = (values > lower) & (values < upper) if name == "contact_angle_deg" else (
        (values >= lower) & (values <= upper)
    )
    if not valid.all():
        if name == "contact_angle_deg":
            raise ValueError("接触角必须大于 0° 且小于 180°。")
        scope = "为非负数" if upper == np.inf else f"在 {lower:g} 至 {upper:g} 之间"
        raise ValueError(f"{label}必须{scope}。")


def _estimated_eco(meta, row):
    key = meta["key"]
    record = get_adjuvant(row[meta["categorical_col"]])
    if record is None:
        # Uncatalogued laboratory materials use the median catalogued material in the case.
        choices = BUILTIN_CASES[key]["feature_specs"][0]["choices"]
        record = {name: np.median([ADJUVANT_DB[choice][name] for choice in choices])
                  for name in ("eco_score", "cost_cny_per_kg")}
    if key == _APPLE:
        return _eco_index(record, 2.5 / row["core_wall_ratio"]) + .68 * row["surfactant_pct"]
    return _eco_index(record, row["adjuvant_pct"]) + .065 * row.get("cosolvent_pct", 0)


def normalize_params(meta, params_dict):
    if not isinstance(params_dict, dict):
        raise ValueError("回写样本须提供配方参数字典。")
    missing = set(meta["feature_cols"]).difference(params_dict)
    if missing:
        raise ValueError(f"回写样本缺失配方参数：{', '.join(sorted(missing))}")
    if set(params_dict) - set(meta["feature_cols"]):
        raise ValueError("包含未知配方参数。")
    row = {}
    for spec in meta["feature_specs"]:
        name = spec["name"]
        if spec["type"] == "categorical":
            value = _canonical_category(params_dict[name])
            if value not in spec["choices"]:
                raise ValueError(f"{meta['field_labels'][name]}不在当前案例的可用分类中：{value}")
        else:
            value = _finite(params_dict[name], meta["field_labels"][name])
            if not spec["low"] <= value <= spec["high"]:
                raise ValueError(f"{meta['field_labels'][name]}超出当前配方设计范围。")
            _validate_range(value, name, meta["field_labels"][name])
        row[name] = value

    return row


def append_measured_sample(rows, meta, params_dict, measured_angle_deg=None, measured_retention=None,
                           eco_cost_index=None, *, measurement=None, source_note="", perspective_mode=None):
    """返回新表。只要同次操作涉及顶视测量，即使另传角度也拒绝。"""
    if isinstance(measured_angle_deg, dict):
        measurement, measured_angle_deg = measured_angle_deg, None
    result = measurement or {}
    if "TOP_DOWN_FALLBACK" in (result.get("perspective_mode"), perspective_mode) or any(
        f.get("perspective_mode") == "TOP_DOWN_FALLBACK" for f in result.get("frames", [])
    ):
        raise ValueError("TOP_DOWN_FALLBACK 仅供铺展参考，禁止写回接触角。")
    angle = _finite(result.get("theta_avg") if measured_angle_deg is None else measured_angle_deg, "实测接触角")
    _validate_range(angle, "contact_angle_deg", "实测接触角")
    row = normalize_params(meta, params_dict)
    primary = meta["primary_retention_col"]
    capsule = primary == "encapsulation_eff_pct"
    # Cassie–Baxter: cos(theta) = f_s (cos(theta_Y) + 1) - 1.
    intrinsic = np.deg2rad(35 if capsule else 28)
    fraction = float(np.clip((1 + np.cos(np.deg2rad(angle))) / (1 + np.cos(intrinsic)), 0, 1))
    row["contact_angle_deg"] = angle
    secondary = "rainfastness_pct" if capsule else "emulsion_stability_pct"
    row[secondary] = (48 + 47 * fraction) if capsule else (70 + 27 * fraction)
    estimates = [meta["field_labels"][secondary]]
    if measured_retention is None:
        row[primary] = (57 + 40 * fraction) if capsule else (.42 + 2.12 * fraction)
        estimates.append(meta["field_labels"][primary])
    else:
        row[primary] = _finite(measured_retention, meta["field_labels"][primary])
        _validate_range(row[primary], primary, meta["field_labels"][primary])
    if eco_cost_index is None:
        row["eco_cost_index"] = _estimated_eco(meta, row)
        estimates.append("生态成本指数")
    else:
        row["eco_cost_index"] = _finite(eco_cost_index, "生态成本指数")
        _validate_range(row["eco_cost_index"], "eco_cost_index", "生态成本指数")

    row["run_id"] = max((r["run_id"] for r in rows), default=0) + 1
    if row["run_id"] >= 2**53:
        raise ValueError("试验编号超出支持范围。")
    source = "手动录入接触角"
    if measured_angle_deg is None:
        source = result.get("measurement_source", "接触角测量")
        if result.get("frames"):
            source += f" 末帧 t={result['frames'][-1]['t_s']:g}s"
    row["measurement_source"] = f"{source}。{'、'.join(estimates)}为估算值。{source_note}"
    return [*rows, row]


_HEADERS = {_token(alias): name for name, label in _FIELD_LABELS.items()
            for alias in (name, label, label.split(" (")[0])}
_HEADERS.update({"fieldretentionpct": "field_retention_pct", "田间滞留率": "field_retention_pct",
                 "田间滞留率(%)": "field_retention_pct", "编号": "run_id", "来源": "measurement_source", "datadisclaimer": "data_disclaimer",
                 "数据声明": "data_disclaimer", "助剂": "adjuvant_type", "滞留量": "retention_mg_cm2"})


def safe_csv_cell(value):
    """只中和公式前缀。引用、逗号与换行交由 csv.writer 处理。"""
    if not isinstance(value, str):
        return value
    text = unicodedata.normalize("NFKC", value.lstrip("'"))
    prefix = text.lstrip(" \t\r\n\v\f\ufeff")
    if text.startswith(("\t", "\r", "\n")) or (
        prefix.startswith(("=", "+", "-", "@")) and
        not re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", text)
    ):
        return "'" + value
    return value


def _unprotect(text):
    if isinstance(text, str) and text.startswith("'") and safe_csv_cell(text[1:]) == text:
        return text[1:]
    return text


def write_table(path, grid, fmt="csv"):
    protected = ([safe_csv_cell(v) for v in row] for row in grid)
    if fmt == "csv":
        with open(path, "w", newline="", encoding="utf-8-sig") as stream:
            csv.writer(stream).writerows(protected)
    elif fmt == "xlsx":
        book = _xlsx().Workbook(write_only=True)
        sheet = book.create_sheet("LeafDrop")
        for row in protected:
            sheet.append(row)
        book.save(path)
    else:
        raise ValueError("仅支持 csv 或 xlsx。")


def export_dataset(rows, meta, path, fmt="csv"):
    cols = ["run_id", *meta["feature_cols"], *meta["all_objectives"], "measurement_source"]
    if any("field_retention_pct" in r for r in rows):
        cols.append("field_retention_pct")
    grid = [cols + ["data_disclaimer"]]
    grid.extend([row.get(name) for name in cols] + [DATA_DISCLAIMER] for row in rows)
    write_table(path, grid, fmt)


def _xlsx():
    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError("请安装 openpyxl 或改用 .csv 文件。") from exc
    return openpyxl


def validate_trial(row, meta):
    normalized = normalize_params(meta, {k: row[k] for k in meta["feature_cols"]})
    for key in meta["all_objectives"]:
        value = _finite(row[key], _FIELD_LABELS[key])
        _validate_range(value, key, _FIELD_LABELS[key])
        normalized[key] = value
    if row.get("field_retention_pct") not in (None, ""):
        field = _finite(row["field_retention_pct"], "田间滞留率")
        if not 0 < field <= 100:
            raise ValueError("田间滞留率须大于 0 且不超过 100%。")
        normalized["field_retention_pct"] = field
    rid = _finite(row["run_id"], "试验编号")
    if not rid.is_integer() or not 1 <= rid < 2**53:
        raise ValueError("试验编号须为正整数。")
    note = row.get("measurement_source")
    if note is not None and not isinstance(note, str):
        raise ValueError("数据来源必须是文本。")
    return dict(run_id=int(rid), **normalized, measurement_source=note or "用户导入实验数据")


def _parse_table(grid, case_key):
    grid = [row for row in grid if any(v not in ("", None) for v in row)]
    if len(grid) < 2:
        raise ValueError("须有表头与至少一条试验记录。")
    cols = [_HEADERS.get(_token(str(name).lstrip("\ufeff"))) for name in grid[0]]
    if None in cols or len(set(cols)) != len(cols):
        raise ValueError("表头含未知、空白或重复列。")
    meta = _case_meta(case_key or _identify_case(cols))
    required = set((*meta["feature_cols"], *meta["all_objectives"]))
    if required - set(cols) or set(cols) - required - {"measurement_source", "run_id", "data_disclaimer", "field_retention_pct"}:
        raise ValueError(f"请核对案例和必填列，缺少 {sorted(required - set(cols))}")
    rows, seen = [], set()
    for i, cells in enumerate(grid[1:], 1):
        if len(cells) != len(cols):
            raise ValueError(f"第 {i} 条字段数与表头不一致。")
        raw = dict(zip(cols, map(_unprotect, cells)))
        raw.setdefault("run_id", i)
        spec = meta["feature_specs"][0]
        material = _canonical_category(raw[spec["name"]])
        if material not in spec["choices"]:
            spec["choices"].append(material)
        try:
            row = validate_trial(raw, meta)
        except ValueError as exc:
            raise ValueError(f"第 {i} 条 {exc}") from exc
        if row["run_id"] in seen:
            raise ValueError("试验编号重复。")
        seen.add(row["run_id"])
        rows.append(row)
    meta.update(n_runs=len(rows), data_disclaimer="用户导入实验表，请核对各行数据来源。")
    return rows, meta


def load_user_dataset(source, case_key=None):
    path = Path(source)
    if path.suffix.lower() == ".xlsx":
        book = _xlsx().load_workbook(path, read_only=True, data_only=False, keep_links=False)
        try:
            return _parse_table(book.active.values, case_key)
        finally:
            book.close()
    if path.suffix.lower() != ".csv":
        raise ValueError("请选择 .csv 或 .xlsx 实验表。")
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("gb18030")
    return _parse_table(csv.reader(StringIO(text, newline=""), strict=True), case_key)
