"""农作物叶片病斑离线分割量化与内置病害农药知识库（纯 NumPy / Pillow 内核）。"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
import math
import unicodedata

import numpy as np
from PIL import Image, ImageDraw

from .formulation_db import CROP_WETTABILITY_PROFILES, recommend_green_adjuvants


DISEASE_DISCLAIMER = (
    "本功能提供 AI 辅助病害初筛与科学防控参考，不可替代农技/植保部门现场确诊；"
    "实际施药请严格遵循国家农药登记标签、推荐剂量、安全间隔期与个人防护规范。"
)

CROP_OPTIONS = (
    {"key": "auto", "name": "自动识别（全作物）", "wettability_profile": "general_foliar"},
    {"key": "wheat", "name": "小麦", "wettability_profile": "wheat_wax"},
    {"key": "rice", "name": "水稻", "wettability_profile": "rice_leaf_microstructure"},
    {"key": "apple", "name": "苹果", "wettability_profile": "apple_cab_hydrophobic"},
    {"key": "cabbage", "name": "甘蓝 / 十字花科", "wettability_profile": "apple_cab_hydrophobic"},
    {"key": "tomato", "name": "番茄 / 茄果类", "wettability_profile": "general_foliar"},
    {"key": "cucumber", "name": "黄瓜 / 瓜类", "wettability_profile": "general_foliar"},
    {"key": "corn", "name": "玉米", "wettability_profile": "wheat_wax"},
)
_CROP_OPTION_MAP = {item["key"]: item for item in CROP_OPTIONS}

LESION_TYPES = ("powdery", "rust", "necrosis", "chlorosis", "water_soaked")
LESION_LABELS = {
    "powdery": "白粉 / 白色霉层",
    "rust": "锈色孢子堆 / 橙黄斑",
    "necrosis": "褐斑 / 坏死斑",
    "chlorosis": "黄化 / 褪绿斑",
    "water_soaked": "水渍状暗斑",
}
_LESION_RGB = {
    "powdery": (60, 210, 245),
    "rust": (255, 125, 30),
    "necrosis": (235, 65, 65),
    "chlorosis": (245, 215, 35),
    "water_soaked": (195, 95, 220),
}


def _pesticide(name_zh, active_ingredient, category, frac_irac_group, recommended_formulation, usage_guidance):
    return {
        "name_zh": name_zh,
        "active_ingredient": active_ingredient,
        "category": category,
        "frac_irac_group": frac_irac_group,
        "recommended_formulation": recommended_formulation,
        "usage_guidance": usage_guidance,
    }


def _disease(
    key, name_zh, name_en, crop_key, crop_name, pathogen_type, symptoms_summary,
    visual_signature, recommended_pesticides, treatment_steps, prevention_tips,
    safety_notes, wettability_profile, suggested_adjuvant_category, suggested_formulation_case,
):
    return {
        "key": key,
        "name_zh": name_zh,
        "name_en": name_en,
        "crop_key": crop_key,
        "crop_name": crop_name,
        "pathogen_type": pathogen_type,
        "symptoms_summary": symptoms_summary,
        "visual_signature": visual_signature,
        "recommended_pesticides": list(recommended_pesticides),
        "treatment_steps": list(treatment_steps),
        "prevention_tips": list(prevention_tips),
        "safety_notes": safety_notes,
        "wettability_profile": wettability_profile,
        "suggested_adjuvant_category": suggested_adjuvant_category,
        "suggested_formulation_case": suggested_formulation_case,
    }


_DISEASE_RECORDS = (
    _disease(
        "wheat_stripe_rust", "小麦条锈病", "Wheat Stripe Rust", "wheat", "小麦", "真菌（条形柄锈菌）",
        "叶片沿叶脉呈虚线状排列的鲜黄色至铁锈色粉状夏孢子堆，后期伴轻度褪绿黄化。",
        {"powdery": 0.0, "rust": 0.72, "necrosis": 0.06, "chlorosis": 0.22, "water_soaked": 0.0, "elongation_hint": 1.0, "narrow_leaf": True},
        (
            _pesticide("戊唑醇", "Tebuconazole", "低毒化学杀菌剂", "FRAC 3（DMI 三唑类）", "悬浮剂 SC / 水乳剂 EW", "发病初期叶面均匀喷雾，建议搭配绿色展着助剂提升蜡质叶滞留。"),
            _pesticide("吡唑醚菌酯", "Pyraclostrobin", "低毒化学杀菌剂", "FRAC 11（QoI 类）", "悬浮剂 SC / 微囊悬浮剂 CS", "具有保护与内吸传导作用，注意与 FRAC 3 轮换。"),
            _pesticide("枯草芽孢杆菌・蛇床子素", "Bacillus subtilis / Osthole", "生物 / 植物源农药", "FRAC BM02 / 植物源", "可湿性粉剂 WP / 水乳剂 EW", "适用于绿色防控或轻发期协同减施，避免与强碱性药剂混用。"),
        ),
        ("1. 发现中心病株立即挑治。", "2. 选用 FRAC 3 与 FRAC 11 轮换，搭配绿色助剂降低弹跳。", "3. 重点覆盖中上部功能叶正反面，避开大风与雨前 4 小时。", "4. 7–10 天复查新生叶并视情补防。"),
        ("选用抗条锈病小麦良种。", "清除田边自生麦苗，降低越冬菌源。", "均衡施肥防旺长郁闭。"),
        "严格执行小麦安全间隔期（三唑类通常 ≥ 21–30 天，见登记标签），避开蜜源花期飘移。",
        "wheat_wax", "绿色表面活性剂", "wheat_wax_nanoemulsion",
    ),
    _disease(
        "wheat_powdery_mildew", "小麦白粉病", "Wheat Powdery Mildew", "wheat", "小麦", "真菌（禾布氏白粉菌）",
        "叶面及叶鞘先出现近圆形至长椭圆形白色粉状霉斑，后期逐步变灰白或黄褐色。",
        {"powdery": 0.72, "rust": 0.0, "necrosis": 0.08, "chlorosis": 0.20, "water_soaked": 0.0, "elongation_hint": 0.4, "narrow_leaf": True},
        (
            _pesticide("醚菌酯", "Kresoxim-methyl", "低毒化学杀菌剂", "FRAC 11（QoI 类）", "悬浮剂 SC / 水分散粒剂 WG", "白粉初现时茎叶喷雾，重点喷透中下部荫蔽叶片。"),
            _pesticide("丙硫菌唑", "Prothioconazole", "低毒化学杀菌剂", "FRAC 3（DMI 三唑类）", "悬浮剂 SC / 乳油 EC", "兼具保护和治疗活性，与 FRAC 11 交替使用防抗药性。"),
            _pesticide("枯草芽孢杆菌・小檗碱", "Bacillus subtilis / Berberine", "生物 / 植物源农药", "FRAC BM02 / 植物源", "水剂 AS / 悬浮剂 SC", "发病早期或抗性风险区轮换应用。"),
        ),
        ("1. 下部叶片见零星白粉斑即刻喷防。", "2. 配合非离子表活助剂穿透蜡质与疏水霉层。", "3. 7–10 天复查并用不同 FRAC 组别巩固。", "4. 排水降湿减少再侵染。"),
        ("推广抗病品种，合理密植。", "控制氮肥防旺长，增施磷钾硅肥。", "雨后清沟排渍。"),
        "严格按标签安全间隔期采收，复配高浓度助剂前先做小试。",
        "wheat_wax", "绿色表面活性剂", "wheat_wax_nanoemulsion",
    ),
    _disease(
        "wheat_leaf_blight", "小麦叶枯病", "Wheat Leaf Blight", "wheat", "小麦", "真菌（链格孢 / 壳针孢等）",
        "叶缘或叶尖出现淡褐色至深褐色不规则枯斑，外围常伴褪绿黄晕。",
        {"powdery": 0.0, "rust": 0.05, "necrosis": 0.58, "chlorosis": 0.37, "water_soaked": 0.0, "elongation_hint": 0.5, "narrow_leaf": True},
        (
            _pesticide("氟环唑", "Epoxiconazole", "低毒化学杀菌剂", "FRAC 3（DMI 三唑类）", "悬浮剂 SC", "抽穗扬花期前后预防及早期治疗。"),
            _pesticide("嘧菌酯", "Azoxystrobin", "低毒化学杀菌剂", "FRAC 11（QoI 类）", "悬浮剂 SC", "广谱保护兼滞绿作用，注意按抗性管理要求轮换。"),
            _pesticide("井冈霉素・枯草芽孢杆菌", "Validamycin / Bacillus subtilis", "生物农药", "农用抗生素 / FRAC BM02", "水剂 AS / 可湿性粉剂 WP", "轻发期联合预防，配合绿色油相或糖苷助剂。"),
        ),
        ("1. 抽穗至灌浆初期保护旗叶。", "2. 选用 FRAC 3 或 FRAC 11 配合绿色助剂延长持效。", "3. 7 天评估枯斑是否干枯稳定。", "4. 复配防蚜前先查桶混相容性。"),
        ("播前种子包衣处理。", "收获深翻腐熟秸秆。", "防后期大水漫灌早衰。"),
        "不可连续超剂量单用同一 QoI 或 DMI 药剂。",
        "wheat_wax", "生物基油相溶剂", "wheat_wax_nanoemulsion",
    ),
    _disease(
        "rice_blast", "水稻稻瘟病", "Rice Blast", "rice", "水稻", "真菌（稻瘟病菌）",
        "叶瘟常见梭形褐色病斑，中心灰白、边缘褐色且外围有明显黄色晕圈。",
        {"powdery": 0.08, "rust": 0.04, "necrosis": 0.56, "chlorosis": 0.24, "water_soaked": 0.08, "elongation_hint": 0.75, "narrow_leaf": True},
        (
            _pesticide("三环唑", "Tricyclazole", "低毒化学杀菌剂", "FRAC I1", "可湿性粉剂 WP / 悬浮剂 SC", "预防叶瘟和穗颈瘟骨干药剂，破口前抢晴预防。"),
            _pesticide("稻瘟灵", "Isoprothiolane", "低毒化学杀菌剂", "FRAC 6", "乳油 EC / 微囊悬浮剂 CS", "兼有预防与治疗作用，可与三环唑交替。"),
            _pesticide("春雷霉素", "Kasugamycin", "生物源农用抗生素", "FRAC 24", "水剂 AS / 可湿性粉剂 WP", "适合绿色稻区与化学药剂轮换。"),
        ),
        ("1. 发现急性水渍斑或梭形斑立即排水晒田并喷雾。", "2. 水稻高阻润叶面配伍低表面张力绿色铺展助剂。", "3. 破口抽穗期轮换保护穗颈。", "4. 严禁偏施速效氮肥。"),
        ("选用抗病良种，播前浸种消毒。", "浅湿干交替灌溉。", "清理田边病稻草。"),
        "避开高毒水生风险助剂，严格遵守稻渔共作安全距离。",
        "rice_leaf_microstructure", "绿色表面活性剂", "wheat_wax_nanoemulsion",
    ),
    _disease(
        "rice_bacterial_blight", "水稻白叶枯病", "Rice Bacterial Blight", "rice", "水稻", "细菌（稻黄单胞菌）",
        "叶尖或叶缘现水渍状暗绿条斑，沿叶脉下延并转为黄白至枯白色。",
        {"powdery": 0.28, "rust": 0.0, "necrosis": 0.16, "chlorosis": 0.34, "water_soaked": 0.22, "elongation_hint": 0.9, "narrow_leaf": True},
        (
            _pesticide("噻唑锌", "Zinc Thiazole", "低毒化学杀菌剂", "细菌专用（噻唑类）", "悬浮剂 SC", "台风暴雨退水后或零星显症时尽早喷雾封锁。"),
            _pesticide("噻菌铜", "Thiediazole Copper", "有机铜杀菌剂", "有机铜类", "悬浮剂 SC", "兼治细菌性条斑病，注意水稻敏感生育期耐受性。"),
            _pesticide("中生菌素・春雷霉素", "Zhongshengmycin / Kasugamycin", "生物源抗生素", "FRAC 24 / 抗生素", "可湿性粉剂 WP / 水剂 AS", "绿色防控优选，禁与碱性药混用。"),
        ),
        ("1. 切勿误用三唑类治细菌病，发现水渍条斑即用细菌专化药剂。", "2. 台风淹水退水后 48 小时内抢晴补喷。", "3. 严禁串灌漫灌扩散细菌。", "4. 7 天复查新叶。"),
        ("严防带菌秧苗移栽。", "清理田边寄主杂草。", "暴雨后扶苗补钾。"),
        "铜制剂避开高温盛夏中午及扬花盛期高浓度喷施。",
        "rice_leaf_microstructure", "绿色表面活性剂", "wheat_wax_nanoemulsion",
    ),
    _disease(
        "rice_brown_spot", "水稻胡麻叶斑病", "Rice Brown Spot", "rice", "水稻", "真菌（稻平脐蠕孢菌）",
        "叶片密生芝麻粒至椭圆形暗褐色小斑，周围常有淡黄色晕圈。",
        {"powdery": 0.0, "rust": 0.05, "necrosis": 0.65, "chlorosis": 0.30, "water_soaked": 0.0, "elongation_hint": 0.35, "narrow_leaf": True},
        (
            _pesticide("咪鲜胺", "Prochloraz", "低毒化学杀菌剂", "FRAC 3", "水乳剂 EW / 乳油 EC", "结合水肥调理于发病初期喷雾。"),
            _pesticide("苯醚甲环唑", "Difenoconazole", "低毒化学杀菌剂", "FRAC 3", "水分散粒剂 WG / 悬浮剂 SC", "保护兼内吸治疗，可配叶面钾肥改善抗性。"),
            _pesticide("多抗霉素", "Polyoxin", "生物源杀菌剂", "FRAC 19", "可湿性粉剂 WP / 水剂 AS", "稻田生态友好，适合绿肥稻鱼区。"),
        ),
        ("1. 优先排查缺钾缺硅及冷水沤根诱因。", "2. 扩展明显时喷施 FRAC 3 或多抗霉素配伍铺展助剂。", "3. 辅以磷酸二氢钾叶面调理。", "4. 7–10 天复查新叶。"),
        ("改良冷浸田，增施钾硅肥与有机肥。", "做好种子消毒育壮秧。", "科学浅湿灌溉。"),
        "稻鱼稻虾田优先选用多抗霉素并注意水生安全距离。",
        "rice_leaf_microstructure", "绿色表面活性剂", "botanical_ew_formulation",
    ),
    _disease(
        "apple_alternaria_blotch", "苹果斑点落叶病", "Apple Alternaria Blotch", "apple", "苹果", "真菌（链格孢菌）",
        "叶片现圆形至近圆形深褐色或紫褐色坏死斑，边缘清晰，偶伴微黄晕。",
        {"powdery": 0.0, "rust": 0.04, "necrosis": 0.82, "chlorosis": 0.14, "water_soaked": 0.0, "elongation_hint": 0.1, "narrow_leaf": False},
        (
            _pesticide("异菌脲", "Iprodione", "低毒化学杀菌剂", "FRAC 2", "悬浮剂 SC / 可湿性粉剂 WP", "春梢与秋梢抽发期关键保护/治疗药剂。"),
            _pesticide("苯醚甲环唑", "Difenoconazole", "低毒化学杀菌剂", "FRAC 3", "水分散粒剂 WG / 微囊悬浮剂 CS", "内吸传导好，建议与代森锰锌或多抗霉素轮换。"),
            _pesticide("代森锰锌（保护性）", "Mancozeb", "广谱保护性杀菌剂", "FRAC M03（多位点）", "水分散粒剂 WG / 可湿性粉剂 WP", "多位点不易产生抗性，注意采前安全间隔期。"),
            _pesticide("多抗霉素", "Polyoxin", "生物源杀菌剂", "FRAC 19", "可湿性粉剂 WP / 水剂 AS", "套袋前后绿色减施优选，适于天然微囊壁材协同。"),
        ),
        ("1. 春梢与秋梢期降雨前后抢晴喷防。", "2. 选用适配疏水苹果叶的绿色表活或缓释壁材提高耐冲刷。", "3. 坚持 FRAC 2 / 3 / 19 与 FRAC M03 轮换。", "4. 清理重病早落叶。"),
        ("休眠期彻底清园扫除落叶。", "夏剪改善树冠通风透光。", "增施钙钾与有机肥。"),
        "套袋前慎用乳油；代森锰锌类严格遵守采前 21–30 天安全间隔期。",
        "apple_cab_hydrophobic", "天然缓释壁材", "apple_leaf_microcapsule",
    ),
    _disease(
        "apple_rust", "苹果锈病", "Apple Cedar-Apple Rust", "apple", "苹果", "真菌（山田胶锈菌）",
        "叶正面初现鲜橙黄色小圆点并扩大为橙红色斑，叶背后期生锈孢子器。",
        {"powdery": 0.0, "rust": 0.78, "necrosis": 0.08, "chlorosis": 0.14, "water_soaked": 0.0, "elongation_hint": 0.08, "narrow_leaf": False},
        (
            _pesticide("三唑酮", "Triadimefon", "低毒化学杀菌剂", "FRAC 3", "可湿性粉剂 WP / 乳油 EC", "展叶至幼果期春雨后抢晴喷施，阻断冬孢子侵染。"),
            _pesticide("戊唑醇", "Tebuconazole", "低毒化学杀菌剂", "FRAC 3", "悬浮剂 SC / 水乳剂 EW", "内吸治疗锈斑效果突出，幼果期控制浓度防果锈。"),
            _pesticide("枯草芽孢杆菌", "Bacillus subtilis", "生物杀菌剂", "FRAC BM02", "可湿性粉剂 WP / 悬浮剂 SC", "展叶前及轻度预防期协同减少三唑类频率。"),
        ),
        ("1. 紧抓春季展叶至落花后 10 天每次春雨窗口。", "2. FRAC 3 正反叶面喷透并配绿色润湿助剂。", "3. 7–10 天巡查补防。", "4. 协同铲除周边桧柏转主寄主冬孢子角。"),
        ("果园周边避免栽植桧柏、龙柏。", "早春先对附近桧柏喷药铲除菌源。", "雨后及时排渍。"),
        "幼果敏感期严格控浓以防产生果锈或抑制新梢。",
        "apple_cab_hydrophobic", "绿色表面活性剂", "apple_leaf_microcapsule",
    ),
    _disease(
        "apple_powdery_mildew", "苹果白粉病", "Apple Powdery Mildew", "apple", "苹果", "真菌（白叉丝单囊壳菌）",
        "新梢顶叶及叶背覆盖灰白至纯白色粉状霉层，叶片卷曲变脆。",
        {"powdery": 0.65, "rust": 0.0, "necrosis": 0.20, "chlorosis": 0.15, "water_soaked": 0.0, "elongation_hint": 0.2, "narrow_leaf": False},
        (
            _pesticide("吡唑萘菌胺", "Isopyrazam", "低毒化学杀菌剂", "FRAC 7（SDHI 类）", "悬浮剂 SC", "花前至新梢期高效专化药剂，严格限次。"),
            _pesticide("氟硅唑", "Flusilazole", "低毒化学杀菌剂", "FRAC 3（DMI 类）", "微乳剂 ME / 乳油 EC", "内吸持效长，建议与 FRAC 7 交替使用。"),
            _pesticide("枯草芽孢杆菌・蛇床子素", "Bacillus subtilis / Osthole", "生物 / 植物源农药", "FRAC BM02 / 植物源", "水乳剂 EW / 可湿性粉剂 WP", "辅助绿色防控与采前保护。"),
        ),
        ("1. 早春及时剪除“白粉梢”销毁。", "2. 铃铛花期及落花后连续喷防并润湿粉层。", "3. 交替选用 FRAC 7 与 FRAC 3。", "4. 7–10 天复查嫩梢转绿。"),
        ("冬剪重剪病虫芽梢。", "增施磷钾与硼锌肥促进木质化。"),
        "花期避免向盛开柱头高浓度喷施乳油防伤花坐果。",
        "apple_cab_hydrophobic", "绿色表面活性剂", "apple_leaf_microcapsule",
    ),
    _disease(
        "cabbage_black_rot", "甘蓝黑腐病", "Cabbage Black Rot", "cabbage", "甘蓝 / 十字花科", "细菌（野油菜黄单胞菌）",
        "从叶缘水孔侵入形成 V 字形黄褐色坏死斑，叶脉变黑呈网状并伴黄晕。",
        {"powdery": 0.0, "rust": 0.05, "necrosis": 0.55, "chlorosis": 0.32, "water_soaked": 0.08, "elongation_hint": 0.35, "narrow_leaf": False},
        (
            _pesticide("噻唑锌", "Zinc Thiazole", "低毒化学杀菌剂", "细菌专用（噻唑类）", "悬浮剂 SC", "育苗期及莲座期现叶缘 V 形黄斑立即喷防。"),
            _pesticide("氢氧化铜", "Copper Hydroxide", "无机铜杀菌剂", "FRAC M01", "水分散粒剂 WG / 悬浮剂 SC", "甘蓝强蜡质叶须配绿色铺展助剂确保着药。"),
            _pesticide("中生菌素", "Zhongshengmycin", "生物源农用抗生素", "农用抗生素", "可湿性粉剂 WP / 水剂 AS", "绿色蔬菜安全间隔期短，禁与强碱混用。"),
        ),
        ("1. 发现 V 形黑脉斑立即摘除重病外叶。", "2. 甘蓝叶极疏水，必须配伍绿色铺展助剂。", "3. 交替喷施噻唑锌、中生菌素或铜制剂。", "4. 结球期严守停药安全间隔期。"),
        ("非十字花科轮作 2–3 年，种子温汤消毒。", "高畦地膜，忌大水漫灌。", "防治菜青虫/跳甲减少伤口传菌。"),
        "铜制剂避开与微生物菌剂或未经测试微肥混用，严守蔬菜采前停药期。",
        "apple_cab_hydrophobic", "绿色表面活性剂", "apple_leaf_microcapsule",
    ),
    _disease(
        "cabbage_downy_mildew", "甘蓝霜霉病", "Cabbage Downy Mildew", "cabbage", "甘蓝 / 十字花科", "卵菌（寄生霜霉菌）",
        "叶正面呈受叶脉限制的多角形黄褐斑，高湿时叶背生白色稀疏霉层。",
        {"powdery": 0.16, "rust": 0.0, "necrosis": 0.24, "chlorosis": 0.44, "water_soaked": 0.16, "elongation_hint": 0.25, "narrow_leaf": False},
        (
            _pesticide("烯酰吗啉", "Dimethomorph", "低毒卵菌专化杀菌剂", "FRAC 40（CAA 类）", "水分散粒剂 WG / 悬浮剂 SC", "卵菌核心治疗剂，需与不同 FRAC 组别轮换。"),
            _pesticide("霜脲氰 + 代森锰锌", "Cymoxanil + Mancozeb", "复配化学杀菌剂", "FRAC 27 + M03", "可湿性粉剂 WP / 水分散粒剂 WG", "内吸兼多位点保护，适合降雨前防控。"),
            _pesticide("寡雄腐霉・氨基寡糖素", "Pythium oligandrum / Oligosaccharin", "生物制剂 / 免疫诱抗剂", "FRAC BM02 / 诱抗剂", "可湿性粉剂 WP / 水剂 AS", "定植预防及采前绿色接替保护。"),
        ),
        ("1. 霜霉属卵菌，立即改用 FRAC 40 / 27 专化药剂。", "2. 重点喷施叶背霉层并配绿色助剂湿润蜡质。", "3. 5–7 天轮换机制防抗性。", "4. 通风排湿缩短结露时间。"),
        ("培育无病壮苗，稀植通风。", "增施磷钾钙肥增厚表皮。", "收后清理病残深翻。"),
        "采收前务必遵守具体产品安全间隔期。",
        "apple_cab_hydrophobic", "绿色表面活性剂", "apple_leaf_microcapsule",
    ),
    _disease(
        "tomato_early_blight", "番茄早疫病", "Tomato Early Blight", "tomato", "番茄 / 茄果类", "真菌（茄链格孢菌）",
        "下部老叶现圆形至近圆形深褐色病斑，常具同心轮纹与外围黄晕。",
        {"powdery": 0.0, "rust": 0.05, "necrosis": 0.65, "chlorosis": 0.30, "water_soaked": 0.0, "elongation_hint": 0.15, "narrow_leaf": False},
        (
            _pesticide("苯醚甲环唑", "Difenoconazole", "低毒化学杀菌剂", "FRAC 3", "水分散粒剂 WG / 悬浮剂 SC", "初见下部轮纹斑时喷雾，可配生物菌剂减施。"),
            _pesticide("嘧菌酯", "Azoxystrobin", "低毒化学杀菌剂", "FRAC 11", "悬浮剂 SC", "每季限用 2–3 次并严格轮换。"),
            _pesticide("多抗霉素・枯草芽孢杆菌", "Polyoxin / Bacillus subtilis", "生物杀菌剂", "FRAC 19 / BM02", "可湿性粉剂 WP / 水剂 AS", "花期与阴天安全替代优选。"),
        ),
        ("1. 摘除底部重病老叶装袋带出。", "2. 喷施 FRAC 3 或多抗霉素并配温和绿色助剂。", "3. 7 天复查后按需切换 FRAC 组。", "4. 补钾钙防脱肥早衰。"),
        ("非茄科轮作 2–3 年，整枝打杈。", "膜下滴灌晴天浇水控湿。", "清除茄科杂草。"),
        "设施避开中午高温强光喷药，严守采前 5–7 天以上安全间隔期。",
        "general_foliar", "绿色表面活性剂", "botanical_ew_formulation",
    ),
    _disease(
        "tomato_late_blight", "番茄晚疫病", "Tomato Late Blight", "tomato", "番茄 / 茄果类", "卵菌（致病疫霉）",
        "叶尖或叶缘产生暗绿色水渍状不规则大斑，潮湿时边缘生白色稀疏霉轮。",
        {"powdery": 0.10, "rust": 0.0, "necrosis": 0.35, "chlorosis": 0.10, "water_soaked": 0.45, "elongation_hint": 0.3, "narrow_leaf": False},
        (
            _pesticide("烯酰吗啉", "Dimethomorph", "低毒卵菌专化杀菌剂", "FRAC 40", "水分散粒剂 WG / 悬浮剂 SC", "初见水渍大斑 24 小时内喷透正反叶与茎部。"),
            _pesticide("氟噻唑吡乙酮", "Oxathiapiprolin", "高效卵菌专化杀菌剂", "FRAC 49", "可分散油悬浮剂 OD / 悬浮剂 SC", "暴发期高活性治疗剂，严格与 FRAC 40 轮换限次。"),
            _pesticide("寡雄腐霉・大黄素甲醚", "Pythium oligandrum / Physcion", "生物 / 植物源农药", "FRAC BM02 / 植物源", "可湿性粉剂 WP / 水剂 AS", "定植预防与压低菌源后持续生物防护。"),
        ),
        ("1. 晚疫病暴发快，24 小时内封锁中心病株。", "2. 用 FRAC 40 / 49 卵菌药剂并摘除重病叶及刮除烂茎。", "3. 棚室停水降湿（RH < 75%）。", "4. 5–7 天轮换巩固。"),
        ("选用抗晚疫病品种，培育无病壮苗。", "高垄覆膜膜下滴灌。", "阴雨降温前提前保护预防。"),
        "避免对设施熊蜂授粉高毒药剂或刺激性芳烃溶剂。",
        "general_foliar", "生物基油相溶剂", "botanical_ew_formulation",
    ),
    _disease(
        "tomato_yellow_leaf_curl", "番茄黄化曲叶病毒病", "Tomato Yellow Leaf Curl Virus", "tomato", "番茄 / 茄果类", "病毒（烟粉虱传播）",
        "上部新叶褪绿发黄、叶缘向上卷曲并伴植株矮化。",
        {"powdery": 0.0, "rust": 0.0, "necrosis": 0.08, "chlorosis": 0.92, "water_soaked": 0.0, "elongation_hint": 0.1, "narrow_leaf": False},
        (
            _pesticide("螺虫乙酯", "Spirotetramat", "低毒杀虫剂（治烟粉虱）", "IRAC 23", "悬浮剂 SC", "双向内吸防治烟粉虱若虫成虫，切断传毒链。"),
            _pesticide("溴氰虫酰胺", "Cyantraniliprole", "低毒杀虫剂（治烟粉虱）", "IRAC 28", "可分散油悬浮剂 OD / 悬浮剂 SC", "高效控虱，注意与 IRAC 23 轮换。"),
            _pesticide("印楝素・氨基寡糖素・宁南霉素", "Azadirachtin / Oligosaccharin / Ningnanmycin", "植物源 / 抗病毒诱抗剂", "植物源 / 免疫诱抗剂", "乳油 EC / 水剂 AS", "驱避传毒害虫兼钝化病毒恢复生长。"),
        ),
        ("1. 病毒病核心为“防虫断毒 + 拔除重病株 + 诱导恢复”。", "2. 苗期早期显症重株立即装袋销毁。", "3. 喷施 IRAC 23 / 28 压低烟粉虱。", "4. 配合氨基寡糖素与含锌硼叶面肥调理。"),
        ("风口加装 50–60 目防虫网并挂黄板。", "选用抗 TYLCV 品种。", "清除棚内外杂草寄主。"),
        "温室授粉蜂作业期优先闭蜂用药并选用对蜂低毒制剂。",
        "general_foliar", "生物基油相溶剂", "botanical_ew_formulation",
    ),
    _disease(
        "cucumber_downy_mildew", "黄瓜霜霉病", "Cucumber Downy Mildew", "cucumber", "黄瓜 / 瓜类", "卵菌（古巴假霜霉菌）",
        "受叶脉限制呈现典型多角形黄褐色病斑，潮湿清晨叶背见稀疏紫灰霉层。",
        {"powdery": 0.14, "rust": 0.02, "necrosis": 0.22, "chlorosis": 0.42, "water_soaked": 0.20, "elongation_hint": 0.2, "narrow_leaf": False},
        (
            _pesticide("烯酰吗啉", "Dimethomorph", "低毒卵菌专化杀菌剂", "FRAC 40", "水分散粒剂 WG / 悬浮剂 SC", "初见多角形黄斑即喷叶背正反，配绿色助剂湿润茸毛。"),
            _pesticide("霜霉威盐酸盐", "Propamocarb hydrochloride", "低毒卵菌杀菌剂", "FRAC 28", "水剂 AS", "内吸较好，与 FRAC 40 轮换防抗性。"),
            _pesticide("寡雄腐霉", "Pythium oligandrum", "生物拮抗菌剂", "FRAC BM02", "可湿性粉剂 WP", "采瓜盛期零农残压力绿色接替防护。"),
        ),
        ("1. 立刻摘除下部多角斑重病老叶。", "2. 使用卵菌专化药剂 FRAC 40 / 28 重点喷透叶背。", "3. 大棚晴天通风控湿缩短水膜时长。", "4. 5–7 天轮换巩固。"),
        ("高畦覆膜暗灌，避免阴天傍晚浇水。", "增施有机肥和钾肥避免徒长。", "清晨短时排湿。"),
        "黄瓜连续采收期严禁长残效药，严格按 3–7 天安全间隔期采摘。",
        "general_foliar", "绿色表面活性剂", "botanical_ew_formulation",
    ),
    _disease(
        "cucumber_powdery_mildew", "黄瓜白粉病", "Cucumber Powdery Mildew", "cucumber", "黄瓜 / 瓜类", "真菌（单囊壳白粉菌）",
        "叶正面及叶背出现白色粉状近圆形霉斑，逐步扩展连片似撒面粉。",
        {"powdery": 0.88, "rust": 0.0, "necrosis": 0.0, "chlorosis": 0.12, "water_soaked": 0.0, "elongation_hint": 0.1, "narrow_leaf": False},
        (
            _pesticide("氟吡菌酰胺", "Fluopyram", "低毒化学杀菌剂", "FRAC 7（SDHI 类）", "悬浮剂 SC", "白粉点片阶段喷雾，耐雨水冲刷，严格按推荐倍数。"),
            _pesticide("吡唑醚菌酯", "Pyraclostrobin", "低毒化学杀菌剂", "FRAC 11（QoI 类）", "微囊悬浮剂 CS / 悬浮剂 SC", "抑菌增绿，注意与 FRAC 7 或植物源轮换。"),
            _pesticide("蛇床子素・小檗碱", "Osthole / Berberine", "植物源绿色杀菌剂", "植物源生物农药", "水乳剂 EW / 水剂 AS", "采收盛期绿色首选，搭配低生态分表活湿润白色粉层。"),
        ),
        ("1. 发现零星白粉小点尽早挑治阻断分生孢子蔓延。", "2. 白粉菌丝疏水，配伍温和绿色表面活性剂润湿正反叶。", "3. 采收盛期优先用蛇床子素等低残留方案或 FRAC 7 / 11 轮换。", "4. 7 天复查白粉转灰干瘪。"),
        ("选用抗白粉品种并摘除下部老叶。", "均衡施肥适喷磷酸二氢钾。"),
        "高温干燥天气慎用硫制剂或高浓三唑类防灼伤瓜条嫩叶。",
        "general_foliar", "绿色表面活性剂", "botanical_ew_formulation",
    ),
    _disease(
        "corn_northern_leaf_blight", "玉米大斑病", "Corn Northern Leaf Blight", "corn", "玉米", "真菌（大斑凸脐蠕孢菌）",
        "下部叶片向上发展形成长梭形灰褐或黄褐色大斑，边缘伴黄化晕边。",
        {"powdery": 0.0, "rust": 0.03, "necrosis": 0.68, "chlorosis": 0.29, "water_soaked": 0.0, "elongation_hint": 0.95, "narrow_leaf": True},
        (
            _pesticide("吡唑醚菌酯", "Pyraclostrobin", "低毒化学杀菌剂", "FRAC 11", "悬浮剂 SC / 微囊悬浮剂 CS", "大喇叭口至抽雄期保护穗三叶功能期。"),
            _pesticide("苯醚甲环唑 + 丙环唑", "Difenoconazole + Propiconazole", "复配化学杀菌剂", "FRAC 3", "乳油 EC / 水乳剂 EW", "内吸治疗大斑效果良好，配伍玉米蜡质叶绿色助剂减滑落。"),
            _pesticide("井冈霉素", "Validamycin", "生物源杀菌剂", "农用抗生素", "水剂 AS / 可湿性粉剂 WP", "轻发期绿色协同配合施用。"),
        ),
        ("1. 大喇叭口至抽雄前抓紧保护棒三叶。", "2. 玉米蜡质叶倾角大，配伍绿色糖苷或油相助剂防滑落。", "3. 10 天左右按需轮换不同 FRAC 组补防。", "4. 后期剥除重病底部老叶。"),
        ("选用抗大斑品种防重茬。", "深翻腐熟秸秆灭菌源。", "早播合理密植。"),
        "飞防控制风速高度防止向邻近敏感作物飘移。",
        "wheat_wax", "生物基油相溶剂", "wheat_wax_nanoemulsion",
    ),
    _disease(
        "general_chlorosis_nutrient", "叶片黄化 / 营养失调或逆境胁迫", "Foliar Chlorosis / Nutrient or Abiotic Stress", "auto", "通用作物", "非侵染性生理性问题",
        "叶片呈大面积均匀褪绿或脉间失绿，无典型真菌孢子堆、白粉或水渍坏死大斑。",
        {"powdery": 0.0, "rust": 0.02, "necrosis": 0.08, "chlorosis": 0.90, "water_soaked": 0.0, "elongation_hint": 0.0, "narrow_leaf": False},
        (
            _pesticide("螯合铁 / 镁 / 锌复合微肥", "Chelated Fe / Mg / Zn", "叶面营养调理剂", "非农药（叶面微肥）", "水溶叶面肥 SL", "脉间失绿时按说明书低浓度叶面喷补，忌盲目用杀菌剂。"),
            _pesticide("海藻酸 / 氨基酸叶面调理剂", "Seaweed Extract / Amino Acids", "生物刺激素", "非农药（抗逆调理）", "水剂 AS", "缓解低温、涝害、药害引起的黄化胁迫。"),
            _pesticide("氨基寡糖素", "Amino-oligosaccharin", "植物免疫诱抗剂", "免疫诱抗剂", "水剂 AS", "增强植株抗逆稳态。"),
        ),
        ("1. 先区分缺素/渍害/药害与传染性病害。", "2. 无明确病原孢子斑时禁止盲目叠加杀菌剂。", "3. 核查墒情与土壤 pH，排涝或针对补素。", "4. 调理 5–7 天后观察新叶转绿。"),
        ("定期测土 EC/pH 平衡施肥。", "避开高温浓药喷雾致药害。", "保持根际疏松防积水。"),
        "生理黄化无需化学杀菌剂；疑似除草剂或混配药害须立即清水洗叶并停用刺激助剂。",
        "general_foliar", "绿色表面活性剂", "botanical_ew_formulation",
    ),
)

DISEASE_KNOWLEDGE_BASE = {record["key"]: record for record in _DISEASE_RECORDS}

DISEASE_DEMO_PRESETS = {
    "wheat_stripe_rust_demo": {"title": "示范病叶 · 小麦条锈病", "crop_hint": "wheat", "description": "模拟窄长小麦叶片上沿叶脉排列的鲜橙黄色条锈病夏孢子堆及轻度黄化边缘。"},
    "apple_blotch_demo": {"title": "示范病叶 · 苹果斑点落叶病", "crop_hint": "apple", "description": "模拟阔卵形苹果叶片上典型深褐色圆形坏死斑点与边缘微弱黄晕。"},
    "cucumber_powdery_demo": {"title": "示范病叶 · 黄瓜白粉病", "crop_hint": "cucumber", "description": "模拟黄瓜叶片正面片状白色粉状霉层与局部轻度褪绿黄化。"},
    "healthy_leaf_demo": {"title": "示范对照 · 健康绿叶", "crop_hint": "auto", "description": "模拟均匀健康的作物绿色叶片（无明显病斑，用于 0 级健康对照验证）。"},
}


def _clean_text(value):
    return "".join(char for char in unicodedata.normalize("NFKC", str(value)).casefold() if not char.isspace())


def _safe_crop_key(crop_hint):
    key = (crop_hint or "auto").strip()
    if key not in _CROP_OPTION_MAP:
        raise ValueError(f"未识别作物类型：{crop_hint}")
    return key


def get_disease_record(key_or_name):
    if not isinstance(key_or_name, str) or not key_or_name.strip():
        return None
    if key_or_name in DISEASE_KNOWLEDGE_BASE:
        return deepcopy(DISEASE_KNOWLEDGE_BASE[key_or_name])
    needle = _clean_text(key_or_name)
    for record in DISEASE_KNOWLEDGE_BASE.values():
        if needle in (_clean_text(record["key"]), _clean_text(record["name_zh"]), _clean_text(record["name_en"])):
            return deepcopy(record)
    return None


def search_disease_knowledge(crop="auto", keyword="", limit=10):
    crop_key = _safe_crop_key(crop)
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 30:
        raise ValueError("检索条数须为 1 至 30 的整数。")
    needle = _clean_text(keyword or "")
    matches = []
    for record in DISEASE_KNOWLEDGE_BASE.values():
        if crop_key != "auto" and record["crop_key"] not in (crop_key, "auto"):
            continue
        if needle:
            fields = [
                record["key"], record["name_zh"], record["name_en"],
                record["crop_name"], record["pathogen_type"], record["symptoms_summary"],
                *(p["name_zh"] for p in record["recommended_pesticides"]),
                *(p["active_ingredient"] for p in record["recommended_pesticides"]),
            ]
            if not any(needle in _clean_text(text) for text in fields):
                continue
        matches.append(deepcopy(record))
        if len(matches) >= limit:
            break
    return matches


def _rgb_to_hsv_planes(rgb: np.ndarray):
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    hue = np.zeros_like(cmax)
    nonzero = delta > 1e-6
    r_max = nonzero & (cmax == r)
    g_max = nonzero & (cmax == g) & ~r_max
    b_max = nonzero & ~r_max & ~g_max

    hue[r_max] = 60.0 * (((g[r_max] - b[r_max]) / delta[r_max]) % 6.0)
    hue[g_max] = 60.0 * (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0)
    hue[b_max] = 60.0 * (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0)
    hue = np.where(hue < 0.0, hue + 360.0, hue)
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    return hue, sat, cmax


def _connected_components_8(mask: np.ndarray):
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    sizes = [0]
    current = 0
    for sy, sx in zip(*np.nonzero(mask)):
        sy, sx = int(sy), int(sx)
        if labels[sy, sx] != 0:
            continue
        current += 1
        q = deque([(sy, sx)])
        labels[sy, sx] = current
        cnt = 0
        while q:
            cy, cx = q.popleft()
            cnt += 1
            for ny in range(max(0, cy - 1), min(h, cy + 2)):
                for nx in range(max(0, cx - 1), min(w, cx + 2)):
                    if mask[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = current
                        q.append((ny, nx))
        sizes.append(cnt)
    return labels, np.asarray(sizes, dtype=np.int32)


def _fill_leaf_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    padded = np.pad(~mask, 1, mode="constant", constant_values=True)
    visited = np.zeros_like(padded, dtype=bool)
    q = deque([(0, 0)])
    visited[0, 0] = True
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h + 2 and 0 <= nx < w + 2 and padded[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))
    return ~visited[1:-1, 1:-1]


def _filter_min_area(mask: np.ndarray, min_area: int) -> np.ndarray:
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    labels, sizes = _connected_components_8(mask)
    if len(sizes) <= 1:
        return np.zeros_like(mask, dtype=bool)
    keep = sizes >= min_area
    keep[0] = False
    return keep[labels]


def _component_aspect_ratio(xs: np.ndarray, ys: np.ndarray) -> float:
    if len(xs) < 5:
        return 1.0
    xf = xs.astype(np.float64)
    yf = ys.astype(np.float64)
    dx = xf - xf.mean()
    dy = yf - yf.mean()
    mu20 = float((dx * dx).mean())
    mu02 = float((dy * dy).mean())
    mu11 = float((dx * dy).mean())
    trace = mu20 + mu02
    delta = math.hypot(mu20 - mu02, 2.0 * mu11)
    l1 = 0.5 * (trace + delta)
    l2 = max(0.05, 0.5 * (trace - delta))
    return float(math.sqrt(max(1.0, l1 / l2)))


def _normalize_roi_box(roi_box):
    if roi_box is None:
        return None
    if not isinstance(roi_box, (tuple, list)) or len(roi_box) != 4:
        raise ValueError("roi_box 须为 4 元归一化坐标 (left, top, right, bottom)。")
    vals = [float(v) for v in roi_box]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("roi_box 坐标须为有限数值。")
    left, top, right, bottom = vals
    if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
        raise ValueError("roi_box 须位于 [0.0, 1.0] 范围内且左上角小于右下角。")
    if (right - left) < 0.15 or (bottom - top) < 0.15:
        raise ValueError("手工框选区域宽和高均不得小于图像尺寸的 15%。")
    return left, top, right, bottom


def _adaptive_lighting_normalize(image_rgb: np.ndarray):
    mean_r, mean_g, mean_b = [float(image_rgb[:, :, idx].mean()) for idx in range(3)]
    hsv_v = np.max(image_rgb, axis=2).astype(np.float32) / 255.0
    mean_v = float(hsv_v.mean())
    p95_v = float(np.percentile(hsv_v, 95))
    p99_v = float(np.percentile(hsv_v, 99))
    is_dark = mean_v < 0.19 or p95_v < 0.46
    has_cast = mean_r > max(12.0, mean_g * 1.15) or mean_b > max(12.0, mean_g * 1.15)
    if not (is_dark or has_cast):
        return image_rgb, False

    out = image_rgb.astype(np.float32)
    if has_cast:
        avg_ch = (mean_r + mean_g + mean_b) / 3.0
        for idx, ch_mean in enumerate((mean_r, mean_g, mean_b)):
            if ch_mean > 8.0:
                out[:, :, idx] *= max(0.78, min(1.26, avg_ch / ch_mean))
    if is_dark and p95_v > 0.06:
        bright_gain = max(1.0, min(1.85, 0.72 / p95_v, 0.86 / max(p99_v, 0.10)))
        out *= bright_gain
    return np.clip(out, 0.0, 255.0).astype(np.uint8), True


def generate_demo_disease_leaf(preset_key: str) -> tuple[dict, np.ndarray]:
    if preset_key not in DISEASE_DEMO_PRESETS:
        raise ValueError(f"未知病害示例：{preset_key}")
    preset = deepcopy(DISEASE_DEMO_PRESETS[preset_key])
    preset["key"] = preset_key
    w, h = 580, 380
    img = Image.new("RGB", (w, h), (24, 28, 34))
    draw = ImageDraw.Draw(img)

    if preset_key == "wheat_stripe_rust_demo":
        draw.ellipse((290 - 245, 190 - 58, 290 + 245, 190 + 58), fill=(60, 138, 52))
        for y_off in (-22, -6, 12, 26):
            for x_pos in range(110, 460, 56):
                draw.ellipse((x_pos - 18, 190 + y_off - 5, x_pos + 18, 190 + y_off + 5), fill=(225, 200, 35))
                draw.ellipse((x_pos - 15, 190 + y_off - 4, x_pos + 15, 190 + y_off + 4), fill=(232, 132, 25))
    elif preset_key == "apple_blotch_demo":
        draw.ellipse((290 - 210, 190 - 135, 290 + 210, 190 + 135), fill=(58, 132, 46))
        for cx, cy, rad in ((185, 145, 20), (275, 130, 17), (355, 175, 22), (240, 235, 19), (330, 248, 16)):
            draw.ellipse((cx - rad - 2, cy - rad - 2, cx + rad + 2, cy + rad + 2), fill=(210, 195, 45))
            draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(102, 62, 38))
    elif preset_key == "cucumber_powdery_demo":
        draw.ellipse((290 - 215, 190 - 140, 290 + 215, 190 + 140), fill=(60, 134, 44))
        for cx, cy, rx, ry in ((190, 140, 26, 20), (285, 170, 32, 24), (370, 150, 24, 19), (245, 245, 28, 22), (355, 235, 22, 18)):
            draw.ellipse((cx - rx - 4, cy - ry - 4, cx + rx + 4, cy + ry + 4), fill=(205, 192, 48))
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(226, 232, 226))
    else:
        draw.ellipse((290 - 215, 190 - 136, 290 + 215, 190 + 136), fill=(62, 142, 48))
        draw.line((95, 190, 485, 190), fill=(72, 154, 58), width=3)

    return preset, np.asarray(img, dtype=np.uint8)


def analyze_leaf_disease(image_rgb: np.ndarray, crop_hint: str = "auto", *, normalize_lighting: bool = True, roi_box=None) -> dict:
    crop_key = _safe_crop_key(crop_hint)
    crop_opt = _CROP_OPTION_MAP[crop_key]
    if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] < 3:
        raise ValueError("输入叶片图像须为三维 RGB 数组。")
    rgb = np.asarray(image_rgb[:, :, :3], dtype=np.uint8)
    h0, w0 = rgb.shape[:2]
    if min(h0, w0) < 24:
        raise ValueError("图像分辨率过小，请更换清晰的近距病叶照片。")

    norm_roi = _normalize_roi_box(roi_box)
    if norm_roi is not None:
        left, top, right, bottom = norm_roi
        x0 = max(0, min(w0 - 1, round(left * w0)))
        y0 = max(0, min(h0 - 1, round(top * h0)))
        x1 = max(x0 + 1, min(w0, round(right * w0)))
        y1 = max(y0 + 1, min(h0, round(bottom * h0)))
        rgb = rgb[y0:y1, x0:x1]
        if min(rgb.shape[:2]) < 24:
            raise ValueError("裁剪区域过小（短边不足 24 px），请放大框选范围。")

    max_edge = 960
    if max(rgb.shape[:2]) > max_edge:
        factor = max_edge / max(rgb.shape[:2])
        new_w = max(1, round(rgb.shape[1] * factor))
        new_h = max(1, round(rgb.shape[0] * factor))
        rgb = np.asarray(Image.fromarray(rgb, mode="RGB").resize((new_w, new_h), Image.Resampling.BILINEAR), dtype=np.uint8)

    lighting_adjusted = False
    if normalize_lighting:
        rgb, lighting_adjusted = _adaptive_lighting_normalize(rgb)

    h, w = rgb.shape[:2]
    total_px = h * w
    hsv_h, hsv_s, hsv_v = _rgb_to_hsv_planes(rgb)
    veg = (hsv_h >= 42.0) & (hsv_h <= 168.0) & (hsv_s >= 0.16) & (hsv_v >= 0.15)
    labels, sizes = _connected_components_8(veg)
    if len(sizes) <= 1:
        raise ValueError("未检测到足够大的叶片区域，请近距离对准作物病叶重拍。")
    max_area = int(sizes[1:].max())
    if max_area < total_px * 0.02:
        raise ValueError("未检测到足够大的叶片区域，请近距离对准作物病叶重拍。")
    keep = sizes >= max(max_area * 0.25, total_px * 0.02)
    keep[0] = False
    leaf_mask = _fill_leaf_holes(keep[labels])
    leaf_px = int(leaf_mask.sum())
    leaf_coverage_pct = 100.0 * leaf_px / max(1, total_px)

    warnings = []
    if leaf_coverage_pct < 8.0:
        warnings.append("叶片占比偏低，建议拉近镜头重拍以提高识别精度。")
    if lighting_adjusted:
        warnings.append("已启用自适应光照/白平衡校正，减轻阴暗或色偏对病斑分割的影响。")
    if norm_roi is not None:
        warnings.append("已按手工框选叶片区域（ROI）裁剪分析。")

    healthy_green = leaf_mask & (hsv_h >= 66.0) & (hsv_h <= 165.0) & (hsv_s >= 0.18) & (hsv_v >= 0.20)
    median_green_v = float(np.median(hsv_v[healthy_green])) if healthy_green.any() else 0.48
    min_area = max(12, leaf_px // 1500)

    raw_powdery = leaf_mask & (hsv_s <= 0.24) & (hsv_v >= 0.68)
    raw_rust = leaf_mask & ~raw_powdery & (hsv_h >= 10.0) & (hsv_h < 38.0) & (hsv_s >= 0.45) & (hsv_v > 0.52) & (hsv_v <= 0.96)
    raw_necrosis = leaf_mask & ~raw_powdery & ~raw_rust & (hsv_h >= 4.0) & (hsv_h < 46.0) & (hsv_s >= 0.14) & (hsv_s <= 0.78) & (hsv_v >= 0.06) & (hsv_v <= 0.60)
    raw_chlorosis = leaf_mask & ~raw_powdery & ~raw_rust & ~raw_necrosis & (hsv_h >= 38.0) & (hsv_h < 66.0) & (hsv_s >= 0.26) & (hsv_v >= 0.35)
    raw_water = leaf_mask & ~raw_powdery & ~raw_rust & ~raw_necrosis & ~raw_chlorosis & (hsv_h >= 45.0) & (hsv_h <= 165.0) & (hsv_s >= 0.10) & (hsv_v < 0.28) & (hsv_v <= median_green_v - 0.18)

    masks = {
        "powdery": _filter_min_area(raw_powdery, min_area),
        "rust": _filter_min_area(raw_rust, min_area),
        "necrosis": _filter_min_area(raw_necrosis, min_area),
        "chlorosis": _filter_min_area(raw_chlorosis, min_area),
        "water_soaked": _filter_min_area(raw_water, min_area),
    }
    combined = np.zeros_like(leaf_mask, dtype=bool)
    for m in masks.values():
        combined |= m

    lesion_px = int(combined.sum())
    lesion_pct = round(100.0 * lesion_px / max(1, leaf_px), 2)
    breakdown = {k: round(100.0 * int(m.sum()) / max(1, leaf_px), 2) for k, m in masks.items()}

    c_labels, c_sizes = _connected_components_8(combined)
    lesion_count = max(0, len(c_sizes) - 1)
    ratios = []
    for lbl in range(1, len(c_sizes)):
        if c_sizes[lbl] >= 6:
            ys, xs = np.nonzero(c_labels == lbl)
            ratios.append(_component_aspect_ratio(xs, ys))
    mean_aspect = float(np.mean(ratios)) if ratios else 1.0
    ly, lx = np.nonzero(leaf_mask)
    leaf_aspect = _component_aspect_ratio(lx, ly)

    if lesion_pct < 1.0:
        grade, severity_label = 0, "0 级（健康/未见明显病斑）"
    elif lesion_pct < 5.0:
        grade, severity_label = 1, "1 级（轻度初发）"
    elif lesion_pct < 15.0:
        grade, severity_label = 2, "2 级（轻中度）"
    elif lesion_pct < 30.0:
        grade, severity_label = 3, "3 级（中度发生）"
    elif lesion_pct < 50.0:
        grade, severity_label = 4, "4 级（重度发生）"
    else:
        grade, severity_label = 5, "5 级（严重暴发）"

    is_healthy = lesion_pct < 1.0
    candidates = []
    if not is_healthy:
        vec = np.asarray([breakdown[k] for k in LESION_TYPES], dtype=np.float64)
        total_b = float(vec.sum()) or 1.0
        obs = vec / total_b
        obs_norm = float(np.linalg.norm(obs)) or 1.0
        elongation = min(1.0, max(0.0, (mean_aspect - 1.3) / 2.2))
        narrow_leaf = leaf_aspect >= 2.35
        for rec in DISEASE_KNOWLEDGE_BASE.values():
            if crop_key != "auto" and rec["crop_key"] not in (crop_key, "auto"):
                continue
            sig = rec["visual_signature"]
            tvec = np.asarray([sig[k] for k in LESION_TYPES], dtype=np.float64)
            tnorm = float(np.linalg.norm(tvec)) or 1.0
            cos_sim = float(np.dot(obs, tvec) / (obs_norm * tnorm))
            aspect_score = 1.0 - abs(elongation - float(sig["elongation_hint"]))
            leaf_match = 1.0 if bool(sig["narrow_leaf"]) == narrow_leaf else 0.72
            crop_bonus = 1.08 if (crop_key != "auto" and rec["crop_key"] == crop_key) else 1.0
            raw_score = (0.76 * cos_sim + 0.14 * aspect_score + 0.10 * leaf_match) * 100.0 * crop_bonus
            candidates.append({"key": rec["key"], "name_zh": rec["name_zh"], "score": round(min(99.0, max(1.0, raw_score)), 1), "record": deepcopy(rec)})
        candidates.sort(key=lambda item: (-item["score"], item["key"]))
        candidates = candidates[:3]

    if is_healthy:
        primary_key = None
        primary_name = "健康叶片（未见明显病斑）"
        primary_conf = round(max(85.0, 99.0 - lesion_pct * 10.0), 1)
        profile_key = crop_opt["wettability_profile"]
        pesticides = []
        steps = ["1. 当前病斑占比低于 1.0%，无需施用治疗性化学杀菌剂。", "2. 保持日常田间巡查。"]
        tips = ["清除田边杂草与枯枝落叶。", "均衡水肥并保持通风透光。"]
        safety = "健康植株切勿预防性滥用化学杀菌剂。"
    else:
        top = candidates[0]["record"]
        primary_key = top["key"]
        primary_name = top["name_zh"]
        primary_conf = candidates[0]["score"]
        profile_key = crop_opt["wettability_profile"] if crop_key != "auto" else top["wettability_profile"]
        pesticides = top["recommended_pesticides"]
        steps = top["treatment_steps"]
        tips = top["prevention_tips"]
        safety = top["safety_notes"]

    adjuvants = recommend_green_adjuvants(profile_key, max_eco_score=4.5, allow_silicone=True, top_k=3)
    return {
        "engine": "offline_screening",
        "crop_hint": crop_key,
        "crop_name": crop_opt["name"],
        "is_healthy": is_healthy,
        "primary_key": primary_key,
        "primary_name": primary_name,
        "primary_confidence": primary_conf,
        "leaf_area_px": leaf_px,
        "leaf_coverage_pct": round(leaf_coverage_pct, 2),
        "lesion_area_pct": lesion_pct,
        "breakdown_pct": breakdown,
        "lesion_count": lesion_count,
        "mean_aspect_ratio": round(mean_aspect, 2),
        "leaf_aspect_ratio": round(leaf_aspect, 2),
        "severity_grade": grade,
        "severity_label": severity_label,
        "lighting_adjusted": lighting_adjusted,
        "roi_box": list(norm_roi) if norm_roi is not None else None,
        "candidates": [{k: v for k, v in item.items() if k != "record"} for item in candidates],
        "recommended_pesticides": pesticides,
        "treatment_plan": steps,
        "prevention_tips": tips,
        "safety_notes": safety,
        "wettability_profile": profile_key,
        "wettability_profile_name": CROP_WETTABILITY_PROFILES[profile_key]["name"],
        "adjuvant_recommendations": adjuvants,
        "warnings": warnings,
        "disclaimer": DISEASE_DISCLAIMER,
    }
