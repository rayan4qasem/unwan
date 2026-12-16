"""Surface forms for each writer persona: how a relation, street or building is phrased."""

from __future__ import annotations

PERSONAS: dict[str, float] = {
    "formal_ar": 0.18,  # careful MSA, as typed into a checkout form
    "najdi": 0.24,  # Riyadh dialect, WhatsApp style
    "hijazi": 0.08,  # western-region dialect speaker living in Riyadh
    "expat_en": 0.20,  # English, often with Arabic place names
    "mixed": 0.13,  # code-switching Arabic/English
    "arabizi": 0.07,  # Arabic in Latin letters with digits (7 = ح, 3 = ع)
    "terse": 0.10,  # very short: "النرجس خلف بنده"
}

SCRIPT = {
    "formal_ar": "ar",
    "najdi": "ar",
    "hijazi": "ar",
    "terse": "ar",
    "expat_en": "en",
    "mixed": "mixed",
    "arabizi": "arabizi",
}

RELATIONS: dict[str, dict[str, list[str]]] = {
    "formal_ar": {
        "next_to": ["بجوار", "بجانب", "ملاصق"],
        "near": ["بالقرب من", "قريب من"],
        "behind": ["خلف"],
        "opposite": ["مقابل", "أمام"],
        "after": ["بعد"],
        "before": ["قبل"],
        "corner": ["على زاوية"],
    },
    "najdi": {
        "next_to": ["جنب", "عند", "لزق", "جنب"],
        "near": ["قريب من", "قريب", "قرب"],
        "behind": ["ورا", "وراء", "خلف"],
        "opposite": ["قبال", "مقابل", "قدام"],
        "after": ["بعد"],
        "before": ["قبل"],
        "corner": ["على زاوية", "زاوية"],
    },
    "hijazi": {
        "next_to": ["جنب", "عند"],
        "near": ["قريب من", "جنب"],
        "behind": ["ورا", "خلف"],
        "opposite": ["قدام", "مقابل"],
        "after": ["بعد"],
        "before": ["قبل"],
        "corner": ["على ركن"],
    },
    "expat_en": {
        "next_to": ["next to", "beside", "by"],
        "near": ["near", "close to", "nearby"],
        "behind": ["behind", "at the back of"],
        "opposite": ["opposite", "in front of", "across from"],
        "after": ["after", "past"],
        "before": ["before"],
        "corner": ["corner of", "on the corner of"],
    },
    "arabizi": {
        "next_to": ["jamb", "janb"],
        "near": ["gareeb", "qareeb"],
        "behind": ["wara", "5alf"],
        "opposite": ["gbal", "godam"],
        "after": ["ba3d", "b3d"],
        "before": ["gabl"],
        "corner": ["corner"],
    },
}
RELATIONS["terse"] = RELATIONS["najdi"]

DISTRICT_FORMS = {
    "ar": [("حي {n}", 0.65), ("{n}", 0.3), ("ح {n}", 0.05)],
    "en": [("{n} district", 0.45), ("{n}", 0.45), ("{n} dist", 0.1)],
    "arabizi": [("7ay {n}", 0.6), ("hay {n}", 0.4)],
}
STREET_FORMS = {
    "ar": [("{k} {n}", 0.85), ("{n}", 0.08), ("ش {n}", 0.07)],
    "en": [("{n} st", 0.35), ("{n} street", 0.35), ("{n} rd", 0.1), ("{n} road", 0.2)],
    "arabizi": [("share3 {n}", 0.7), ("{n} st", 0.3)],
}
STREET_JOIN = {"ar": ["على", "في", "ب"], "en": ["on"], "arabizi": ["3la", "fi"]}

ORDINALS_AR = ["أول", "ثاني", "ثالث", "رابع"]
ORDINALS_AR_FEM = ["الأولى", "الثانية", "الثالثة", "الرابعة"]
ORDINALS_EN = ["first", "second", "third", "fourth", "1st", "2nd", "3rd"]
ORDINALS_ARABIZI = ["awal", "thani", "thalith"]
SIDES = {
    "ar": ["يمين", "يسار", "اليمين", "اليسار"],
    "en": ["right", "left"],
    "arabizi": ["yameen", "yasar"],
}
HOUSE_HEADS = {
    "ar": ["فيلا", "بيت", "عمارة", "فله"],
    "en": ["villa", "house", "building"],
    "arabizi": ["fella", "bait", "3mara"],
}

BUILDING_FORMS = {
    "ar": ["فيلا {v}", "فيلا رقم {v}", "عمارة {b}", "مبنى {b}", "رقم المبنى {b}", "بيت {v}"],
    "en": [
        "villa {v}",
        "villa no. {v}",
        "bldg {b}",
        "building {b}",
        "building no {b}",
        "house {v}",
    ],
    "arabizi": ["fella {v}", "3mara {b}"],
}
UNIT_FORMS = {
    "ar": ["شقة {u}", "شقة رقم {u}", "الدور {fl}", "الدور الأرضي", "شقة {u} الدور {fl}"],
    "en": ["apt {u}", "flat {u}", "apartment {u}", "{fle} floor", "ground floor"],
    "arabizi": ["sh8a {u}"],
}
FLOORS_AR = ["الأول", "الثاني", "الثالث"]
FLOORS_EN = ["1st", "2nd", "3rd", "first", "second"]

DESCRIPTORS = {
    "ar": [
        "البوابة سوداء",
        "الباب بني",
        "بيت دورين",
        "فيلا بيضاء",
        "البيت اللي عليه شجرة",
        "العمارة الزرقاء",
        "مدخل جانبي",
        "باب حديد أخضر",
        "قدامه سيارة بيضاء",
        "البوابة الكبيرة",
        "عمارة جديدة",
        "بيت شعبي",
        "الباب الخشب",
    ],
    "en": [
        "black gate",
        "white villa",
        "brown door",
        "two storey house",
        "blue glass building",
        "big gate",
        "new building",
        "green metal door",
    ],
    "arabizi": ["el bab aswad", "bawaba sawda"],
}
INSTRUCTIONS = {
    "ar": [
        "اتصل قبل توصل",
        "كلمني اذا وصلت",
        "اتصل لا وصلت",
        "حطه عند الباب",
        "رن الجرس",
        "لا ترن الجرس اتصل",
        "اترك الطلب عند الحارس",
        "اتصل على الجوال",
        "دق الجرس مرتين",
    ],
    "en": [
        "call when u arrive",
        "pls call before delivery",
        "leave at the door",
        "ring the bell",
        "call me when you reach",
        "please call on arrival",
        "dont ring the bell, call",
    ],
    "arabizi": ["ettesel lama tewsal", "kalimni lama tooṣal"],
}
CITY_FORMS = {
    "ar": ["الرياض", "الرياض", "مدينة الرياض"],
    "en": ["Riyadh", "riyadh", "RUH"],
    "arabizi": ["riyadh", "elriyadh"],
}
SHORT_CODE_CUES = {
    "ar": ["العنوان المختصر", "الرمز", ""],
    "en": ["short address", "code", ""],
    "arabizi": ["el code", ""],
}
POSTCODE_CUES = {
    "ar": ["الرمز البريدي", "ص.ب", ""],
    "en": ["postal code", "zip", ""],
    "arabizi": ["zip", ""],
}
FILLERS_START = {
    "ar": ["", "", "", "البيت ", "بيتنا ", "العنوان: ", "السلام عليكم، ", "يا كابتن "],
    "en": ["", "", "", "Address: ", "hi, ", "my house is "],
    "arabizi": ["", "", "salam, ", "el bait "],
}
SEPARATORS = {
    "formal_ar": ["، ", "، ", " - ", "\n"],
    "najdi": [" ", "، ", " ", " - ", "\n"],
    "hijazi": [" ", "، ", " "],
    "terse": [" "],
    "expat_en": [", ", ", ", " - ", " "],
    "mixed": [" ", ", ", "، "],
    "arabizi": [" ", ", "],
}
