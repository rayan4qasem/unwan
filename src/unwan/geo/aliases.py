"""Hand-curated aliases for chains and categories people use as landmarks in Saudi cities."""

from __future__ import annotations

# Brand / chain -> spellings (Arabic and Latin). The first Arabic and the first Latin entry
# are used as canonical names.
BRANDS: dict[str, list[str]] = {
    "panda": ["بنده", "هايبر بنده", "بندة", "panda", "hyperpanda", "hyper panda"],
    "danube": ["الدانوب", "دانوب", "danube"],
    "tamimi": ["التميمي", "اسواق التميمي", "tamimi", "tamimi markets"],
    "othaim": ["العثيم", "اسواق العثيم", "othaim", "al othaim"],
    "lulu": ["لولو", "لولو هايبر", "lulu", "lulu hypermarket"],
    "carrefour": ["كارفور", "carrefour"],
    "nahdi": ["النهدي", "صيدليه النهدي", "صيدلية النهدي", "nahdi", "al nahdi"],
    "aldawaa": ["الدواء", "صيدلية الدواء", "al dawaa", "aldawaa"],
    "starbucks": ["ستاربكس", "starbucks"],
    "dunkin": ["دانكن", "دانكن دونات", "dunkin", "dunkin donuts", "dunkin'"],
    "kudu": ["كودو", "kudu", "kuduksa"],
    "herfy": ["هرفي", "herfy"],
    "albaik": ["البيك", "albaik", "al baik"],
    "mcdonalds": ["ماكدونالدز", "ماك", "mcdonald's", "mcdonalds"],
    "kfc": ["كنتاكي", "kfc"],
    "jarir": ["جرير", "مكتبه جرير", "مكتبة جرير", "jarir", "jarir bookstore"],
    "extra": ["اكسترا", "extra"],
    "ikea": ["ايكيا", "ikea"],
    "alrajhi": ["الراجحي", "مصرف الراجحي", "بنك الراجحي", "al rajhi", "alrajhi bank"],
    "riyadbank": ["بنك الرياض", "riyad bank"],
    "snb": ["الاهلي", "البنك الاهلي", "snb", "alahli"],
    "aldrees": ["الدريس", "محطه الدريس", "محطة الدريس", "aldrees", "al drees"],
    "sasco": ["ساسكو", "sasco"],
    "petromin": ["بترومين", "petromin", "petromin it"],
    "pizzahut": ["بيتزا هت", "pizza hut"],
    "dominos": ["دومينوز", "domino's", "dominos", "domino's pizza"],
    "burgerking": ["برجر كنج", "burger king"],
    "shawarmer": ["شاورمر", "shawarmer"],
    "fitnesstime": ["وقت اللياقه", "وقت اللياقة", "fitness time"],
    "baskin": ["باسكن روبنز", "baskin robbins", "baskin-robbins"],
    "cinnabon": ["سينابون", "cinnabon"],
    "barnscafe": ["بارنز", "barn's", "barns"],
    "half_million": ["هاف مليون", "half million"],
    "dr_cafe": ["د.كيف", "دكتور كيف", "dr.cafe", "dr cafe"],
}

# Overture basic_category -> (our landmark category, Arabic head word, English head word, weight)
# weight = how likely people are to use a place of this kind as a landmark (0..1).
CATEGORIES: dict[str, tuple[str, str, str, float]] = {
    "muslim_place_of_worship": ("mosque", "مسجد", "mosque", 1.0),
    "mosque": ("mosque", "مسجد", "mosque", 1.0),
    "shopping_mall": ("mall", "مول", "mall", 1.0),
    "hospital": ("hospital", "مستشفى", "hospital", 0.9),
    "supermarket": ("supermarket", "سوبرماركت", "supermarket", 0.9),
    "hypermarket": ("supermarket", "هايبر", "hypermarket", 1.0),
    "grocery_store": ("supermarket", "بقاله", "grocery", 0.6),
    "convenience_store": ("supermarket", "بقاله", "grocery", 0.5),
    "food_and_beverage_store": ("supermarket", "تموينات", "store", 0.4),
    "pharmacy_and_drug_store": ("pharmacy", "صيدليه", "pharmacy", 0.8),
    "pharmacy": ("pharmacy", "صيدليه", "pharmacy", 0.8),
    "gas_station": ("gas_station", "محطه", "gas station", 0.9),
    "school": ("school", "مدرسه", "school", 0.9),
    "place_of_learning": ("school", "مدرسه", "school", 0.7),
    "college_university": ("university", "جامعه", "university", 0.8),
    "park": ("park", "حديقه", "park", 0.8),
    "bank_or_credit_union": ("bank", "بنك", "bank", 0.6),
    "atm": ("bank", "صراف", "atm", 0.4),
    "coffee_shop": ("cafe", "كافيه", "cafe", 0.6),
    "cafe": ("cafe", "كافيه", "cafe", 0.6),
    "restaurant": ("restaurant", "مطعم", "restaurant", 0.5),
    "fast_food_restaurant": ("restaurant", "مطعم", "restaurant", 0.7),
    "casual_eatery": ("restaurant", "مطعم", "restaurant", 0.4),
    "bakery": ("bakery", "مخبز", "bakery", 0.5),
    "hotel": ("hotel", "فندق", "hotel", 0.7),
    "government_office": ("government", "", "", 0.6),
    "health_care": ("clinic", "مستوصف", "clinic", 0.6),
    "dental_clinic": ("clinic", "عياده", "clinic", 0.4),
    "medical_center": ("clinic", "مستوصف", "medical center", 0.7),
    "gym": ("gym", "نادي", "gym", 0.6),
    "electronics_store": ("store", "محل", "store", 0.3),
    "shopping": ("store", "محل", "store", 0.3),
    "automotive_service": ("store", "ورشه", "workshop", 0.3),
}

# A category word on its own ("مسجد", "pharmacy") names no particular place, so it is never a
# landmark name (annotation rule 4).
GENERIC_WORDS: frozenset[str] = frozenset(
    {"جامع", "مخرج", "exit", *(w for _, ar, en, _ in CATEGORIES.values() for w in (ar, en) if w)}
)

# Words that say what kind of place it is rather than which one ("سفارة اليمن", "كلية الطب").
# When a mention starts with one, the rest of the name decides the match: otherwise every
# "سفارة ..." looks alike. Superset of the single-word GENERIC_WORDS.
HEAD_WORDS: frozenset[str] = frozenset(
    {
        *(w for w in GENERIC_WORDS if " " not in w),
        "سفاره",
        "سفارة",
        "قنصليه",
        "قنصلية",
        "كليه",
        "كلية",
        "مجمع",
        "مركز",
        "شركه",
        "شركة",
        "وزاره",
        "وزارة",
        "مكتب",
        "معهد",
        "مدارس",
        "مطاعم",
        "مستشفي",
        "embassy",
        "consulate",
        "college",
        "complex",
        "center",
        "centre",
        "company",
        "office",
        "ministry",
        "institute",
    }
)

# One-letter abbreviations people put before a name ("م الحرس" = مستشفى الحرس).
ABBREVIATIONS: dict[str, tuple[str, ...]] = {
    "م": ("مستشفى", "مسجد", "مدرسة"),
    "ج": ("جامعة", "جامع"),
}
