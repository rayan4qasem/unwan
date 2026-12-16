"""Address vocabulary: spatial relations, head words, ordinals and Arabizi spellings.

All surface forms here are written in *normalized* form (see ``normalize``): bare alef,
ya instead of alef maqsura, lower-case Latin.
"""

from __future__ import annotations

import re

# The Arabic article as written in Latin script ("al nakheel", "el malqa", "ar rimal").
LATIN_ARTICLE = re.compile(r"^(?:al|el|an|ar|as|ad|at|ash|az)\s+")

# canonical relation -> surface forms (Arabic MSA, Saudi dialect, English)
RELATIONS: dict[str, list[str]] = {
    "next_to": [
        "جنب",
        "بجنب",
        "جانب",
        "بجانب",
        "بجوار",
        "جوار",
        "لزق",
        "لصق",
        "ملاصق",
        "ملاصقه",
        "عند",
        "next to",
        "beside",
        "by",
    ],
    "near": ["قريب من", "قريب", "قرب", "بالقرب من", "حول", "near", "close to", "nearby", "around"],
    "behind": ["خلف", "ورا", "وراء", "ورى", "من ورا", "behind", "at the back of"],
    "opposite": [
        "مقابل",
        "قبال",
        "قدام",
        "امام",
        "مواجه",
        "opposite",
        "in front of",
        "across from",
        "facing",
    ],
    "after": ["بعد", "after", "past"],
    "before": ["قبل", "before"],
    "corner": ["زاويه", "على زاويه", "ركن", "على الزاويه", "corner of", "on the corner of"],
}

RELATION_BY_FORM: dict[str, str] = {form: rel for rel, forms in RELATIONS.items() for form in forms}

DISTRICT_HEADS = ["حي", "district", "dist", "hay", "neighborhood", "neighbourhood"]
STREET_HEADS = ["شارع", "طريق", "street", "st", "road", "rd", "avenue", "ave"]
BUILDING_HEADS = [
    "فيلا",
    "فله",
    "فلة",
    "عماره",
    "عمارة",
    "مبنى",
    "بيت",
    "منزل",
    "استراحه",
    "مجمع",
    "villa",
    "building",
    "bldg",
    "house",
    "compound",
]
UNIT_HEADS = [
    "شقه",
    "شقة",
    "دور",
    "الدور",
    "مكتب",
    "apartment",
    "apt",
    "flat",
    "floor",
    "office",
    "unit",
]
SIDE_WORDS = ["يمين", "يسار", "اليمين", "اليسار", "right", "left"]

ORDINALS: dict[str, int] = {
    "اول": 1,
    "الاول": 1,
    "الاولى": 1,
    "ثاني": 2,
    "الثاني": 2,
    "ثانيه": 2,
    "الثانيه": 2,
    "ثالث": 3,
    "الثالث": 3,
    "ثالثه": 3,
    "رابع": 4,
    "الرابع": 4,
    "خامس": 5,
    "الخامس": 5,
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
}

LANDMARK_HEADS = [
    "مسجد",
    "جامع",
    "مدرسه",
    "مستشفى",
    "مستوصف",
    "صيدليه",
    "مول",
    "سوق",
    "حديقه",
    "محطه",
    "بنزين",
    "مطعم",
    "كافيه",
    "مخبز",
    "بقاله",
    "سوبرماركت",
    "هايبر",
    "بنك",
    "جامعه",
    "مركز",
    "دوار",
    "اشاره",
    "كوبري",
    "جسر",
    "mosque",
    "school",
    "hospital",
    "pharmacy",
    "mall",
    "park",
    "station",
    "restaurant",
    "bank",
    "roundabout",
    "signal",
    "bridge",
    "supermarket",
    "hypermarket",
    "cafe",
]

INSTRUCTION_CUES = [
    "اتصل",
    "كلمني",
    "رن",
    "دق",
    "اتصال",
    "call",
    "ring",
    "whatsapp",
    "واتس",
    "اترك",
    "حط",
    "leave",
    "knock",
]

# Words that may carry a one-letter proclitic (و, ب, ل, ف) which the tokenizer splits off.
_GENERIC_FIRST_WORDS = {"على", "من", "at", "in", "the", "close", "next", "across", "on"}
PROCLITIC_HOSTS: frozenset[str] = frozenset(
    [f for f in RELATION_BY_FORM if " " not in f]
    + [
        f.split()[0]
        for f in RELATION_BY_FORM
        if " " in f and f.split()[0] not in _GENERIC_FIRST_WORDS
    ]
    + DISTRICT_HEADS
    + STREET_HEADS
    + BUILDING_HEADS
    + UNIT_HEADS
    + SIDE_WORDS
    + list(ORDINALS)
    + LANDMARK_HEADS
)

# Common Arabizi (Arabic chat alphabet) spellings of address words -> Arabic.
ARABIZI_WORDS: dict[str, str] = {
    "7ay": "حي",
    "7ai": "حي",
    "hai": "حي",
    "hay": "حي",
    "7y": "حي",
    "share3": "شارع",
    "shari3": "شارع",
    "sharee3": "شارع",
    "shar3": "شارع",
    "6areeg": "طريق",
    "6ariq": "طريق",
    "tareeq": "طريق",
    "6reeq": "طريق",
    "6ari8": "طريق",
    "masjid": "مسجد",
    "masjed": "مسجد",
    "msjd": "مسجد",
    "mesjed": "مسجد",
    "jame3": "جامع",
    "jam3": "جامع",
    "jamb": "جنب",
    "janb": "جنب",
    "jnb": "جنب",
    "ganb": "جنب",
    "wara": "ورا",
    "wra": "ورا",
    "warah": "ورا",
    "5alf": "خلف",
    "khalf": "خلف",
    "gbal": "قبال",
    "gibal": "قبال",
    "qbal": "قبال",
    "8bal": "قبال",
    "godam": "قدام",
    "gdam": "قدام",
    "jdam": "قدام",
    "8dam": "قدام",
    "gddam": "قدام",
    "ba3d": "بعد",
    "b3d": "بعد",
    "baad": "بعد",
    "gabl": "قبل",
    "qabl": "قبل",
    "8abl": "قبل",
    "gareeb": "قريب",
    "qareeb": "قريب",
    "garib": "قريب",
    "8reeb": "قريب",
    "yameen": "يمين",
    "ymeen": "يمين",
    "yamin": "يمين",
    "yasar": "يسار",
    "ysar": "يسار",
    "yesar": "يسار",
    "thani": "ثاني",
    "thane": "ثاني",
    "2nd": "ثاني",
    "awal": "اول",
    "awwal": "اول",
    "fela": "فيلا",
    "fella": "فيلا",
    "felah": "فيلا",
    "3mara": "عماره",
    "3marah": "عماره",
    "3emara": "عماره",
    "sh8a": "شقه",
    "shu8a": "شقه",
    "shiqqa": "شقه",
    "madrasa": "مدرسه",
    "madrasah": "مدرسه",
    "sydalia": "صيدليه",
    "saydaliya": "صيدليه",
    "ettesel": "اتصل",
    "etasal": "اتصل",
    "kalimni": "كلمني",
}

_ARABIZI_CHARS = [
    ("sh", "ش"),
    ("kh", "خ"),
    ("th", "ث"),
    ("dh", "ذ"),
    ("gh", "غ"),
    ("2", "ء"),
    ("3", "ع"),
    ("5", "خ"),
    ("6", "ط"),
    ("7", "ح"),
    ("8", "ق"),
    ("9", "ص"),
    ("b", "ب"),
    ("t", "ت"),
    ("j", "ج"),
    ("d", "د"),
    ("r", "ر"),
    ("z", "ز"),
    ("s", "س"),
    ("f", "ف"),
    ("q", "ق"),
    ("g", "ق"),
    ("k", "ك"),
    ("l", "ل"),
    ("m", "م"),
    ("n", "ن"),
    ("h", "ه"),
    ("w", "و"),
    ("y", "ي"),
    ("p", "ب"),
    ("v", "ف"),
    ("c", "ك"),
    ("x", "كس"),
]


def looks_like_arabizi(token: str) -> bool:
    """Latin token that mixes letters with the digits Arabizi uses for Arabic sounds."""
    t = token.lower()
    has_alpha = any("a" <= c <= "z" for c in t)
    has_digit = any(c in "235678" for c in t)
    return (has_alpha and has_digit) or t in ARABIZI_WORDS


def arabizi_to_arabic(token: str) -> str:
    """Best-effort transliteration of one Arabizi token into Arabic script.

    Known address words use the dictionary; anything else gets a rough letter mapping that
    is only meant to produce a key for fuzzy matching against Arabic place names.
    """
    t = token.lower()
    if t in ARABIZI_WORDS:
        return ARABIZI_WORDS[t]
    if t.startswith("al") and len(t) > 3:
        return "ال" + arabizi_to_arabic(t[2:])
    if t.startswith("el") and len(t) > 3:
        return "ال" + arabizi_to_arabic(t[2:])
    out: list[str] = []
    i = 0
    while i < len(t):
        for src, dst in _ARABIZI_CHARS:
            if t.startswith(src, i):
                out.append(dst)
                i += len(src)
                break
        else:
            ch = t[i]
            if ch in "aeiou":
                # Long vowels (doubled) become letters; short vowels are dropped,
                # except a word-initial vowel which Arabic writes with alef.
                if i == 0:
                    out.append("ا")
                elif i + 1 < len(t) and t[i + 1] == ch:
                    out.append({"a": "ا", "e": "ي", "i": "ي", "o": "و", "u": "و"}[ch])
                    i += 1
                elif ch in "ou" and (i + 1 == len(t) or t[i + 1] not in "aeiou"):
                    out.append("و")
                elif ch == "i" and i + 1 == len(t):
                    out.append("ي")
            elif ch.isdigit():
                out.append(ch)
            i += 1
    return "".join(out)
