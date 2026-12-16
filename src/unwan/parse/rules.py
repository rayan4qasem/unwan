"""Baseline B1: hand-written rules over the lexicon and gazetteer names."""

from __future__ import annotations

from unwan.parse.base import Parser
from unwan.parse.bio import Tokenized
from unwan.parse.features import Lexicons, gazetteer_marks, token_flags

_SEPARATORS = {",", ";", "-", "/", "|", ".", ":", "?", "!"}
_EN_DISTRICT_TAIL = {"district", "dist", "neighborhood", "neighbourhood"}
_EN_STREET_TAIL = {"st", "street", "rd", "road", "avenue", "ave"}


class RuleParser(Parser):
    name = "rules"

    def __init__(self, lex: Lexicons | None = None) -> None:
        self.lex = lex

    def tag(self, tk: Tokenized) -> list[str]:
        words = tk.words
        n = len(words)
        tags = ["O"] * n
        flags = [token_flags(w, self.lex) for w in words]
        dmarks = gazetteer_marks(words, self.lex.district_names) if self.lex else ["O"] * n

        def is_boundary(j: int) -> bool:
            f = flags[j]
            return (
                words[j] in _SEPARATORS
                or f["rel"]
                or f["rel_first"]
                or f["district_head"]
                or f["street_head"]
                or f["building_head"]
                or f["instruction"]
                or words[j] in ("و",)
            )

        def run(i: int, label: str, max_len: int) -> int:
            """Tag words[i] as B-label and following words as I-label until a boundary."""
            tags[i] = f"B-{label}"
            j = i + 1
            while j < n and j - i < max_len and not is_boundary(j) and tags[j] == "O":
                tags[j] = f"I-{label}"
                j += 1
            return j

        def retro(i: int, label: str, max_back: int) -> None:
            """English tails: "Al Nakheel district", "Olaya st" -> tag backwards."""
            j = i
            while j - 1 >= 0 and i - j < max_back and tags[j - 1] == "O" and not is_boundary(j - 1):
                j -= 1
            for k in range(j, i + 1):
                tags[k] = ("B-" if k == j else "I-") + label

        i = 0
        while i < n:
            w, f = words[i], flags[i]
            if tags[i] != "O":
                i += 1
            elif f["short_code"]:
                tags[i] = "B-SHORT_CODE"
                i += 1
            elif f["postcode"]:
                tags[i] = "B-POSTCODE"
                i += 1
            elif f["district_head"] and w not in _EN_DISTRICT_TAIL:
                i = run(i, "DISTRICT", 4)
            elif dmarks[i] == "B":
                j = i
                while j < n and (j == i or dmarks[j] == "I"):
                    tags[j] = ("B-" if j == i else "I-") + "DISTRICT"
                    j += 1
                if j < n and words[j] in _EN_DISTRICT_TAIL:
                    tags[j] = "I-DISTRICT"
                    j += 1
                i = j
            elif w in _EN_DISTRICT_TAIL and i > 0:
                retro(i, "DISTRICT", 3)
                i += 1
            elif f["street_head"] and w not in _EN_STREET_TAIL:
                i = run(i, "STREET", 7)
            elif w in _EN_STREET_TAIL and i > 0:
                retro(i, "STREET", 6)
                i += 1
            elif f["rel"] or (
                f["rel_first"] and i + 1 < n and words[i + 1] in ("من", "to", "from", "of")
            ):
                tags[i] = "B-SPATIAL_REL"
                j = i + 1
                if j < n and words[j] in ("من", "to", "from", "of", "the"):
                    tags[j] = "I-SPATIAL_REL"
                    j += 1
                if j < n and not is_boundary(j):
                    j = run(j, "LANDMARK", 5)
                i = j
            elif (
                f["building_head"]
                and i + 1 < n
                and (words[i + 1].isdigit() or words[i + 1] in ("رقم", "no"))
            ):
                j = i + 1
                while j < n and (words[j].isdigit() or words[j] in ("رقم", "no", ".")):
                    j += 1
                for k in range(i, j):
                    tags[k] = ("B-" if k == i else "I-") + "BUILDING_NO"
                i = j
            elif f["unit_head"]:
                j = i + 1
                while j < n and (words[j].isdigit() or flags[j]["ordinal"] or words[j] in ("رقم",)):
                    j += 1
                if j > i + 1:
                    for k in range(i, j):
                        tags[k] = ("B-" if k == i else "I-") + "UNIT"
                i = max(j, i + 1)
            elif f["ordinal"]:
                tags[i] = "B-ORDINAL"
                i += 1
            elif f["side"]:
                tags[i] = "B-SIDE"
                i += 1
            elif f["instruction"]:
                j = i
                while j < n and words[j] not in _SEPARATORS:
                    tags[j] = ("B-" if j == i else "I-") + "INSTRUCTION"
                    j += 1
                i = j
            elif f["city"]:
                tags[i] = "B-CITY"
                i += 1
            else:
                i += 1
        return tags
