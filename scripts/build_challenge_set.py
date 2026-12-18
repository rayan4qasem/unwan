"""Convert data/gold/challenge_raw.txt (inline markup) + contexts.json into challenge.jsonl."""

from __future__ import annotations

import json
import re
from pathlib import Path

from unwan.schema import ClueTruth, Example, Span, write_jsonl
from unwan.synth.noise import check_spans

GOLD = Path(__file__).resolve().parents[1] / "data" / "gold"
_MARK = re.compile(r"\[([^\]]+)\]\(([A-Z_]+)(?::(\d))?\)")


def parse_line(line: str) -> tuple[int, str, list[Span], list[int]]:
    idx_s, body = line.split("|", 1)
    body = body.strip()
    text_parts: list[str] = []
    spans: list[Span] = []
    lm_refs: list[int] = []
    pos = last = 0
    for m in _MARK.finditer(body):
        plain = body[last : m.start()]
        text_parts.append(plain)
        pos += len(plain)
        surface, label, ref = m.group(1), m.group(2), m.group(3)
        spans.append(Span(start=pos, end=pos + len(surface), label=label))
        if label == "LANDMARK":
            lm_refs.append(int(ref) if ref is not None else 0)
        text_parts.append(surface)
        pos += len(surface)
        last = m.end()
    text_parts.append(body[last:])
    return int(idx_s), "".join(text_parts), spans, lm_refs


def main() -> None:
    contexts = {c["i"]: c for c in json.loads((GOLD / "contexts.json").read_text(encoding="utf-8"))}
    out: list[Example] = []
    for line in (GOLD / "challenge_raw.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        i, text, spans, refs = parse_line(line)
        check_spans(text, spans)
        c = contexts[i]
        clues = []
        for r in refs:
            lm = c["landmarks"][r]
            clues.append(
                ClueTruth(
                    relation=lm["rel"],
                    place_id=lm["place_id"],
                    street_id=lm["street_id"],
                    distance_m=lm["dist"],
                )
            )
        has_street = any(s.label == "STREET" for s in spans)
        out.append(
            Example(
                id=f"challenge-{i:03d}",
                text=text,
                spans=spans,
                lon=c["lon"],
                lat=c["lat"],
                district_id=c["district_id"],
                street_ids=[c["street_id"]] if has_street and c["street_id"] is not None else [],
                clues=clues,
                split="challenge",
                meta={"source": "challenge", "written_by": "AI assistant, see data/gold/README.md"},
            )
        )
    n = write_jsonl(GOLD / "challenge.jsonl", out)
    print(f"wrote {n} examples")


if __name__ == "__main__":
    main()
