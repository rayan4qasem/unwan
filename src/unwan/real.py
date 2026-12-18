"""Real addresses written by people: import a survey, label it, evaluate on it.

The protocol, consent text and form questions are in ``data/real/README.md``. Raw responses and
work in progress stay in ``data/real/private/`` (git-ignored) until every row has been read for
personal data.

    python -m unwan.real import responses.csv          # Google Forms CSV export
    streamlit run demo/label.py                        # correct the pre-labelled spans
    python -m unwan.real eval                          # writes reports/real/

Rows are ordinary :class:`~unwan.schema.Example` records: the text as written (phone numbers and
emails masked), the place's point, spans pre-labelled by the CRF parser, and ``meta`` with
``verified`` (spans checked by a person), ``rejected``, ``place_type`` and ``script``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from unwan.config import CITIES, DATA, REPORTS
from unwan.schema import LABELS, Example, Span, read_examples
from unwan.text.lexicon import looks_like_arabizi

log = logging.getLogger(__name__)

REAL_DIR = DATA / "real" / "private"
REAL_FILE = REAL_DIR / "riyadh.jsonl"
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# --- coordinates ------------------------------------------------------------------------------

_NUM = r"[-+]?\d{1,3}\.\d+"
_PLACE = re.compile(rf"!3d({_NUM})!4d({_NUM})")  # the place itself, not the map's viewport
_DMS = re.compile(
    r"(\d{1,3})°\s*(\d{1,2})['′]\s*([\d.]+)[\"″]?\s*([NS])[\s,+]*"
    r"(\d{1,3})°\s*(\d{1,2})['′]\s*([\d.]+)[\"″]?\s*([EW])"
)
_PAIR = re.compile(rf"({_NUM})\s*[,،\s]\s*\+?({_NUM})")
_SHORT = re.compile(r"https?://(maps\.app\.goo\.gl|goo\.gl/maps)/\S+")


def _in_bbox(lon: float, lat: float, bbox: tuple[float, float, float, float]) -> bool:
    return bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]


def parse_location(text: str, city: str = "riyadh") -> tuple[float, float] | None:
    """(lon, lat) from a Google Maps link, coordinates or a DMS string; None if not found.

    Accepts lat,lon or lon,lat (Riyadh's ranges do not overlap), Arabic-Indic digits, the Arabic
    comma, ``@lat,lon`` and ``?q=lat,lon`` links, and the ``!3d…!4d…`` place marker, which wins
    over the viewport centre in the same link. Points outside the city's bounding box are refused.
    """
    bbox = CITIES[city]["bbox"]
    s = urllib.parse.unquote_plus(text.translate(_DIGITS))
    candidates: list[tuple[float, float]] = []
    candidates += [(float(a), float(b)) for a, b in _PLACE.findall(s)]
    for m in _DMS.finditer(s):
        lat = int(m[1]) + int(m[2]) / 60 + float(m[3]) / 3600
        lon = int(m[5]) + int(m[6]) / 60 + float(m[7]) / 3600
        candidates.append((-lat if m[4] == "S" else lat, -lon if m[8] == "W" else lon))
    candidates += [(float(a), float(b)) for a, b in _PAIR.findall(s)]
    for a, b in candidates:
        for lon, lat in ((b, a), (a, b)):
            if _in_bbox(lon, lat, bbox):
                return round(lon, 6), round(lat, 6)
    return None


def expand_short_link(text: str, timeout: float = 10.0) -> str:
    """Follow a maps.app.goo.gl / goo.gl/maps redirect (needs internet); else return the text."""
    m = _SHORT.search(text)
    if not m:
        return text
    req = urllib.request.Request(m[0], method="HEAD", headers={"User-Agent": "unwan-importer"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return str(r.url)
    except OSError as e:
        log.warning("could not expand %s: %s", m[0], e)
        return text


# --- personal data --------------------------------------------------------------------------

_D = "[0-9٠-٩۰-۹]"
_PHONE = re.compile(rf"(?<!{_D})(?:(?:\+|00)?966[\s-]?|[0٠۰])?[5٥۵]{_D}(?:[\s-]?{_D}){{7}}(?!{_D})")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def mask_personal(text: str) -> tuple[str, list[str]]:
    """Replace Saudi mobile numbers and emails with placeholders; return what was masked."""
    found: list[str] = []

    def sub(kind: str) -> Any:
        def f(m: re.Match[str]) -> str:
            found.append(kind)
            return f"<{kind.lower()}>"

        return f

    text = _EMAIL.sub(sub("EMAIL"), text)
    text = _PHONE.sub(sub("PHONE"), text)
    return text, found


def script_of(text: str) -> str:
    """'arabic', 'arabizi' or 'english' (majority script; Arabizi = Latin with digit letters)."""
    ar = len(re.findall(r"[؀-ۿ]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    if ar >= lat:
        return "arabic"
    words = re.findall(r"[A-Za-z0-9']+", text)
    arabizi = [
        w for w in words if looks_like_arabizi(w) and not re.fullmatch(r"\d+(st|nd|rd|th)", w, re.I)
    ]
    return "arabizi" if arabizi else "english"


# --- span markup for labelling: "[حي اليرموك](DISTRICT) [ورا](SPATIAL_REL) [الدريس](LANDMARK)" ---

_MARK = re.compile(r"\[([^\[\]]+)\]\(([A-Z_]+)\)")


def to_markup(text: str, spans: list[Span]) -> str:
    out, pos = [], 0
    for s in sorted(spans, key=lambda s: s.start):
        out += [text[pos : s.start], f"[{text[s.start : s.end]}]({s.label})"]
        pos = s.end
    out.append(text[pos:])
    return "".join(out)


def from_markup(markup: str) -> tuple[str, list[Span]]:
    """Inverse of :func:`to_markup`. Raises ValueError on unknown labels or bad spans."""
    text, spans, pos = "", [], 0
    for m in _MARK.finditer(markup):
        text += markup[pos : m.start()]
        inner, label = m[1], m[2]
        if label not in LABELS:
            raise ValueError(f"unknown label {label!r}; use one of {', '.join(LABELS)}")
        if inner != inner.strip():
            raise ValueError(f"span [{inner}] has spaces at its edge")
        spans.append(Span(start=len(text), end=len(text) + len(inner), label=label))
        text += inner
        pos = m.end()
    text += markup[pos:]
    if "[" in text or "](" in text:
        raise ValueError("unclosed or nested [ ] in the markup; remove stray brackets")
    return text, spans


# --- import -----------------------------------------------------------------------------------

# Google Forms exports one column per question, titled as in the form. The form questions in
# data/real/README.md start with these numbers, so columns are found by their prefix.
COLUMNS = {"consent": "1.", "text": "2.", "location": "3.", "place_type": "4.", "person": "5."}


def _column(header: list[str], prefix: str) -> str | None:
    return next((h for h in header if h.strip().startswith(prefix)), None)


def import_survey(
    csv_path: Path, out: Path = REAL_FILE, expand: bool = False, parser: Any = None
) -> dict[str, Any]:
    """Read a Google Forms CSV export into ``out``; rows already there keep their labels."""
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    cols = {k: _column(header, p) for k, p in COLUMNS.items()}
    if not cols["text"] or not cols["location"]:
        raise SystemExit(f"columns starting with 2. and 3. not found in {header}")
    old = {ex.id: ex for ex in read_examples(out)} if out.exists() else {}
    seen_texts = {ex.text for ex in old.values()}
    if parser is None:
        from unwan.parse.features import Lexicons
        from unwan.service import load_parser

        parser = load_parser("crf", Lexicons.load())
    kept: list[Example] = []
    rejected: list[dict[str, str]] = []
    for row in rows:
        raw = (row.get(cols["text"]) or "").strip()
        consent = row.get(cols["consent"] or "", "")
        why = ""
        if cols["consent"] and not re.search(r"أوافق|agree", consent, re.I):
            why = "no consent"
        elif len(raw) < 6:
            why = "address too short"
        loc_text = row.get(cols["location"]) or ""
        if expand:
            loc_text = expand_short_link(loc_text)
        point = parse_location(loc_text)
        if not why and point is None:
            why = "no location inside Riyadh (short links need --expand)"
        text, masked = mask_personal(" ".join(raw.split()))
        rid = "real-" + hashlib.sha1(raw.encode()).hexdigest()[:8]
        if not why and rid not in old and text in seen_texts:
            why = "duplicate text"
        if why:
            rejected.append({"reason": why, "text": text, "location": loc_text})
            continue
        if rid in old:
            kept.append(old.pop(rid))
            continue
        seen_texts.add(text)
        person = (row.get(cols["person"] or "") or "").strip().lower()
        assert point is not None  # checked above
        kept.append(
            Example(
                id=rid,
                text=text,
                spans=parser.spans(text),
                lon=point[0],
                lat=point[1],
                split="real",
                meta={
                    "verified": False,
                    "rejected": False,
                    "place_type": (row.get(cols["place_type"] or "") or "").strip(),
                    "script": script_of(text),
                    "masked": masked,
                    # only to count distinct people; the name itself is never stored
                    "person": hashlib.sha1(person.encode()).hexdigest()[:8] if person else "",
                },
            )
        )
    kept += old.values()  # rows no longer in the CSV are kept, not silently dropped
    write_rows(kept, out)
    with (out.parent / "rejected.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["reason", "text", "location"])
        w.writeheader()
        w.writerows(rejected)
    return {
        "kept": len(kept),
        "rejected": len(rejected),
        "masked": sum(bool(e.meta["masked"]) for e in kept),
    }


def write_rows(rows: list[Example], out: Path = REAL_FILE) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(
        "".join(ex.model_dump_json(exclude_defaults=True) + "\n" for ex in rows), encoding="utf-8"
    )
    tmp.replace(out)  # atomic: a crash while labelling never truncates the file


# --- evaluation -------------------------------------------------------------------------------


def evaluate_real(
    path: Path = REAL_FILE, parsers: tuple[str, ...] = ("crf", "bilstm_crf"), workers: int = 4
) -> dict[str, Any]:
    from unwan.config import MODELS
    from unwan.eval.parser_metrics import evaluate
    from unwan.eval.run_resolver import run, summarize
    from unwan.parse.features import Lexicons
    from unwan.parse.structure import to_structure
    from unwan.service import load_parser

    rows = [ex for ex in read_examples(path) if not ex.meta.get("rejected")]
    verified = [ex for ex in rows if ex.meta.get("verified")]
    if not rows:
        raise SystemExit(f"no usable rows in {path}")
    relations: dict[str, list[str]] = {}
    for ex in rows:  # truth relations come from labelled spans; unlabelled rows are grouped apart
        if ex.meta.get("verified"):
            clues = to_structure(ex.text, ex.spans).clues
            relations[ex.id] = [c.relation or "unspecified" for c in clues]
        else:
            relations[ex.id] = ["unlabelled"]
    cal = MODELS / "calibrator.pkl"
    results: dict[str, Any] = {
        "n": len(rows),
        "n_verified": len(verified),
        "people": len({ex.meta.get("person") for ex in rows if ex.meta.get("person")}),
        "scripts": _count(ex.meta.get("script", "?") for ex in rows),
        "place_types": _count(ex.meta.get("place_type") or "?" for ex in rows),
    }
    lex = Lexicons.load()
    results["parser"] = (
        {name: evaluate(load_parser(name, lex), verified).summary() for name in ("rules", *parsers)}
        if verified
        else {}
    )
    sources = [*parsers, "gold"] if verified else list(parsers)
    for source in sources:
        data = verified if source == "gold" else rows
        out = run(
            data,
            source,
            list(parsers),
            str(cal) if cal.exists() else None,
            source == parsers[0],
            workers,
        )
        for r in out:
            r["relations"] = relations[r["id"]]
        summ = summarize(out)
        by_script: dict[str, list[float]] = {}
        for ex, r in zip(data, out, strict=True):
            by_script.setdefault(ex.meta.get("script", "?"), []).append(r["error"])
        summ["by_script"] = {
            k: {"n": len(v), "median_error_m": round(float(np.median(v)), 1)}
            for k, v in by_script.items()
        }
        results[f"real/{source}"] = summ
        if source == parsers[0]:
            REPORTS.joinpath("real").mkdir(parents=True, exist_ok=True)
            (REPORTS / "real" / "rows.jsonl").write_text(
                "".join(
                    json.dumps({k: v for k, v in r.items() if k != "features"}, ensure_ascii=False)
                    + "\n"
                    for r in out
                ),
                encoding="utf-8",
            )
    return results


def _count(items: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def to_markdown(res: dict[str, Any]) -> str:
    """Real-address results next to the challenge set's, from reports/resolver/results.json."""
    ch_path = REPORTS / "resolver" / "results.json"
    ch = json.loads(ch_path.read_text(encoding="utf-8")) if ch_path.exists() else {}
    lines = [
        f"{res['n']} addresses ({res['n_verified']} with checked labels) from "
        f"{res['people'] or 'an unknown number of'} people. Scripts: "
        + ", ".join(f"{k} {v}" for k, v in res["scripts"].items())
        + ".",
        "",
        "| Set / parses | Median error (m) | ≤100 m | ≤150 m | ≤500 m | ECE | truth inside 80% radius |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, r in [
        *((k, v) for k, v in res.items() if k.startswith("real/")),
        *((k, ch[k]) for k in ("challenge/crf", "challenge/gold") if k in ch),
    ]:
        lines.append(
            f"| {key} | {r['median_error_m']} | {r['acc_100m']:.2f} | {r['acc_150m']:.2f} | "
            f"{r['acc_500m']:.2f} | {r['calibration']['ece']:.3f} | {r['truth_inside_80pct_radius']:.2f} |"
        )
    first = next((v for k, v in res.items() if k.startswith("real/")), None)
    if first:
        b = first["baseline_district"], first["baseline_landmark"]
        lines += [
            "",
            f"Baselines on the same rows: district centre {b[0]['median_error_m']} m, "
            f"best landmark {b[1]['median_error_m']} m.",
            "",
            "| Script | n | median error (m) |",
            "|---|---|---|",
            *(f"| {k} | {v['n']} | {v['median_error_m']} |" for k, v in first["by_script"].items()),
        ]
        if "clarification" in first:
            c = first["clarification"]
            lines += [
                "",
                f"Clarification: asked on {c['asked_share']:.0%}; within 150 m "
                f"{c['acc_150m_before']:.0%} → {c['acc_150m_after']:.0%} → {c['acc_150m_after_two']:.0%} "
                "after one and two answers.",
            ]
    if res["parser"]:
        lines += ["", "| Parser | span F1 | exact match |", "|---|---|---|"]
        lines += [
            f"| {k} | {v['micro']['f1']:.3f} | {v['exact_match']:.2f} |"
            for k, v in res["parser"].items()
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    imp = sub.add_parser("import", help="Google Forms CSV export -> data/real/private/riyadh.jsonl")
    imp.add_argument("csv", type=Path)
    imp.add_argument("--out", type=Path, default=REAL_FILE)
    imp.add_argument(
        "--expand", action="store_true", help="follow short Google Maps links (online)"
    )
    ev = sub.add_parser("eval", help="parser and resolver results -> reports/real/")
    ev.add_argument("--path", type=Path, default=REAL_FILE)
    ev.add_argument("--parsers", nargs="+", default=["crf", "bilstm_crf"])
    ev.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.cmd == "import":
        print(json.dumps(import_survey(args.csv, args.out, args.expand)))
        print(f"rejected rows and reasons: {args.out.parent / 'rejected.csv'}")
    else:
        res = evaluate_real(args.path, tuple(args.parsers), args.workers)
        out = REPORTS / "real"
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out / "results.md").write_text(to_markdown(res), encoding="utf-8")
        print(to_markdown(res))


if __name__ == "__main__":
    main()
