"""Layer B of the synthetic data: Claude rewrites template addresses the way real customers write.

Templates (layer A) are correct by construction but stiff. Here each template example is sent to
Claude with a persona ("Najdi customer on WhatsApp", "Indian expat writing English", ...) and the
instruction to rewrite it *without changing any fact*. The answer is JSON (structured outputs):
the new text and, for every entity, the exact substring and its label. We then:

1. locate every returned substring in the new text (in order, exact match) to rebuild spans;
2. reject the rewrite unless every LANDMARK / STREET / DISTRICT of the original is still present
   (compared with ``match_key``, so spelling variants of the same name pass);
3. keep the original coordinates, district and clue truth (the facts did not change).

Requests go through the Message Batches API (half price, results within 24 h). This module needs
``pip install 'unwan[llm]'`` and ``ANTHROPIC_API_KEY`` (or ``ant auth login``); nothing else in the
project depends on it.

    python -m unwan.synth.llm submit --n 2000          # writes the batch id to synth/llm_batch.json
    python -m unwan.synth.llm collect                  # validates and writes synth/llm_train.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import random
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from unwan.config import processed_dir
from unwan.schema import LABELS, Example, Span, read_examples, write_jsonl
from unwan.text.normalize import match_key

log = logging.getLogger(__name__)

MODEL = "claude-opus-5-5"  # pass --model claude-haiku-5-5 for a much cheaper run

PERSONA_BRIEFS = {
    "najdi": "a Riyadh local writing a quick WhatsApp message to a delivery driver in Najdi dialect "
    "(e.g. ورا، جنب، قدام، اللي، يم)",
    "hijazi": "someone from Jeddah living in Riyadh, writing in Hijazi dialect (e.g. جمب، ورا، قصاد)",
    "formal_ar": "a customer filling in an online checkout form in Modern Standard Arabic",
    "expat_en": "an expat (South Asian or Filipino) writing in simple English with Saudi place names "
    "spelled the way they hear them",
    "mixed": "a young Saudi mixing Arabic and English words in one message",
    "arabizi": "a young Saudi writing Arabic in Latin letters and digits (Arabizi: 3=ع, 7=ح, 5=خ)",
    "terse": "a busy customer who writes as few words as possible, no punctuation",
}

SYSTEM = f"""You rewrite Saudi delivery addresses so they read like real customer messages.

Rules:
- Keep every fact: the same district, street, landmark(s), spatial relation (behind, opposite, next to,
  after, before, near, on the corner of), building number, floor/apartment and codes. Do not add any
  new place, number or fact. You may drop the city name.
- Change the wording, order, spelling and tone to match the persona. Brand names can be written the
  way people say them (e.g. "Panda", "بنده"). Dialect relation words are welcome.
- Return the rewritten address and every entity in it as an exact substring with one of these labels:
  {", ".join(LABELS)}.
  Substrings must appear in the rewritten text exactly as written, in reading order.
- Never include real personal names or phone numbers."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "label": {"type": "string", "enum": list(LABELS)},
                },
                "required": ["text", "label"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["text", "entities"],
    "additionalProperties": False,
}

KEY_LABELS = ("LANDMARK", "STREET", "DISTRICT")


def request_params(ex: Example, persona: str, model: str = MODEL) -> dict[str, Any]:
    facts = [{"text": s.text_of(ex.text), "label": s.label} for s in ex.spans]
    user = (
        f"Persona: {PERSONA_BRIEFS[persona]}\n\nOriginal address:\n{ex.text}\n\n"
        f"Its entities:\n{json.dumps(facts, ensure_ascii=False)}"
    )
    return {
        "model": model,
        "max_tokens": 2000,
        # The instructions are identical for every request, so they are cached once per batch.
        "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": user}],
        "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}, "effort": "low"},
    }


def align(text: str, entities: list[dict[str, str]]) -> list[Span] | None:
    """Find each entity substring in order; None if any is missing."""
    spans, pos = [], 0
    for e in entities:
        k = text.find(e["text"], pos)
        if k < 0:
            k = text.find(e["text"])  # tolerate out-of-order entities
        if k < 0 or not e["text"].strip():
            return None
        spans.append(Span(start=k, end=k + len(e["text"]), label=e["label"]))
        pos = k + len(e["text"])
    spans.sort(key=lambda s: s.start)
    if any(a.end > b.start for a, b in itertools.pairwise(spans)):
        return None
    return spans


def validate(original: Example, text: str, entities: list[dict[str, str]]) -> Example | None:
    spans = align(text, entities)
    if spans is None:
        return None
    for label in KEY_LABELS:
        want = sorted(
            match_key(s.text_of(original.text)) for s in original.spans if s.label == label
        )
        got = sorted(match_key(s.text_of(text)) for s in spans if s.label == label)
        if len(want) != len(got):
            return None
        # a rewrite may respell a name; require most characters to survive
        if any(fuzz.ratio(a, b) < 60 for a, b in zip(want, got, strict=True)):
            return None
    meta = {**original.meta, "layer": "llm", "source_id": original.id}
    return original.model_copy(
        update={"id": f"llm-{original.id}", "text": text, "spans": spans, "meta": meta}
    )


def submit(n: int, model: str, seed: int = 0) -> str:
    import anthropic

    d = processed_dir("riyadh") / "synth"
    train = [ex for ex in read_examples(d / "train.jsonl") if not ex.meta.get("noise")]
    rng = random.Random(seed)
    chosen = rng.sample(train, min(n, len(train)))
    personas = list(PERSONA_BRIEFS)
    requests = [
        {"custom_id": ex.id, "params": request_params(ex, rng.choice(personas), model)}
        for ex in chosen
    ]
    client = anthropic.Anthropic()
    batch = client.messages.batches.create(requests=requests)  # type: ignore[arg-type]
    (d / "llm_batch.json").write_text(
        json.dumps({"batch_id": batch.id, "n": len(requests), "model": model}), encoding="utf-8"
    )
    log.info("submitted batch %s with %d requests", batch.id, len(requests))
    return batch.id


def collect() -> Path:
    import anthropic

    d = processed_dir("riyadh") / "synth"
    info = json.loads((d / "llm_batch.json").read_text(encoding="utf-8"))
    by_id = {ex.id: ex for ex in read_examples(d / "train.jsonl")}
    client = anthropic.Anthropic()
    batch = client.messages.batches.retrieve(info["batch_id"])
    if batch.processing_status != "ended":
        raise SystemExit(f"batch {batch.id} is still {batch.processing_status}")
    kept, stats = [], {"ok": 0, "rejected": 0, "errored": 0, "refused": 0}
    for result in client.messages.batches.results(batch.id):
        if result.result.type != "succeeded":
            stats["errored"] += 1
            continue
        msg = result.result.message
        if msg.stop_reason == "refusal":
            stats["refused"] += 1
            continue
        raw = next((b.text for b in msg.content if b.type == "text"), "")
        try:
            out = json.loads(raw)
        except json.JSONDecodeError:
            stats["rejected"] += 1
            continue
        ex = validate(by_id[result.custom_id], out["text"], out["entities"])
        if ex is None:
            stats["rejected"] += 1
        else:
            stats["ok"] += 1
            kept.append(ex)
    path = d / "llm_train.jsonl"
    write_jsonl(path, kept)
    log.info("collected %s -> %s", stats, path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--n", type=int, default=2000)
    s.add_argument("--model", default=MODEL)
    sub.add_parser("collect")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.cmd == "submit":
        submit(args.n, args.model)
    else:
        collect()


if __name__ == "__main__":
    main()
