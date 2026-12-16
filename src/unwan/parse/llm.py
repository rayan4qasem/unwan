"""Claude as an address parser (zero/few-shot, structured outputs) - a strong baseline to compare
the small local taggers against, and a labeller for hard cases.

The model returns entities as exact substrings with labels; they are aligned back to character
spans with the same routine the LLM data generator uses. Not run in the published results (no API
key in the build environment); run it with:

    pip install 'unwan[llm]'; export ANTHROPIC_API_KEY=...   # or: ant auth login
    python -m unwan.parse.llm --n 130                         # scores it on the challenge set
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Literal

from pydantic import BaseModel

from unwan.config import gold_dir
from unwan.parse.base import Parser
from unwan.parse.bio import Tokenized
from unwan.schema import LABELS, Example, Span, read_examples
from unwan.synth.llm import align

MODEL = "claude-opus-5-5"

Label = Literal[LABELS]  # type: ignore[valid-type]


class Entity(BaseModel):
    text: str
    label: Label


class Parsed(BaseModel):
    entities: list[Entity]


GUIDE = """You label the parts of Saudi delivery addresses (Arabic, English, Arabizi or mixed).
Labels: CITY, DISTRICT (حي), STREET (شارع/طريق, including its head word), LANDMARK (shops, mosques,
schools, malls, brands, petrol stations...), SPATIAL_REL (ورا، خلف، مقابل، جنب، بعد، قبل، قريب من،
behind, opposite, next to...), ORDINAL (ثاني، 3rd), SIDE (يمين، يسار، left), BUILDING_NO,
UNIT (floor, apartment, villa, دور، شقة), SHORT_CODE (Saudi short address like RHMA1234),
POSTCODE, DESCRIPTOR (colours and looks: باب أسود، فيلا بيضاء), INSTRUCTION (اتصل، call me...).
Return each entity as the exact substring of the address, in reading order. Leave connective
words (في، و، at, the) out unless they are part of a name."""

FEW_SHOT = [
    (
        "حي النرجس شارع ابو بكر الصديق ورا بنده الثاني يمين، فيلا لونها بيج",
        [
            ("حي النرجس", "DISTRICT"),
            ("شارع ابو بكر الصديق", "STREET"),
            ("ورا", "SPATIAL_REL"),
            ("بنده", "LANDMARK"),
            ("الثاني", "ORDINAL"),
            ("يمين", "SIDE"),
            ("فيلا لونها بيج", "DESCRIPTOR"),
        ],
    ),
    (
        "Al Malqa, opposite Starbucks on Anas bin Malik Rd, building 12 flat 4, call when outside",
        [
            ("Al Malqa", "DISTRICT"),
            ("opposite", "SPATIAL_REL"),
            ("Starbucks", "LANDMARK"),
            ("Anas bin Malik Rd", "STREET"),
            ("building 12", "BUILDING_NO"),
            ("flat 4", "UNIT"),
            ("call when outside", "INSTRUCTION"),
        ],
    ),
]


def _messages(text: str) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    for t, ents in FEW_SHOT:
        msgs.append({"role": "user", "content": t})
        msgs.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    {"entities": [{"text": a, "label": b} for a, b in ents]}, ensure_ascii=False
                ),
            }
        )
    msgs.append({"role": "user", "content": text})
    return msgs


class LLMParser(Parser):
    name = "claude"

    def __init__(self, model: str = MODEL, client: Any = None) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model

    def spans(self, text: str) -> list[Span]:
        resp = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=2000,
            system=[{"type": "text", "text": GUIDE, "cache_control": {"type": "ephemeral"}}],
            messages=_messages(text),
            output_format=Parsed,
            output_config={"effort": "low"},
            # if a safety classifier declines, the API retries on a fallback model in the same call
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            return []
        ents = [e.model_dump() for e in resp.parsed_output.entities]
        return align(text, ents) or _greedy(text, ents)

    def tag(self, tk: Tokenized) -> list[str]:  # pragma: no cover - spans() is overridden
        raise NotImplementedError


def _greedy(text: str, ents: list[dict[str, str]]) -> list[Span]:
    """Keep the entities that can be found without overlaps (when strict alignment fails)."""
    out: list[Span] = []
    for e in ents:
        k = text.find(e["text"])
        if (
            k >= 0
            and e["text"].strip()
            and all(k >= s.end or k + len(e["text"]) <= s.start for s in out)
        ):
            out.append(Span(start=k, end=k + len(e["text"]), label=e["label"]))
    return sorted(out, key=lambda s: s.start)


def main() -> None:
    from unwan.eval.parser_metrics import SpanScores, default_groups

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, default=130)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    exs: list[Example] = list(read_examples(gold_dir() / "challenge.jsonl"))[: args.n]
    parser = LLMParser(args.model)
    scores = SpanScores()
    for ex in exs:
        scores.add(ex.spans, parser.spans(ex.text), default_groups(ex))
    print(json.dumps(scores.summary(), indent=2, default=str))


if __name__ == "__main__":
    main()
