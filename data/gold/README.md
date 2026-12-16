# Challenge set (held out, never used for training)

`challenge.jsonl` has **130 addresses** for real building points in Riyadh. Every point lies in a
**validation or test district**, so no training example comes from the same neighbourhood.

## How it was made

1. `scripts/sample_challenge_contexts.py` picked random building points and printed their true
   context from the gazetteer: district, nearest street, and up to two landmarks with the spatial
   relation that actually holds ("behind", "opposite", "after", ...). Saved as `contexts.json`.
2. An address was written for each context **in free form**, deliberately using phrasing the
   template generator never produces: "ساكن في", "على ناصية", "جهة", "لاصق", "حول", "بشوي",
   shortened and misspelled landmark names ("جامع النصار", "دكتور كيف", "TGI Fridays"),
   Arabizi sentences, and missing district or street words. Entities are marked inline in
   `challenge_raw.txt`.
3. `scripts/build_challenge_set.py` converted the markup into `challenge.jsonl`. True
   coordinates and clue targets come from the context, not from the text.

## Important: who wrote it

**These addresses were written by Claude (an AI assistant), not by Saudi customers.** They are
independent of the generator's templates, so they test generalisation to unseen phrasing, but
they are *not* a substitute for real, human-written addresses.

Phase 5 of [PLAN.md](../../PLAN.md) still applies: collect 300–500 addresses written by people
(no real personal data), annotate them in Label Studio with `scripts/sample_challenge_contexts.py`
as the prompt source, and report results on that set as the headline numbers.

## Later use for error analysis

The set was never trained on, but in the second version its parser errors were read to find gaps
in the generator. Some phrasing listed above is now produced by it (coordinated landmarks such as
"قريب هرفي والنهدي", trailers such as "بشوي", two-part units, "ص ب" postcodes, street names without
"شارع"). The exact challenge strings were not copied into the generator, but results on this set
are now somewhat optimistic: it works partly as a development set.

## Integrity

`CHECKSUMS.sha256` locks the three files. CI fails if they change without the checksums being
updated deliberately (`sha256sum -c data/gold/CHECKSUMS.sha256`).
