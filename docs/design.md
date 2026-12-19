# Design

Unwan turns a free-text Saudi delivery address into a point, an uncertainty radius, a calibrated
probability that the point is right, and, when it is not sure, one yes/no question for the customer.

```
text ─► normalize ─► tag (BIO) ─► structure ─► match (gazetteer) ─► fuse (grid posterior)
                                                                       │
                                     point, 80% radius, modes ◄────────┤
                                     calibrated confidence ◄── logistic regression
                                     clarifying question ◄── expected information gain
                                     routing ◄── road graph + VRPTW + Saudi day scenarios
```

## 1. Gazetteer (`unwan.geo`)

Built from an Overture Maps extract of the Riyadh bounding box (HTTP range reads on the public
GeoParquet files, pruned with row-group bbox statistics; no DuckDB or PostGIS needed).

| Table | Rows | Notes |
|---|---|---|
| districts | 68 | Overture `neighborhood`/`microhood` areas. Municipality names and squares/campuses removed. |
| more districts | 97 | OpenStreetMap `place=neighbourhood/suburb/quarter` areas whose name is not an Overture district (83 polygons, 14 points as 1 km discs), `make osm-districts`, ODbL. Matched by name only (see below) |
| places | 42,333 | confidence ≥ 0.2, open; brand aliases (بنده/Panda, العثيم/Othaim, ...) and category heads (مسجد، صيدلية، مدرسة) |
| exits | 38 | numbered ring-road exits (مخرج 1–38) from OpenStreetMap `motorway_junction` nodes, ramps within 2 km merged to one point (`make exits`, ODbL). Matchable as landmarks; kept out of the spatial index so the synthetic generator is unchanged |
| streets | 29,983 | named segments merged per (name key, district) |
| buildings | 190,526 | building centroids (a sample), the prior and the evaluation targets |

**District territories.** Overture's neighbourhood polygons are small: 51% of building points in
a district's synthetic addresses fell *outside* its polygon (median 727 m outside). Real Riyadh
districts tile the city. Each district therefore gets a *territory*: every 100 m cell within 1.5 km
of a polygon is assigned to the nearest polygon, and the cells are merged with the core. This alone
took the challenge-set median error from 199 m to 117 m (gold parses).

**Districts Overture lacks.** Overture names 68 of Riyadh's districts; large ones such as
الياسمين، النرجس، العليا and السليمانية were missing, so an address there lost its most basic
clue. `unwan.geo.osm_districts` adds the 97 OpenStreetMap districts whose name is not already an
Overture district (or an umbrella of some: "ام الحمام" covers "ام الحمام الغربي/الشرقي").
Boundaries drawn as pieces that do not quite meet (gaps of 10–150 m) are joined; gaps over 300 m
are not, and those districts become a point. They are appended after the Overture rows, so
Overture ids are unchanged, and they are used **only as resolver clues**. They are not grown into
territories and stay out of `Gazetteer.district_tree`, so the district of every building and
place, the train/val/test split and `make synth` are byte-identical. Their names are matched with
a whole-name `fuzz.ratio` ≥ 85, not WRatio: with partial matching a short name ("نور", "قدس")
scored 90 inside longer misspelt Overture names, and 17 of the 1,219 district mentions in the
evaluation sets changed district; with the whole-name ratio none do.

`make new-districts` measures them. For each of the 93 official districts in the city box that
are not Overture districts, it writes addresses (generator phrasing, always naming that district)
for up to 8 buildings inside the official boundary: 739 addresses in total. Each is resolved with
and without the OpenStreetMap districts. With CRF parses the median error went from 2,990 m to
221 m, ≤ 500 m from 45% to 66%; with gold spans from 4,175 m to 195 m. The 12 districts
OpenStreetMap also lacks stay at about 11.6 km. The official boundaries decide which district a
building is in, and OpenStreetMap's districts follow them almost exactly (median IoU 0.99 over
the 79 polygons with an official match), so the test cannot check the boundaries themselves. It
shows what knowing the district people name is worth if the official map is right. The error is
measured to the building, which neither source decides. The addresses are derived from GPL data
and stay in `data/official/`; only the scores are committed.

**Official boundaries (opt-in).** `make official` builds a second, local gazetteer whose districts
are the 150 official Riyadh districts inside the city box (of 189), from the community dataset
`homaily/Saudi-Arabia-Regions-Cities-and-Districts` (collected from maps.address.gov.sa, pinned to
one commit). That data is GPL-2.0, so it is downloaded on demand into `data/official/` (ignored by
git) and the build refuses to write it over the committed ODbL gazetteer. It names districts that
Overture lacks (الياسمين، النرجس، العليا). It is not the default because it cannot be judged fairly
here: the synthetic data and the challenge set were both written against the Overture territories
(the true building lies inside the named Overture district for 130/130 challenge addresses, inside
the official one for 48/130), so the challenge median rises from 112 m to 212 m with official
boundaries. That measures disagreement between the two boundary sets, not which is right; a test
set written by real residents is needed to choose.

## 2. Text (`unwan.text`)

`normalize()` removes diacritics, tatweel and invisible marks, unifies alef/ya/digit variants,
lowercases Latin, splits digits from Arabic letters, and keeps a character offset map so every
span found on normalized text maps back to the raw text. `match_key()` folds further (ة→ه, ال
prefixes) for name matching only. It runs on every gazetteer name at start-up, so it skips the
offset bookkeeping and caches the per-character fold; a property test checks it still agrees with
`normalize()`. The tokenizer splits proclitics (و، ب، ل، ف) before address words and "و" before
the article ("والنهدي" → و + النهدي, so two coordinated landmarks are two spans), and recognises
Arabizi.

## 3. Synthetic data (`unwan.synth`)

Real labelled Saudi addresses are not public, and collecting customer addresses raises PDPL
issues. Training data is generated from the map:

* **Layer A, templates.** Pick a real building, its district, the street it fronts and up to two
  landmarks that *actually* stand in a valid spatial relation to it (behind, opposite, next to,
  after, before, near, on the corner; definitions in `geo/relations.py`, shared with the resolver).
  Render with one of seven personas (Najdi, Hijazi, formal Arabic, expat English, mixed, Arabizi,
  terse). Spans and the true coordinates are exact by construction.
  After error analysis on the challenge set the generator also writes two landmarks under one
  relation ("قريب هرفي والنهدي"), unlabelled words after a landmark ("بشوي"), a wider descriptor
  and unit vocabulary, "شقة 4 الدور الثاني" as two UNIT spans and "ص ب 14321" as one POSTCODE span
  (as the guidelines say), street names without "شارع", and the Arabizi article as al/el/il.
  Because the challenge set guided these changes, it now works partly as a development set and
  its numbers are optimistic.
* **Layer B, LLM rewrites** (`synth/llm.py`, Message Batches API). Claude rewrites a template in a
  persona's voice and returns entities as substrings; rewrites are kept only if every district,
  street and landmark survives. Code and tests are in place; it was not run for the published
  numbers (no API key in the build environment).
* **Layer C, noise.** Alef/ya/ta-marbuta variants, Eastern digits, typos, dropped punctuation,
  diacritics, tatweel, joined proclitics, emoji, letter stretching. Every edit keeps spans aligned
  (property-tested).

Near-duplicates are removed with MinHash (Jaccard 0.9). **Splits are by district** (48/10/10):
test addresses are in districts no model saw in training.

## 4. Parsing (`unwan.parse`)

13 labels in BIO: CITY, DISTRICT, STREET, LANDMARK, SPATIAL_REL, ORDINAL, SIDE, BUILDING_NO,
UNIT, SHORT_CODE, POSTCODE, DESCRIPTOR, INSTRUCTION.

| Parser | What it is |
|---|---|
| rules | lexicon heads + gazetteer lookup; the floor |
| CRF | sklearn-crfsuite with word shape, affixes, lexicon and gazetteer-match features, ±2 window |
| BiLSTM-CRF | word embeddings + char-CNN + the same lexicon flags → 2-layer BiLSTM → CRF (PyTorch, from scratch) |
| transformer | 4-layer BERT trained from scratch with its own WordPiece vocabulary (`hf_finetune.py`); the same script fine-tunes CAMeLBERT/MARBERT when huggingface.co is reachable |
| Claude | few-shot structured-output parser (`parse/llm.py`), for comparison and hard cases (not run here) |

`structure.py` turns spans into a `ParsedAddress`: district, streets, and *clues*
(relation + landmark + ordinal + side), with dialect relation words mapped to canonical relations.

## 5. Resolution (`unwan.resolve`)

**Matching.** RapidFuzz over aliases: districts (WRatio ≥ 72), streets (≥ 80, boosted inside the
stated district), places (≥ 78, boosted near the district, generic heads like "مسجد" alone
excluded). Arabizi mentions are transliterated first. Scoring runs over all cores (`rapidfuzz.process.cdist`, with the
same hits and order as `process.extract`) and is cached per query.

Four rules were added after testing real mentions from IDRISI-DA (Arabic tweets with locations
linked to OpenStreetMap; 24 distinct mentions fall inside the city box), where the matcher picked
the right place first for only 8 of 24:

* **Numbers must agree.** If the mention has a number ("مخرج 15", "مدارس 7"), a name with a
  different number scores 0 and a name with no number is scaled by 0.85. Fuzzy ratios alone rank
  "مخرج 12" next to "مخرج 15".
* **Abbreviations.** A leading "م" expands to مستشفى/مسجد/مدرسة and "ج" to جامعة/جامع, and
  every expansion is scored ("م الحرس" → مستشفى الحرس الوطني).
* **The type word and the name are scored apart.** Head words (مستشفى، سفارة، مركز، مجمع، كلية،
  embassy, ...) are removed and the rest lightly stemmed (اليمنية → اليمن), so "سفارة اليمن" and
  "السفارة اليمنية" both reach the Yemeni embassy. The score is half the full-name ratio and half
  the core ratio, times 0.9 when the mention's type word and the place's differ (so
  "مستشفى الحبيب" no longer lands on a gift shop called الحبيب) and 0.93 when the place has none.
* **Exits** are now in the gazetteer (§1).

On IDRISI the first pick changed for the Yemeni embassy (it was a Russian visa office), exits 15
and 2, and the National Guard hospital; all four are now the right place, though exits and the
hospital campus sit 0.5–1.6 km from the OSM point used as truth. These rules were written from
those failures, so IDRISI is no longer a fair test of them. On the challenge set (CRF parses) the
median went from 141 m to 136 m and ≤ 500 m from 80% to 82%; the synthetic test set did not move
(292 m → 290 m).

**Run-together district and street.** Without a comma the CRF often tags "ام الحمام سابق
البربري" as one street (the BiLSTM-CRF splits it), so the district is lost and the street match
is searched city-wide. When no district was tagged, `Matcher.split_district` reads a street
mention as district + street if its first 1–3 words spell a district (`fuzz.ratio` ≥ 90, or the
whole-word start of one, at least 5 letters: "ام حمام" for "ام حمام غربي") and the rest matches
a street. A whole street mention that spells a district (ratio ≥ 85, e.g. the misspelt
"الازدددهار") becomes the district. It never splits a mention that is itself a street name
(ratio ≥ 90): 23 real streets start with a district name ("خليج قابس", "ريان بن عمار"), and a
test checks all of them stay whole. Nor does it split one that starts with "شارع"/"طريق". Across
130 challenge, 800 test and 600 validation addresses it fires 4 times with CRF parses, all
correctly. Two challenge addresses went from 904 m to 41 m and 1,531 m to 59 m (median 136 m →
134 m, ≤ 500 m 82% → 84%); the one synthetic case moved from 146 m to 157 m.

**Fusion.** A log-posterior over a metric grid (UTM 38N):

    log p(cell) = log prior(building density, weak)
                + Σ_clues log( floor + Σ_candidates w_c · L_relation(cell | candidate) )

Each term is a mixture over candidate matches with a floor, so one wrong match cannot zero out
the truth. Relation likelihoods use the same geometry as the generator: "behind" is a band
30–220 m away on the side of the landmark facing away from its frontage street; "opposite" is
across that street; "after/before" lie along the frontage street; and so on. The grid is solved
coarse (≤ 40k cells) and then fine (≥ 15 m) around the top modes. Output: the weighted mean
near the arg-max, the radius holding 80% of the mass, and up to three modes.

**Speed.** Each candidate is evaluated only in a window of the grid around it (5 km for a district,
400 m for a street, 2 km for a landmark), beyond which its term is under 1e-8 of the floor; points
inside a district polygon skip the distance computation; the capped building count is a 3-nearest
query in a cKDTree. Together with the matcher changes this took resolution from 0.47 to 0.15 s per
address on the challenge set (one core), and Matcher start-up from ~23 s to under 3 s, with every
output unchanged (checked address by address before and after).

When the address names only an area (district, no street or landmark), the posterior is flat and
its peak is arbitrary; the resolver then reports the posterior mean (if its expected error is at
least 20% lower) and measures the radius on the coarse grid. In an A/B on the same 300 synthetic
and 130 challenge addresses this left point accuracy unchanged and raised the share of true points
inside the 80% radius from 0.63 to 0.87 (synthetic) and from 0.85 to 0.90 (challenge). Switching
to the mean for *all* diffuse posteriors was worse (median error 265 → 358 m), because the mean of
a multi-modal posterior falls between the modes; that variant was rejected.

A second rejected idea: re-weighting a brand's branches by how well each fits the stated district
before mixing them (tested as a `Resolver` option, since removed). It double-counts the district term that the
posterior already multiplies in, and lowered accuracy within 150 m by about one point on both sets
(challenge 0.577 → 0.562, synthetic 0.347 → 0.337), so it was dropped. "Behind Starbucks in
Hittin" is genuinely ambiguous when Hittin has several Starbucks; the right answer there is a
low confidence and a clarifying question, which is what the resolver does.

**Baselines.** District centre; best landmark match.

## 6. Confidence and clarification (`unwan.confidence`)

A logistic regression on 11 features of the posterior (top mass, radius, entropy, matched
evidence, second-mode mass, ...) predicts P(error ≤ 150 m). It is fit on validation districts
and reported with ECE, a reliability table and a coverage curve (how many addresses can be
dispatched automatically at a given accuracy).

When confidence is below 0.5 or a second mode is strong, the clarifier scores yes/no questions
about landmarks, streets and districts in the hot region by **expected information gain** on the
posterior grid, with an answer model P(yes | cell) = 0.06 + 0.86·match(cell) (customers make
mistakes). The answer multiplies into the grid.

## 7. Routing (`unwan.routing`)

* **Road graph**: Overture segments cut at their connectors (227,823 nodes, 332,416 edges,
  29,700 km), class-based free-flow speeds, scipy Dijkstra. Undirected (one-way restrictions were
  not downloaded).
* **Scenarios**: normal weekday, Ramadan (Hijri calendar via `hijridate`; late shift, pre-iftar
  rush, iftar blackout), summer heat (midday break, slower service), Friday (Jumu'ah blackout).
* **VRPTW**: OR-Tools with time windows, capacity, optional drops, blocked periods removed from
  arrival domains. Plans are replayed hour by hour with the scenario's congestion profile.
* **Simulation**: drivers go to each strategy's believed point; outcomes (found / phone call /
  failed) follow stated assumptions; costs in SAR under stated unit costs.

## 8. Serving

`unwan.service.Unwan` wraps the pipeline; FastAPI (`/normalize`, `/parse`, `/resolve`, `/clarify`,
`/route`, `/health`), a CLI and a Streamlit + pydeck demo use it. Clarification state is kept per
session id in memory (15 min).

## Choices that differ from the original plan

| Plan | Built | Why |
|---|---|---|
| PostGIS + Martin | in-memory GeoPandas-free tables + shapely STRtree | 11 MB of data; one process; no Docker daemon in the build environment |
| H3 cells for the posterior | metric numpy grid | exact metric distances, simpler coarse-to-fine |
| Fine-tuned CAMeLBERT | BiLSTM-CRF + small BERT from scratch; CAMeLBERT script ready | huggingface.co was not reachable |
| BGE-M3 retrieval | RapidFuzz over aliases | no model download; matching is not the bottleneck |
| OSRM | scipy Dijkstra over an Overture graph | no Docker; good enough for city-scale matrices |
| LLM-written layer B | code + mocked tests | no API key during the build |
