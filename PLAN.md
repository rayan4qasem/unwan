# Unwan (عنوان): Project Plan

**AI for resolving Arabic delivery addresses and planning last-mile delivery in Saudi Arabia**

This is the full build plan: tools, languages, methods and data, in the order to do them.

> **Status (December 2026).** The first full version is built: phases 0–4 and 6–12 are done.
> Some tools differ from this plan (an in-memory gazetteer instead of PostGIS, a metric grid
> instead of H3, a CRF/BiLSTM-CRF parser because the Hugging Face hub was not reachable from the
> build environment, an Overture road graph with scipy instead of OSRM). Each change and its reason is
> listed in [docs/design.md](docs/design.md#choices-that-differ-from-the-original-plan).
> Still open: phase 5 (a test set written by real people), running the Claude-based generator and
> parser, fine-tuning CAMeLBERT, and phase 13 (write-up and video).

---

## Table of contents

0. [What you're building and how you'll know it works](#0-what-youre-building-and-how-youll-know-it-works)
1. [Tech stack](#1-tech-stack)
2. [Phases, in order](#2-phases-in-order)
3. [Timeline](#3-timeline)
4. [Repository structure](#4-repository-structure)
5. [Risks and mitigations](#5-risks-and-mitigations)
6. [Extensions for later](#6-extensions-for-later)

---

## 0. What you're building and how you'll know it works

**One-sentence pitch:** Unwan turns messy Saudi delivery addresses (Arabic dialect, English, Arabizi, landmarks, WhatsApp pins) into a precise point with an uncertainty radius. It asks the customer a clarifying question when unsure, then plans delivery routes with Saudi-specific constraints.

**The pipeline:**

```
raw text (+ optional pin)
  → [1] Normalize   → [2] Parse into components   → [3] Find candidate places
  → [4] Combine the clues spatially → point + uncertainty radius + confidence
  → [5] If unsure: ask one clarifying question in Arabic
  → [6] Route planning (time windows, Ramadan, heat)
```

**Targets to report at the end.** Set the final numbers once you have baselines; these are starting goals.

| Component | Metric | Starting goal |
|---|---|---|
| Parser | Entity-level F1 on the hand-written test set | ≥ 0.85 |
| Resolver | Share of addresses within 100 m of the true point | Clearly beats the baselines |
| Confidence | Calibration error (ECE) | ≤ 0.05 |
| Clarification | Accuracy gain after one question | Measured and reported |
| Routing | Failed deliveries / km driven vs. raw pins | Measured in a simulation |

**Principles:**

1. Every component gets a simple baseline first, then a better model, and the improvement is measured.
2. Train, validation and test data are **split by district**, so the model is tested on neighborhoods it never saw.
3. Synthetic data is fine if you're open about it and you evaluate on a hand-written set.
4. Everything is reproducible: one command to rebuild the data, retrain and re-evaluate.

---

## 1. Tech stack

| Layer | Choice | Why |
|---|---|---|
| **Main language** | Python 3.12 | Machine learning, geospatial and API work |
| **Database language** | SQL (PostgreSQL + PostGIS) | Spatial queries |
| **Frontend (optional)** | TypeScript + React + MapLibre GL | Polished map demo. Streamlit if you want Python only |
| **Environment** | `uv`, Docker, Docker Compose | Fast, reproducible setup |
| **Code quality** | `ruff`, `pyright`, `pytest`, `hypothesis`, `pre-commit` | Professional standard |
| **CI** | GitHub Actions | Tests and evaluation on every push |
| **Data processing** | `pandas` / `polars`, `duckdb`, `pyarrow` | DuckDB reads Overture's Parquet files straight from S3 |
| **Geospatial** | `geopandas`, `shapely`, `pyproj`, `h3`, `osmnx`, `pyrosm` / `osmium` | Gazetteer, spatial reasoning, road network |
| **Arabic NLP** | `camel-tools`, `pyarabic`, `rapidfuzz` | Normalization, fuzzy matching |
| **Machine learning** | PyTorch, Hugging Face `transformers`, `datasets`, `seqeval`, `sklearn-crfsuite`, `lightgbm` | Tagging models, baselines, ranking |
| **Embeddings / search** | `BAAI/bge-m3` or `intfloat/multilingual-e5-base`, FAISS | Multilingual matching of place names |
| **LLM** | Claude API (`anthropic` Python SDK): Message Batches, structured outputs, prompt caching | Synthetic data and the LLM comparison baseline |
| **Experiment tracking** | MLflow (local) or Weights & Biases | Comparing runs |
| **Annotation** | Label Studio | Labeling spans and pins for the test set |
| **Routing** | OSRM (Docker) + Google OR-Tools | Travel-time matrices and route solving |
| **Dates** | `hijridate` (Umm al-Qura calendar) | Ramadan and Hijri dates |
| **Serving** | FastAPI, Pydantic v2, ONNX Runtime | Fast inference on a normal CPU |
| **Deployment** | Hugging Face Spaces (Docker) or a small VPS | Free or cheap public demo |

---

## 2. Phases, in order

### Phase 0: Setup (Week 1)

**Goal:** a clean, professional repository before writing any machine learning code.

1. Create a GitHub repo with the structure in [section 4](#4-repository-structure), an MIT or Apache-2.0 license, and a `CONTRIBUTING.md`.
2. Set up `uv`, `ruff`, `pyright`, `pytest` and `pre-commit`, plus a `Makefile` with targets: `data`, `train`, `eval`, `serve`, `test`.
3. Write a `docker-compose.yml` with PostGIS, and later OSRM and the API.
4. Add a GitHub Actions workflow for lint, type checks and tests.
5. Write a design doc, `docs/design.md`: problem, users, scope, what's out of scope, metrics.

**Done when:** `make test` passes in CI and PostGIS runs locally.

---

### Phase 1: Domain research (Week 1, alongside Phase 0)

**Goal:** understand the problem well enough to write about it convincingly.

1. Collect 50–100 examples of how people actually write Saudi addresses: checkout forms, WhatsApp messages, map notes. **Write or paraphrase them yourself. Never copy real people's personal data.** Saudi Arabia's Personal Data Protection Law (PDPL) applies.
2. Group them into patterns: landmark-only, district + street, short address code, pin + note, mixed language, Arabizi, voice-typed.
3. Learn the National Address structure and the **8-character short address** format: 4 letters + 4 digits.
4. Write `docs/domain.md` covering these patterns. This file feeds the annotation schema and the generator.

---

### Phase 2: Geographic data (Weeks 2–3)

**Goal:** a clean **gazetteer** (a searchable database of place names) for Riyadh, extendable to Jeddah later.

| Source | What you get | How |
|---|---|---|
| **OpenStreetMap**, Geofabrik "GCC States" extract | Streets, district names, POIs with Arabic and English names | `pyrosm` or `osmium` → GeoParquet |
| **Overture Maps Places** | Extra POIs (shops, mosques, schools) with categories | DuckDB query on Overture's public S3 Parquet files |
| **geoBoundaries** (SAU, ADM1/ADM2) | Region and governorate boundaries | Download GeoJSON from GitHub |
| **OSM district polygons** (`place=neighbourhood/suburb`, admin boundaries) | Riyadh district shapes | Extract and clean |

Steps:

1. Clip all data to the Riyadh city boundary.
2. Design the tables:
   - `places(id, name_ar, name_en, aliases[], category, geom POINT, district_id, source, popularity)`
   - `streets(id, name_ar, name_en, geom LINESTRING)`
   - `districts(id, name_ar, name_en, geom POLYGON)`
3. **Merge duplicates** across sources: points within about 50 m that have similar names.
4. **Build alias lists**: Arabic spelling variants, English names, transliterations, chain-store names (e.g. "بنده" / "Panda" / "هايبر بنده").
5. Rank landmarks by how recognizable they are. Mosques, malls, chain stores, hospitals and schools are what people actually mention.
6. Load everything into PostGIS with spatial (GIST) indexes.
7. **License compliance:** OSM is under ODbL and needs attribution. Check Overture's license for each dataset. Document both in `DATA_LICENSES.md`.

**Done when:** queries return the correct district, street and landmarks for 20 places you check by hand.

---

### Phase 3: Address schema and labeling guidelines (Week 3)

**Goal:** a precise definition of what the model has to extract.

**Entity labels** (BIO tagging):

| Label | Examples |
|---|---|
| `CITY` | الرياض, Riyadh |
| `DISTRICT` | حي النرجس, Al Narjis |
| `STREET` | شارع الأمير محمد بن سعد |
| `LANDMARK` | مسجد الراجحي, Panda |
| `SPATIAL_REL` | خلف، جنب، مقابل، بعد، قبل, behind, next to |
| `ORDINAL` | ثاني، أول, second |
| `BUILDING_NO` | فيلا 12, building 4471 |
| `UNIT` | شقة 3، الدور الثاني |
| `SHORT_CODE` | 8-character short address |
| `POSTCODE` | 5-digit postal code |
| `DESCRIPTOR` | البوابة سوداء ("the gate is black") |
| `INSTRUCTION` | اتصل قبل لا توصل ("call before you arrive") |

**Structured output** as a Pydantic model:

```python
class Clue(BaseModel):
    relation: str | None        # "behind", "next_to", "opposite", "after", ...
    landmark: str
    ordinal: int | None         # "second villa on the right" -> 2

class ParsedAddress(BaseModel):
    city: str | None
    district: str | None
    streets: list[str]
    clues: list[Clue]
    building_no: str | None
    unit: str | None
    short_code: str | None
    postcode: str | None
    descriptors: list[str]
    instructions: list[str]
```

Write `docs/annotation_guidelines.md` with at least 30 worked examples and edge cases (nested phrases, two landmarks, contradicting clues).

---

### Phase 4: Synthetic data generation (Weeks 4–5)

**Goal:** 20k–50k labeled examples with **known true coordinates**.

**Layer A: template generator** (deterministic, labels are perfectly accurate)

1. Sample a true point inside a district, e.g. a random building location from OSM.
2. Use PostGIS to find its context: district, nearest street, 1–3 nearby landmarks, and the spatial relation to each (bearing and distance → "behind", "next to", "opposite", "after").
3. Fill grammar templates in Arabic, English and mixed text. Because the generator puts each component into the text, you know exactly where every label is.

**Layer B: LLM rewrites** (diversity)

1. Give the LLM the structured record and a **persona**: Najdi speaker, Hijazi speaker, expat writing English, Arabizi texter, voice-to-text. Also give it a **channel**: checkout form, WhatsApp message, driver note.
2. Ask for the address text **with labeled spans**, returned through **structured outputs** (`client.messages.parse()` / `output_config.format` in the `anthropic` SDK) so every response matches your schema.
3. **Check every example automatically:** each span must appear exactly in the text, and each named landmark must match the source record. Drop anything that fails.
4. Run it through the **Message Batches API**, which costs 50% less. Use **prompt caching** on the fixed system prompt and few-shot examples.
5. Model: `claude-opus-5-5` gives the best quality; `claude-haiku-5-5` costs much less per token. Run both on 200 samples, compare quality against cost, then decide.

**Layer C: noise added in code** (controlled and measurable)

- Typos, mixed alef forms, dropped dots, Eastern Arabic numerals (٠١٢), Arabizi (3=ع, 7=ح, 5=خ), abbreviations, random word order, emojis, phone-number-like noise.
- Tag every example with its noise types, so you can report results by noise type.

**Quality control**

- Remove near-duplicates with MinHash (`datasketch`).
- Check the label distribution and balance it.
- **Split by district:** 70/15/15 by district, not at random.
- Publish the synthetic dataset on the Hugging Face Hub with a dataset card.

**Done when:** one command regenerates the dataset, and a manual review of 100 random samples finds fewer than 5% bad examples.

---

### Phase 5: Hand-written test set (Week 5, alongside Phase 4)

**Goal:** a credible, independent test set. This is what makes your numbers believable.

1. Write **300–500 addresses by hand** in the style real customers use, for random true points picked on a map. Ask 3–5 friends to write some too, for natural variety (no real personal data).
2. Annotate the spans and true pins in Label Studio.
3. If possible, have a second person annotate 100 of them and report **agreement between annotators** (span F1 or Cohen's kappa).
4. **Never train on this set.** Lock it in `data/gold/` with checksums.

---

### Phase 6: Arabic normalization (Week 6)

**Goal:** a well-tested library that cleans the text while still mapping every character back to the original.

- Remove diacritics and tatweel (ـ); unify alef forms (أ إ آ → ا), ya/alif maqsura (ى/ي) and ta marbuta (ة/ه), applied consistently.
- Convert Eastern Arabic and Persian digits to Western digits.
- Convert Arabizi to Arabic script for known address words.
- Expand abbreviations from a dictionary: ش → شارع (street), ط → طريق (road), and so on.
- Unicode NFKC, removal of invisible bidi control characters, whitespace cleanup.
- **Keep an offset map** so labels predicted on normalized text map back to the original.

**Tests:** 100+ unit tests with Arabic cases, plus property-based tests with `hypothesis` (e.g. running normalization twice gives the same result as once).

---

### Phase 7: Address parsing (Weeks 6–8)

**Goal:** extract the address components, compared across four approaches.

| # | Approach | Tools | Purpose |
|---|---|---|---|
| B1 | Rules + gazetteer lookup | regex, `rapidfuzz` | Simplest baseline |
| B2 | CRF with hand-made features | `sklearn-crfsuite` | Classic machine-learning baseline |
| M1 | Fine-tuned Arabic BERT for token tagging | `transformers`: try **CAMeLBERT-Mix/DA**, **MARBERTv2** (strong on dialect), **AraBERTv02** | Main model |
| L1 | LLM with zero or few examples, structured output | Claude API | Comparison point |

Steps:

1. Train M1 with the HF `Trainer`: about 5 epochs, a learning-rate sweep, early stopping, 3 random seeds per configuration. Report mean ± standard deviation.
2. Evaluate everything on the **test districts** and the **hand-written set**: entity-level F1 with `seqeval`, per label and per noise type.
3. Error analysis: confusion matrix and the 50 worst mistakes, grouped by cause.
4. Compare **cost per approach**: latency (p50/p95), cost per 1,000 addresses, F1.
5. Export the best model to **ONNX**, quantize it to int8, and confirm the F1 drop is under 1 point.

Optional: add **ALLaM** (SDAIA's Arabic LLM, open weights on Hugging Face) as another LLM to compare.

---

### Phase 8: Turning clues into a location (Weeks 9–10), the core of the project

**Goal:** turn the extracted components into a **probability map** of where the address is.

**8.1 Find candidate places** for each component:

- Fuzzy and alias matching (`rapidfuzz`) plus **embedding search** (BGE-M3 + FAISS) over gazetteer names.
- Restrict by city and district polygons in PostGIS (`ST_Contains`, `ST_DWithin`).

**8.2 Model each clue's spatial relation** as a likelihood over **H3 cells** (resolution 11, about 25 m hexagon edges):

| Clue | How it's modeled |
|---|---|
| District | Uniform inside the polygon, low outside |
| Street | Decays with distance from the street line |
| "next to / near" X (جنب / قريب) | Concentrated around X, falling off within about 150 m |
| "behind" X (خلف) | Half-ring on the side of X away from its front street |
| "opposite" X (مقابل) | Across the street that X faces |
| "after X on street Y" (بعد) | Along Y past X, using the road network from `osmnx` |
| WhatsApp pin | Centered on the pin with GPS-error spread, plus a check for conflicts with the text |

**8.3 Combine the clues:** multiply the likelihoods (sum of logs), weight each clue by the parser's confidence and the landmark's reliability, then normalize. Output:

- **Point:** the highest-probability cell, refined to its center.
- **Uncertainty radius:** the radius containing 80% of the probability.
- **Multiple possible locations:** clustering of high-probability areas (e.g. two branches with the same name).

**8.4 Learned ranking (improvement):** train a LightGBM ranking model on candidate features (name similarity, distance, category, popularity, clue agreement) and compare it with the pure probabilistic method.

**Baselines to beat:** (a) district center only, (b) the best single landmark match, (c) the LLM asked directly for coordinates.

**Metrics:** median error (m); share within 50 m / 100 m / 500 m; results by address pattern; accuracy versus coverage curves.

---

### Phase 9: Confidence and clarifying questions (Week 11)

**Goal:** know when the system is unsure, and ask the question that helps most.

1. **Calibrate** the confidence: temperature scaling or isotonic regression on validation data. Report ECE and reliability diagrams.
2. **Decide when to ask:** confidence below a threshold, radius above a threshold, or two or more possible locations. Choose thresholds from the accuracy versus coverage curve.
3. **Choose the best question:** for each possible question ("Is it near X or Y?", "Which street?", "Please share your short address"), estimate how much it would reduce uncertainty and ask the one that reduces it most.
4. **Write the question:** Arabic templates by default; an LLM can optionally polish the wording.
5. **Simulate answers** on the test set (answered from the known true location) and report the accuracy gain after one question.

---

### Phase 10: Route planning (Weeks 12–13)

**Goal:** show the business impact.

1. Run **OSRM** in Docker on the Geofabrik extract (car profile) to get travel-time and distance matrices.
2. Solve **routing with vehicle capacity and time windows** in OR-Tools (several drivers and depots).
3. **Saudi-specific scenarios:**
   - Normal day vs. **Ramadan**: customer availability shifts to evening and late night. Ramadan dates from `hijridate`.
   - **Summer heat**: maximum time-in-vehicle for perishables, and penalties for midday deliveries.
   - **Friday**: a reduced window around midday.
4. **Delivery simulation:** generate a day of orders. Model the chance of a failed delivery as a function of location error (**state clearly that this is an assumption**). Compare raw pins with Unwan-resolved addresses: failed deliveries, km driven, on-time rate, driver hours.

---

### Phase 11: API and demo (Weeks 13–14)

**API (FastAPI):**

| Endpoint | Purpose |
|---|---|
| `POST /normalize` | Cleaned text + offset map |
| `POST /parse` | `ParsedAddress` |
| `POST /resolve` | Point + radius + confidence + optional question |
| `POST /clarify` | Re-resolve using the customer's answer |
| `POST /route` | Routes for a set of orders |
| `GET /health` | Health check |

Pydantic schemas, OpenAPI docs, input validation, rate limiting, structured logging.

**Demo UI** (Streamlit, or React + MapLibre GL):

- A right-to-left text box with example buttons ("Try a Najdi WhatsApp address").
- A map showing the probability heatmap, predicted pin and uncertainty circle.
- Extracted components highlighted in color in the text.
- The clarifying question as a chat bubble.
- A routing tab comparing routes before and after.

---

### Phase 12: Engineering quality and deployment (Week 14)

- Test coverage above 80% on the core packages; integration tests against PostGIS in Docker.
- **Evaluation in CI:** run the parser and resolver on a small fixed sample and fail if accuracy drops.
- Model card on the Hugging Face Hub: intended use, limits, known biases (e.g. weak coverage in newer districts).
- Deploy to Hugging Face Spaces (Docker) or a small VPS. Keep the demo on CPU with ONNX.

---

### Phase 13: Presenting it in your portfolio (Week 15)

1. **README:** demo GIF at the top, architecture diagram, results table, quickstart in three commands.
2. **Technical write-up:** "Resolving Saudi addresses: Arabic NLP meets spatial reasoning", including a "what failed" section.
3. A **3-minute video** walking through the demo.
4. A **LinkedIn post** in Arabic and English.
5. Dataset and model published on the Hugging Face Hub.

---

## 3. Timeline

About 15 weeks at roughly 15 hours/week.

| Weeks | Phases | What you have at the end |
|---|---|---|
| 1 | 0–1 | Repo, CI, design doc, domain notes |
| 2–3 | 2–3 | Riyadh gazetteer in PostGIS, labeling guidelines |
| 4–5 | 4–5 | Synthetic dataset on the HF Hub, locked hand-written test set |
| 6–8 | 6–7 | Normalization library, 4 parsers compared, ONNX model |
| 9–10 | 8 | Resolver with probability maps, ahead of the baselines |
| 11 | 9 | Calibrated confidence, clarifying questions |
| 12–13 | 10 | Routing simulation with Saudi scenarios |
| 13–14 | 11–12 | Live API and demo, tested and deployed |
| 15 | 13 | README, write-up, video, posts |

**If time runs short:** Phases 0–9 are a complete, strong project on their own. Routing can be version 2.

---

## 4. Repository structure

```
unwan/
├── README.md  PLAN.md  LICENSE  DATA_LICENSES.md  Makefile  pyproject.toml  docker-compose.yml
├── docs/            design.md  domain.md  annotation_guidelines.md  results.md
├── configs/         data.yaml  train_parser.yaml  resolver.yaml  routing.yaml
├── data/            raw/  interim/  processed/  gold/ (locked, with checksums)
├── src/unwan/
│   ├── geo/         gazetteer build, PostGIS I/O, H3 utilities, OSM road graph
│   ├── text/        normalization, Arabizi, offset mapping
│   ├── synth/       templates, LLM generation (batch), noise, validation
│   ├── parse/       rules, CRF, transformer, LLM baseline, ONNX export
│   ├── resolve/     candidate search, clue likelihoods, combining, ranking model
│   ├── confidence/  calibration, ask-or-not decision, question selection
│   ├── routing/     OSRM client, OR-Tools solver, scenarios, simulation
│   ├── api/         FastAPI app, schemas
│   └── eval/        metrics, reports, error analysis
├── app/             Streamlit or React demo
├── notebooks/       exploration only, never the source of truth
└── tests/           unit/  integration/  eval_regression/
```

---

## 5. Risks and mitigations

| Risk | Mitigation |
|---|---|
| OSM is missing places in some districts | Combine with Overture data, report coverage per district, list under limitations |
| Synthetic data doesn't look like real input | Many personas and noise types; always evaluate on the hand-written set; report the synthetic-to-real gap |
| LLM generation costs too much | Batch API (50% off), prompt caching, pilot on 200 samples before scaling |
| Data leaks between training and test | District-level split; test set locked with checksums |
| Project grows beyond the plan | Phases 0–9 first; routing is optional |
| Privacy (PDPL) | No real personal data; synthetic names and phone numbers only |

---

## 6. Extensions for later

- Add Jeddah and Dammam and measure how well the model transfers to a new city.
- Voice input: Arabic speech-to-text for addresses drivers dictate.
- Learn from delivery history: driver-confirmed drop-off points improve future predictions.
- A WhatsApp bot that runs the clarifying conversation end to end.
