<div align="center">

# Unwan · عنوان

**AI that understands Saudi delivery addresses: where the customer means, not just what they typed.**

Arabic NLP · Geospatial reasoning · Last-mile route planning

`Status: 🚧 in development (see the roadmap below)`

</div>

---

## The problem

In Saudi Arabia, a delivery address often looks like this:

> حي النرجس، شارع بعد مسجد الراجحي، ثاني فيلا يمين، البوابة سوداء
>
> *Al Narjis district, the street after Al Rajhi Mosque, second villa on the right, black gate*

> Al Narjis, behind Panda, near the new mosque, call when u arrive

> 📍 a WhatsApp pin that's 400 m off + "Villa 12"

Addresses are written in dialect, English, Arabizi or a mix, and described by **landmarks** rather than structured fields. Couriers end up calling customers, driving in circles, or failing the delivery. Standard geocoders aren't built for this kind of input.

## What Unwan does

Unwan takes the raw address (plus an optional pin) and returns:

- 📍 **a precise drop-off point** with an **uncertainty radius**
- 🎯 **a calibrated confidence score**
- 💬 **one clarifying question in Arabic** when it isn't sure, e.g. *"هل تقصد مسجد الراجحي في شارع الأمير…؟"* ("Do you mean the Al Rajhi mosque on Prince… Street?")
- 🚚 **delivery routes** that account for time windows, Ramadan hours and summer heat

### Example (target output)

```json
POST /resolve
{
  "text": "حي النرجس، خلف بنده، ثاني فيلا يمين، البوابة سوداء",
  "pin": null
}
```

```json
{
  "parsed": {
    "city": "الرياض",
    "district": "النرجس",
    "streets": [],
    "clues": [{ "relation": "behind", "landmark": "بنده", "ordinal": 2 }],
    "descriptors": ["البوابة سوداء"]
  },
  "location": { "lat": 24.0000, "lon": 46.0000 },
  "radius_m": 60,
  "confidence": 0.82,
  "clarifying_question": null
}
```

<sub>Coordinates and values above are illustrative placeholders.</sub>

---

## How it works

```mermaid
flowchart LR
    A[Raw address text<br/>+ optional pin] --> B[Normalize<br/>Arabic, Arabizi, digits]
    B --> C[Parse<br/>fine-tuned Arabic BERT]
    C --> D[Candidate search<br/>fuzzy + embeddings + PostGIS]
    D --> E[Spatial evidence fusion<br/>H3 probability map]
    E --> F{Confident?}
    F -- yes --> G[Point + radius<br/>+ confidence]
    F -- no --> H[Clarifying question<br/>in Arabic]
    H -- customer answer --> E
    G --> I[Route planning<br/>OSRM + OR-Tools]
```

1. **Normalize:** unify Arabic letter forms, strip diacritics, convert Eastern Arabic digits and Arabizi, and keep an offset map back to the original text.
2. **Parse:** a fine-tuned Arabic transformer (CAMeLBERT / MARBERT) labels the district, street, landmark, spatial relation, building number, short address code and more.
3. **Find candidates:** look each mention up in a Riyadh gazetteer built from OpenStreetMap and Overture Maps, using fuzzy matching, multilingual embeddings and spatial filters.
4. **Combine the clues:** each clue ("behind X", "on street Y", "in district Z", the GPS pin) becomes a likelihood over H3 hexagons. Multiplying them gives a probability map; the peak is the point and the spread is the uncertainty.
5. **Clarify:** if confidence is low or there are two possible locations, ask the single question that reduces uncertainty most.
6. **Route:** plan delivery routes with time windows, using Saudi scenarios such as Ramadan evening peaks, summer midday heat and Friday prayer.

---

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.12, SQL (PostGIS), TypeScript (optional frontend) |
| NLP / ML | PyTorch, Hugging Face Transformers, CAMeL Tools, seqeval, sklearn-crfsuite, LightGBM, ONNX Runtime |
| Retrieval | rapidfuzz, BGE-M3 / multilingual-E5, FAISS |
| Geospatial | PostgreSQL + PostGIS, GeoPandas, Shapely, H3, OSMnx, pyrosm, DuckDB |
| LLM | Claude API: Message Batches, structured outputs, prompt caching (synthetic data + baseline) |
| Routing | OSRM, Google OR-Tools, hijridate |
| Serving | FastAPI, Pydantic v2, Docker |
| Demo | Streamlit or React + MapLibre GL |
| Quality | uv, ruff, pyright, pytest, hypothesis, pre-commit, GitHub Actions, MLflow |

---

## Project structure

```
unwan/
├── docs/          design, domain notes, annotation guidelines, results
├── configs/       data, training, resolver and routing configs
├── data/          raw/ interim/ processed/ gold/ (locked test set)
├── src/unwan/
│   ├── geo/         gazetteer, PostGIS, H3, road graph
│   ├── text/        Arabic normalization, Arabizi, offset mapping
│   ├── synth/       synthetic data generation and validation
│   ├── parse/       rule, CRF, transformer and LLM parsers
│   ├── resolve/     candidate search and spatial evidence fusion
│   ├── confidence/  calibration and clarifying questions
│   ├── routing/     OSRM client, OR-Tools solver, simulation
│   ├── api/         FastAPI service
│   └── eval/        metrics and reports
├── app/           demo UI
└── tests/         unit, integration and evaluation regression tests
```

---

## Getting started

> ⚠️ These commands describe the intended workflow and will work once Phase 0 is complete.

```bash
git clone https://github.com/<your-username>/unwan.git
cd unwan

uv sync                      # install dependencies
docker compose up -d db      # start PostGIS

make data                    # download OSM/Overture, build the gazetteer, generate synthetic data
make train                   # train the parser
make eval                    # evaluate on the held-out districts and the hand-written test set
make serve                   # start the API at http://localhost:8000/docs
```

To generate synthetic data with the Claude API, sign in with `ant auth login` or set `ANTHROPIC_API_KEY`.

---

## Evaluation

How the numbers are kept honest:

- **District-level split:** test districts are never seen in training.
- **Hand-written test set:** 300–500 addresses written by people, with hand-placed true pins, never used for training.
- **Every component is compared with baselines:** rules, CRF and a zero-shot LLM for parsing; district center, single landmark and LLM-guessed coordinates for location.

### Results

<sub>To be filled in as each phase finishes.</sub>

| Component | Metric | Baseline | Unwan |
|---|---|---|---|
| Parser | Entity F1 (hand-written set) | – | – |
| Resolver | Median error (m) | – | – |
| Resolver | Share within 100 m | – | – |
| Confidence | ECE | – | – |
| Clarification | Accuracy after one question | – | – |
| Routing | Failed deliveries (simulated) | – | – |

---

## Roadmap

- [ ] **Phase 0:** repository, tooling, CI, design doc
- [ ] **Phase 1:** domain research and address patterns
- [ ] **Phase 2:** Riyadh gazetteer (OSM + Overture) in PostGIS
- [ ] **Phase 3:** address schema and annotation guidelines
- [ ] **Phase 4:** synthetic dataset (templates + LLM + noise)
- [ ] **Phase 5:** hand-written test set
- [ ] **Phase 6:** Arabic normalization library
- [ ] **Phase 7:** parsers: rules → CRF → Arabic BERT → LLM comparison
- [ ] **Phase 8:** spatial evidence fusion resolver
- [ ] **Phase 9:** calibrated confidence and clarifying questions
- [ ] **Phase 10:** route planning and delivery simulation
- [ ] **Phase 11:** API and interactive map demo
- [ ] **Phase 12:** testing, model card, deployment
- [ ] **Phase 13:** write-up and video

The full plan is in [PLAN.md](PLAN.md).

---

## Data and licenses

- Map data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, available under the Open Database License (ODbL).
- Place data from [Overture Maps Foundation](https://overturemaps.org/). See each dataset's license.
- Administrative boundaries from [geoBoundaries](https://www.geoboundaries.org/).
- Full details in [DATA_LICENSES.md](DATA_LICENSES.md).

## Privacy

Unwan uses **no real customer data**. All training data is synthetic or written by hand, with fictional names and phone numbers, in line with Saudi Arabia's Personal Data Protection Law (PDPL).

## Limitations

- Coverage depends on OpenStreetMap and Overture, which may miss places in newer districts.
- The synthetic data may not capture every real-world writing style; the hand-written test set measures that gap.
- The routing failure model is a stated simulation assumption, not real courier data.
- The first version covers Riyadh only.

## License

[MIT](LICENSE)

## Author

**Your Name**: CS graduate specializing in AI
[LinkedIn](#) · [Portfolio](#)
