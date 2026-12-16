<div align="center">

# Unwan · عنوان

**Turning messy Saudi delivery addresses into a point on the map, with an honest estimate of how sure it is.**

Arabic NLP · probabilistic geospatial reasoning · last-mile routing

`Status: v0.1, working end to end for Riyadh (see Results and Limitations)`

<img src="docs/img/demo.png" width="860" alt="Unwan demo: an Arabic address is tagged, placed on a probability map with an 80% radius, and a clarifying question is asked">

<sub>Demo screenshot. The base map is blank because map tiles were blocked in the build sandbox; they load normally when you run it.</sub>

</div>

---

## The problem

Saudi customers rarely type a structured address. They write:

> حي اليرموك، ورا الدريس، عمارة 12 الدور الثاني
>
> *Al Yarmouk district, behind the Aldrees station, building 12, second floor*

> As Sahafah, opposite Al Rajhi bank, villa with black gate

> fe 7ay al yarmook gonb al drees, call me when u arrive

The text mixes dialect, English and Arabizi, and the location is carried by **landmarks and
relations** ("behind", "opposite", "the second street on the right"), not by fields a geocoder can
read. Drivers phone customers, circle blocks, or fail the delivery.

## What Unwan returns

For any address text (plus an optional map pin):

- 📍 **a point** and the **radius that holds 80% of the probability**
- 🎯 **a calibrated confidence**: P(the point is within 150 m of the door)
- 💬 **one yes/no question in Arabic and English** when it is unsure, chosen to remove the most uncertainty, e.g. *"هل البيت على طريق الدمام؟"*
- 🚚 **delivery routes** with time windows under Saudi day scenarios (normal, Ramadan, summer heat, Friday)

```bash
$ unwan resolve "حي اليرموك ورا الدريس، عمارة 12 الدور الثاني"
```
```jsonc
{
  "lon": 46.7589, "lat": 24.8006, "radius_m": 1091.1, "confidence": 0.15,
  "district": {"name_ar": "اليرموك", "name_en": "Al Yarmouk"},
  "evidence": [{"kind": "district", "mention": "حي اليرموك", …},
               {"kind": "landmark", "mention": "الدريس", "relation": "behind", …}],
  "clarify": {"text_ar": "هل البيت على طريق الدمام؟", "text_en": "Is it on Dammam street?", …}
}
```
Al Yarmouk has several Aldrees stations, so "behind Aldrees" is genuinely ambiguous. Unwan reports
a low confidence and asks, instead of guessing confidently.

---

## How it works

```mermaid
flowchart LR
    A[Address text<br/>+ optional pin] --> B[Normalize<br/>Arabic, Arabizi, digits<br/>with offset map]
    B --> C[Tag 13 entity types<br/>CRF / BiLSTM-CRF]
    C --> D[Match to gazetteer<br/>districts, streets, 42k places]
    D --> E[Fuse evidence on a metric grid<br/>relation-aware likelihoods]
    E --> F{Calibrated<br/>confidence}
    F -- high --> G[Point + 80% radius]
    F -- low --> H[Ask the max-information<br/>yes/no question]
    H -- answer --> E
    G --> I[VRPTW routing<br/>Saudi day scenarios]
```

1. **Gazetteer from Overture Maps:** 68 districts (with territories that tile the city), 42,333 places with brand aliases (بنده/Panda, الدريس/Aldrees), 29,983 named streets and 190k building points, read straight from Overture's cloud GeoParquet with HTTP range requests.
2. **Synthetic training data:** 38,928 addresses generated from real buildings and the landmarks actually *behind / opposite / next to* them, in 7 personas (Najdi, Hijazi, formal, expat English, mixed, Arabizi, terse), with realistic noise. Split **by district**, so test districts are never seen in training.
3. **Parsing:** rules → CRF → BiLSTM-CRF → small transformer; a Claude structured-output parser for comparison.
4. **Resolution:** each clue becomes a likelihood over space. "Behind X" is a band on the far side of X from the street it faces; "opposite" is across that street; "after" runs along it. Multiplying these with a weak building-density prior gives a posterior; it is solved coarse-to-fine.
5. **Confidence and clarification:** logistic calibration of the posterior's shape, then expected-information-gain question selection.
6. **Routing:** Overture road graph (228k nodes), OR-Tools VRPTW, Ramadan via the Hijri calendar, and a failed-delivery simulation.

Details and every design decision are in **[docs/design.md](docs/design.md)**.

---

## Results

All numbers come from `make eval`. Two test sets:

- **Synthetic test:** 5,436 addresses (800 sampled for resolution) in 10 districts held out from training.
- **Challenge set:** 130 free-form addresses for real buildings in held-out districts, written to differ from the templates. ⚠️ They were written by an AI assistant, not by Saudi customers ([data/gold/README.md](data/gold/README.md)), so they test robustness to unseen phrasing, not real-world accuracy.

### Parsing (span micro-F1)

| Parser | Synthetic test | Challenge | Challenge exact match | ms / address |
|---|---|---|---|---|
| Rules + gazetteer | 0.797 | 0.801 | 0.28 | 0.2 |
| **CRF** | 0.993 | **0.925** | **0.77** | 0.3 |
| BiLSTM-CRF (3 seeds) | **0.995** | 0.920 ± 0.004 | 0.75 | 0.7 |
| Transformer from scratch (4-layer BERT, 4 epochs) | 0.945 | 0.724 | 0.33 | 0.5 |

The near-perfect synthetic scores and the ~7-point drop on the challenge set are the honest
picture: templates are easy, real phrasing is not. The CRF generalises slightly better and is the default. A transformer
trained from random weights does much worse: without pretraining or the gazetteer features it
memorises template wording. This is why the next step is fine-tuning a pretrained Arabic model
(CAMeLBERT; the script is ready).
Weakest labels on the challenge set: DESCRIPTOR (0.69), UNIT (0.67), POSTCODE (0/1).
Full per-label tables: [reports/parser/results.md](reports/parser/results.md).

### Resolution (error from the true building, CRF parses)

| Set | Method | Median error | ≤ 100 m | ≤ 150 m | ≤ 500 m |
|---|---|---|---|---|---|
| Challenge | District centre | 1,794 m | 1% | 1% | 5% |
| Challenge | Best landmark match | 311 m | 8% | 16% | 62% |
| Challenge | **Unwan** | **137 m** | **43%** | **54%** | **81%** |
| Challenge | Unwan with gold parses | 117 m | 47% | 57% | 83% |
| Synthetic | District centre | 2,252 m | 0% | 1% | 4% |
| Synthetic | Best landmark match | 341 m | 10% | 16% | 54% |
| Synthetic | **Unwan** | **264 m** | **28%** | **35%** | **64%** |

By clue type (challenge, gold parses): *behind* 52 m median, *opposite* 53 m, *next to* 51 m,
*near* 196 m. On the synthetic set 27% of addresses name only a district; nothing can place those
precisely, which is why its median is higher.

### Confidence and clarification

| | Challenge | Synthetic |
|---|---|---|
| Expected calibration error | 0.097 | 0.033 |
| True point inside the 80% radius | 86% | 86% |
| Auto-dispatch the most confident 40% | 83% within 150 m | 65% within 150 m |
| Share where Unwan asks a question | 67% | 75% |
| Within 150 m: before → 1 question → 2 questions | 54% → 61% → 62% | 35% → 39% → 42% |

The calibrator is fit on validation districts; ECE is higher on the challenge set (distribution
shift), which is exactly what a real deployment would need to monitor.

### Delivery simulation (800 synthetic addresses, stated assumptions)

| Where the driver goes | First-attempt success | Found without a call | Failed / 1000 | Extra min / stop |
|---|---|---|---|---|
| District centre | 71.4% | 0.1% | 286 | 13.8 |
| Best landmark | 73.0% | 6.4% | 270 | 9.8 |
| Customer pin only | 89.9% | 64.2% | 101 | 3.7 |
| Unwan, text only | 78.1% | 22.1% | 219 | 8.0 |
| **Unwan + pin check** | **91.9%** | **70.5%** | **81** | **2.9** |

Text alone is far better than text-only geocoding, but a good pin beats text alone. The best
strategy uses both: trust the pin when it falls inside Unwan's radius, and fall back to the text
when the pin is stale. That cuts failed deliveries by 20% versus the pin alone. The simulation
assumes a pin error model (65% accurate, 25% stale, 10% missing), 70% of customers answering the
phone, and SAR unit costs; all are listed in
[reports/routing/results.md](reports/routing/results.md), together with one van-day replay per
scenario (normal, Ramadan, summer, Friday).

---

## Quick start

```bash
git clone https://github.com/rayan4qasem/unwan.git && cd unwan
uv sync --all-extras --group dev           # Python 3.11+

# The processed gazetteer, road graph and trained models are in the repo, so this works at once:
uv run unwan resolve "حطين جنب ستاربكس، شقة 4"
uv run unwan serve                          # API docs at http://localhost:8000/docs
uv run streamlit run demo/app.py            # interactive map demo

# Rebuild everything from scratch (~45 min on 4 CPUs):
make data gazetteer roads synth train eval simulate
make test lint typecheck
```

API: `POST /normalize`, `/parse`, `/resolve`, `/clarify` (answer a question), `/route`, `GET /health`.
Docker: `docker build -t unwan . && docker run -p 8000:8000 unwan`.

Optional, needs credentials or network access the build environment did not have:

```bash
# Claude: LLM-rewritten training data (Batch API) and an LLM parser baseline
ant auth login   # or set ANTHROPIC_API_KEY
uv run python -m unwan.synth.llm submit --n 2000 && uv run python -m unwan.synth.llm collect
uv run python -m unwan.parse.llm --n 130

# Official district boundaries (GPL-2.0, local build in data/official, never committed)
make official && UNWAN_DATA=data/official uv run unwan serve

# Fine-tune CAMeLBERT (needs huggingface.co)
uv run python -m unwan.parse.hf_finetune --model CAMeL-Lab/bert-base-arabic-camelbert-mix
```

---

## Project structure

```
src/unwan/
├── geo/         Overture reader, gazetteer, district territories, spatial relations
├── text/        Arabic/Arabizi normalization with offset maps, lexicon, tokenizer
├── synth/       template generator, noise, dedup + district split, Claude rewriter
├── parse/       BIO tools, rules, CRF, BiLSTM-CRF, transformer, Claude parser, training
├── resolve/     fuzzy matching, evidence fusion, baselines
├── confidence/  calibration, clarifying questions
├── routing/     road graph, Saudi scenarios, VRPTW, failed-delivery simulation
├── api/         FastAPI app
├── eval/        parser metrics, end-to-end evaluation
├── service.py   the whole pipeline as one object
└── cli.py       `unwan` command
data/gold/       challenge set (checksummed)      docs/     design, domain, guidelines, model card
models/          CRF, BiLSTM-CRF, calibrator       reports/  every number in this README
```

## Tech stack

Python 3.13 · PyTorch · sklearn-crfsuite · scikit-learn · Hugging Face Transformers/Tokenizers ·
RapidFuzz · Shapely 2 · pyproj · PyArrow (Overture GeoParquet over HTTP) · SciPy (graphs) ·
OR-Tools · hijridate · FastAPI · Streamlit + pydeck · Anthropic SDK (Batches, structured outputs,
prompt caching) · uv · ruff · mypy · pytest + hypothesis · GitHub Actions · Docker

---

## Limitations (read these)

- **Map coverage.** Overture names 68 Riyadh neighbourhoods; the city has about 190. Large districts such as **الياسمين، النرجس، العليا، السليمانية** have no polygon, so addresses there fall back to streets and landmarks only. `make official` builds a local gazetteer with all official district boundaries (GPL-2.0 data, so it is not committed); the evaluation sets were drawn against the Overture districts and cannot judge it fairly ([design notes](docs/design.md#1-gazetteer-unwangeo)).
- **No real customer addresses.** Training data is synthetic and the challenge set was written by an AI. A test set written by real people (PLAN phase 5) is the most important next step.
- **Arabizi gaps.** The generator writes the article as "al", so "7ay el malqa" is mis-tagged while "7ay al malqa" works.
- **Not run in this build:** the Claude data generator and parser (no API key), CAMeLBERT fine-tuning (no access to huggingface.co). Both are implemented and unit-tested with mocks.
- **Routing** uses class-based speeds and assumed hourly congestion, ignores one-way streets, and the simulation's costs are assumptions. Read the strategy *ordering*, not the SAR figures.

More in the [model card](docs/model_card.md).

## Data, licences and privacy

Map data © OpenStreetMap contributors and Overture Maps Foundation (ODbL / CDLA-Permissive-2.0);
derived databases in `data/processed/` are ODbL. Code is [MIT](LICENSE). Details:
[DATA_LICENSES.md](DATA_LICENSES.md). No real personal data is used anywhere, in line with
Saudi Arabia's PDPL.

## Author

**Your Name**: CS graduate specializing in AI · [LinkedIn](#) · [Portfolio](#)
