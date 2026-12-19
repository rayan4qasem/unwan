<div align="center">

# Unwan · عنوان

**Turning messy Saudi delivery addresses into a point on the map, with an honest estimate of how sure it is.**

Arabic NLP · probabilistic geospatial reasoning · last-mile routing

`Status: v0.1, working end to end for Riyadh (see Results and Limitations)`

**[▶ Try the live demo: unwan-riyadh.streamlit.app](https://unwan-riyadh.streamlit.app)**

<img src="docs/img/demo.gif" width="860" alt="Unwan demo: an Arabic address is typed and tagged, placed on a street map with every Aldrees station it could mean, an 80% radius and a probability heatmap; Unwan asks whether the place is on Dammam street, and the answer shrinks the radius from 1,091 m to 570 m">

<sub>"Al Yarmouk, behind Aldrees, building 12": the district has many Aldrees stations (orange), so
Unwan reports 8% confidence and asks one question instead of guessing. Try it [live](https://unwan-riyadh.streamlit.app)
(free hosting, so it may need a minute to wake up) or run it locally with `uv run streamlit run demo/app.py`.</sub>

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
  "lon": 46.7589, "lat": 24.8006, "radius_m": 1091.1, "confidence": 0.08,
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

1. **Gazetteer from Overture Maps:** 68 districts (with territories that tile the city) plus 97 that Overture lacks from OpenStreetMap (الياسمين، النرجس، العليا ...), 42,333 places with brand aliases (بنده/Panda, الدريس/Aldrees), 29,983 named streets and 190k building points, read straight from Overture's cloud GeoParquet with HTTP range requests, plus 38 numbered ring-road exits (مخرج ١٥) from OpenStreetMap.
2. **Synthetic training data:** 38,928 addresses generated from real buildings and the landmarks actually *behind / opposite / next to* them, in 7 personas (Najdi, Hijazi, formal, expat English, mixed, Arabizi, terse), with realistic noise. Split **by district**, so test districts are never seen in training.
3. **Parsing:** rules → CRF → BiLSTM-CRF → small transformer; a Claude structured-output parser for comparison.
4. **Resolution:** each clue becomes a likelihood over space. "Behind X" is a band on the far side of X from the street it faces; "opposite" is across that street; "after" runs along it. Multiplying these with a weak building-density prior gives a posterior; it is solved coarse-to-fine.
5. **Confidence and clarification:** logistic calibration of the posterior's shape, then expected-information-gain question selection.
6. **Routing:** Overture road graph (228k nodes), OR-Tools VRPTW, Ramadan via the Hijri calendar, and a failed-delivery simulation.

Details and every design decision are in **[docs/design.md](docs/design.md)**.

---

## Results

All numbers come from `make eval`. Two test sets:

- **Synthetic test:** 6,014 addresses (800 sampled for resolution) in 10 districts held out from training.
- **Challenge set:** 130 free-form addresses for real buildings in held-out districts, written to differ from the templates. ⚠️ They were written by an AI assistant, not by Saudi customers ([data/gold/README.md](data/gold/README.md)), so they test robustness to unseen phrasing, not real-world accuracy. Its errors also guided the second version of the generator, so treat it as partly a development set.

### Parsing (span micro-F1)

| Parser | Synthetic test | Challenge | Challenge exact match | ms / address |
|---|---|---|---|---|
| Rules + gazetteer | 0.775 | 0.810 | 0.29 | 0.08 |
| **CRF** | **0.992** | 0.939 | **0.83** | 0.2 |
| BiLSTM-CRF (3 seeds) | **0.992** ± 0.001 | **0.942** ± 0.003 | **0.83** | 0.4 |
| Transformer from scratch (4-layer BERT, 4 epochs) | 0.927 | 0.717 | 0.33 | 0.3 |
| Fine-tuned CAMeLBERT (`bert-base-arabic-camelbert-mix`, 3 epochs) | 0.981 | 0.896 | 0.71 | 36.9 |

The near-perfect synthetic scores and the ~5-point drop on the challenge set are the honest
picture: templates are easy, real phrasing is not. CRF and BiLSTM-CRF are within noise of each
other; the CRF is the default because it is twice as fast and needs no PyTorch (the API image ships without it). A transformer
trained from random weights does much worse: without pretraining or the gazetteer features it
memorises template wording. Fine-tuning a pretrained Arabic model (CAMeLBERT, 109M parameters,
trained on a GPU, timed on the CPU like the others) recovers most of that gap, from 0.717 to 0.896
on the challenge set, but still trails the CRF by 4 points of F1 and 12 points of exact match while
being about 180× slower. Pretraining is no substitute for the gazetteer features here, so the CRF
stays the default.
Weakest CRF labels on the challenge set: DESCRIPTOR (0.76), CITY (0.80, 2 spans), UNIT (0.88).
Full per-label tables: [reports/parser/results.md](reports/parser/results.md).

### Resolution (error from the true building, CRF parses)

| Set | Method | Median error | ≤ 100 m | ≤ 150 m | ≤ 500 m |
|---|---|---|---|---|---|
| Challenge | District centre | 1,803 m | 1% | 1% | 4% |
| Challenge | Best landmark match | 299 m | 9% | 18% | 67% |
| Challenge | **Unwan** | **134 m** | **44%** | **55%** | **84%** |
| Challenge | Unwan with BiLSTM-CRF parses | 133 m | 45% | 57% | 85% |
| Challenge | Unwan with CAMeLBERT parses* | 134 m | 44% | 54% | 80% |
| Challenge | Unwan with gold parses | 112 m | 48% | 58% | 86% |
| Synthetic | District centre | 2,715 m | 0% | 0% | 4% |
| Synthetic | Best landmark match | 338 m | 9% | 17% | 54% |
| Synthetic | **Unwan** | **290 m** | **26%** | **33%** | **61%** |
| Synthetic | Unwan with CAMeLBERT parses* | 294 m | 25% | 33% | 60% |

\* The CAMeLBERT rows were measured before the matcher changes below (they need a GPU to train);
the other rows are current. Measured on the same code, CAMeLBERT's weaker parsing barely showed up
in location error: its challenge median was a little lower than the CRF's (134 m vs 141 m), and on
the synthetic set the two were equal. With 130 challenge addresses a
gap of a few percentage points is within noise, so this does not change the choice of parser.

The matcher was revised after testing 24 real place mentions from Arabic tweets
([IDRISI-DA](https://huggingface.co/datasets/rsuwaileh/IDRISI-DA)): numbers must agree ("مخرج 15"
is not exit 12), "م"/"ج" abbreviations expand, the type word (مستشفى، سفارة) and the name are scored
separately, and the 38 ring-road exits were added. That moved the CRF challenge median from 141 m
to 136 m and the synthetic one from 292 m to 290 m; the BiLSTM-CRF challenge median went the other
way (128 m to 133 m) while its ≤ 500 m share rose from 83% to 85%. Shifts this size on 130
addresses are noise-level; the real gain is on the kinds of mention the synthetic data never
contains. Details in [docs/design.md](docs/design.md#5-resolution-unwanresolve).

When no district is tagged, the resolver also checks whether a "street" starts with a district
name ("ام الحمام سابق البربري" is the district ام الحمام and the street سابق البربري; the CRF reads
it as one street). That fixed the two challenge addresses written this way (904 m → 41 m and
1,531 m → 59 m), taking the CRF challenge median from 136 m to 134 m.

By clue type (challenge, gold parses): *behind* 61 m median, *opposite* 53 m, *next to* 51 m,
*near* 196 m. On the synthetic set 37% of addresses name no landmark (a district, sometimes a
street); nothing can place those precisely, which is why its median is higher. The resolver
takes about 0.15 s per address on one CPU core.

### Districts Overture lacks

Overture names only 68 of Riyadh's districts, and both test sets above only name those. Unwan
also knows 97 more from OpenStreetMap. To measure them, `make new-districts` writes 739 addresses
for buildings in the 93 official districts that are not Overture districts (8 per district,
generator phrasing). It then resolves each one with and without the OpenStreetMap districts. The
error is measured to the building.

| Parses | Districts known | Median error | ≤ 150 m | ≤ 500 m | ≤ 1 km |
|---|---|---|---|---|---|
| CRF | Overture only | 2,990 m | 28% | 45% | 46% |
| CRF | **+ OpenStreetMap** | **221 m** | **41%** | **66%** | **73%** |
| Gold | Overture only | 4,175 m | 28% | 44% | 45% |
| Gold | + OpenStreetMap | 195 m | 43% | 70% | 77% |

Without them, a district Overture lacks either matches nothing or matches a similar-looking name
kilometres away. The 12 official districts OpenStreetMap also lacks (91 of the addresses) still
have a median error of about 11.6 km. Caveats: the district each building is in comes from the
official boundaries (GPL-2.0, downloaded locally, not committed). OpenStreetMap's Riyadh districts
follow those boundaries almost exactly (median overlap 0.99), so this shows what knowing the
districts people name is worth, not whether the boundaries are right. Adding them left every
challenge and synthetic address within a few metres of where it was. Full table:
[reports/new_districts/results.md](reports/new_districts/results.md).

### Confidence and clarification

| | Challenge | Synthetic |
|---|---|---|
| Expected calibration error | 0.110 | 0.062 |
| True point inside the 80% radius | 89% | 82% |
| Auto-dispatch the most confident 40% | 85% within 150 m | 66% within 150 m |
| Share where Unwan asks a question | 65% | 76% |
| Within 150 m: before → 1 question → 2 questions | 55% → 59% → 62% | 33% → 37% → 40% |

The calibrator is fit on validation districts; ECE is higher on the challenge set (distribution
shift), which is exactly what a real deployment would need to monitor.

### Delivery simulation (800 synthetic addresses, stated assumptions)

| Where the driver goes | First-attempt success | Found without a call | Failed / 1000 | Extra min / stop |
|---|---|---|---|---|
| District centre | 71.3% | 0.0% | 288 | 14.3 |
| Best landmark | 73.0% | 6.0% | 270 | 9.6 |
| Customer pin only | 89.9% | 64.2% | 101 | 3.7 |
| Unwan, text only | 76.9% | 21.4% | 231 | 7.8 |
| **Unwan + pin check** | **91.4%** | **69.6%** | **86** | **2.9** |

Text alone is far better than text-only geocoding, but a good pin beats text alone. The best
strategy uses both: trust the pin when it falls inside Unwan's radius, and fall back to the text
when the pin is stale. That cuts failed deliveries by 15% versus the pin alone. The simulation
assumes a pin error model (65% accurate, 25% stale, 10% missing), 70% of customers answering the
phone, and SAR unit costs; all are listed in
[reports/routing/results.md](reports/routing/results.md), together with one van-day replay per
scenario (normal, Ramadan, summer, Friday).

---

## Quick start

```bash
git clone https://github.com/rayan4qasem/unwan.git && cd unwan
uv sync --all-extras --group dev           # Python 3.11+

# The processed gazetteer, road graph, synthetic splits and trained models are in the repo, so this works at once:
uv run unwan resolve "حطين جنب ستاربكس، شقة 4"
uv run unwan serve                          # API docs at http://localhost:8000/docs
uv run streamlit run demo/app.py            # interactive map demo

# Rebuild everything from scratch (~40 min on 4 CPUs, half of it training):
make data gazetteer roads synth train eval simulate
make test lint typecheck
```

**Windows:** the same `uv` commands work in PowerShell (install uv with `winget install astral-sh.uv`).
`make` is not available there, so run the commands its targets list in the `Makefile`. On Windows `uv sync`
installs the CUDA build of PyTorch, so an NVIDIA GPU (RTX 20 series or newer, recent driver) is used for
fine-tuning: `uv run python -c "import torch; print(torch.cuda.get_device_name(0))"` should print its name.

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

# Fine-tune CAMeLBERT (needs huggingface.co; a GPU is used when present), then resolve with it
uv run python -m unwan.parse.hf_finetune --model CAMeL-Lab/bert-base-arabic-camelbert-mix --name camelbert --epochs 3
uv run python -m unwan.eval.run_resolver --parsers crf camelbert
```

No GPU? [Open the notebook in Colab](https://colab.research.google.com/github/rayan4qasem/unwan/blob/main/notebooks/camelbert_colab.ipynb): it runs the fine-tune and
both evaluations on a free Colab T4 in about 30 minutes.

---

## Project structure

```
src/unwan/
├── geo/         Overture reader, gazetteer, district territories, official boundaries (opt-in), spatial relations
├── text/        Arabic/Arabizi normalization with offset maps, lexicon, tokenizer
├── synth/       template generator, noise, dedup + district split, Claude rewriter
├── parse/       BIO tools, rules, CRF, BiLSTM-CRF, transformer, Claude parser, training
├── resolve/     fuzzy matching, evidence fusion, baselines
├── confidence/  calibration, clarifying questions
├── routing/     road graph, Saudi scenarios, VRPTW, failed-delivery simulation
├── api/         FastAPI app
├── eval/        parser metrics, end-to-end evaluation
├── real.py      real-address survey import, privacy masking, evaluation
├── service.py   the whole pipeline as one object
└── cli.py       `unwan` command
data/gold/       challenge set (checksummed)      docs/       design, domain, guidelines, model card
data/real/       protocol for real addresses       demo/       map demo, labelling tool
models/          CRF, BiLSTM-CRF, calibrator       notebooks/  CAMeLBERT fine-tune on Colab
reports/         every number in this README       deploy/     hosting the demo
```

## Tech stack

Python 3.13 · PyTorch · sklearn-crfsuite · scikit-learn · Hugging Face Transformers/Tokenizers ·
RapidFuzz · Shapely 2 · pyproj · PyArrow (Overture GeoParquet over HTTP) · SciPy (graphs) ·
OR-Tools · hijridate · FastAPI · Streamlit + pydeck · Anthropic SDK (Batches, structured outputs,
prompt caching) · uv · ruff · mypy · pytest + hypothesis · GitHub Actions · Docker

---

## Limitations (read these)

- **Map coverage.** Overture names 68 Riyadh neighbourhoods; OpenStreetMap adds 97 more (**الياسمين، النرجس، العليا، السليمانية** ...), 14 of them only as a point (a 1 km disc). 12 of the 150 official districts in the city box are in neither, so addresses there fall back to streets and landmarks. The added districts are used as clues only: the district Unwan *reports* for a point is still an Overture one. `make official` builds a local gazetteer with all official boundaries (GPL-2.0, not committed) ([design notes](docs/design.md#1-gazetteer-unwangeo)).
- **No real customer addresses.** Training data is synthetic and the challenge set was written by an AI. A test set written by real people is the most important next step; the protocol, form, importer, labelling tool and evaluation for it are ready in [data/real/](data/real/README.md).
- **Run-together names.** A district followed by a street with no comma ("ام الحمام سابق البربري") is often tagged as one street by the CRF. The resolver now splits it when the start of the "street" is a district name and the rest is a known street, but a district *after* the street, or a district name missing from the map, is still lost.
- **The challenge set is no longer untouched.** Its errors were used to find generator gaps (coordinated landmarks, units, postcodes, dropped "شارع"), so its numbers are somewhat optimistic. A fresh, human-written set is the honest test.
- **Not run in this build:** the Claude data generator and parser (no API key). It is implemented and unit-tested with mocks. CAMeLBERT fine-tuning was run separately on a local NVIDIA GPU (Windows); its checkpoint is not committed (`models/camelbert` is git-ignored).
- **Routing** uses class-based speeds and assumed hourly congestion, ignores one-way streets, and the simulation's costs are assumptions. Read the strategy *ordering*, not the SAR figures.

More in the [model card](docs/model_card.md).

## Data, licences and privacy

Map data © OpenStreetMap contributors and Overture Maps Foundation (ODbL / CDLA-Permissive-2.0);
derived databases in `data/processed/` are ODbL. Code is [MIT](LICENSE). Details:
[DATA_LICENSES.md](DATA_LICENSES.md). No real personal data is used anywhere, in line with
Saudi Arabia's PDPL.

## Author

**Rayan Alqasem**: CS graduate specializing in AI · [LinkedIn](https://www.linkedin.com/in/rayan-alqasem-)
