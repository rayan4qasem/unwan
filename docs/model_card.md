# Model card: Unwan address parser and resolver

## Intended use

Turning free-text delivery addresses written by customers in Riyadh (Arabic, English, Arabizi,
mixed) into a point with an uncertainty radius and a calibrated confidence, to decide whether a
parcel can be dispatched as is, needs one clarifying question, or needs a call. It is a portfolio
and research project, not a production system.

## Not intended for

* Cities other than Riyadh without rebuilding the gazetteer (the code is city-agnostic; only the
  Riyadh extract was built and evaluated).
* Identifying or locating people. It resolves addresses that customers give voluntarily for delivery.
* Legal or emergency addressing. The Saudi National Address is the authoritative system.

## Components

| Component | Type | Size | Trained on |
|---|---|---|---|
| CRF tagger | linear-chain CRF | 0.5 MB | 26,713 synthetic addresses (48 districts) |
| BiLSTM-CRF tagger | word + char-CNN BiLSTM, CRF head | 6 MB | same |
| Transformer tagger | 4-layer BERT from scratch (not shipped: challenge F1 0.72) | 17 MB | same |
| Resolver | probabilistic fusion, no trained weights | – | geometry from Overture Maps |
| Calibrator | logistic regression, 11 features | <10 kB | resolver outputs on validation districts |

## Data

Synthetic, generated from Overture Maps places/streets/buildings in Riyadh (see `docs/design.md`
§3), split **by district** so test districts are unseen. A 130-address challenge set was written
as free-form prose for building points in validation/test districts. **It was written by an AI
assistant, not by Saudi customers**, so it measures robustness to wording the generator
never produced, not real-world accuracy. A human-written test set is the most important next step.

## Evaluation

See `reports/parser/results.md`, `reports/resolver/results.md`, `reports/routing/results.md`, and
the summary in the README. Main metrics: span micro-F1 and exact match (parsing); median error,
accuracy within 100/150/500 m, share of true points inside the 80% radius (resolution); ECE and
coverage at fixed accuracy (confidence).

## Known limitations

* **Map coverage.** Overture has 68 named Riyadh neighbourhoods and OpenStreetMap adds 97 (12 of the
  150 official districts in the city box are in neither); places
  coverage is uneven; a brand branch missing from the map cannot be found ("behind Panda" in a
  district with no Panda in the data gives a wide, low-confidence answer, by design).
* **Synthetic training text.** Real customers write things no template anticipated. The challenge
  set shows the drop (parser F1 on it is several points below the synthetic test).
* **Relation geometry is approximate.** "Behind" and "opposite" depend on frontage streets
  inferred from the nearest named street.
* **Routing assumptions.** Speeds by road class and hour-of-day multipliers are assumptions, not
  measured traffic; one-way streets are ignored.
* **Simulation.** Failure, phone-answer and cost parameters are stated assumptions; the relative
  ordering of strategies is the result, not the absolute SAR figures.

## Ethics and privacy

No real customer data is used anywhere. Generated text never contains names or phone numbers. The
LLM generator and parser send only synthetic addresses to the API.
