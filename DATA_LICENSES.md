# Data sources and licences

| Data | Source | Licence | Used for |
|---|---|---|---|
| Places, divisions, transportation segments, buildings (release 2026-11-18.0) | [Overture Maps Foundation](https://overturemaps.org) | Places: CDLA-Permissive-2.0. Divisions, transportation, buildings: ODbL-1.0 (they contain OpenStreetMap data) | Gazetteer, district territories, street names, road graph, building points |
| Numbered motorway exits (`highway=motorway_junction` with `ref`, downloaded 2026-12-19) | [OpenStreetMap](https://www.openstreetmap.org) via the Overpass API | ODbL-1.0 | `exits.parquet`: exit points ("مخرج 15") added to the landmarks |
| District areas Overture lacks (`place` = neighbourhood, suburb or quarter; downloaded 2026-12-19) | [OpenStreetMap](https://www.openstreetmap.org) via the Overpass API | ODbL-1.0 | `districts_osm.parquet`: 97 more districts (الياسمين، النرجس، العليا ...), matched by name |
| *Optional, not committed:* official district boundaries (`make official`; `make new-districts` uses them as test truth) | [homaily/Saudi-Arabia-Regions-Cities-and-Districts](https://github.com/homaily/Saudi-Arabia-Regions-Cities-and-Districts), collected from maps.address.gov.sa | GPL-2.0 | A local gazetteer in `data/official/` (git-ignored); the build refuses to write it into `data/processed/` |

Attribution: © OpenStreetMap contributors, © Overture Maps Foundation.

ODbL is share-alike for *databases*. The derived files in `data/processed/` (gazetteer parquet,
lexicons, road graph) are derived databases and are released under ODbL-1.0. The code is MIT
(see `LICENSE`).

The synthetic addresses in `data/processed/*/synth/` and the challenge set in `data/gold/` contain
no personal data: every address was generated or written for a building point taken from the map,
never from a real customer.
