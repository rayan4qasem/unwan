# Annotation guidelines

Used for the challenge set (`data/gold/`) and for any future human-labelled data.

## Labels

| Label | Covers | Examples |
|---|---|---|
| CITY | city name | الرياض، Riyadh |
| DISTRICT | district name **with** its head word if present | حي النرجس، النرجس، Al Malqa district |
| STREET | street name **with** its head word | شارع الثمامة، طريق الملك فهد، Anas bin Malik Rd |
| LANDMARK | a named place or brand, with its category word | بنده، مسجد الراجحي، صيدلية النهدي، Starbucks |
| SPATIAL_REL | the relation word(s) | ورا، خلف، مقابل، جنب، بعد، قبل، قريب من، behind, opposite |
| ORDINAL | position words | الثاني، ثالث، 2nd |
| SIDE | side words | يمين، يسار، على اليمين، left |
| BUILDING_NO | building number with its head | عمارة 12، مبنى ٤، building 7 |
| UNIT | floor / apartment / villa number | الدور الثاني، شقة 4، flat 3 |
| SHORT_CODE | National Address short code | RHMA1234 |
| POSTCODE | postal code, with ص ب / zip if present | 12345، ص ب 14321 |
| DESCRIPTOR | what the place looks like | باب أسود، فيلا بيضاء، عمارة جديدة |
| INSTRUCTION | instructions to the driver | اتصل اذا وصلت، call me |

## Rules

1. Spans never start or end with whitespace or separators (`, ; - / | . :`).
2. Proclitics attached to a word stay outside the span where the tokenizer splits them
   (`وبنده` → `و` + `[بنده]`), so mark the host word only.
3. "حي" / "شارع" / "طريق" belong to the DISTRICT / STREET span; "في" / "على" do not.
4. A landmark's category word is part of it when it is part of the name people use
   (`[مسجد الراجحي]`), and alone it is not a landmark (`مسجد` with no name stays O).
5. Multi-word relations are one span (`[بالقرب من]`, `[next to]`).
6. Each clue is RELATION → LANDMARK in reading order; an ORDINAL/SIDE after it refines the same clue.
7. When unsure, leave it O and write a note; consistency matters more than coverage.

Inline markup used in `challenge_raw.txt`: `[text](LABEL)`, and `[text](LANDMARK:k)` to link a
landmark mention to entry *k* of the context so its location can be checked.
