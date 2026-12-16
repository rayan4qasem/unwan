# Real addresses: collection protocol

Every number in the main README comes from synthetic addresses or from a challenge set written by
an AI assistant. This folder is for the missing piece: addresses written by real people, the way
they would text them to a delivery driver.

## Privacy first (PDPL)

- People describe how to reach a **public place they know** (a mosque, school, shop, clinic,
  park, office), **never their home** or anyone else's.
- The form asks for no name, phone number, email or ID. An optional nickname is only used to
  count distinct people; the importer stores a one-way hash of it, never the nickname.
- Phone numbers and emails typed into the address are masked on import (`<phone>`, `<email>`).
  Every row is still read by a person before anything is published.
- Raw exports and work in progress live in `data/real/private/`, which git ignores. Publish only
  the reviewed file, and only if the consent text below was shown.

## Who and how many

- **150+ addresses from 30+ people**, at most about 5 from one person, all inside Riyadh.
- Mix on purpose: Arabic, English and Arabizi writers; men and women; different ages; people from
  many districts; delivery drivers and shop staff if you know any (they read addresses all day).
- Share the form in family and university groups. Say what it is for in one line; do not show
  examples of "good" answers, which would make people copy their style.

## The Google Form (copy and paste)

Create a form at forms.google.com. Keep the numbers at the start of each question title: the
importer finds the columns by them. Settings: do not collect email addresses.

**Title:** ساعدنا نفهم كيف نكتب العناوين في الرياض / How do people in Riyadh write addresses?

**Description:**
> مشروع بحثي مفتوح المصدر يعلّم الحاسب فهم العناوين كما نكتبها فعلاً للمندوب. اختر مكاناً عاماً
> تعرفه في الرياض (مسجد، مدرسة، محل، مستوصف، حديقة) — وليس بيتك — واكتب وصف الوصول إليه كما
> ترسله في الواتساب. لا نطلب اسمك أو رقمك. يمكنك تعبئة النموذج أكثر من مرة لأماكن مختلفة (حتى 5).
>
> An open-source research project that teaches a computer to understand addresses the way we
> really write them for drivers. Pick a public place you know in Riyadh (a mosque, school, shop,
> clinic, park), not your home, and describe how to get there as you would on WhatsApp. We do not
> ask for your name or number. You can fill the form again for other places (up to 5).

**1. الموافقة / Consent** (required, single checkbox):
> أوافق على نشر ما أكتبه هنا (بدون أي بيانات شخصية) كبيانات مفتوحة لأغراض البحث تحت رخصة
> CC BY 4.0، وعمري 18 سنة أو أكثر.
> I agree that what I write here (without any personal data) may be published as open research
> data under CC BY 4.0, and I am 18 or older.

**2. العنوان كما ترسله للمندوب / The address as you would text it to a driver** (required,
paragraph):
> اكتب بطريقتك المعتادة، بالعربي أو الإنجليزي أو "عربيزي". لا تكتب رقم جوال أو اسم شخص.
> Write it your usual way, in Arabic, English or Arabizi. Do not include a phone number or a
> person's name.

**3. موقع المكان / Where the place is** (required, short answer):
> افتح خرائط Google، اضغط مطولاً على المكان، وانسخ الإحداثيات (مثل 24.7113, 46.6740) أو رابط
> المشاركة.
> Open Google Maps, long-press the place, and copy the coordinates (like 24.7113, 46.6740) or the
> share link.

**4. نوع المكان / Kind of place** (dropdown): مسجد / Mosque · مدرسة أو جامعة / School or
university · محل أو سوق / Shop or market · مطعم أو مقهى / Restaurant or café · مستشفى أو مستوصف
/ Hospital or clinic · حديقة / Park · مكتب أو جهة حكومية / Office · أخرى / Other

**5. اسم مستعار (اختياري) / Nickname (optional)** (short answer):
> فقط لنعرف كم شخصاً شارك؛ لا يُنشر ولا يُحفظ. Only to count how many people took part; never
> stored or published.

## From responses to results

```bash
# 1. Google Forms > Responses > Download (.csv), then:
uv run python -m unwan.real import ~/Downloads/responses.csv --expand   # --expand follows short links
#    -> data/real/private/riyadh.jsonl (pre-labelled by the CRF) and rejected.csv (with reasons)

# 2. Check every span, about 30 seconds an address (docs/annotation_guidelines.md):
uv run streamlit run demo/label.py

# 3. Results, side by side with the challenge set:
uv run python -m unwan.real eval        # -> reports/real/results.md
```

Importing again after more responses arrive keeps every label already made.

## Before publishing the set

1. Every row is verified or rejected in the labelling tool.
2. Someone other than the labeller reads every text once more for personal data.
3. Copy the file to `data/real/riyadh_v1.jsonl`, add its checksum to `data/gold/CHECKSUMS.sha256`,
   and freeze it like the challenge set: never edit it after results are reported on it.
4. Say in the main README how many people, which scripts, and how the places were chosen.

## Limits to state with the results

- Public places only: home addresses (apartments, villas in residential streets) are probably
  harder, because fewer landmarks are named near them.
- Volunteers from one social circle write alike; report the number of distinct people.
- The location is where the respondent says the place is; a few will be wrong. Reject rows whose
  point clearly does not match the text.
