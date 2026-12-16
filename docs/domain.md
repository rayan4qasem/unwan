# Domain notes: why Saudi addresses are hard

* **The national address exists but is not what customers type.** Saudi Post's National Address
  (building number, street, district, postcode, additional number, and the 8-character short
  address such as `RHMA1234`) covers most buildings, yet checkout forms and WhatsApp messages are
  dominated by descriptions: district + street + "behind/opposite the landmark".
* **Landmarks carry the information.** Supermarkets (Panda, Othaim, Tamimi, Danube), pharmacies
  (Nahdi, Al-Dawaa), petrol stations (Aldrees, SASCO), mosques and schools. Many brands have
  dozens of branches in one city, so "behind Panda" is only useful together with the district.
* **Relations are directional.** "ورا" (behind) means the street behind the shop's frontage, not
  any point within 200 m. "مقابل" (opposite) means across the street the shop faces. "بعد" (after)
  assumes a direction of travel along that street. The resolver models each one geometrically.
* **Dialect and script mixing.** Najdi (ورا، يم، جنب)، Hijazi (جمب، قصاد), Modern Standard
  Arabic (خلف، مقابل), English with phonetic spellings ("Al Malga", "Olaya"), and Arabizi
  ("wara tamimi", "7ay el yasmeen").
* **Orthographic noise.** أ/إ/آ/ا, ى/ي, ة/ه, Eastern digits (١٢٣), tatweel, missing spaces
  after و/ب, stretched letters, emoji.
* **Pins are not a fix.** Customers often share a pin from where they are when ordering (office,
  car), an old saved location, or none at all. The simulation treats the pin as noisy evidence.
* **Time matters for delivery.** Ramadan moves activity to the night and creates a severe
  pre-iftar rush; Friday prayer closes the city around midday; summer heat makes midday walking
  deliveries unsafe.
* **Privacy.** The Personal Data Protection Law (PDPL) applies to customer addresses. This project
  uses no real customer data: every address is generated from map features or written for a map
  point.
