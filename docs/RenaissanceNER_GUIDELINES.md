# RenaissanceNER — annotation guidelines (v1.0)

Scope: named entities in Renaissance/early-modern printed and manuscript-derived editions (1400–1650), multilingual (de, la, fr, en, it, es). Texts are **human-edited editions** (TEI), not OCR: errors come from orthographic variation (long s ⟨ſ⟩, ligatures, case), typographic abbreviations (ꝛ, ꝑ), editorial marks, and genre variation — not OCR noise.

## 1. Coarse labels (primary task)

- `pers` — persons (real or mythological), including single first names and family names when used referentially (e.g. "Orsini", "Michele").
- `loc` — places (settlements, regions, countries, buildings used as places).
- Everything else is `O` — in particular: organisations, works, events, dates, and **editorial apparatus** (publisher names like "Manuzio", printing-place lines, "REGINA" in all-caps running heads) are NOT annotated.

## 2. Fine labels (secondary, NE-FINE-LIT)

TEI subtypes kept when present: `persName`, `rs@person`, `rs@person_nobility`, `rs@person_royalty`, `rs@person_gentry`, `rs@person_commoner`, `rs@person_male`, `rs@person_female`, `rs@person_statusother`, `placeName`, `rs@place`, `rs@place_pa_settlement`, `rs@place_county`, `rs@place_f_residence`, `rs@place_f_playhouse`.

## 3. Boundaries

- Spans are token spans (start inclusive, end exclusive) over the stored tokenization.
- **Particles and multi-word names**: include particles when they are part of the name as used ("de Soliers", "Nizza di Provenza") — annotate the full referring expression.
- **accept-alt**: a gold span with a long form (title or generic word in front of the core, e.g. "Mons. re de Soliers") may be matched by the core or the long form at evaluation.
- **trim**: trailing/leading punctuation-only tokens of a span (e.g. "Aristotelis .") may be excluded when matching (trim mode).
- Apostrophes split by the tokenizer ("Thoma '") belong to the same span.
- Editorial brackets inside a name ("Francesch [e]tto Cibo") are part of the span.
- Nested entities: not annotated at coarse level.

## 4. Protocol

1. Automatic proposals (encoders + LLM agents) — never used alone.
2. Expert line-by-line review; adjudication by the senior annotator.
3. Double independent annotation on a 10% stratified sample (by language/edition/century) → IAA: Cohen's kappa on token IOB + span-level F1 between annotators, published in the manifest.
4. Passage selection rules (from `ner3_dev3_build.py`): 120–200 words, ≥ 8 capitalised words, ≤ 10% digits, diplomatic reading kept, hyphens rejoined, detached drop capitals repaired.
