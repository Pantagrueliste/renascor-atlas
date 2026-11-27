# RenaissanceNER — benchmark NER multilingue pour les documents de la Renaissance (v1.0)

**Statut** : spec v1.0 (2026-11-08). Données : gold Renascor atlas (dev3 + testv2), filtrées 1400–1650.
**Objectif** : premier benchmark publié de NER (LOC/PER) sur documents imprimés/manuscrits de la période 1400–1650, multilingue (de, la, fr, en, it, es), évaluable avec le scorer HIPE officiel.

## 1. Périmètre et sources

- Documents issus des collections de l'atlas Renascor (éditions numérisées, correspondance, traités), métadonnée `year` ∈ [1400, 1650].
- Langues : de, la, fr, en (testv2) + it, es (dev3). La v2 du benchmark complétera le couple de langues manquant par une annotation fraîche (voir §6).
- Licences d'origine conservées par document (`licence` : CC-BY-4.0, CC-BY-SA-4.0, CC-BY-unversioned, CC-BY-NC-SA-4.0). Les documents **NC-SA sont exclus du release public** (fichier séparé, §8).

## 2. Schéma d'annotation

- **Coarse** (tâche principale) : `pers`, `loc` — notation IOB, compatible HIPE (B-/I- en minuscules dans les TSV).
- **Fine** (tâche secondaire, quand présent) : sous-types TEI (`persName`, `rs@person`, `rs@person_nobility`, `placeName`, `rs@place`, `rs@place_pa_settlement`, …) exportés en `NE-FINE-LIT`.
- Règles de passage (héritées de `ner3_dev3_build.py`) : 120–200 mots, ≥ 8 mots capitalisés, ≤ 10 % de chiffres, lecture diplomatique conservée, traits d'union recollés, lettrines réparées.
- Règles de frontières : accept-alt (forme longue avec titre/mot générique devant le noyau = même entité que le noyau) ; spans en coordonnées de tokens (début inclus, fin exclus).

## 3. Splits

| split | source | usage |
|---|---|---|
| `dev` | dev3 gold (358 passages ; it/la/es ; 85 % dans 1400–1650) | sélection de modèles, seuils |
| `test` | testv2 gold filtré 1400–1650 (8 803 passages ; de/la/fr/en) | évaluation finale, jamais vu à l'entraînement |

Aucun document du benchmark ne doit apparaître dans un mix d'entraînement (vérifié par shingles, §5).

## 4. Protocole d'annotation (rigueur)

1. Propositions automatiques (encodeurs R3 + agents LLM) — jamais utilisées seules.
2. Revue experte ligne par ligne (owner), adjudication des désaccords.
3. **Double annotation indépendante sur 10 % des documents** (échantillon stratifié par langue/édition/siècle) → IAA rapporté : kappa de Cohen sur les tokens IOB + F1 span-level entre annotateurs, publié dans le manifest.
4. Guidelines écrites (frontières, alt, entités emboîtées exclues du coarse, NIL/non-annotables → `O`).

## 5. Politique anti-fuite

- Vérification par shingles de 8 mots (normalisation identique à `ner_audit_leak.py`) contre l'union de **tous** les mixes d'entraînement : `data_v1/train.jsonl`, `train_v21/data/train_nomap.jsonl`, `train_mono/data/ours_*.jsonl`, `aug_*.jsonl`, `hist_gold/train.jsonl`, `modern_silver/train.jsonl`, `silver/final/silver_balanced_*.jsonl`, `silver_reserve_*.jsonl`.
- Exclusion d'un document si doublon exact ou ≥ 50 % de shingles retrouvés. Rapport : `benchmark_ren/leak/leak_ren.json` + par-record.
- Le test final n'a servi à aucune décision de modeling (dev3 seul a servi à la sélection).

## 6. Annotation fraîche (v2)

Pour équilibrer les langues (dev3 manque de/fr ; testv2 manque d'it/es) : échantillonner 300–500 documents 1400–1650 dans les collections sous-représentées, suivre le protocole §4 (propositions + revue + double annotation 10 %), puis les ajouter comme split `test-v2` (ou rééquilibrer dev/test).

## 7. Métriques et scorer

- Primaire : **micro F1 strict** (span exacte) par type (pers, loc) et micro global, sur `test`.
- Secondaires : trim (frontières après suppression des ponctuations de bord), overlap (chevauchement 1-pour-1), par langue.
- Intervalle de confiance : bootstrap 1000 tirages sur les documents, seed fixe (20261024).
- **Scorer officiel** : HIPE-scorer (`pip install hipe-scorer` / `hipe-eval/HIPE-scorer`) sur les TSV exportés (coarse strict/fuzzy × literal) — compatibilité totale grâce au format §8.
- Scorer interne de secours : `ner3_extcmp_score_pub.py` sur le jsonl.

## 8. Format de release

```
RenaissanceNER-v1.0/
  data/v1.0/<lang>/RenaissanceNER-v1.0-<split>-<lang>.tsv   # IOB HIPE v2.1 (header + blocs # metadata + tokens)
  data/v1.0/jsonl/<split>-<lang>.jsonl                      # format interne (tokens, spans, métadonnées)
  manifest.json          # counts, spans, licences, sha256, leak report, IAA, métriques de référence
  GUIDELINES.md          # règles d'annotation (frontières, accept-alt, fine)
  README.md              # splits, licences, scorer, citation
  leaderboard/           # résultats des baselines (v1.0)
  nc_sa/                 # documents CC-BY-NC-SA (non redistribuables librement)
```

## 9. Baselines publiées (v1.0)

Fine-tunés Renascor : v22_rembert, v22_mmbert, v23_xlmr_xl, v23_eurobert_2p1b, v23_eurobert_610m, v22_la_mediberta.
Off-the-shelf : flair hipe2022 fr/de, impresso mmBERT, GLiNER2.5.
Métriques : §7, sur `test` 1400–1650.

## 10. Versioning et citation

- v1.0 = release initial (dev3 + testv2 filtré). Toute modification passe par v1.1, v2.0… avec changelog.
- Citation : à définir avec l'équipe (article atlas Renascor).
