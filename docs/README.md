# Dokumentace projektu (`docs/`)

Tato složka obsahuje **interní podklady, návrhy, metodické poznámky a rozhodnutí** k diplomové práci *Small Language Models (SLM) na malých datech: statistická analýza výkonu a škálování* (Katedra statistiky a pravděpodobnosti, FIS VŠE v Praze).

> Externí akademické zdroje, výtažky z vědeckých článků, ověřená bibliografie (`references.bib`) a audit pravosti zdrojů jsou odděleny ve složce [`sources/`](../sources/README.md).

---

## Struktura složky `docs/`

### 1. Zadání, varianty a abstrakty (`docs/zadani/`)
| Soubor | Popis | Stav |
| :--- | :--- | :--- |
| [`puvodni_zadani_insis.md`](zadani/puvodni_zadani_insis.md) | Doslovný záznam schváleného zadání v systému InSIS (KSTP FIS VŠE) | Kanonický podklad |
| [`varianty_diplomove_prace_akademicke.md`](zadani/varianty_diplomove_prace_akademicke.md) | **Hlavní vědecká a technická specifikace** 3 variant diplomové práce (V1 Statistická hloubka, V2 Transformer vs. Mamba, V3 Muon vs. AdamW) včetně opravených metodických pravidel | **Aktuální referenční dokument** |
| [`varianty_diplomove_prace_manazerske_shrnuti.md`](zadani/varianty_diplomove_prace_manazerske_shrnuti.md) | Srozumitelné manažerské shrnutí všech 3 variant a argumentace k obhajobě | Aktuální shrnutí |
| [`evoluce_abstraktu_a_smeru.md`](zadani/evoluce_abstraktu_a_smeru.md) | Přehled historických návrhů abstraktů (CZ/EN, styl InSIS) a alternativních směrů z NotebookLM | Archiv návrhů |

### 2. Metodika, kritika a technické poznámky (`docs/metodika/`)
| Soubor | Popis | Poznámka |
| :--- | :--- | :--- |
| [`scaling_laws_methodology.md`](metodika/scaling_laws_methodology.md) | Základní metodika škálovacích zákonů (Kaplan/Chinchilla) a normalizace na BPC | Kódu odpovídající základ |
| [`toki_pona_grammar_rules.md`](metodika/toki_pona_grammar_rules.md) | Přehled syntaktických pravidel toki pona (*li*, *e*, *pi*, *la*) pro evaluační testy BLiMP | Podklad pro `src/evaluation/` |
| [`metodicky_plan_notebooklm.md`](metodika/metodicky_plan_notebooklm.md) | Rozsáhlý pracovní metodický plán z NotebookLM (faktorový experiment, Muon, vlastní forky `mamba-ssm`, BLiMP, SLURM/HF) | Pracovní návrh (s poznámkami k aktualizacím ve `varianty_diplomove_prace_akademicke.md`) |
| [`oponentni_kritika_a_rizika.md`](metodika/oponentni_kritika_a_rizika.md) | Přísná oponentní kritika návrhu (BPE slovník, MLA režie, `u_seed`, longitudinální epochy) **včetně faktické opravy k Mamba-3** | Důležitá kontrola rizik |
| [`audit_varianta2_sota_2026.md`](metodika/audit_varianta2_sota_2026.md) | **Hloubkový vědecký a metodický audit Varianty 2 (12/2026):** stav vědění (2020–2026), 6 kritických pastí (toki pona rámování, Muennighoff vs. U-křivka, iso-FLOP, čistý Python bez R, strop/délkové zkreslení BLiMP) a plán oprav | **Aktuální audit** |
| [`mamba3_implementace_a_hybridy.md`](metodika/mamba3_implementace_a_hybridy.md) | Technické poznámky k `state-spaces/mamba` (`modules/mamba3.py`, `bfloat16`, mikro-škála vs. 500M–2.8B hybrid s MLA) | Implementační reference |
| [`neparametricke_metody_4ST508.md`](metodika/neparametricke_metody_4ST508.md) | Propojení s předmětem 4ST508 (Friedman, Wilcoxon, exaktní binomický test, bootstrap vs. delta metoda, EDF/DKW, KDE/směsi, Kaplan–Meier) | Statistický doplněk / semestrální práce |
| [`overovani_teorie_a_infrastruktura.md`](metodika/overovani_teorie_a_infrastruktura.md) | Praktická rozhodnutí: ověřování matematických odvození (SymPy/NumPy vs. Lean 4) a rozdělení GitHub vs. Hugging Face | Workflow & infrastruktura |

### 3. Prezentace (`docs/prezentace/`)
| Soubor | Popis |
| :--- | :--- |
| [`prvni_prezentace_napadu_poznamky.md`](prezentace/prvni_prezentace_napadu_poznamky.md) | Struktura slajdů a poznámky řečníka pro seminární prezentaci tématu (doplňuje `slides/pavlik_seminar_uvod_tema.yaml`) |
