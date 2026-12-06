# Dokumentace projektu (`docs/`)

Tato složka obsahuje **aktuální závaznou specifikaci, vědecký audit, metodické pokyny a kanonický záznam zadání** k diplomové práci *Small Language Models (SLM) na malých datech: statistická analýza výkonu a škálování* (KSTP FIS VŠE v Praze, psáno v **angličtině**, realizováno čistě v **Pythonu**).

> **Pro agenty a spolupracovníky:** Začněte souborem [`zadani/specifikace_diplomove_prace.md`](zadani/specifikace_diplomove_prace.md) – jde o jediný závazný zdroj pravdy (*Single Source of Truth*) pro zvolenou **Variantu 2 (Transformer vs. Mamba-3)**. Externí literatura a BibTeX jsou v [`sources/`](../sources/README.md).

---

## Struktura složky `docs/`

### 1. Zadání a závazná specifikace (`docs/zadani/`)
| Soubor | Popis | Stav |
| :--- | :--- | :--- |
| [`specifikace_diplomove_prace.md`](zadani/specifikace_diplomove_prace.md) | **Jednotná závazná specifikace diplomové práce** (Transformer vs. Mamba-3 na toki pona, hypotézy H1–H3 + výzkumná otázka, 100 % čistý Python stack, pravidla férovosti, angličtina + LaTeX FIS VŠE) | **Aktuální závazný podklad** |
| [`puvodni_zadani_insis.md`](zadani/puvodni_zadani_insis.md) | Doslovný záznam schváleného zadání v systému InSIS (KSTP FIS VŠE) | Kanonický historický podklad |

### 2. Audit, metodika a technické podklady (`docs/metodika/`)
| Soubor | Popis | Stav |
| :--- | :--- | :--- |
| [`audit_varianta2_sota_2026.md`](metodika/audit_varianta2_sota_2026.md) | **Hloubkový vědecký a metodický audit (12/2026):** stav vědění (2020–2026), 6 odhalených metodických pastí, opravy pro čistý Python, pilotní nálezy z 4ST508 a akční plán oprav kódu | **Aktuální audit** |
| [`mamba3_implementace.md`](metodika/mamba3_implementace.md) | Technická reference `state-spaces/mamba` (`Mamba3`, `bfloat16`, párování $N_{\text{non-emb}}$, mikro-škála) | Aktuální implementace |
| [`toki_pona_grammar_rules.md`](metodika/toki_pona_grammar_rules.md) | Pravidla syntaxe toki pona (*li*, *e*, *pi*, *la*) a pravidla pro délkově normalizované skórování $\Delta_{\text{char}}$ v `src/evaluation/` | Aktuální reference |
| [`neparametricke_metody_4ST508.md`](metodika/neparametricke_metody_4ST508.md) | Přenos empirických nálezů, neparametrických metod (kvantilová regrese, dvoucestný bootstrap, Wilcoxon, splin) a čistšího kódu ze semestrálky `neparametricke_metody` | Aktuální shrnutí |
| [`overovani_teorie_a_infrastruktura.md`](metodika/overovani_teorie_a_infrastruktura.md) | Workflow ověřování odvození (`SymPy`/`NumPy`) a rozdělení GitHub vs. Hugging Face | Aktuální workflow |
| [`oponentni_kritika_a_rizika.md`](metodika/oponentni_kritika_a_rizika.md) | Raná oponentní kritika, faktické erratum k Mamba-3 (`arXiv:2603.15569`) a odhad GPU hodin na L4 | Historický záznam (vyřešeno) |
