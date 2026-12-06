# Výtažky z literatury: Lingvistická evaluace (BLiMP), umělé jazyky a nízkozdrojová adaptace

> **Téma:** Syntaktické minimální páry (BLiMP), jazyk toki pona a umělé jazyky (*conlangs*) jako experimentální testbedy, nízkozdrojové a doménově adaptované malé jazykové modely.  
> **BibTeX klíče:** `warstadt2020blimp`, `lang2014toki`, `eldan2023tinystories`, `alper2026conlangcrafter`, `wang2025aicentric`, `imani2023glot500`, `parmar2024reuse`, `xie2023efficient`, `faroz2025domain`, `touchent2026clmdetour`.

---

## 1. Lingvistická evaluace a minimalistické / umělé jazyky

### Warstadt et al. (2020) – *BLiMP: The Benchmark of Linguistic Minimal Pairs for English* (`warstadt2020blimp`)
* **Identifikátor:** TACL 8 (2020), s. 377–392; `arXiv:1912.00582`; GitHub: `github.com/alexwarstadt/blimp`
* **Metodika:** 67 gramatických sad po 1 000 **minimálních párech** (celkem 67 000 párů vět lišících se v jediném syntaktickém/morfologickém/sémantickém rysu; lidská shoda 96,4 %). Model uspěje bez jakéhokoliv finetuningu (*zero-shot*), pokud přiřadí gramaticky správné větě vyšší pravděpodobnost než negramatické: $P(S^+) > P(S^-)$.
* **Význam pro `DP_SLM`:** Přímý metodický vzor pro **2. pilíř evaluace (`src/evaluation/grammar_generator.py`, `grammar_suite.py`)** – automaticky generovaná sada 447 minimálních párů **BLiMP-Toki Pona** pokrývající částice *li*, *e*, *pi*, *la*, slovosled modifikátorů a lexikální validitu, vyhodnocovaná položkovým GLMM.

### Sonja Lang (2014) – *Toki Pona: The Language of Good* (`lang2014toki`)
* **Typ:** Kanonická gramatická a lexikální příručka (*pu*, ~120 jádrových slov; pozdější slovník *ku suli* ~137 slov).
* **Význam pro `DP_SLM`:** Definuje přísně analytickou SVO syntax bez morfologické flexe a přesná pravidla gramatických částic (*li*, *e*, *pi*, *la*) použitá pro konstrukci testů v `docs/metodika/toki_pona_grammar_rules.md`.

### Eldan & Li (2023) – *TinyStories* (`eldan2023tinystories`)
* **Identifikátor:** `arXiv:2305.07759`
* **Klíčový poznatek:** Syntetický korpus jednoduchých anglických pohádek prokazuje, že i velmi malé Transformery (< 10M parametrů) dokážou generovat koherentní a gramaticky správný text v zúžené lexikální doméně.
* **Kontrast s `DP_SLM`:** TinyStories stále operuje nad anglickým BPE slovníkem (tisíce až desítky tisíc tokenů), takže neumožňuje čisté srovnání `CHAR` vs. `BPE` vs. `WORD` bez masivního podílu embeddingů – na rozdíl od toki pona.

### Alper, Yanuka, Giryes & Beguš (2026) – *ConlangCrafter* (`alper2026conlangcrafter`)
* **Identifikátor:** ACL 2026 Long Papers (`aclanthology.org/2026.acl-long.422/`, Tel Aviv Univ., CMU, UC Berkeley)
* **Princip:** Vícekroková LLM pipeline rozkládající návrh umělého jazyka (*conlang*) na modulární lingvistické vrstvy (fonologie, morfologie, syntax, lexikon, překlad).
* **Význam pro `DP_SLM`:** Dokládá rostoucí akademický zájem špičkových NLP konferencí (ACL 2026) o umělé/konstruované jazyky jako výzkumný nástroj pro zkoumání metalingvistických schopností modelů.

### Wang & Wen (2025) – *Building a Unified AI-Centric Language System* (`wang2025aicentric`)
* **Identifikátor:** `arXiv:2502.04488` (Harvard, Univ. of Sydney)
* **Princip:** Analyzuje neefektivitu přirozených jazyků (mnohoznačnost, nepravidelnosti, tokenizační režie) v Transformerových architekturách a inspiruje se umělými jazyky (Esperanto, Lojban) při návrhu kompaktního jazykového rámce pro AI.

---

## 2. Nízkozdrojové jazyky a doménově adaptovaný pre-training

### Imani et al. (2023) – *Glot500: Scaling Multilingual Corpora and LMs to 500 Languages* (`imani2023glot500`)
* **Identifikátor:** ACL 2023 Long Papers (`aclanthology.org/2023.acl-long.61/`, LMU Munich)
* **Klíčový poznatek:** Horizontální škálování na 511 převážně nízkozdrojových jazyků ukazuje, jak kriticky omezená velikost korpusu a sdílená tokenizace limitují reprezentaci nízkozdrojových jazyků.

### Parmar et al. / NVIDIA (2024) – *Reuse, Don't Retrain* (`parmar2024reuse`) & Xie et al. (2023) (`xie2023efficient`) & Faroz (2025) (`faroz2025domain`)
* **Identifikátory:** `arXiv:2407.07263` (NVIDIA), `arXiv:2311.08545` (Amazon – FinPythia-6.9B), `arXiv:2504.09687` (SLM educational domain CPT).
* **Společné poznatky:** Doménové pokračování v pre-trainingu (*Continued Pre-Training*, CPT) vyžaduje pečlivé řízení datové směsi, deduplikace a rozvrhu rychlosti učení, aby se zabránilo katastrofickému zapomínání a maximalizovala tokenová efektivita u malých i středních modelů.

### Touchent et al. (2026) – *A Causal Language Modeling Detour Improves Encoder Continued Pretraining* (`touchent2026clmdetour`)
* **Identifikátor:** `arXiv:2605.12438`
* **Klíčový poznatek:** Dočasné přepnutí trénovacího cíle z Masked LM na Causal LM (*CLM detour*) před krátkým MLM útlumem zlepšuje výkon enkodérů (ModernBERT) v biomedicínských doménách díky hustšímu superviznímu signálu CLM na každý token.
