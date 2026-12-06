# Výtažky z literatury: Škálovací zákony a datově omezený režim

> **Téma:** Teoretické a empirické zákony škálování jazykových modelů (2020–2026), více-epochové opakování dat ($D_{\text{eff}}$), kvalita dat a syntetické škálování.  
> **BibTeX klíče:** `kaplan2020scaling`, `hoffmann2022training`, `muennighoff2023scaling`, `chang2024parameter`, `wang2024scalingarch`, `kiyomaru2026synthetic`, `longpre2025atlas`, `hagele2024wsd`.

---

## 1. Fundamentální zákony škálování (1-epochový režim)

### Kaplan et al. (2020) – *Scaling Laws for Neural Language Models* (`kaplan2020scaling`)
* **Identifikátor:** `arXiv:2001.08361`
* **Klíčový poznatek:** Testovací křížová entropie autoregresivních Transformerů vykazuje hladký mocninný pokles vůči počtu ne-embeddingových parametrů $N$, velikosti datasetu $D$ a výpočetnímu rozpočtu $C$ napříč řády velikosti.
* **Omezení:** Předpokládal neomezený přísun unikátních dat (1 epocha, $R = 1$), pevně daný BPE tokenizér a doporučoval rychlejší růst $N$ než $D$ (později korigováno Chinchillou).

### Hoffmann et al. (2022) – *Training Compute-Optimal Large Language Models (Chinchilla)* (`hoffmann2022training`)
* **Identifikátor:** `arXiv:2203.15556`
* **Parametrický škálovací zákon:**
  $$\mathcal{L}(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$
  kde $E$ je ireducibilní entropie jazyka, $A, B > 0$ a $\alpha, \beta > 0$ jsou empirické konstanty/exponenty.
* **Hlavní výsledek:** Při pevném výpočetním rozpočtu $C \approx 6ND$ by se parametry $N$ i počet tokenů $D$ měly škálovat přibližně proporcionálně ($D/N \approx 20$ tokenů na parametr pro anglický BPE tokenizér).
* **Význam pro `DP_SLM`:** Slouží jako referenční model pro nelineární regresi BPC v `src/evaluation/stats.py` a jako teoretický kontrast k režimu, kde je $D$ pevně omezeno a data se opakují.

### Hägele et al. (2024) – *Scaling Laws Beyond Fixed Training Durations (WSD)* (`hagele2024wsd`)
* **Identifikátor:** `arXiv:2405.18392`
* **Klíčový poznatek:** Klasický kosinový pokles rychlosti učení (*cosine decay*) váže každou evaluaci na předem fixní horizont tréninku. Rozvrh **WSD (Warmup–Stable–Decay)** umožňuje trénovat jednu stabilní trajektorii a z vybraných bodů rozpočtu odvětvovat krátké fáze útlumu (*decay*), čímž dramaticky zlevňuje empirické měření škálovacích křivek při zachování férové konvergence.
* **Význam pro `DP_SLM`:** Metodický základ pro měření checkpointů napříč epochami v `docs/zadani/varianty_diplomove_prace_akademicke.md` (kap. 4.3).

---

## 2. Datově omezený režim (*Data-Constrained Scaling*) a opakování dat

### Muennighoff et al. (2023) – *Scaling Data-Constrained Language Models* (`muennighoff2023scaling`)
* **Identifikátor:** NeurIPS 2023, `arXiv:2305.16264`
* **Rozsah experimentu:** Přes 400 trénovacích běhů (až do 9B parametrů a 900B tokenů) při opakování unikátního korpusu.
* **Hlavní výsledky:**
  * Opakování unikátních dat až do ~4 epoch přináší téměř srovnatelný pokles ztráty jako nová unikátní data.
  * Při vyšším počtu opakování klesá mezní užitek opakovaných tokenů exponenciálně k nule a model přechází do přefitování (přechod za kritickou hranici $R_{\text{crit}}$).
* **Modifikovaný škálovací zákon s efektivními tokeny ($D_{\text{eff}}$) a efektivními parametry ($N_{\text{eff}}$):**
  $$D_{\text{eff}} = U_D + U_D \cdot R_D^* \left(1 - e^{-R_D / R_D^*}\right)$$
  kde $U_D$ je počet unikátních tokenů, $R_D = \max(0, D/U_D - 1)$ je počet opakování nad první epochu a $R_D^*$ je poločas poklesu informační hodnoty opakovaných tokenů (v původní studii řádově $R_D^* \approx 15$).
* **Význam pro `DP_SLM`:** Ústřední teoretická rovnice pro všechny 3 varianty DP – zkoumáme, jak se $R_D^*$ a bod minima validační ztráty ($R_{\text{crit}}$) mění v závislosti na tokenizaci (`CHAR`/`BPE`/`WORD`), architektuře (`Transformer` vs. `Mamba`) a optimalizátoru (`Muon` vs. `AdamW`).

### Kiyomaru et al. (2026) – *Scaling Data-Constrained Language Models with Synthetic Data* (`kiyomaru2026synthetic`)
* **Identifikátor:** Findings of EACL 2026 (`aclanthology.org/2026.findings-eacl.52/`)
* **Kontext:** Pre-training nejazykově dominantního jazyka (japonština) při malém objemu organických webových textů a fixním rozpočtu tokenů.
* **Klíčový poznatek:** Syntetické texty generované silným instrukčním LLM výrazně překonávají prosté více-epochové opakování organických dat i míchání s anglickým webem a přibližují se přínosu nových organických dat.
* **Význam pro `DP_SLM`:** Inspirace pro rozšiřující diskusi / případnou ablaci porovnávající opakování organických dat toki pona vs. syntetické parafráze.

---

## 3. Parametricky omezené modely, kvalita dat a přenositelnost zákonů

### Chang et al. (2024) – *Scaling Parameter-Constrained Language Models with Quality Data* (`chang2024parameter`)
* **Identifikátor:** EMNLP 2024 Industry Track (`aclanthology.org/2024.emnlp-industry.8/`)
* **Klíčový poznatek:** U parametricky omezených (malých) modelů klasické zákony zanedbávají **kvalitu a rozmanitost dat**. Autoři zavádějí pojem *effective training tokens* vážený diverzitou a kvalitou textu, což výrazně zpřesňuje predikci ztráty i výkonu v downstream úlohách u malých modelů.
* **Význam pro `DP_SLM`:** Teoretická opora pro rozdělení korpusu toki pona podle domén/žánrů (*Tatoeba*, *Wikipesija*, *Poki Lapo*, *Lipu Sewi*) a měření doménové generalizační mezery $\Delta\text{BPC}_{\text{domain}}$.

### Wang et al. (2024) – *Scaling Laws Across Model Architectures: Dense and MoE* (`wang2024scalingarch`)
* **Identifikátor:** EMNLP 2024 Main (`aclanthology.org/2024.emnlp-main.319/`)
* **Klíčový poznatek:** Mocninný škálovací rámec přechází mezi odlišnými architekturami (Dense vs. MoE), ale konkrétní konstanty, exponenty i optimální hyperparametry (batch size, learning rate) jsou **závislé na architektuře**.
* **Význam pro `DP_SLM`:** Metodická opora pro samostatnou kalibraci hyperparametrů a grupovanou nelineární regresi exponentů $(\alpha, \beta)$ zvlášť pro Transformer a Mambu (Varianta 2).

### Longpre, Muennighoff et al. (2025) – *ATLAS: Adaptive Transfer Scaling Laws* (`longpre2025atlas`)
* **Identifikátor:** `arXiv:2510.22037` (MIT, UW, Stanford, Google Cloud AI, Google DeepMind)
* **Rozsah:** 774 trénovacích běhů (10M–8B parametrů, 400+ jazyků).
* **Klíčový poznatek:** Formuluje adaptivní přenosové škálovací zákony kvantifikující pozitivní přenos i negativní interferenci (*curse of multilinguality*) napříč jazykovými páry a přesné hranice mezi pretrainingem od nuly a finetuningem.
* **Význam pro `DP_SLM`:** Ukazuje, proč je izolovaný jednojazyčný testbed (toki pona) cenný pro oddělení základních zákonů škálování od multilingvální interference.
