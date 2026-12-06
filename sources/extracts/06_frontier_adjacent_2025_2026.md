# Výtažky z literatury: Přilehlý výzkumný kontext (2025–2026)

> **Účel:** Tento soubor shrnuje **ověřené špičkové studie mimo přímé experimentální jádro DP_SLM**, které byly prozkoumány v NotebookLM při mapování širšího stavu AI výzkumu v letech 2025–2026. Slouží jako přesný podklad pro kapitolu **Úvod (zasazení do kontextu)** a **Diskuze / Směry dalšího výzkumu**, nikoli jako hlavní experimentální zadání.  
> **BibTeX klíče:** `snell2025testtime`, `bi2025forest`, `hariri2026testtime`, `jeong2026specscale`, `kumbong2026ncm`.

---

## 1. Škálování výpočtu v čase inference (*Test-Time Scaling*)

### Snell, Lee, Xu & Kumar (2025) – *Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Model Parameters* (`snell2025testtime`)
* **Identifikátor:** ICLR 2025, `arXiv:2408.03314` (UC Berkeley, Google DeepMind)
* **Klíčový poznatek:** Alokace dodatečného výpočetního výkonu při inferenci (prohledávání nad procesními reward modely PRM nebo iterativní revize odpovědi) může u náročných úloh překonat prosté zvětšování počtu parametrů modelu; optimální strategie závisí na obtížnosti promptu (adaptivní alokace přináší > 4× efektivitu oproti prostému Best-of-$N$).

### Bi et al. (2025) – *Forest-of-Thought: Scaling Test-Time Compute for Enhancing LLM Reasoning* (`bi2025forest`)
* **Identifikátor:** ICML 2025, PMLR Vol. 267 (`proceedings.mlr.press/v267/bi25a.html`)
* **Klíčový poznatek:** Rozšiřuje Chain-of-Thought a Tree-of-Thought na kolektivní více-stromové prohledávání (*Forest-of-Thought*) s dynamickou korekcí chybných větví.

### Hariri et al. (2026) – *Test-Time Scaling in Reasoning LLMs: Inference Regimes, Evaluation, and Reproducibility* (`hariri2026testtime`)
* **Identifikátor:** `arXiv:2608.04001` (srpen 2026)
* **Klíčový poznatek:** Formalizuje test-time scaling nad autoregresivními prefixovými stromy do tří statisticky odlišných režimů: (1) sekvenční prodloužení jedné trajektorie, (2) nezávislé vzorkování listů + hlasování/verifikace, (3) stromové prohledávání prefixů. Na > 1,4M pokusů poukazuje na metodické a reprodukovatelnostní chyby při vyhodnocování TTS a ukazuje, že modely generují správná řešení výrazně častěji, než je praktické bezreferenční verifikátory dokážou vybrat.

### Jeong et al. (2026) – *Taming Speculative Search for Test-Time Scaling in LLM Serving* (`jeong2026specscale`)
* **Identifikátor:** `arXiv:2609.39334` (září 2026; Korea University, POSTECH)
* **Klíčový poznatek:** Systém **SpecScale** optimalizuje provozní nasazení stromového test-time scalingu pomocí časného prořezávání větví (*Early Pruning*), deduplikace sdílených prefixů (*Computation Deduplication*) a opožděného dávkového ověřování (*Lazy Verification*).

---

## 2. Alternativy k token-po-tokenu autoregresi a průmyslové hybridy (2026)

### Kumbong, Ré et al. (2026) – *Next-Concept Modeling (NCM): Fast, Parallel Coarse-to-Fine Text Generation* (`kumbong2026ncm`)
* **Identifikátor:** `arXiv:2610.14162` (říjen 2026; Stanford / Hazy Research & Together AI)
* **Princip:** Dvoufázový ne-autoregresivní rámec:
  1. Víceúrovňový reziduální VQ-VAE tokenizer kóduje text do hierarchie diskrétních latentních konceptů (od hrubé sémantické struktury k jemné lexikální realizaci).
  2. Generativní Transformer predikuje celý text po jednotlivých úrovních **paralelně** (*coarse-to-fine*), nikoli token po tokenu.
* **Výsledky:** 10×–31× rychlejší generování oproti silným difuzním jazykovým modelům při 4–5× menším počtu trénovacích tokenů a silném výkonu na logických úlohách s globálními omezeními (např. Sudoku).

### Xiaomi LLM-Core (2026) – *MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement*
* **Zdroj:** Technická zpráva & Hugging Face (`XiaomiMiMo/MiMo-V2.6-Pro-RL`)
* **Kontextová relevance:** Ilustruje průmyslový směr roku 2026 – kombinace **hybridní architektury s klouzavým oknem pozornosti (hybrid-SWA)** (příbuzné k lokální pozornosti zvažované u hybridů s Mambou) a masivního škálování asynchronního posilovaného učení (RL) s dlouhým kontextem.
