# Výtažky z literatury: Stavové modely (Mamba-1/2/3), MLA, hybridy a interpretabilita

> **Téma:** Vývoj sub-kvadratických architektur stavového prostoru (SSM) od Mamby-1 přes Mambu-2 (SSD) po **Mambu-3 (2026)**, latentní komprese KV cache (MLA / TransMLA), hybridní architektury a mechanistická interpretovatelnost SSM.  
> **BibTeX klíče:** `vaswani2017attention`, `gu2023mamba`, `dao2024mamba2`, `lahoti2026mamba3`, `deepseek2024v2`, `meng2025transmla`, `jafari2024mambalrp`, `paulo2025transcoders`.

---

## 1. Evoluce selektivních modelů stavového prostoru (Mamba-1 → Mamba-2 → Mamba-3)

### Gu & Dao (2023) – *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (`gu2023mamba`)
* **Identifikátor:** `arXiv:2312.00752`
* **Princip:** Zavedení **selektivity** – parametry diskrétního stavového prostoru $(\Delta_t, B_t, C_t)$ jsou funkcí aktuálního vstupu $x_t$, takže model může dynamicky rozhodovat, které informace v pevném skrytém stavu $h_t \in \mathcal{O}(1)$ zachovat a které zapomenout. Hardware-aware paralelní scan přináší lineární složitost $\mathcal{O}(L)$ při tréninku i inferenci.

### Dao & Gu (2024) – *Transformers are SSMs: Structured State Space Duality (Mamba-2)* (`dao2024mamba2`)
* **Identifikátor:** ICML 2024, `arXiv:2405.21060`
* **Princip:** Odvozuje formální matematickou dualitu (**SSD – Structured State Space Duality**) mezi selektivními SSM se skalárně-identitní maticí $A_t$ a strukturovanou lineární pozorností (semiseparabilní matice). Umožňuje formulovat blokový výpočet převážně přes maticové násobení (tensor cores), výrazně zrychluje trénink a umožňuje větší stavovou dimenzi $d_{\text{state}}$.

### Lahoti, Li, Chen, Wang, Bick, Kolter, Dao & Gu (2026) – *Mamba-3: Improved Sequence Modeling using State Space Principles* (`lahoti2026mamba3`)
* **Identifikátor:** `arXiv:2603.15569` (16. března 2026; CMU, Princeton, Together AI, Cartesia AI) — **ověřeno přímo na arXiv i v `state-spaces/mamba`!**
* **Motivace:** Přechod k *inference-first* návrhu sub-kvadratických modelů – předchozí lineární modely zaostávaly ve *state tracking* úlohách a jejich teoreticky lineární dekódování mělo nízkou aritmetickou intenzitu na moderních GPU.
* **Tři hlavní metodologické inovace:**
  1. **Expresivnější diskretizace (exponenciálně-lichoběžníkové pravidlo):** Přesnější diskretizace spojitého SSM oproti Eulerově / ZOH aproximaci.
  2. **Komplexní aktualizace stavu (Complex-Valued State Updates):** Zavedení fázových rotací do rekurze (ekvivalentní datově závislému RoPE uvnitř SSM), což zásadně zlepšuje schopnost řešit nekomutativní sledování stavu (*state tracking*).
  3. **MIMO formulace (Multi-Input, Multi-Output, např. rank $R=4$):** Zvyšuje expresivitu i využití tenzorových jader GPU bez nárůstu dekódovací latence.
* **Empirické výsledky (1,5B škála):** Mamba-3 překonává předchozí nejlepší lineární model (Gated DeltaNet) o +0,6 procentního bodu průměrné downstream přesnosti; MIMO varianta přidává dalších +1,2 pb (celkem **+1,8 pb**).
* **Implementace:** Oficiálně dostupná v `https://github.com/state-spaces/mamba` (`mamba_ssm/modules/mamba3.py`, `from mamba_ssm import Mamba3`).
* **Význam pro `DP_SLM`:** Stěžejní referenční architektura pro **Variantu 2 (Transformer vs. Mamba)** – zkoumání, jak se fixní paměť stavu $\mathcal{O}(1)$ chová vůči globální pozornosti $\mathcal{O}(L^2)$ při 5–7× prodloužení sekvencí znakovou tokenizací (`CHAR`) na malých datech.

---

## 2. Multi-Head Latent Attention (MLA) a hybridní architektury (kontext pro velké modely)

### DeepSeek-AI (2024) – *DeepSeek-V2* (`deepseek2024v2`)
* **Identifikátor:** `arXiv:2405.04434`
* **Princip MLA:** Komprimuje klíče a hodnoty do společného nízkorozměrného latentního vektoru $c_t^{KV} = W^{DKV} x_t \in \mathbb{R}^{d_c}$ s odděleným pozičním kódováním (*Decoupled RoPE*). Při inferenci se dekompresní matice algebraicky absorbují do projekcí dotazů ($W_{QK}$), takže se v KV cache ukládá pouze kompaktní latentní vektor (úspora KV cache ~93 % oproti MHA).

### Meng et al. (2025) – *TransMLA: Multi-Head Latent Attention Is All You Need* (`meng2025transmla`)
* **Identifikátor:** `arXiv:2502.07864` (Peking University, Tencent Youtu Lab, Xiaomi)
* **Princip:** Post-training konverzní rámec, který převádí existující předtrénované GQA modely (Llama, Qwen, Mixtral) na MLA s minimálním dotrénováním, přičemž dosahuje vysokého zrychlení dekódování a plné kompatibility s DeepSeek MLA inferenčními kernely.

### Kredibilní technické reference k MLA (Tier 2)
* Sebastian Raschka, PhD – *Multi-Head Latent Attention (MLA)* (`sebastianraschka.com/llm-architecture-gallery/mla/`)
* Shashank Shekhar – *Understanding DeepSeek's MLA / FlashMLA* (`shashankshekhar.com/blog/flashmla/flashmla-1-mla`)

> [!NOTE]
> **Relevance pro `DP_SLM`:** MLA řeší paměťové úzké hrdlo dlouhého kontextu (32k–128k) u velkých/středních LLM. Na mikro-škále (1–10M parametrů, krátké sekvence toki pona) přidává parametrickou režii bez paměťového přínosu – proto v `DP_SLM` patří do **teoretického kontextu / diskuze**, nikoli do mikro-experimentu.

---

## 3. Interpretovatelnost stavových a transformerových modelů (doplňkový směr)

### Jafari, Montavon, Müller & Eberle (2024) – *MambaLRP* (`jafari2024mambalrp`)
* **Identifikátor:** NeurIPS 2024 (TU Berlin / BIFOLD)
* **Princip:** Přenos metody *Layer-wise Relevance Propagation (LRP)* na selektivní stavové modely Mamba pro vysvětlitelnost a přisuzování relevance vstupním tokenům bez porušení konzervativnosti relevance.

### Paulo, Shabalin & Belrose (2025) – *Transcoders Beat Sparse Autoencoders for Interpretability* (`paulo2025transcoders`)
* **Identifikátor:** `arXiv:2501.18823` (EleutherAI)
* **Princip:** Ukazuje, že *transcodery* (rekonstruující výstup komponenty z jejího vstupu) a zejména *skip transcoders* (s afinním skip spojením) produkují výrazně interpretovatelnější rysy než klasické řídké autoenkodéry (SAE) při lepším poměru rekonstrukční chyby a interpretovatelnosti.
