# Výtažky z literatury: Tokenizace, velikost slovníku a bajtové škálování

> **Téma:** Vliv tokenizace (`CHAR` / `BPE` / `WORD`), embedding/vocabulary bottleneck, kompresní míra $T$, normalizace na bity na znak/bajt (BPC/BPB) a OOV past.  
> **BibTeX klíče:** `sennrich2016neural`, `wies2021vocabulary`, `mielke2021between`, `tao2024vocabulary`, `dagan2024tokenizer`, `huang2025overtokenized`, `pagnoni2025blt`, `limisiewicz2026compute`, `chowdhury2026benchmarking`.

---

## 1. Tokenizace, BPC/BPB a OOV past

* **Sennrich, Haddow & Birch (ACL 2016) (`sennrich2016neural`, `arXiv:1508.07909`):** Zavedení podslovního kódování **BPE** jako kompromisu mezi znakovou a slovní reprezentací.
* **Mielke et al. (2021) – *Between Words and Characters* (`mielke2021between`, `arXiv:2112.10508`):** Přehled otevřeného modelování slovníku. **Klíčové pravidlo pro `DP_SLM`:** Jedinou férovou metrikou napříč tokenizéry je **BPC / BPB**, ale pouze při **0 % OOV** (bezztrátový byte-fallback) – jinak `<UNK>` uměle zlevňuje ztrátu slovního modelu.
* **Chowdhury & Woolf (ACL 2026 MeLLM) (`chowdhury2026benchmarking`):** Extrinzické srovnání `BPE`, `SuperBPE` (slučování přes mezery) a `MorphBPE` přes **BPB**; potvrzuje nutnost oddělit čistě podslovní BPE od slučování přes mezery.

---

## 2. Velikost slovníku a dvě strany „embedding bottleneck“

* **Tao et al. (NeurIPS 2024) – *Scaling Laws with Vocabulary* (`tao2024vocabulary`, `arXiv:2407.13623`):** Optimální velikost slovníku $V^*$ roste mocninně s $N_{\text{non-emb}}$. U malých modelů na běžných jazycích velký slovník ($32\text{k–}128\text{k}$) pohlcuje neúměrnou část parametrů i FLOPs výstupní hlavy.
* **Wies et al. (ICML 2021) – *A Vocabulary Bottleneck in Self-Attention* (`wies2021vocabulary`, `arXiv:2105.03928`) & Huang et al. (ICML 2025) – *Over-Tokenized Transformer* (`huang2025overtokenized`, `arXiv:2501.16975`):** Upozorňují na **druhou stranu mince**: extrémně malý vstupní slovník mění rank self-attention a optimální poměr hloubky/šířky a u velkých LLM je velký vstupní slovník naopak zdrojem kapacity. **Důsledek pro `DP_SLM`:** Toki pona nerámovat jako „přímou zmenšeninu GPT-4“, ale jako **kontrolovaný hraniční případ s minimálním slovníkem**.

---

## 3. Bajtové škálování a iso-data vs. iso-FLOP férovost

* **Limisiewicz, Pagnoni et al. (2026) – *Compute Optimal Tokenization* (`limisiewicz2026compute`, `arXiv:2605.01188`):** Na 988 modelech (50M–7B) ukazují, že compute-optimální škálování je stabilní v **surových bajtech** ($\approx 60$ bajtů/parametr pro angličtinu), nikoli v tokenech, a že optimální kompresní poměr $T^*$ závisí na výpočetním rozpočtu $C$ i na jazyce.
* **Pagnoni et al. (ACL 2025) – *Byte Latent Transformer (BLT)* (`pagnoni2025blt`, `arXiv:2412.09871`) & Dagan et al. (2024) (`dagan2024tokenizer`, `arXiv:2402.01035`):** Metodický standard pro férové srovnání tokenizací vyžaduje **oddělit a reportovat obě roviny**: (1) *iso-data* (stejný text v bajtech/znacích) pro datovou efektivitu a (2) *iso-FLOP* (exaktní výpočetní rozpočet včetně pozornosti a unembeddingu), protože znakový model dělá na krok výrazně více FLOPs než slovní.
