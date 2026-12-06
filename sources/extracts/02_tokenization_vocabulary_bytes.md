# Výtažky z literatury: Tokenizace, velikost slovníku a bajtové škálování

> **Téma:** Vliv tokenizace (`CHAR` / `BPE` / `WORD` / byte patches) na škálovací zákony, embedding bottleneck, kompresní míru $T$ a normalizaci na bity na znak/bajt (BPC/BPB).  
> **BibTeX klíče:** `sennrich2016neural`, `tao2024vocabulary`, `pagnoni2025blt`, `limisiewicz2026compute`, `yu2025vocabulary`, `chowdhury2026benchmarking`.

---

## 1. Základy podslovního kódování a embedding bottleneck

### Sennrich, Haddow & Birch (2016) – *Neural Machine Translation of Rare Words with Subword Units* (`sennrich2016neural`)
* **Identifikátor:** ACL 2016, `arXiv:1508.07909`
* **Klíčový poznatek:** Zavedení algoritmu **Byte-Pair Encoding (BPE)** do neuronového zpracování jazyka jako kompromisu mezi znakovou a celoslovní reprezentací pro zvládání vzácných a neznámých slov (OOV).

### Tao et al. (2024) – *Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies* (`tao2024vocabulary`)
* **Identifikátor:** NeurIPS 2024, `arXiv:2407.13623` (HKU, Sea AI Lab, Stanford – vč. N. Muennighoffa)
* **Hlavní výsledky:**
  * Rozšiřuje klasické škálovací zákony o velikost slovníku $V$ (tj. explicitně započítává parametry embeddingové matice $N_{\text{emb}} \propto V \cdot d_{\text{model}}$ a výpočetní cenu softmax výstupní hlavy).
  * Ukazuje, že optimální velikost slovníku roste mocninně s počtem ne-embeddingových parametrů ($V^* \propto N_{\text{non-emb}}^\gamma$), a většina reálných malých modelů na přirozených jazycích má **příliš velký slovník** vzhledem ke své kapacitě, což plýtvá rozpočtem parametrů v embedding vrstvě.
* **Význam pro `DP_SLM`:** **Klíčová teoretická opora pro volbu toki pona!** Přímé kvantitativní zdůvodnění, proč u SLM ($10^5\text{–}10^7$) přirozený jazyk s $V = 32\text{k–}128\text{k}$ deformuje škálování, zatímco toki pona ($V \approx 137$) přirozeně minimalizuje podíl $N_{\text{emb}}$ a umožňuje odděleně sledovat $N_{\text{non-emb}}$.

---

## 2. Bajtové a kompresně-optimální škálování (2025–2026)

### Limisiewicz, Pagnoni et al. (2026) – *Compute Optimal Tokenization* (`limisiewicz2026compute`)
* **Identifikátor:** `arXiv:2605.01188` (květen 2026, FAIR at Meta & University of Washington; blog: `co-tok.github.io`)
* **Rozsah experimentu:** **988 natrénovaných modelů** (50M až 7B parametrů) – jak s podslovním (BPE), tak s latentním bajtovým tokenizérem napříč různými mírami komprese $T$ (průměrný počet bajtů na token).
* **Stěžejní vědecké výsledky (ověřeno přímo v primárním článku):**
  1. **Stabilita v bajtech, nikoli v tokenech:** Token není fyzikálně invariantní jednotka informace. Při přeformulování škálovacích zákonů do **surových bajtů ($B$)** zůstává compute-optimální poměr bajtů na parametr **pozoruhodně konstantní** napříč různými tokenizéry i kompresními poměry:
     $$\rho^\star = \frac{B^\star}{N^\star} \approx 60 \text{ bajtů / parametr (pro angličtinu)}$$
  2. **Optimální komprese $T^\star$ závisí na škále výpočtu:** Pro každý výpočetní rozpočet $C$ existuje optimální kompresní míra $T^\star$, která **mírně klesá s rostoucím rozpočtem** (větší modely těží z jemnější granularity než menší modely) a často se liší od výchozí komprese standardního BPE (~4,57 bajtu/token v angličtině).
  3. **Jazyková specifika:** Optimální $T^\star$ se liší napříč jazyky podle jejich informační hustoty.
* **Význam pro `DP_SLM`:** Mimořádně aktuální teoretický most pro celou práci! Umožňuje interpretovat náš přechod `CHAR` ($T \approx 1$) $\rightarrow$ `BPE` ($T \approx 2\text{–}3$) $\rightarrow$ `WORD` ($T \approx 4\text{–}5$) skrze přesnou fyzikální veličinu **kompresní míry $T$** a zdůvodňuje metodické pravidlo vyrovnání **počtu znaků/bajtů na krok** (místo počtu tokenů) mezi tokenizéry!

### Pagnoni et al. (2025) – *Byte Latent Transformer: Patches Scale Better Than Tokens (BLT)* (`pagnoni2025blt`)
* **Identifikátor:** ACL 2025 Long Papers (`aclanthology.org/2025.acl-long.453/`, FAIR at Meta & UW)
* **Princip:** Architektura zcela bez statického tokenizéru – pracuje přímo nad bajty a dynamicky je seskupuje do **patchů** podle entropie predikce dalšího bajtu (více výpočetní kapacity tam, kde je text nepředvídatelný; delší patche v předvídatelných pasážích).
* **Výsledky:** V FLOP-řízených experimentech až do 8B parametrů a 4T bajtů poprvé dorovnává či překonává BPE Transformery při vyšší robustnosti vůči šumu a lepších inferenčních vlastnostech.
* **Význam pro `DP_SLM`:** Kontext pro srovnání pevné tokenizace (`CHAR`/`BPE`/`WORD`) vůči dynamické beztokenové reprezentaci v teoretické kapitole a diskuzi.

---

## 3. Extrinzické srovnávání tokenizérů přes BPB a dynamický slovník

### Chowdhury & Woolf (2026) – *Benchmarking Byte-Pair Encoding Tokenizers on Different Languages with Bits per Byte* (`chowdhury2026benchmarking`)
* **Identifikátor:** MeLLM Workshop @ ACL 2026 (`aclanthology.org/2026.mellm-1.27/`)
* **Metodika:** Extrinzické mezijazykové srovnání `BPE`, `SuperBPE` (slučování přes mezery) a `MorphBPE` na angličtině, mandarínštině a maďarštině při slovnících 8k/16k/32k s využitím metriky **Bits per Byte (BPB)**.
* **Hlavní výsledek:** Standardní BPE je překvapivě robustní baseline; SuperBPE sice dorovnává BPE v angličtině, ale v maďarštině a mandarínštině zaostává o 0,01–0,06 BPB.
* **Význam pro `DP_SLM`:**
  1. Potvrzuje **BPC/BPB** jako standardní metodiku férového porovnávání tokenizérů napříč různými slovníky.
  2. Přímo souvisí s naším omezením v BPE: oddělit čistě podslovní BPE (bez slučování přes mezery) od případného frázového slučování (*SuperBPE*).

### Yu (2025) – *Scaling LLM Pre-training with Vocabulary Curriculum* (`yu2025vocabulary`)
* **Identifikátor:** `arXiv:2502.17910`
* **Princip:** Postupné rozšiřování slovníku během pre-trainingu řízené entropií (*Vocabulary Curriculum Learning*), inspirované lidským osvojováním jazyka od krátkých k delším jednotkám.
* **Význam pro `DP_SLM`:** Doplňkový teoretický kontext pro kapitolu o tokenizaci a kurikulárním učení.
