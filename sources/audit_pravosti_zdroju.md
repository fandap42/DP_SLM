# Audit pravosti a kvality zdrojů z NotebookLM

> **Datum ověření:** Prosinec 2026  
> **Předmět auditu:** Export NotebookLM `Takeout/NotebookLM/Diplomka` – celkem **90 importovaných zdrojů** (`Sources/`), **6 poznámek** (`Notes/`), **2 artefakty** (`Artifacts/`), **1 historie chatu** a **6 záznamů Deep Research** (`Discovered Sources/`, 236 kandidátních položek / 147 unikátních citovaných URL).  
> **Metoda ověření:** Křížová kontrola primárních HTML/PDF exportů (autoři, abstrakty, arXiv/ACL identifikátory, DOI) proti živému webovému vyhledávání (`arxiv.org`, `aclanthology.org`, `proceedings.neurips.cc`, `proceedings.iclr.cc`, `proceedings.mlr.press`, `github.com`, `tridao.me`).

---

## 1. Shrnutí výsledků auditu

| Kategorie položek v `NotebookLM/Sources/` | Počet souborů | Status / Akce |
| :--- | :---: | :--- |
| **Interní dokumenty uživatele a Gemini chaty** | 8 | Přesunuto a strukturováno do [`docs/`](../docs/README.md) |
| **NotebookLM Deep Research souhrnné zprávy (CZ)** | 5 | Zkontrolováno proti primárním zdrojům; vyčištěné a ověřené poznatky přeneseny do `sources/extracts/` (odstraněny šumové/chybné citace) |
| **Tier 1 – Ověřené akademické články (včetně duplicit arXiv/ACL/HF)** | 45 (≈ 32 unikátních studií) | **Ověřeno ✅** – výtažky v `sources/extracts/`, citace v `sources/references.bib` |
| **Tier 2 – Kvalitní technické blogy, oficiální repozitáře a model cards** | 7 | **Ověřeno (sekundární / implementační)** – uvedeno s označením typu zdroje |
| **Tier 3 – Nízko-kvalitní SEO weby, YouTube shrnutí, newsletty, profily** | 16 | **Vyloučeno z akademického citování ⚠️** |
| **Off-topic akademické zdroje (vizuální SSM, Text-to-SQL, MLLM, LLM Agents)** | 5 | **Označeno jako mimo záběr DP** |
| **Rozbité / zablokované importy (OpenReview CAPTCHA ~470 B)** | 4 | **Neplatné scrape soubory ❌** (u relevantních studií nahrazeno přímým arXiv/ICLR zdrojem) |

---

## 2. 🚨 Kritická zjištění a faktické opravy

### Oprava 1: Mamba-3 (`arXiv:2603.15569`) je skutečná – starší oponentní poznámka byla mylná
* **Co tvrdila poznámka v NotebookLM (`Notes/Odpověd na abstrakt toki pona hybridů.html`):** Označila Mamba-3 (*„exponenciálně-lichoběžníková diskretizace, komplexní stavové rotace a MIMO“*) za **LLM halucinaci** a doporučila přejít na Mamba-2 (2024).
* **Ověřená skutečnost:** Jde o **skutečný a plně validní článek** z 16. března 2026: Aakash Lahoti, Kevin Y. Li, Berlin Chen, Caitlin Wang, Aviv Bick, J. Zico Kolter, Tri Dao a Albert Gu, *Mamba-3: Improved Sequence Modeling using State Space Principles*, **[`arXiv:2603.15569`](https://arxiv.org/abs/2603.15569)**. Oficiální implementace existuje přímo v `state-spaces/mamba` (`modules/mamba3.py`). Oponentní posudek pocházel z modelu s neaktuálním cutoffem před březnem 2026.

### Oprava 2: Záměna Moonlight (3B/16B MoE) a Kimi K2 (1T MoE) v rešerši k Muonu
* **Co tvrdila Deep Research zpráva (`Analýza architektury a optimalizátoru Muon`):** Připisovala článku Liu et al. (2025) *Muon is Scalable for LLM Training* (`arXiv:2502.16982`) přímé škálování na 1T model Kimi K2.
* **Ověřená skutečnost:** Článek `arXiv:2502.16982` (Moonshot AI, únor 2025) zavedl škálovací úpravy (weight decay + RMS update matching) a představil model **Moonlight** (3B aktivních / 16B celkových parametrů MoE, trénovaný na 5,7T tokenech s ~2× vyšší výpočetní efektivitou vůči AdamW). Model Kimi K2 (1T MoE s MuonClip) je samostatná pozdější technická zpráva z léta 2025.

### Oprava 3: Šumové zdroje z částicové fyziky v rešerši k Muonu
* NotebookLM Deep Research (`Discovered Sources - 1.json`) v důsledku kolize klíčového slova *„muon“* zařadil dva články o spouštěcích detektorech mionů na LHC v CERNu (`europeandissemination.eu`: CMS Muon Trigger / INTREPID) a pracovní inzerát společnosti *Muon Space*. Tyto položky byly zcela odstraněny.

### Oprava 4: Ověření tvrzení „~60 bajtů na parametr“ (*Byte-Centric Scaling*)
* **Co tvrdily poznámky v NotebookLM:** Že nová studie z roku 2026 nahrazuje Chinchilla poměr 20 tokenů/parametr stabilním poměrem ~60 bajtů/parametr.
* **Ověřená skutečnost:** **Potvrzeno ✅** – pochází z ověřeného článku Tomasz Limisiewicz, Artidoro Pagnoni, Srini Iyer, Mike Lewis, Sachin Mehta, Alisa Liu, Margaret Li, Gargi Ghosh a Luke Zettlemoyer (FAIR at Meta & UW), *Compute Optimal Tokenization* (**[`arXiv:2605.01188`](https://arxiv.org/abs/2605.01188)**, květen 2026), který na 988 modelech (50M–7B) ukázal stabilní poměr $\rho^\star = B/N \approx 60$ bajtů na parametr (pro angličtinu) a závislost optimální kompresní míry $T^\star$ na výpočetním rozpočtu i jazyce.

---

## 3. Tabulka ověřených primárních akademických zdrojů (Tier 1)

Všechny níže uvedené studie byly ověřeny co do existence, autorů, roku a identifikátoru (duplicitní kopie z arXiv/ACL/HF/OpenDataLab jsou zde sloučeny do jedné kanonické položky):

| # | Zkrácená citace | Identifikátor / Venue | Relevantnost pro DP | Stav ověření |
| :-: | :--- | :--- | :--- | :---: |
| 1 | Kaplan et al. (2020) – *Scaling Laws for Neural LMs* | `arXiv:2001.08361` | Jádro (škálovací zákony) | ✅ Ověřeno |
| 2 | Hoffmann et al. (2022) – *Chinchilla* | `arXiv:2203.15556` | Jádro (compute-optimal) | ✅ Ověřeno |
| 3 | Muennighoff et al. (2023) – *Scaling Data-Constrained LMs* | NeurIPS 2023 / `arXiv:2305.16264` | Jádro (multi-epoch $D_{\text{eff}}$) | ✅ Ověřeno |
| 4 | Kiyomaru et al. (2026) – *Scaling Data-Constrained LMs w/ Synthetic Data* | Findings EACL 2026 (`2026.findings-eacl.52`) | Vysoká (datová omezení) | ✅ Ověřeno |
| 5 | Chang et al. (2024) – *Scaling Parameter-Constrained LMs w/ Quality Data* | EMNLP 2024 Industry (`2024.emnlp-industry.8`) | Vysoká (malé $N$, kvalita dat) | ✅ Ověřeno |
| 6 | Wang et al. (2024) – *Scaling Laws Across Architectures (Dense vs. MoE)* | EMNLP 2024 (`2024.emnlp-main.319`) | Střední (přenositelnost zákonů) | ✅ Ověřeno |
| 7 | Longpre, Muennighoff et al. (2025) – *ATLAS Transfer Scaling Laws* | `arXiv:2510.22037` | Střední (škálování napříč jazyky) | ✅ Ověřeno |
| 8 | Sennrich et al. (2016) – *BPE Subword Units* | ACL 2016 / `arXiv:1508.07909` | Jádro (BPE tokenizace) | ✅ Ověřeno |
| 9 | Tao et al. (2024) – *Scaling Laws with Vocabulary* | NeurIPS 2024 / `arXiv:2407.13623` | Jádro (embedding bottleneck) | ✅ Ověřeno |
| 10 | Pagnoni et al. (2025) – *Byte Latent Transformer (BLT)* | ACL 2025 (`2025.acl-long.453`) | Vysoká (token-free / bajty) | ✅ Ověřeno |
| 11 | Limisiewicz, Pagnoni et al. (2026) – *Compute Optimal Tokenization* | `arXiv:2605.01188` | Jádro (komprese $T$, ~60 B/param) | ✅ Ověřeno |
| 12 | Yu (2025) – *Vocabulary Curriculum* | `arXiv:2502.17910` | Střední (dynamický slovník) | ✅ Ověřeno |
| 13 | Chowdhury & Woolf (2026) – *Benchmarking BPE w/ Bits per Byte* | MeLLM @ ACL 2026 (`2026.mellm-1.27`) | Vysoká (BPB/BPC srovnání BPE) | ✅ Ověřeno |
| 14 | Gu & Dao (2023) – *Mamba* | `arXiv:2312.00752` | Jádro (Varianta 2 – SSM) | ✅ Ověřeno |
| 15 | Dao & Gu (2024) – *Mamba-2 / Transformers are SSMs (SSD)* | ICML 2024 / `arXiv:2405.21060` | Jádro (Varianta 2 – SSD) | ✅ Ověřeno |
| 16 | Lahoti, Dao, Gu et al. (2026) – *Mamba-3* | `arXiv:2603.15569` | Jádro (Varianta 2 – Mamba-3) | ✅ Ověřeno |
| 17 | DeepSeek-AI (2024) – *DeepSeek-V2 (MLA)* | `arXiv:2405.04434` | Kontext (KV cache komprese) | ✅ Ověřeno |
| 18 | Meng et al. (2025) – *TransMLA* | `arXiv:2502.07864` | Kontext (GQA → MLA konverze) | ✅ Ověřeno |
| 19 | Jafari et al. (2024) – *MambaLRP* | NeurIPS 2024 | Doplňková (interpretabilita SSM) | ✅ Ověřeno |
| 20 | Paulo, Shabalin, Belrose (2025) – *Transcoders Beat SAEs* | `arXiv:2501.18823` | Doplňková (interpretabilita) | ✅ Ověřeno |
| 21 | Jordan et al. (2024) – *Muon Optimizer* | Technická zpráva & GitHub | Jádro (Varianta 3 – Muon) | ✅ Ověřeno |
| 22 | Liu et al. / Moonshot AI (2025) – *Muon is Scalable for LLM Training* | `arXiv:2502.16982` | Jádro (Varianta 3 – škálování) | ✅ Ověřeno |
| 23 | Page et al. (2025) – *MuonAll* | `arXiv:2511.06086` | Střední (1D→2D unifikace) | ✅ Ověřeno |
| 24 | Du & Su (2026) – *The Newton-Muon Optimizer* | `arXiv:2604.01472` | Střední (teoretická analýza Muon) | ✅ Ověřeno |
| 25 | Si et al. (2025) – *AdaMuon* | `arXiv:2507.11005` | Doplňková (adaptivní Muon) | ✅ Ověřeno |
| 26 | Warstadt et al. (2020) – *BLiMP* | TACL 2020 (`2020.tacl-1.25` / `1912.00582`) | Jádro (Pilíř 2 – minimální páry) | ✅ Ověřeno |
| 27 | Lang (2014) – *Toki Pona: The Language of Good* | Kniha (*pu*) | Jádro (lingvistický základ) | ✅ Ověřeno |
| 28 | Alper et al. (2026) – *ConlangCrafter* | ACL 2026 (`2026.acl-long.422`) | Střední (conlangs v NLP) | ✅ Ověřeno |
| 29 | Wang & Wen (2025) – *Unified AI-Centric Language System* | `arXiv:2502.04488` | Doplňková (umělé jazyky pro AI) | ✅ Ověřeno |
| 30 | Imani et al. (2023) – *Glot500* | ACL 2023 (`2023.acl-long.61`) | Střední (nízkozdrojové jazyky) | ✅ Ověřeno |
| 31 | Parmar et al. / NVIDIA (2024) – *Reuse, Don't Retrain* | `arXiv:2407.07263` | Doplňková (continued pretraining) | ✅ Ověřeno |
| 32 | Xie et al. (2023) – *Efficient Continual Pre-training* | `arXiv:2311.08545` | Doplňková (domain adaptation) | ✅ Ověřeno |
| 33 | Faroz (2025) – *Domain-Adaptive Continued Pre-Training of SLMs* | `arXiv:2504.09687` | Doplňková (SLM doménová adaptace) | ✅ Ověřeno |
| 34 | Touchent et al. (2026) – *CLM Detour Improves Encoder CPT* | `arXiv:2605.12438` | Doplňková (CLM vs. MLM) | ✅ Ověřeno |
| 35 | Snell et al. (2025) – *Scaling LLM Test-Time Compute Optimally* | ICLR 2025 (`arXiv:2408.03314`) | Kontext (Úvod / Diskuze) | ✅ Ověřeno |
| 36 | Bi et al. (2025) – *Forest-of-Thought* | ICML 2025 (PMLR v267) | Kontext (Test-Time Compute) | ✅ Ověřeno |
| 37 | Hariri et al. (2026) – *Test-Time Scaling in Reasoning LLMs* | `arXiv:2608.04001` | Kontext (reprodukovatelnost TTS) | ✅ Ověřeno |
| 38 | Jeong et al. (2026) – *Taming Speculative Search (SpecScale)* | `arXiv:2609.39334` | Kontext (serving TTS) | ✅ Ověřeno |
| 39 | Kumbong, Ré et al. (2026) – *Next-Concept Modeling (NCM)* | `arXiv:2610.14162` | Kontext (paralelní generování) | ✅ Ověřeno |
| 40 | Xiaomi LLM-Core (2026) – *MiMo-V2.6* | Technická zpráva & HF | Kontext (hybrid-SWA + RL) | ✅ Ověřeno |

---

## 4. Zdroje vyřazené nebo označené s výhradou

### A. Rozbité / zablokované soubory z exportu (OpenReview CAPTCHA – 469–501 B)
Všechny 4 níže uvedené soubory v NotebookLM obsahovaly pouze stránku *"Verifying your browser | OpenReview"* bez skutečného textu článku:
* `ACL ARR 2021 November - OpenReview.html`
* `EvoLM: In Search of Lost Training Dynamics for Language Model Reasoning - OpenReview.html`
* `Mamba-3: Improved Sequence Modeling using State Space Principles | OpenReview.html` → nahrazeno přímým arXiv (`2603.15569`)
* `Scaling LLM Test-Time Compute Optimally... | OpenReview.html` → nahrazeno ICLR 2025 / arXiv (`2408.03314`)

### B. Nízko-kvalitní, SEO, populární a ne-recenzované zdroje (NECITOVAT v DP)
* **SEO / komerční blogy:** `ALLPCB` (*Mamba vs Transformer* na webu výrobce plošných spojů), `techinterview.net`, `explainx.ai`, `Atomic Chat` (SmolLM2 návod), `Envisioning Vocab`, `Colendi AI`, `Spheron Network`, `Digital Applied`, `AINotDie`, `Warsaw.AI News`.
* **Populární blogy a fóra:** Medium / *AI in Plain English* (Raktim Singh), osobní Notion stránky (`glorious-potato-19.notion.site`), Reddit (`r/LocalLLaMA`), Wikipedia (*Large language model*).
* **YouTube přepisy:** *AI Paper Slop* (NCM, Test-Time Scaling), *Cloud Codes* (*The End of LLMs?*).
* **Nižší / nerecenzované akademické zdroje (pouze s velkou opatrností, ne jako primární teoretický důkaz):**
  * `GPT-BERT for Sample-Efficient Language Modelling of Ancient Greek` (Dimitrios Dalakas, bakalářská/honours práce na University of Cape Town, 2025 – není recenzovaný konferenční článek).
  * `Beyond the Tokenization Bottleneck... (ASEAN LLM Adaptation)` (*Cureus Journals* – nižší open-access časopis).
  * `RtaForge/Mamba3-2.7B` na Hugging Face (komunitní konverze vah, nikoli oficiální release autorů Mamba-3).
* **Navigační a indexové stránky (nejsou články):** `60th Annual Meeting of ACL` (1,28 MB seznam všech příspěvků ACL 2022), Google Scholar profily (Alex Warstadt, Niklas Muennighoff), `OpenDataLab BLiMP` download stránka.

### C. Kvalitní, ale pro téma DP mimoběžné (Off-Topic) akademické studie
Zahrnuty do NotebookLM při širokých rešerších, ale nesouvisí s jádrem práce (SLM na toki pona / škálovací zákony / SSM / Muon):
* `SPATIAL-MAMBA` (ICLR 2025 – vizuální SSM pro počítačové vidění)
* `Text-to-SQL Parsing: Using Execution Plans as an Intermediate Language` (Ben Eyal, PhD disertace)
* `Evaluating Test-Time Scaling LLMs for Legal Reasoning` (Findings EMNLP 2025)
* `Ask in Any Modality: Multimodal RAG Survey` (`arXiv:2502.08826`), `From Specific-MLLMs to Omni-MLLMs` (ACL 2025 Findings), `Towards Unified MLLMs` (ACL 2026 Findings), `Self-Improvement in MLLMs` (`arXiv:2510.02665`), `Multimodal LLMs Survey` (ResearchGate), `LLM Agents Survey` (ResearchGate).

### D. Kredibilní sekundární / technické zdroje (Tier 2 – vhodné jako implementační / didaktický odkaz)
* Keller Jordan (2024) – *Muon blog* (`kellerjordan.github.io/posts/muon/`) & GitHub (`KellerJordan/muon`, `KellerJordan/modded-nanogpt`)
* Jeremy Bernstein (2025) – *Deriving Muon* (`jeremybernste.in/writing/deriving-muon`)
* Tri Dao (2026) – *Gram Newton-Schulz* (`tridao.me/blog/2026/gram-newton-schulz/`)
* `state-spaces/mamba` GitHub repozitář (oficiální implementace Mamba-1/2/3)
* `alexwarstadt/blimp` GitHub repozitář (oficiální generátor a data BLiMP)
* Sebastian Raschka, PhD – *Multi-Head Latent Attention (MLA)* (`sebastianraschka.com/llm-architecture-gallery/mla/`)
* Shashank Shekhar – *Understanding DeepSeek's MLA / FlashMLA* (`shashankshekhar.com/blog/flashmla/flashmla-1-mla`)
* Hazy Research (Stanford, prof. Christopher Ré) – mateřská výzkumná skupina SSM/Mamba/NCM.
