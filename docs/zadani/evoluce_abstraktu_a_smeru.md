# Evoluce abstraktů a průzkum výzkumných směrů (NotebookLM)

> **Zdroj:** Syntéza poznámek z NotebookLM (`Notes/Toki pona na mambě abstrakt.html`, `Notes/Revizovaný abstrakt - tokipona mamba.html`, `Notes/Výzkum AI modelů.html`, `Sources/Teoretické téma diplomové práce VŠE.html`).  
> **Aktuální stav:** Finální a metodicky revidovaná specifikace 3 variant práce je udržována v [`varianty_diplomove_prace_akademicke.md`](varianty_diplomove_prace_akademicke.md). Tento dokument uchovává dřívější návrhy abstraktů (včetně anglických verzí a variant ve stylu InSIS) a širší brainstormované směry.

---

## 1. Revizovaný abstrakt – Toki Pona + Transformer vs. Mamba-3 vs. Hybrid

### Česká verze (pro zadání / InSIS)
Tato diplomová práce se zabývá statistickou analýzou výkonu, datové efektivity a škálování malých jazykových modelů (SLM) v mikro-škále (do 10 milionů parametrů) v podmínkách přísně omezeného datového rozpočtu. Jako kontrolované experimentální prostředí je využit umělý minimalistický jazyk toki pona s pravidelnou syntaxí a uzavřeným lexikonem přibližně 137 základních slov. Tato vlastnost eliminuje zkreslení způsobené rozsáhlou maticí embeddingů u běžných přirozených jazyků a umožňuje alokovat většinu parametrické kapacity přímo do výpočetních vrstev modelu. V rámci opakovaného plného faktorového experimentu práce systematicky porovnává tři sekvenční architektury – dekodérový Transformer s mechanismem globální pozornosti, strukturovaný model stavového prostoru Mamba-3 a jejich střídané hybridní uspořádání – v interakci se třemi úrovněmi reprezentace textu (znakovou, atomickou celoslovní a podslovní/kompoziční BPE tokenizací), počtem parametrů a dostupnou frakcí trénovacího korpusu. Všechny modely jsou trénovány od počátku napříč vícero náhodnými inicializacemi v kontrolovaných režimech fixního datového objemu a srovnatelného výpočetního rozpočtu (iso-FLOP). Predikční výkon a syntaktická kompetence jsou vyhodnocovány pomocí metriky nezávislé na tokenizaci – křížové entropie normalizované na znak (Bits Per Character – BPC) a slovně normalizované perplexity – doplněné o baterii testů gramatické přijatelnosti na bázi lingvistických minimálních párů (benchmark BLiMP adaptovaný pro toki pona). Statistická inference hlavních efektů a vyšších interakcí je provedena prostřednictvím vícefaktorové analýzy rozptylu (ANOVA) a zobecněných lineárních modelů se smíšenými efekty (GLMM), doplněných o nelineární odhad mocninných škálovacích zákonů. Výsledky práce kvantifikují kompromis mezi explicitní kompozicí v tokenizéru a implicitní kompozicí ve vrstvách sítě, poskytují empirické srovnání stavových modelů s globální pozorností a definují optimální konfigurace SLM pro učení z malých dat.

> [!NOTE]
> V původním návrhu byla zmíněna „kompoziční nadslovní BPE tokenizace“. Oponentní kritika (viz [`oponentni_kritika_a_rizika.md`](../metodika/oponentni_kritika_a_rizika.md)) upozornila, že pro čisté srovnání `CHAR` vs. `BPE` vs. `WORD` je nutné v BPE zakázat slučování přes mezery a nastavit velikost slovníku pod počet kořenových slov ($V \approx 64\text{–}100$), aby šlo o skutečnou podslovní (slabičnou) úroveň.

### Anglická verze (Abstract)
This master's thesis investigates the statistical performance analysis, data efficiency, and scaling properties of micro-scale Small Language Models (SLMs, up to 10M parameters) under a strictly constrained data budget. The constructed minimalist language Toki Pona, characterized by regular syntax and a closed lexicon of approximately 137 root words, serves as a controlled experimental environment. This setting eliminates the parameter overhead of massive embedding matrices typical of natural languages, allowing the vast majority of model capacity to be allocated directly to computational backbone layers. Using a replicated full factorial design, the study systematically compares three sequence architectures—a standard causal Transformer with global self-attention, a structured state space model (Mamba-3), and an interleaved hybrid architecture—across three levels of text representation granularity (character-level, atomic word-level, and subword BPE tokenization), model scales, and training corpus fractions. All models are trained from scratch across multiple random seeds under clearly decoupled data-constrained and compute-matched (iso-FLOP) regimes. Predictive performance and syntactic competence are evaluated using tokenizer-agnostic metrics—Bits Per Character (BPC) and word-normalized perplexity—alongside a suite of linguistic minimal pair acceptability tests (a Toki Pona adaptation of the BLiMP benchmark). Statistical inference of main effects and higher-order interactions is conducted via multi-way Analysis of Variance (ANOVA) and Generalized Linear Mixed-Effects Models (GLMM), complemented by nonlinear regression for estimating power-law scaling laws. The findings quantify the trade-off between explicit lexical composition in the tokenizer and implicit composition within model layers, providing empirical evidence on the competitiveness of state space models against global attention in low-resource regimes.

**Klíčová slova (CZ):** Malé jazykové modely, SLM, Mamba-3, Transformer, hybridní architektury, Toki Pona, tokenizace, škálovací zákony, ANOVA, lineární modely se smíšenými efekty (LMEM).  
**Keywords (EN):** Small Language Models, SLM, Mamba-3, Transformer, Hybrid Architectures, Toki Pona, Tokenization, Scaling Laws, Factorial ANOVA, Linear Mixed-Effects Models.

---

## 2. Varianty ve formátu InSIS (3. osoba budoucího času)

Z diskuze nad teoretickým ukotvením práce na KSTP FIS VŠE vznikly dvě stručné varianty ve stylu zadání InSIS (120–160 slov):

### Varianta A – Teoretický střet rekurence a pozornosti + zákony škálování
* **Alternativní teoretický název:** *Statistická analýza zákonů škálování a induktivního zkreslení sekvenčních architektur u malých jazykových modelů na omezených datech*
* **Abstrakt:** Umělý minimalistický jazyk toki pona, tvořený pravidelnou syntaxí a uzavřeným slovníkem o zhruba 137 základních slovech, poslouží jako kontrolované nízkozdrojové prostředí pro teoretické zkoumání Small Language Models (SLM) bez zkreslení způsobeného rozsáhlou maticí embeddingů. Cílem diplomové práce je statisticky popsat a porovnat, jak volba sekvenční architektury, granularita tokenizace, počet parametrů a množství dat ovlivňují informační kompresi, datovou efektivitu a mocninné zákony škálování SLM. Student připraví reprodukovatelný deduplikovaný korpus a od začátku natrénuje tři architektonická paradigmata o srovnatelném počtu parametrů (jednotky až desítky milionů) – dekodérový Transformer s globální pozorností $\mathcal{O}(L^2)$, rekurentní model stavového prostoru Mamba-3 s konstantní pamětí stavu $\mathcal{O}(1)$ a jejich střídaný hybrid – v kombinaci se znakovou, podslovní (BPE) a celoslovní tokenizací. Plný faktorový experiment zkombinuje několik velikostí korpusu a modelu, více náhodných inicializací a striktně srovnatelný výpočetní rozpočet. Výkon bude hodnocen křížovou entropií normalizovanou na znaky (BPC), perplexitou a automaticky generovanými testy gramatické přijatelnosti (BLiMP) a kompozičního zobecnění. Faktorová analýza rozptylu (ANOVA), lineární modely se smíšenými efekty (LMEM) a nelineární regrese mocninných zákonů odhadnou empirické exponenty škálování, kvantifikují interakce mezi délkou sekvence a paměťovou kompresí architektur a určí optimální konfigurace SLM pro učení z malých dat.

### Varianta B – Čistý Transformer + informační teorie tokenizace ($T$) a více-epochové přeučení ($R_{\text{crit}}$)
* **Alternativní teoretický název:** *Informačně-teoretická a statistická analýza škálovacích zákonů a komprese tokenizace u malých jazykových modelů v datově omezeném režimu*
* **Hlavní teoretická mezera:** Navázání na *Scaling Data-Constrained Language Models* (Muennighoff et al., 2023) a *Compute Optimal Tokenization* (Limisiewicz et al., 2026; optimální poměr $\approx 60$ bajtů na parametr) s cílem odvodit a empiricky odhadnout, jak kompresní poměr tokenizátoru $T$ (bajtů/token) posouvá kritickou hranici přefitování $R_{\text{crit}}$ při více-epochovém tréninku.

---

## 3. Širší alternativní směry zvažované v NotebookLM (mimo hlavní linii Toki Pona)

Během počátečního brainstormingu (při zvažování přístupu k 100 GB VRAM GPU v Google Colab) byly posouzeny i tři alternativní směry mimo minimalistický korpus toki pona:

1. **Hybridní architektura Mamba-3 + MLA u SLM (500M–2.8B parametrů, kontext 8k–128k):**
   * Zkoumání optimálního poměru střídání vrstev (3:1 vs. 7:1), velikosti latentního prostoru $d_c \in \{256, 512\}$ a paměťové úspory KV cache u dlouhého kontextu (SlimPajama / FineWeb-Edu nebo konverze TransMLA).
   * *Poznámka:* Podrobný návrh metodiky je archivován v [`mamba3_implementace_a_hybridy.md`](../metodika/mamba3_implementace_a_hybridy.md). Pro mikro-škálu (1–10M) na toki pona byla MLA vyřazena jako nerelevantní (viz oponentní kritika).
2. **Test-Time Compute & Reasoning Bottleneck u SLM (100M–1B):**
   * Zmapování kapacitního bodu zlomu, od jakého počtu parametrů dokáže malý model zobecňovat uvažovací řetězce (CoT / tree search / PRM) v čase inference oproti pouhému memorování.
   * *Kontextová literatura:* Snell et al. (ICLR 2025), Hariri et al. (`arXiv:2608.04001`), Bi et al. (ICML 2025) – viz [`sources/extracts/06_frontier_adjacent_2025_2026.md`](../../sources/extracts/06_frontier_adjacent_2025_2026.md).
3. **Mechanistická interpretovatelnost SSM (Skip Transcoders vs. MambaLRP):**
   * Aplikace Skip Transcoderů (Paulo et al., 2025) na stavové sítě a srovnání s MambaLRP (Jafari et al., NeurIPS 2024).
4. **Teoretická analýza optimalizátoru Muon (spektrum singulárních hodnot, Muon vs. AdamW):**
   * Následně úspěšně integrována přímo do rámce Toki Pona jako **Varianta 3** v [`varianty_diplomove_prace_akademicke.md`](varianty_diplomove_prace_akademicke.md).
