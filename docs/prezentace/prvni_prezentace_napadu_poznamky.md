# Seminární prezentace nápadů na téma – struktura slajdů a poznámky řečníka

> **Zdroj:** Export z NotebookLM (`Notes/První prezentace napadů na temata.html`), vyčištěný od syrových značek `[cite: ...]`.  
> **Související soubory v repozitáři:** [`slides/pavlik_seminar_uvod_tema.yaml`](../../slides/pavlik_seminar_uvod_tema.yaml).

---

## Úvodní modul: Hlavní větve současného AI výzkumu

### Obsah na slidu
* **Sub-kvadratické sekvenční architektury (SSM / Mamba-3):** Nahrazování kvadratické Attention $\mathcal{O}(L^2)$ lineární rekurzí $\mathcal{O}(L)$.
* **Optimalizace KV cache (MLA):** Řešení paměťové zdi u dlouhých kontextů pomocí latentní komprese.
* **Škálování v datové tísni (Data-Constrained Scaling Laws):** Více-epochový trénink a limity přefitování ($R_{\text{crit}}$).
* **Syntetická data a destilace:** Využití silných učitelských LLM pro tvorbu tréninkových i testovacích dat.
* **Propojení s diplomovou prací:** Testování fundamentálních vlastností těchto trendů v izolovaném a statisticky řízeném prostředí.

### Poznámky řečníka
> „Na úvod bych rád zasadil svůj diplomový výzkum do širšího kontextu současného AI výzkumu. V posledních dvou letech došlo k zásadnímu posunu: výzkum se už nesoustředí jen na extenzivní zvětšování počtu parametrů, ale na strukturální a datovou efektivitu. Rezonují čtyři hlavní témata: boj s kvadratickou složitostí (SSM / Mamba-3), paměťová zeď KV cache (MLA), datová zeď (více-epochové škálování při nedostatku unikátních dat) a syntetická data. Můj výzkum bere tyto pilíře a testuje jejich základní statistické a informačně-teoretické principy v čistém, kontrolovaném prostředí.“

---

## Nápad 1: Toki Pona jako izolovaná laboratoř

### Obsah na slidu
* **Umělý minimalistický jazyk:** Pravidelná analytická syntax bez flexe, uzavřený slovník (~137 základních slov).
* **Eliminace úzkého hrdla embeddingů (*Embedding Bottleneck*):**
  * U běžných jazyků ($|V| \in [32\text{k}, 128\text{k}]$) zabere matice embeddingů u malých modelů desítky procent až většinu kapacity.
  * U toki pona ($|V| \approx 137\text{–}140$) je podíl embeddingů řádově nižší ($\sim 1\text{–}4\,\%$ u modelů $10^6\text{–}10^7$) $\Rightarrow$ kapacita jde přímo do skrytých vrstev sítě.
* **Čistá izolace sekvenčního jádra:** Srovnání `CHAR`, `BPE` a `WORD` tokenizace bez lexikálního šumu.

### Poznámky řečníka
> „Proč právě toki pona? Když trénujete malý jazykový model na angličtině se slovníkem 32–128 tisíc tokenů, samotná matice embeddingů pohltí u modelu s několika miliony parametrů většinu kapacity. Pak netestujete, jak dobře síť modeluje sekvenci, ale jak velkou má paměť na slovíčka. Toki pona má pouze ~137 kořenových slov, takže kapacita směřuje do výpočetního jádra sítě a funguje jako čistá statistická laboratoř.“

---

## Nápad 2: Srovnání architektur (Transformer vs. Mamba-3 vs. Střídaný Hybrid)

### Obsah na slidu
* **Vybalancovaný experiment (Iso-parametry $N_{\text{non-emb}}$ a srovnatelný rozpočet):**
  * **Causal Transformer:** Globální self-attention s přímým přístupem k historii, složitost $\mathcal{O}(L^2)$.
  * **Mamba-3 (Selective SSM, Lahoti et al., 2026):** Rekurentní skrytý stav $\mathcal{O}(1)$, lichoběžníková diskretizace, komplexní stavové rotace a MIMO formulace.
  * **Střídaný Hybrid (Interleaved, např. 5:1):** Periodické kombinování vrstev Mamba-3 a Attention.

### Poznámky řečníka
> „Ve druhém bloku porovnávám sekvenční architektury při sladěném počtu ne-embeddingových parametrů. Transformer představuje náš benchmark s globální pamětí. Mamba-3 z roku 2026 zavádí přesnější diskretizaci, komplexní fázové rotace a MIMO s lineární složitostí $\mathcal{O}(L)$ a konstantním stavem $\mathcal{O}(1)$. Sledujeme, jak si rekurentní stavový model vede proti globální pozornosti v režimu malých dat.“

---

## Nápad 3: Vliv tokenizace (`CHAR` vs. `BPE` vs. `WORD`)

### Obsah na slidu
* **Tři úrovně reprezentace textu:**
  * **Znaková (`CHAR`, $|V| \approx 30$):** 5–7× delší sekvence, stres-test paměti/rekurence, nulový OOV.
  * **Podslovní (`BPE`, $|V| \approx 64\text{–}100$):** Podslovní / slabičné jednotky bez slučování přes mezery.
  * **Celoslovní (`WORD`, $|V| \approx 137\text{–}140$):** Atomická sémantická úroveň (1 token = 1 slovo).
* **Výzkumná otázka:** Kompromis mezi explicitní kompozicí v tokenizéru a implicitní kompozicí ve vrstvách sítě.

---

## Nápad 4: Overfitting v opakovaných epochách (Škálování v datové tísni)

### Obsah na slidu
* **Datově omezený režim (*Data-Constrained Scaling*):** Více-epochový trénink (1 až 64 epoch) na omezených frakcích korpusu.
* **Klesající výnosy z opakování:** Modelování efektivního objemu dat $D_{\text{eff}}$ (Muennighoff et al., 2023).
* **Detekce bodu zlomu ($R_{\text{crit}}$):** Kdy validační BPC přestává klesat a přechází v memorování (U-křivka), a jak se $R_{\text{crit}}$ liší podle tokenizace, architektury či optimalizátoru.

---

## Nápad 5: Syntetická data a destilace (rozšiřující myšlenka)

### Obsah na slidu
* **Tvorba / rozšíření BLiMP benchmarku:** Systematická generace a lingvistická verifikace minimálních párů pro toki pona.
* **Ablační idea se syntetickými parafrázemi:** Srovnání 4 epoch opakovaného organického textu oproti 1 epoše organických dat + 3 epochám syntetických parafrází (inspirace Kiyomaru et al., EACL 2026).

---

## Nápad 6: Metodika evaluace a statistická inference (jádro pro KSTP FIS VŠE)

### Obsah na slidu
* **Metriky nezávislé na tokenizaci:** Bits Per Character (BPC) a slovně normalizovaná perplexita; doménová generalizace (*in-domain* vs. *out-of-domain*).
* **BLiMP-Toki Pona:** Zero-shot gramatická přijatelnost na minimálních párech ($P(S^+) > P(S^-)$) pro pravidla *li*, *e*, *pi*, *la* a slovosled.
* **Statistický aparát:** Nelineární regrese mocninných škálovacích zákonů, faktorová ANOVA, lineární smíšené modely (LMM pro opakovaná měření) a položkové logistické smíšené modely (GLMM).

---

## Nápad 7: Průmyslový přesah na velké hybridy (kontextový závěr)

### Obsah na slidu
* **Most mezi mikro-laboratoří a velkou praxí (2025–2026):**
  * Velké průmyslové systémy kombinují lineární SSM/SWA vrstvy s komprimovanou pozorností (MLA – DeepSeek-V2/V3, TransMLA; hybrid-SWA v MiMo-V2.6) pro dlouhé kontexty (100k+ tokenů).
  * Náš kontrolovaný experiment na toki pona izoluje fundamentální zákonitosti škálování, tokenizace a sekvenčních architektur, které na obřích modelech nelze v plném faktorovém designu statisticky replikovat.
