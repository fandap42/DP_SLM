# Oponentní kritika původního návrhu a metodická rizika (Historický záznam)

> [!NOTE]
> **HISTORICKÝ ZÁZNAM (vyřešeno):** Tento dokument archivuje ranou oponentní kontrolu původního návrhu (včetně důležitého faktického errata potvrzujícího existenci **Mamba-3**, `arXiv:2603.15569`, a orientačního odhadu GPU hodin).  
> Pro aktuální závaznou specifikaci a hloubkový audit 2026 použijte [`specifikace_diplomove_prace.md`](../zadani/specifikace_diplomove_prace.md) a [`audit_varianta2_sota_2026.md`](audit_varianta2_sota_2026.md).

---

## 1. Validní technické a konceptuální chyby (✅ Opraveno v aktuální metodice)

### Riziko 1: BPE se slovníkem $V = 256\text{–}1024$ na jazyce se 137 slovy
* **Problém:** Slovní zásoba toki pona má ~137 základních slov a 14 písmen. Pokud je slovník BPE větší než ~155:
  * buď se BPE předčasně vyčerpá (pokud je zakázáno slučování přes mezery),
  * nebo začne slučovat víceslovné fráze (*toki pona*, *jan pona*, *mi moku*), čímž se z podslovního tokenizéru stane **frázový n-gramový tokenizér** a srovnání `CHAR` vs. `BPE` vs. `WORD` ztratí čistou hierarchii granularity.
* **Řešení:** Nastavit `BPE` na $V \approx 64\text{–}100$ (skutečné podslovní/slabičné jednotky) a přísně zakázat slučování přes bílé znaky (nebo explicitně odlišit subword BPE od multi-word/SuperBPE režimu).

### Riziko 2: MLA (Multi-Head Latent Attention) na mikro-modelech (1M–50M)
* **Problém:** MLA (DeepSeek-V2/V3) byla navržena pro produkční LLM s kontextem 32k–128k a stovkami GB KV cache. Při $d_{\text{model}} = 128\text{–}256$ a krátkých větách toki pona má KV cache řádově desítky KB až jednotky MB; projekční matice $W^{DKV}, W^{UK}, W^{UV}$ přidávají parametrickou režii bez reálného paměťového přínosu.
* **Řešení:** MLA **vyřadit z mikro-experimentů na toki pona** (použít standardní MHA/GQA, případně srovnání čistý Transformer vs. Mamba vs. jednoduchý hybrid). MLA má smysl pouze u výrazně větších modelů (500M–2.8B) s dlouhým kontextem (8k–128k).

### Riziko 3: Statistický faul – náhodný efekt $u_{\text{seed}}$ se 3 úrovněmi v LMEM
* **Problém:** Odhad rozptylu náhodného efektu $\sigma^2_{\text{seed}}$ ze pouhých 3 úrovní (seedů) vede v `lme4` / `statsmodels` téměř jistě k `Singular Fit` ($\hat{\sigma}^2 \to 0$).
* **Řešení:** Buď zvýšit počet seedů na $\ge 5$ (ideálně 5–10), nebo modelovat seed jako blokový / pevný faktor, resp. random efekt vázat na jednotlivé **tréninkové běhy** (v kombinaci s opakovanými měřeními přes epochy) a větné položky v GLMM.

### Riziko 4: Epochy (1, 4, 16, 64) nejsou nezávislý faktor v ANOVA
* **Problém:** Checkpointy téhož běhu v epochách 1, 4, 16, 64 jsou **longitudinální (opakovaná) měření** se silnou autokorelací a nelineární (U-tvarovou) dynamikou přeučení. Lineární člen $\beta \cdot \text{Epochs}$ i standardní nezávislá ANOVA porušují předpoklady.
* **Řešení:** Modelovat trajektorie pomocí **LMM pro opakovaná měření s AR(1) korelací** a nelineárním členem v $\log E$ (spline / kvadratický člen), případně pomocí WSD (*Warmup-Stable-Decay*) větví v konkrétních bodech rozpočtu.

### Riziko 5: Masivní nepoměr parametrů a dat (50M parametrů na 1M tokenů)
* **Problém:** Při 1M tokenů a 50M parametrech je poměr $D/N = 0{,}02$ (vs. Chinchilla $20$). Při 64 epochách si 50M model celý korpus doslova zapamatuje nazpaměť.
* **Řešení:** Omezit rozsah modelů v hlavním pokusu na rozumnou mikro-škálu ($10^5$ až $10^7$ parametrů) a explicitně formulovat cíl jako **měření dynamiky přeučení ($R_{\text{crit}}$) a efektivních dat ($D_{\text{eff}}$)** v datově omezeném režimu (Muennighoff et al., 2023).

### Riziko 6: Lingvistická validita BLiMP-Toki Pona
* **Problém:** Toki pona je extrémně multifunkční a kontextový jazyk bez flexe – je nutné ověřit, že negativní věty $S^-$ jsou skutečně jednoznačně negramatické a netestují pouze triviální šum.
* **Řešení:** Zaměřit generátor na striktní syntaktická pravidla (*li* po *mi/sina* vs. ostatní podměty, povinné *e* před přímým předmětem, jednoznačně chybný výskyt *pi* před jedním modifikátorem, pozice *la*) a doplnit manuální lingvistickou kontrolu vzorku párů.

---

## 2. 🚨 Faktické erratum k původní oponentní poznámce (Ověřeno 12/2026)

> [!CAUTION]
> **Původní oponentní text („Nesmysl 3“) chybně označil Mamba-3 za LLM halucinaci!**  
> Oponentní posudek byl zjevně vygenerován starším modelem se znalostním cutoffem před březnem 2026 a tvrdil, že existuje pouze Mamba-1 (2023) a Mamba-2 (2024) a že *„exponenciálně-lichoběžníková diskretizace, komplexní rotace stavu a MIMO“* jsou halucinace bez kódu.

**Ověřená skutečnost (viz [`sources/audit_pravosti_zdroju.md`](../../sources/audit_pravosti_zdroju.md)):**
* Článek **Mamba-3: Improved Sequence Modeling using State Space Principles** (Aakash Lahoti, Kevin Y. Li, Berlin Chen, Caitlin Wang, Aviv Bick, J. Zico Kolter, Tri Dao, Albert Gu) byl oficiálně publikován **16. března 2026** na arXiv jako **[`arXiv:2603.15569`](https://arxiv.org/abs/2603.15569)**.
* Obsahuje přesně tyto tři principy: (1) expresivnější rekurzi ze stavové diskretizace (lichoběžníkové pravidlo), (2) komplexní aktualizaci stavu (datově závislé fázové rotace) a (3) MIMO formulaci.
* Oficiální implementace je přímo v repozitáři **`state-spaces/mamba`** (`modules/mamba3.py`, exportováno jako `from mamba_ssm import Mamba3`).
* **Co z původní technické opatrnosti přesto platí:** Kompilace CUDA/Triton kernelů `mamba-ssm` vyžaduje Linux + NVIDIA GPU (`bfloat16`), na Windows či AMD ROCm může být problematická (viz [`mamba3_implementace.md`](mamba3_implementace.md)). Z tohoto důvodu zůstává platné doporučení mít záložní čistou PyTorch referenční implementaci nebo ověřit prostředí na klastru v pilotní fázi.

---

## 3. Odhad výpočetní náročnosti (L4 GPU, 24 GB VRAM)

Orientační kalkulace z oponentního auditu (pro 36 unikátních konfigurací × 3 seedy = 108 běhů po 64 epochách na korpusu ~1M tokenů s průběžným checkpointováním):

| Velikost modelu | 1 běh (64 epoch) | 36 běhů | Odhad času na L4 |
| :--- | :--- | :--- | :--- |
| ~1M parametrů | ~3 min | 36 běhů | ~2 hodiny |
| ~10M parametrů | ~20 min | 36 běhů | ~12 hodin |
| ~50M parametrů | ~1,5 hod | 36 běhů | ~54 hodin |
| **Celkem (s 50M)** | — | **108 běhů** | **~68 GPU hodin** |

*Závěr:* Omezením horní hranice na ~10M parametrů (místo 50M) klesá výpočetní náročnost na zlomek (~15–20 GPU hodin i při 5 seedech), což je pohodlně zvládnutelné na jediné L4/A100 GPU nebo školním klastru.
