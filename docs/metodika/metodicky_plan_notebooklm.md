# Metodický plán výzkumu pro diplomovou práci (export artefaktu z NotebookLM)

> **Zdroj:** Exportovaný artefakt z NotebookLM (`Artifacts/Kompletní přehled a metodický plán výzkumu pro diplomovou práci (DP_SLM).md`).  
> **Vztah k aktuální specifikaci:** Tento dokument zachycuje ucelenou pracovní syntézu nápadů z NotebookLM (včetně ablace Muon a nápadů na forky `mamba-ssm`). Pro finální, metodicky zpřísněná pravidla (např. longitudinální modelování epoch přes AR(1), kalibrace podílu embeddingů, WSD rozvrh, vyrovnání počtu znaků na krok a odložení MLA/vlastních forků) je závazný dokument [`varianty_diplomove_prace_akademicke.md`](../zadani/varianty_diplomove_prace_akademicke.md).

---

## 1. Rámcová architektura a teoretické ukotvení výzkumu

Výzkum v oblasti malých jazykových modelů (*Small Language Models* – SLM) se přesouvá od extenzivního zvětšování počtu parametrů ke strukturální a reprezentační efektivitě v podmínkách přísně omezeného datového rozpočtu (*data-constrained regime*).

### 1.1 Toki Pona jako izolovaná statistická laboratoř
Při trénování malých jazykových modelů na standardních přirozených jazycích (angličtina, čeština) vzniká metodický problém zvaný **Embedding Bottleneck**: standardní subword tokenizátory s $|V| \in \langle 32\,000, 128\,000 \rangle$ vyžadují masivní matici vnoření $E \in \mathbb{R}^{|V| \times d_{\text{model}}}$, která u modelů do 10M parametrů pohltí 30 % až 80 % celkového parametrického rozpočtu.

Minimalistický jazyk toki pona s uzavřeným lexikonem přibližně 137 základních kořenových slov a pravidelnou syntaxí tento problém zásadně redukuje:
* Při celoslovní tokenizaci ($|V| \approx 137\text{–}140$) tvoří u větších mikro-modelů (např. $N \approx 10^7$) matice embeddingů jen jednotky procent kapacity (u nejmenších modelů $N \approx 10^5$ je však podíl stále ~15–18 %, proto se sleduje $N_{\text{non-emb}}$ i $N_{\text{total}}$).
* Převážná část parametrického rozpočtu směřuje přímo do sekvenčních vrstev (Self-Attention, SSM rekurze, FFN).
* Pravidelná analytická syntax umožňuje měřit induktivní zkreslení sítě bez lexikálního šumu a flexe.

### 1.2 Konfrontace sekvenčních paradigmat
1. **Causal Self-Attention (Transformer):** Globální paměť s přímým QKV porovnáním nad celou historií, kvadratická složitost $\mathcal{O}(L^2)$ a lineárně rostoucí KV cache.
2. **Selective State Space Model (Mamba-3, Lahoti et al., 2026):** Sub-kvadratická architektura s konstantní pamětí skrytého stavu $\mathcal{O}(1)$ a lineární časovou složitostí $\mathcal{O}(L)$; využívá exponenciálně-lichoběžníkovou diskretizaci, komplexní aktualizace stavu (datově závislé fázové rotace) a MIMO formulaci.
3. **Střídaný Hybrid (Interleaved Hybrid):** Periodické řazení bloků Mamba-3 a vrstev Attention (např. v poměru 5:1 nebo 3:1), kombinující lineární rekurzi s globálním indexováním.

---

## 2. Hlavní plný faktorový experiment (pracovní návrh $3 \times 3 \times 3 \times 4$)

```text
                      [ Vstupní korpus Toki Pona ]
                                   │
         ┌─────────────────────────┼─────────────────────────┐
         ▼                         ▼                         ▼
   [ CHAR (|V|≈30) ]       [ BPE (|V|≈100) ]       [ WORD (|V|≈137) ]
         │                         │                         │
         ├─────────────────────────┼─────────────────────────┤
         ▼                         ▼                         ▼
  ┌──────────────┐          ┌──────────────┐          ┌──────────────┐
  │ Transformer  │          │   Mamba-3    │          │  5:1 Hybrid  │
  └──────┬───────┘          └──────┬───────┘          └──────┬───────┘
         │                         │                         │
         ├─────────────────────────┼─────────────────────────┤
         ▼                         ▼                         ▼
  [ SLM-Micro 1M ]          [ SLM-Mini 5M ]          [ SLM-Small 10M ]
         │                         │                         │
         └─────────────────────────┴─────────────────────────┘
                                   ▼
                [ Frakce dat: 10%, 25%, 50%, 100% ]
                [ Multi-epochy: 1, 4, 16, 64 epoch ]
```

* **Faktor A – Architektura:** Causal Transformer (RMSNorm, SwiGLU, RoPE) vs. Mamba-3 (SISO / MIMO $R=4$) vs. Střídaný Hybrid (5:1).
* **Faktor B – Tokenizace:** `CHAR` ($|V| \approx 30$, sekvence ~5–7× delší), `BPE` ($|V| \approx 64\text{–}100$, bez slučování přes bílé znaky), `WORD` ($|V| \approx 137\text{–}140$).
* **Faktor C – Velikost modelu ($N_{\text{non-emb}}$):** Micro (~1M), Mini (~5M), Small (~10M), se sladěním $N_{\text{Transformer}} \approx N_{\text{Mamba-3}} \approx N_{\text{Hybrid}} \pm 1\,\%$.
* **Faktor D – Korpusová frakce a opakování:** 10 %, 25 %, 50 %, 100 % korpusu; sledování dynamiky v epochách 1, 4, 16, 64 pro odhad $D_{\text{eff}}$ a kritického bodu přeučení $R_{\text{crit}}$.

> [!WARNING]
> **Metodická poznámka (opraveno ve `varianty_diplomove_prace_akademicke.md`):** Opakované checkpointy jednoho tréninkového běhu v epochách 1, 4, 16, 64 nejsou nezávislá pozorování pro klasickou ANOVA – musí být modelovány longitudinálně (LMM s korelační strukturou AR(1) a nelineární složkou v $\log E$) a/nebo s WSD (*Warmup-Stable-Decay*) větvemi.

---

## 3. Ablační směr: Optimalizátor Muon vs. AdamW

### 3.1 Matematická mechanika optimalizátoru Muon
Muon (*MomentUm Orthogonalized by Newton-Schulz*, Jordan et al., 2024; škálování Liu et al., 2025) provádí spektrální sestup nad 2D váhovými maticemi $W_{t-1} \in \mathbb{R}^{n \times m}$:
1. Výpočet Nesterovovy hybnosti:
   $$M_t = \mu M_{t-1} + \nabla \mathcal{L}_t(W_{t-1})$$
2. Aproximace polárního faktoru $O_t = \operatorname{polar}(M_t) = UV^\top$ pomocí 5 kroků Newton–Schulzovy iterace pátého stupně:
   $$X_0 = \frac{M_t}{\|M_t\|_F}, \quad X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k \quad (k = 0, \dots, 4)$$
   s koeficienty $a = 3{,}4445$, $b = -4{,}7750$, $c = 2{,}0315$.

### 3.2 Hybridní dělba parametrů
* **Muon (2D matice skrytých vrstev):** Projekce $Q, K, V, O$ a MLP matice u Transformeru (resp. `in_proj`, `out_proj` u Mamby). Výchozí nastavení: $\text{lr} \approx 0{,}02$, $\mu = 0{,}95$, 5 kroků NS.
* **AdamW (1D a speciální parametry):** RMSNorm váhy, biasy, vstupní embeddingy, LM head (a u SSM parametry $\Delta, A$). Výchozí nastavení: $\text{lr} \approx 10^{-3}$, $\beta_1 = 0{,}9, \beta_2 = 0{,}95$.

| Vlastnost | Čistý AdamW | Hybrid Muon + AdamW |
| :--- | :--- | :--- |
| **Operativní prostor** | Prvkový (element-wise) | Ortogonální spektrální ($UV^\top$) |
| **Stav optimalizátoru v VRAM** | $2\times$ parametry ($m_t, v_t$) | Nižší pro 2D vrstvy (pouze buffer hybnosti $M_t$) |
| **Literaturou uváděná efektivita** | $1{,}0\times$ (baseline) | $\sim 1{,}35\times\text{–}2{,}0\times$ na velkých/středních LLM (předmět ověření u SLM!) |

### 3.3 Testované hypotézy
1. **Tokenová / konvergenční efektivita:** Zda Muon na mikro-SLM dosáhne srovnatelného BPC s nižším počtem zpracovaných tokenů než vyladěný AdamW.
2. **Posun $R_{\text{crit}}$:** Zda ortogonalizace aktualizací zpomaluje nástup přeučení při opakování dat.

---

## 4. Rozšiřující architektonické koncepty (volitelné forky `mamba-ssm`)

V rámci brainstormingové fáze v NotebookLM byly navrženy čtyři volitelné architektonické úpravy realizovatelné jako lehký fork oficiálního repozitáře `state-spaces/mamba` (při zachování C++/Triton kernelů a úpravě Python obálky v `models/mixer_seq_simple.py`):

1. **Tapered Mamba-3 (TLM):** Monotonické zužování šířky vrstev od spodních k horním (kosinová křivka) při zachování celkového $N$ – hypotéza, že spodní vrstvy nesou hlavní zátěž morfosyntaxe.
2. **Mamba-3 + Local Sliding Window Attention (SWA):** Periodické lokální okno (16–32 tokenů) pro exaktní lokální vazby částic (*li, e, la, pi*).
3. **Gated DeltaNet / Delta-SSM:** Srovnání fázové rotace Mamba-3 s Delta-pravidlem (aktivní přepisování stavu, např. reset kontextu za částicí *la*).
4. **Byte Latent Mamba (BLM):** Entropické patchování bajtů (inspirované BLT, Pagnoni et al., 2025) nad jádrem Mamba-3.

> [!NOTE]
> Tyto 4 modifikace jsou **nad rámec hlavních variant diplomové práce** a slouží spíše jako zásobník témat pro kapitolu *Diskuze / Další výzkum* nebo samostatný navazující projekt.

---

## 5. Evaluace, statistika a distribuce výsledků

* **Metriky:** BPC (Bits Per Character), BPB (Bits Per Byte), slovně normalizovaná perplexita, BLiMP-Toki Pona ($\text{Acc} = \frac{1}{M}\sum \mathbb{I}(P(S_m^+) > P(S_m^-))$), kompoziční generalizace (Hold-Out Compounding).
* **Statistická inference:** Vícefaktorová ANOVA, LMM/GLMM a nelineární odhad mocninných škálovacích zákonů (Kaplan / Hoffmann / Muennighoff $D_{\text{eff}}$).
* **Infrastruktura a obhajoba:**
  * **GitHub (`fandap42/DP_SLM`):** Zdrojový kód, experimentální konfigurace, LaTeX práce, GitHub Actions CI/CD, GitHub Releases.
  * **SLURM (`experiments/scripts/run_slurm.sh`):** Dávkové spouštění mřížky na klastru FIS VŠE / MetaCentru.
  * **Hugging Face (volitelné):** Publikace korpusu a BLiMP-Toki Pona (HF Datasets), vah (HF Hub) a interaktivního Gradio dema pro obhajobu (HF Spaces).
