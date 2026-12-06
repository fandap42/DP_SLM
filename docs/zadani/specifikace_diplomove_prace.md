# Specifikace diplomové práce (DP_SLM) – Aktuální závazný podklad

> **Stav:** **Závazný referenční dokument (Single Source of Truth)** – aktualizováno a auditováno v prosinci 2026.  
> **Oficiální schválené zadání (InSIS):** [`puvodni_zadani_insis.md`](puvodni_zadani_insis.md)  
> **Zvolený směr (Varianta 2):** Statistické srovnání architektur **Transformer vs. Mamba-3** na malých datech (toki pona).  
> **Autor:** Bc. František Pavlík | **Vedoucí práce:** Ing. Karel Šafr, Ph.D.  
> **Pracoviště:** Katedra statistiky a pravděpodobnosti (KSTP), FIS VŠE v Praze  
> **Jazyk práce:** **Angličtina** (sazba v LaTeXu ve fakultní šabloně FIS VŠE, citace přes BibLaTeX)  
> **Výpočetní a statistický stack:** **100 % čistý Python** (`PyTorch`, `state-spaces/mamba`, `statsmodels`, `SciPy`, `lifelines`, `matplotlib`; **R se nepoužívá**).

---

## 1. Vymezení cíle a metodické ukotvení (Proč toki pona)

Cílem diplomové práce je statisticky porovnat dvě rozdílná sekvenční paradigmata – **kauzální Transformer** (globální pozornost) a **selektivní stavový model Mamba-3** (rekurentní stav pevné velikosti, *Lahoti et al., 2026*, `arXiv:2603.15569`) – při **základním předtréninku od nuly** (*Phase 1 pre-training*, bez SFT/RL) na omezených datech napříč třemi typy tokenizace (znaky, podslova, celá slova).

### Rámování toki pona (vědecky přesné, bez nadhodnocení)
* U malých jazykových modelů ($10^5\text{–}10^7$ parametrů) na přirozených jazycích ($|V| \in [32\text{k}, 128\text{k}]$) zabírá matice vnoření většinu parametrů a zkresluje srovnání samotného sekvenčního jádra.
* Umělý minimalistický jazyk **toki pona** (~137 základních slov *ku suli*, pravidelná analytická syntax bez flexe) slouží jako **kontrolovaný hraniční případ s minimálním slovníkem** (*controlled minimal-lexicon boundary probe*):
  * většinu parametrů lze alokovat přímo do skrytých vrstev (u $N \approx 10^6\text{–}10^7$ tvoří vnoření jen ~1–4 %; vždy reportujeme $N_{\text{non-emb}}$ i $N_{\text{total}}$),
  * v jednom jazyce lze férově porovnat znakovou, podslovní i celoslovní tokenizaci s nulovým výskytem OOV,
  * pravidelná syntax (*li, e, pi, la*) umožňuje konstrukci syntaktických minimálních párů po vzoru BLiMP.
* **Meze vnější validity:** Toki pona **není** přímou zmenšeninou velkých anglických LLM (chybí morfologická flexe, Zipfovský dlouhý chvost, nižší entropie na slovo $\le 7{,}1$ bitu a malý slovník zavádí odlišný režim v self-attention – *Wies et al., 2021*; *Tao et al., 2024*). Závěry platí pro nízkozdrojový mikro-režim a slouží jako čisté srovnání induktivního zkreslení obou architektur.

---

## 2. Výzkumné hypotézy a otázka

* **H1 (Architektura × dělení textu – konfirmační):** Rozdíl v chybě na znak (BPC/BPB) mezi Mambou-3 a Transformerem se mění podle způsobu tokenizace (znaky vs. podslova vs. celá slova).
* **H2 (Rychlost zlepšování / škálování – konfirmační):** Lokální rychlost poklesu chyby při zvětšování počtu parametrů ($N$) nebo objemu dat ($D$) se mezi oběma architekturami liší.
* **H3 (Gramatická pravidla – konfirmační):** Délkově normalizovaný náskok gramaticky správné věty nad chybnou ($\Delta_{\text{char}}$) se mezi architekturami liší podle typu gramatického pravidla.
* **Výzkumná otázka (Přeučení – průzkumná):** Liší se průběh validační chyby v čase a bod přeučení ($R_{\text{crit}}$) mezi Transformerem a Mambou-3 při opakovaném tréninku na stejném korpusu?

*(Korekce vícenásobného testování: konfirmační hypotézy H1–H3 tvoří jednu rodinu s Holmovou korekcí; výzkumná otázka je reportována jako explorativní.)*

---

## 3. Datové zdroje a experimentální pravidla

### 3.1 Korpus a rozdělení dat
* **Zdroje:** **Tatoeba** (krátké věty a překlady), **Wikipesija** (encyklopedické články), **Lipu Sewi** (překlady delších textů), **Poki Lapo** (delší souvislé články a komunitní tvorba).
* **Deduplikace a prevence leakage:** Exaktní i přibližná deduplikace; **group-aware split po `source_id`** (před segmentací, tvrdé `assert` pojistky nulového průniku, v `val`/`test` max 1 segment na zdrojový článek – převzato z auditu `neparametricke_metody`).
* **Oddělení vyhodnocení:** (1) trénovací sada, (2) validační sada ze stejných zdrojů, (3) testovací sada ze stejných zdrojů, (4) **testovací sada ze zcela odložených zdrojů** + oddělené vyhodnocení **nativních textů vs. překladů** (*translationese*).
* **Gramatické testy (BLiMP-Toki Pona):** Minimální páry pokrývající pravidla *li*, *e*, *pi*, *la*, slovosled a náročnější víceslovné vazby; doplnit **délkově vyrovnané a těžší páry** (prevence stropového efektu) a ruční verifikaci mluvčím.

### 3.2 Tokenizace a férovost srovnání
* **Bezztrátová tokenizace s 0 % OOV:** Byte-level základ + ověřený `verify_roundtrip` pro všechny 3 tokenizéry (`CHAR`, `BPE` s $|V| < 137$ bez slučování přes mezery, `WORD` s byte-fallbackem a logováním byte-fallback rate). **Pozor:** přilepit úvodní mezeru ke slovu (styl GPT-2 `Ġ`), aby nedocházelo k „separate-space tax“ zjištěné v semestrálce 4ST508.
* **Párování architektur:** Moderní Transformer (RoPE, SwiGLU, RMSNorm, svázané embeddingy) vs. **Mamba-3** (`state-spaces/mamba`) spárované na $N_{\text{non-emb}} \pm 1\,\%$ napříč měřítky $10^5\text{–}10^7$ parametrů.
* **Vyrovnání kroků a měření výpočtu:**
  * Primárně **stejný objem znaků/bajtů na krok a stejný znakový kontext** (~280 znaků, nulová truncace) s `drop_last=True` a samostatně laděnou rychlostí učení pro každou architekturu a tokenizaci.
  * Sekundárně **exaktní účetnictví FLOPs** (ne aproximace $6ND$) a reálná propustnost (znaky/s), protože `CHAR` spotřebuje na krok více výpočtu než `WORD`.
* **Replikace a trénink:** Cílově **5 nezávislých náhodných inicializací** (min. 3), trénink v `bf16` AMP s odděleným weight decay (bez 1D parametrů), evaluace v čistém `fp32` s reportováním jak **korpusového (micro)**, tak **dokumentového (macro)** BPC/BPB.
* **Měření přeučení (WSD):** Rozvrh *Warmup–Stable–Decay* (Hägele et al., 2024) s krátkými dojezdovými větvemi ukončenými přesně na měřených epochách $e$ + kontrolní srovnání 2–3 bodů s nezávislým Cosine Decay.

---

## 4. Statistická analýza (100 % čistý Python)

Veškeré statistické modely běží přímo v Pythonu (`statsmodels`, `SciPy`, `lifelines`, `matplotlib`):

| Co ověřujeme | Hlavní metoda v Pythonu | Doplněk / robustnost | Co konkrétně testujeme |
| :--- | :--- | :--- | :--- |
| **H1:** Architektura × dělení textu | Faktorová ANOVA / OLS s HC3 na finálním BPC (`statsmodels`) + Holmova korekce | **Kvantilová regrese** ($Q_{0.90}, Q_{0.95}$) s klastrovým bootstrapem + párový Wilcoxon (Hodges–Lehmann, $r_{\text{rb}}$) | Interakce Architektura × Tokenizace v průměru i v pravém chvostu nejtěžších textů |
| **H2:** Rychlost zlepšování (škálování) | **Log-log lineární regrese s interakcemi** (`statsmodels`) + **bootstrap přes běhy** (`SciPy`) | Citlivostní nelineární fit s fixovaným/regulovaným $E$ + korelační matice parametrů | Srovnání lokálních škálovacích elasticit ($\alpha, \beta$) mezi Transformerem a Mambou-3 |
| **H3:** Gramatické testy | **Lineární smíšený model** (`statsmodels.MixedLM` s `(1 \| run_id)`) nad délkově normalizovaným $\Delta_{\text{char}}$ na vyvážených průměrech `(běh, pravidlo)` | **Dvoucestný bootstrap** přes běhy i věty (*pigeonhole bootstrap*) + $\Delta\text{SLOR}$ kontrola | Interakce Architektura × Pravidlo bez stropového efektu a délkového zkreslení |
| **Výzkumná otázka:** Přeučení | **Kubický vyhlazovací splin** (`SciPy`) pro $\hat{R}_{\text{crit}}$ + **GEE s `Autoregressive()`** a spliny epoch (`statsmodels`) + **analýza přežití** (`lifelines`: KM, Cox, Weibull AFT) | Porovnání s `N / U_D` škálováním (*Akimoto et al., 2024/2026*) | Průběh U-křivky v čase a doba do přeučení včetně pravostranně cenzorovaných běhů ($e^* = e_{\max}$) |
| **Doménová a kompoziční generalizace** | `statsmodels.MixedLM` s `(1 \| run_id)` pro spárované *in-domain vs. out-of-domain* a *nativní vs. překlady* | Robustní M-regrese (Huber/Tukey s klastrovým bootstrapem) | Odolnost architektur na nové zdroje a neviděné složeniny |

---

## 5. Historická poznámka (zvažované, ale nezvolené varianty)

Během přípravné fáze (10–12/2026) byly posouzeny i dvě alternativní cesty, které **nejsou předmětem realizace**:
* *Varianta 1 (pouze Transformer + čistá statistická hloubka)* – sloužila jako konzervativní záloha; celý její statistický aparát je zachován uvnitř zvolené Varianty 2.
* *Varianta 3 (optimalizátor Muon+AdamW vs. AdamW na Transformeru)* a *větší hybridy Mamba-3 + MLA (500M–2.8B)* – odloženo mimo rozsah diplomové práce (vhodné nanejvýš jako kontext v úvodu/diskuzi).
