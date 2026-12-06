# Hloubkový vědecký a metodický audit: Varianta 2 (Transformer vs. Mamba na toki pona)

> **Datum auditu:** prosinec 2026  
> **Předmět auditu:** Diplomová práce *Small Language Models (SLM) na malých datech: statistická analýza výkonu a škálování* – Varianta 2 (Transformer vs. Mamba na korpusu toki pona)  
> **Metodika auditu:** 4 paralelní nezávislé rešerše ověřené odborné literatury (2020–2026), forenzní kontrola kódu a pilotních dat v repozitáři (`src/evaluation/`, `results/metrics/`) a následná oponentní revizní smyčka.

---

## 1. Exekutivní verdikt: Nedělám kravinu?

**Verdikt: PODMÍNĚNÉ GO (téma je originální, smysluplné a obhajitelné – ale v předchozím návrhu bylo 6 vážných metodických pastí, které je nutné opravit dřív, než spustíš hlavní experimenty).**

### Proč to MÁ smysl (skutečná mezera v literatuře k 12/2026)
1. **Nikdo toto srovnání dosud nepublikoval:** K prosinci 2026 **neexistuje recenzovaný článek**, který by systematicky porovnal autoregresivní Transformer vs. Mambu (Mamba-2/3) v mikro-škále ($10^5\text{–}10^7$ parametrů) na minimalistickém jazyce toki pona napříč třemi typy tokenizace (znaky, podslova, slova).
   * Publikované články k toki pona řeší zatím jen statické Word2Vec embeddingy (*Huang & Wu, SCiL 2026*, `arXiv:2606.17299`), korpusovou změnu jazyka (*Huang & Joo, 2025*, `arXiv:2508.10246`) nebo testování hotových velkých LLM (*ConlangBench*, *Jeong et al., 2026*, `arXiv:2608.03505`).
   * Existující srovnání Mamba vs. Transformer cílí téměř výhradně na řádově větší modely: 125M (*BabyLM*, *Salhan et al., EMNLP 2025*), 353M–972M (*MambaByte*, *Wang et al., COLM 2024*), 1,5B (*Mamba-3*, *Lahoti et al., ICLR 2026*) nebo 8B (*Waleffe et al., 2024*).
2. **Krátké sekvence jsou obhajitelné pro *induktivní zkreslení* (nikoli pro rychlost):** *Salhan et al. (EMNLP 2025 BabyLM, `arXiv:2510.19493`)* přímo ukázali, že Mamba dosahuje na syntaktických testech BLiMP svého maxima právě na **krátkých až středních délkách sekvencí (128–512 tokenů)**. A *H-Net (Hwang, Wang & Gu, 2025, `arXiv:2507.07955`)* ukázal silný induktivní bias Mamby pro lokální znakovou/bajtovou kompresi.
3. **Vysoká přidaná hodnota pro KSTP FIS VŠE:** Většina empirických AI prací srovnává jednotlivé běhy bez intervalů spolehlivosti, bez ošetření závislosti v datech a s délkově zkreslenými benchmarky. Statisticky čistá studie v kontrolovaném prostředí je na katedře statistiky silně obhajitelná.

---

## 2. Stav aktuálního vědění (State of the Art 2020–2026)

### 2.1 Transformer vs. Mamba (SSM)
| Oblast | Ověřený konsenzus literatury | Klíčové zdroje |
| :--- | :--- | :--- |
| **Velká měřítka (130M–8B, BPE)** | Čistá Mamba drží krok v perplexitě a má lineární složitost $\mathcal{O}(L)$ s konstantní pamětí $\mathcal{O}(1)$, ale zaostává v přesném kopírování, vyhledávání v kontextu (MQAR) a few-shot ICL. Nejlépe vycházejí **hybridy** (Mamba + malé procento vrstev pozornosti). | Gu & Dao (2023, `2312.00752`); Dao & Gu Mamba-2 (2024, `2405.21060`); Waleffe et al. (2024, `2406.07887`); Arora et al. (ICLR 2024, `2312.04927`); Jelassi et al. (ICML 2024, `2402.01032`) |
| **Formální gramatika a stav (2024–2026)** | Mamba-1/2 nepřekračují třídu $\mathsf{TC}^0$ kvůli omezení přechodové matice na kladná vlastní čísla; **záporná/komplexní vlastní čísla** tuto bariéru prolamují. Na tom staví **Mamba-3 (2026)** s lichoběžníkovou diskretizací, komplexními rotacemi a MIMO. | Merrill et al. (ICML 2024, `2404.08819`); Sarrof et al. (NeurIPS 2024, `2405.17394`); Grazzi et al. (ICLR 2025, `2411.12537`); Lahoti et al. Mamba-3 (ICLR 2026, `2603.15569`) |
| **Znaková / bajtová úroveň** | Mamba má silný lokální induktivní bias (lokální konvoluce + selektivní útlum); *MambaByte* (353M–972M) poráží bajtové Transformery na dlouhých kontextech ($L=8192$) a *H-Net* používá Mambu jako bajtový kodér/dekodér. | Wang et al. MambaByte (COLM 2024, `2401.13660`); Hwang, Wang & Gu H-Net (2025, `2507.07955`) |
| **Malá data (BabyLM 10M–100M slov)** | Na 10M–100M slov jsou moderní SSM/lineární RNN konkurenceschopné na BLiMP; Mamba vrcholí na kratších kontextech (128–512 tokenů). Zároveň byly popsány specifické slabiny Mamby: tendence k lokálním zkratkám (*local pattern shortcuts*) a přehlcování příliš velkého stavu (*Stuffed Mamba*). | Haller et al. BabyHGRN (2024, `2412.15978`); Salhan et al. (EMNLP 2025 BabyLM, `2510.19493`); Lee et al. (2025, `2510.26912`); You et al. (2024, `2410.15678`); Chen et al. (2024, `2410.07145`) |

### 2.2 Umělé jazyky, slovník a „embedding bottleneck“
* **Conlangy jako vědecké sondy (2024–2026):** Umělé a řízené jazyky jsou zavedeným nástrojem pro izolaci syntaktické generalizace bez kontaminace z internetu (*Kallini et al., ACL 2024*; *Allen-Zhu & Li, 2023*; *Taguchi & Sproat, ACL 2026*; *Alper et al., ACL 2026*; *ConlangBench, 2026*).
* **Škálování slovníku není jednosměrné:** *Tao et al. (NeurIPS 2024, `2407.13623`)* ukázali, že optimální velikost slovníku roste mocninně s velikostí modelu. *Huang et al. (ICML 2025, Over-Tokenized Transformer, `2501.16975`)* ukázali, že příliš malý vstupní slovník naopak nutí spodní vrstvy skládat fragmenty a *Wies et al. (ICML 2021, `2105.03928`)* dokázali teoretický *rank/vocabulary bottleneck* v self-attention při malém $|V|$. *Limisiewicz et al. (TMLR 2026, `2605.01188`)* pak ukázali, že compute-optimal škálování se řídí objemem dat v **bajtech**, nikoli v tokenech.

### 2.3 Škálování na omezených datech a více-epochové přeučení
* *Muennighoff et al. (NeurIPS 2023, `2305.16264`)* zavedli koncept efektivních dat $D'$ pro opakované epochy, ale **jejich formule modeluje výhradně monotónní saturaci, nikoli U-křivku přeučení**.
* Novější práce (*Xue et al., NeurIPS 2023*, `2305.13230`; *Akimoto et al., 2024/2026*, `2410.12325`; *Yan et al., 2025/2026*, `2511.13421`; *Yang, Miao & Bordelon, 2026*, `2611.03590`) ukazují, že **neexistuje univerzální konstanta epoch** – optimální počet epoch do přeučení klesá s poměrem $N/U_D$ (větší model na menším korpusu se přeučí podstatně dříve).
* *Besiroglu et al. (2024, `2404.10102`)*, *Pearce & Song (TMLR 2024, `2406.12907`)*, *Porian et al. (NeurIPS 2024, `2406.19146`)* a *Bryant & Liu (2026, `2605.09189`)* upozorňují na **kolaps identifikovatelnosti** 5–6parametrových škálovacích zákonů na úzkém rozsahu škál (asymptota $E$ se zaměňuje za exponenty $\alpha, \beta$).
* *Hu et al. (2024)*, *Hägele et al. (NeurIPS 2024, `2405.18392`)* a *Wen et al. (ICLR 2025, `2410.05192`)* etablovali **WSD (Warmup–Stable–Decay)** s odvětveným cooldownem jako standard pro efektivní měření více horizontů tréninku.

---

## 3. Šest kritických metodických pastí odhalených auditem (a jejich oprava)

### Past 1: Neudržitelné rámování „toki pona = věrný aerodynamický tunel pro GPT-4“
* **Problém:** Zmenšení slovníku na ~137 slov neodstraňuje *embedding bottleneck* u LLM beze změny režimu – podle *Wies et al. (2021)* a *Tao et al. (2024)* mění optimální poměr hloubky/šířky, snižuje entropii na slovo ($\le 7{,}1$ bitu), odstraňuje flektivní morfologii a část korpusu (Tatoeba, *Lipu Sewi*) tvoří překlady (*translationese*, *Doshi et al., 2024*).
* **Oprava:** Neprezentovat toki pona jako zmenšeninu GPT-4, ale přesně a obhajitelně jako **kontrolovaný hraniční případ s minimálním slovníkem**, který minimalizuje paměťovou zátěž slovníku a přesouvá většinu zátěže do sekvenčního jádra modelu. Ve vyhodnocení oddělit **nativní texty vs. překlady** (a v diskusi otevřeně přiznat meze přenositelnosti na flektivní jazyky).

### Past 2: Muennighoffova formule matematicky NEUMÍ popsat přeučení a 6parametrový fit je neidentifikovatelný
* **Problém:** Pro $D'(R_D) = U_D + U_D R_D^*(1 - e^{-R_D/R_D^*})$ platí $\frac{\partial L}{\partial R_D} < 0$ pro každé $R_D \ge 0$ – křivka je vždy přísně klesající a **nikdy nevytvoří U-křivku přeučení**. Navíc odhad 5–6 volných parametrů ($E, A, \alpha, B, \beta, R_D^*$) přes pouhé 2 řády v $N$ ($10^5\text{–}10^7$) a 1 řád v $D$ (10–100 % ze ~7M znaků) vede k těžké kolinearitě a neidentifikovatelnosti (*Besiroglu et al., 2024*; *Bryant & Liu, 2026*).
* **Oprava:**
  1. **Test hypotézy H2 (škálování):** Použít **linearizovaný log-log regresní model s interakcemi architektury** $\ln(\text{BPC}) = \beta_0 + \tau_{a,t} - \alpha_{a,t}\ln N - \beta_{a,t}\ln D + \varepsilon$ (přímo identifikovatelný, testovatelný a doplněný bootstrapem přes běhy). Protože se neodečítá neznámá neredukovatelná entropie $E > 0$, interpretují se odhadnuté směrnice $\alpha_{a,t}, \beta_{a,t}$ korektně jako **lokální škálovací elasticity** na sledovaném intervalu, nikoli jako asymptotické Chinchilla exponenty. Nelineární mocninný model s fixovanou/regulovanou asymptotou $E$ uvádět jen jako citlivostní doplněk s korelační maticí odhadů.
  2. **Přeučení (výzkumná otázka):** Bod přeučení $R_{\text{crit}} = \arg\min_e L_{\text{val}}(e)$ určovat empiricky z WSD větví (dojezd ukončený přesně na epoše $e$ + kontrolní srovnání s Cosine Decay na 2–3 bodech). Je-li $e^* < e_{\max}$, jde o pozorovaný bod přeučení ($\delta = 1$); pokud validační ztráta klesá až k $e^* = e_{\max}$, je pozorování **pravostranně cenzorované** ($\delta = 0$) a modeluje se analýzou přežití spolu se závislostí na poměru $N/U_D$ (*Akimoto et al., 2024/2026*).

### Past 3: Vyrovnání znaků na krok NENÍ vyrovnání výpočtu (iso-FLOP)
* **Problém:** Při shodném počtu znaků v kontextu a dávce zpracuje znaková tokenizace (`CHAR`) zhruba $4{,}4\times$ více tokenů na krok než slovní (`WORD`), což znamená $\sim 4{,}4\times$ více FLOPs v lineárních vrstvách a u Transformeru až $\sim 19\times$ více FLOPs v pozornosti. Zároveň aproximace $6ND$ pro srovnání Transformer vs. Mamba na různých délkách sekvencí neplatí.
* **Oprava:** Jasně oddělit a reportovat **dvě roviny srovnání**:
  1. **Primární (stejná data a stejné parametry mimo slovník):** měří datovou efektivitu a induktivní zkreslení obou architektur na stejném textu.
  2. **Sekundární (exaktní FLOPs a propustnost):** ukáže reálnou výpočetní cenu při přechodu na delší znakové sekvence (*Tao et al., 2024*; *Waleffe et al., 2024*).

### Past 4: Softwarová realita v čistém Pythonu (bez R!)
* **Problém:** Student nechce používat R, jenže v čistém Pythonu (`statsmodels` + `SciPy`):
  * `MixedLM` **neumí** AR(1) autokorelaci reziduí (podporuje jen nezávislá rezidua),
  * `statsmodels` **nemá** frekventistický binomický GLMM se zkříženými náhodnými efekty `(1|Item) + (1|Run)`,
  * `statsmodels` **nemá** nativní Tobitovu regresi,
  * a stávající kód v [`src/evaluation/stats.py`](file:///home/fandapka/Documents/git/DP_SLM/src/evaluation/stats.py#L403-L495) označuje za „GLMM“ prostý `smf.logit` s jednosměrným klastrováním na `item_id` (což by u obhajoby na KSTP neprošlo).
* **Oprava – 100% čistě Python statistická strategie (3 čisté pilíře, vše nativně spustitelné v `statsmodels`, `SciPy`, `lifelines` a `matplotlib`):**
  1. **Výkon a škálování (H1 a H2):** Faktorová analýza rozptylu na finálním BPC + log-log lineární regrese s interakcemi (`statsmodels` OLS/WLS s robustními SE HC3 + korekce vícenásobného testování + bootstrap přes běhy) a `MixedLM` s `(1 | run_id)` pro spárované srovnání *in-domain vs. out-of-domain*.
  2. **Gramatika (H3):** Přechod z problematického binárního GLMM na **spojitý délkově normalizovaný rozdíl log-pravděpodobností na znak** $\Delta_{\text{char}}$ (viz Past 5). Protože `statsmodels.MixedLM` neumí nativně řídké zkřížené náhodné efekty na statisících řádků, vyhodnocuje se $\Delta_{\text{char}}$ na **vyvážených průměrech za dvojici `(běh, pravidlo)`** (příp. na větně vycentrovaných datech po odstranění fixního efektu věty) pomocí `statsmodels.MixedLM` s `(1 | run_id)` + **dvoucestného bootstrapu přes běhy i věty** (pigeonhole bootstrap v `SciPy`/NumPy), čímž se korektně oddělí obtížnost vět i variabilita mezi běhy bez rizika *Clark 1973 fallacy*.
  3. **Průběh učení a přeučení (výzkumná otázka):** **GEE s `Autoregressive()` korelací a nelineární parametrizací epoch (spliny / faktor epochy)** (`statsmodels.genmod.gee.GEE`, marginální model zachycující U-křivku opakovaných měření v čase) + **analýza přežití v `lifelines`** (`KaplanMeierFitter` / `CoxPHFitter` / `WeibullAFTFitter`) pro pravostranně cenzorovaný bod přeučení.

### Past 5: Masivní stropový efekt (99,6 %) a délkové zkreslení v současném `BLiMP-Toki Pona`
* **Problém (forenzně prokázán na pilotních datech [`grammar_item_eval.csv`](file:///home/fandapka/Documents/git/DP_SLM/results/metrics/grammar_item_eval.csv)):**
  * **Délkové zkreslení (*length bias*):** 71,3 % párů v [`grammar_generator.py`](file:///home/fandapka/Documents/git/DP_SLM/src/evaluation/grammar_generator.py) má jiný počet slov a 85,1 % jiný počet znaků, zatímco [`score_sentence()`](file:///home/fandapka/Documents/git/DP_SLM/src/evaluation/metrics.py#L169-L206) sčítá nenormalizované $\log P(S)$. Výsledek v pilotu (`char micro d25`): u pravidla `mandatory_e_marker` ($S^+$ delší o `" e"`) je úspěšnost **0/80 = 0,0 %**, zatímco u `no_e_before_preposition` ($S^+$ kratší o `" e"`) je **12/12 = 100,0 %**!
  * **Stropový efekt:** Všech 5 `WORD` modelů má 98,1–99,6 % binární přesnosti (nejmenší `micro 25%` má paradoxně nejvyšší 99,57 %!); 450 ze 463 položek (97,2 %) má 100 % úspěšnost bez jediné chyby ⇒ binární GLMM s interakcemi kolabuje do úplné separace.
* **Oprava:**
  1. Normalizovat skóre vět na délku ve znacích $\Delta_{\text{char}} = \frac{\log P(S^+)}{|S^+|_c} - \frac{\log P(S^-)}{|S^-|_c}$ (ekvivalent $-\ln(2)\,\Delta\text{BPC}$) nebo $\Delta\text{SLOR}$ (*Lau et al., 2017*). Už na stávajících pilotních datech roste $\Delta_{\text{char}}$ přísně monotónně s velikostí modelu i dat (`+0,290 → +0,330 → +0,346 → +0,387 → +0,412`), a odstraňuje strop i separaci!
  2. Doplnit gramatickou sadu o délkově shodné a syntakticky náročnější páry (vnořené *pi*, delší vzdálenost podmětu a *li*, rozlišení slovních druhů).

### Past 6: Zastaralost při srovnání pouze Mamba-1 (2023) a drobné nesrovnalosti v pilotním kódu
* **Problém:** Porovnávat v roce 2026 jen Mamba-1 proti modernímu Transformeru (RoPE + SwiGLU + RMSNorm) vystavuje práci oprávněné námitce zastaralosti – dnes existují Mamba-2 (SSD, 2024) a Mamba-3 (2026, komplexní stavy + MIMO). Navíc `src/data/downloader.py` zatím dělí data 80/10/10 *uvnitř* zdrojů (nemá ještě skutečný hold-out celého zdroje) a `results/metrics/statistical_report.md` obsahuje zbytkové textové nesrovnalosti ze staršího běhu (např. řádek 142 vs. tabulka).
* **Oprava:** V hlavním experimentu nasadit **Mamba-3** (`state-spaces/mamba`, `arXiv:2603.15569`, případně s čistou PyTorch referencí pro pilot na CPU/ROCm), sladit `downloader.py` se zdrojovým rozdělením a před ostrým vyhodnocením opravit `src/evaluation/stats.py` a `metrics.py`.

---

## 4. Konkrétní akční plán oprav před spuštěním hlavních experimentů

1. **Prezentace (hned):** Přidat snímek *Stav aktuálního vědění*, zpřesnit statistickou část na čistý Python (bez falešného slibu R-kového binomického GLMM s AR(1) LMM; místo toho jasné propojení **Metoda → Proč → Jak ověří H1/H2/H3** včetně délkově normalizovaného rozdílu skóre pro gramatiku a marginálního modelu / analýzy přežití pro křivky učení a přeučení).
2. **Evaluace a data (před pilotem):** Opravit [`metrics.py`](file:///home/fandapka/Documents/git/DP_SLM/src/evaluation/metrics.py) (normalizace skóre vět na znak / SLOR), rozšířit [`grammar_generator.py`](file:///home/fandapka/Documents/git/DP_SLM/src/evaluation/grammar_generator.py) o těžší a délkově vyrovnané páry, upravit [`downloader.py`](file:///home/fandapka/Documents/git/DP_SLM/src/data/downloader.py) na skutečné oddělení odložených zdrojů a nativních vs. překladových textů.
3. **Model a trénink (pilot):** Doplnit Mamba-3 spárovanou na $N_{\text{non-emb}} \pm 1\,\%$, zavést exaktní výpočet FLOPs a WSD větve s kontrolním Cosine Decay sanity-checkem.
4. **Statistická pipeline:** Přepsat [`src/evaluation/stats.py`](file:///home/fandapka/Documents/git/DP_SLM/src/evaluation/stats.py) na čistě Python 3pilířovou architekturu (`statsmodels` OLS/WLS/ANOVA/MixedLM/GEE + `SciPy`/bootstrap + `lifelines`), bez falešného označení `smf.logit` jako GLMM.

---

## 5. Navázání na nálezy ze semestrální práce 4ST508 (`neparametricke_metody`)

Forenzní audit sesterského repozitáře `fandap42/neparametricke_metody` (36 běhů faktorového pokusu + 9 běhů 45epochových U-křivek na toki pona, 1 200 testovacích a 600 validačních dokumentů) přinesl pro diplomku čtyři klíčová empirická zjištění a jasný plán přenosu kódu i metod:

### 5.1 Hlavní empirická zjištění (pilotní důkazy pro `DP_SLM`)
1. **Extrémní nenormalita dokumentového BPB a převrácení pořadí v chvostu ($Q_{0.95}$):** Dokumentové BPB má šikmost `2.62–2.67` a exces špičatosti `10.5–10.9` (párové rozdíly mají špičatost `56–91`). `WORD` vyhrává v průměru (`1.283`) i mediánu (`1.184`), ale má **nejhorší 95. percentil (`2.094` vs. `2.073` BPE vs. `2.045` CHAR)** – pro srovnání Transformer vs. Mamba-3 je proto klíčové sledovat nejen průměr, ale i pravý chvost ($Q_{0.90}, Q_{0.95}$).
2. **`4.29×` podhodnocení SE bez blokového bootstrapu a `2–2.7×` dominance trénovacích seedů:** Naivní i.i.d. SE podhodnocují chybu domén až `4.29×` a u $R_{\text{crit}}$ je mezi-seedová odchylka (`seed_sd = 0.37–0.54`) 2–2,7× větší než evaluační bootstrapová SE (`0.14–0.24`). To přímo ospravedlňuje **dvoucestný bootstrap (dokumenty × běhy)** a potřebu **5 nezávislých seedů** v diplomce.
3. **Ostrá U-křivka přeučení na toki pona:** Na všech 9/9 bězích vznikla čistá U-křivka (`+1.28` až `+1.46` BPB po minimu). `WORD`/`BPE` dosáhly minima v ep. `8.0–8.5`, zatímco `CHAR` až v ep. `9.9–10.4` (~2 epochy později) a na ep. 45 je pomalejší memorizací dokonce předběhl (`2.829` vs. `2.899` a `2.973`).
4. **Silná interakce `tokenizace × měřítko`:** Výhoda `WORD` nad `CHAR` klesla **5×** od `micro/25 %` (`-0.174` BPB) k `mini/100 %` (`-0.034` BPB) – potvrzuje nutnost interakčních modelů (H1/H2).

### 5.2 Co převzít do `DP_SLM` (a co opravit při přenosu)
* **Neparametrické metody k převzetí (čistý Python):**
  1. **Kvantilová regrese (`statsmodels.QuantReg` s klastrovým bootstrapem SE)** a analýza chvostu ($Q_{0.90}, Q_{0.95}$) jako doplněk k H1/H2.
  2. **Dvoucestný blokový bootstrap** (dokumenty/položky × běhy) pro H2 a H3.
  3. **Párový Wilcoxonův test + Hodges–Lehmann + $r_{\text{rb}}$** jako neparametrická kontrola primárních kontrastů Transformer vs. Mamba-3 (vyšší síla při špičatosti rozdílů > 50).
  4. **Robustní M-regrese (Huber/Tukey s klastrovými SE)** jako citlivostní kontrola proti 3–5 % odlehlých dokumentů.
  5. **Kubický vyhlazovací splin** pro lokalizaci bodu přeučení $\hat{R}_{\text{crit}}$ před analýzou přežití (nepoužívat `KernelReg` ani lineárně interpolovaný LOWESS).
* **Nepřenášet do diplomky (kurzový balast 4ST508):** ověřování axiomů jader / srovnání 4 jader KDE, DKW vs. Čebyšev / Markov / Bernoulli factory, 1D GMM dekompozici domén, samostatnou MC simulaci síly a srovnávání 3 vyhlazovačů.
* **Technický kód k převzetí z `neparametricke_metody/src/experiment/`:**
  1. **Bezztrátová tokenizace s 0 % OOV + `verify_roundtrip`** – *ale opravit „separate-space tax“* (v `neparametricke_metody` dělal regex z každé mezery samostatný token, čímž se délky `bpe` a `word` lišily jen o 2,7 %; v diplomce přilepit úvodní mezeru ke slovu styl GPT-2 `Ġ` a logovat byte-fallback rate).
  2. **Group-aware split po `source_id` + leakage asserty** (odstraní document leakage u `poki_lapo` v současném `DP_SLM/src/data/downloader.py`).
  3. **Nulová truncace + moderní Transformer (RoPE, SwiGLU, svázané embeddingy, oddělený weight decay, `bf16` trénink + `fp32` evaluace)** + `drop_last=True` (odstraní pilovitý artefakt půlepoch v U-křivce) a reportování jak korpusového (micro), tak dokumentového (macro) BPB.
