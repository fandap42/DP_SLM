# Výtažky z literatury: Stavové modely (Mamba-1/2/3) vs. Transformer

> **Téma:** Evoluce selektivních SSM (Mamba-1 → Mamba-2 → **Mamba-3**), empirické srovnání s Transformery na velkých i malých datech (BabyLM), znakové modely (MambaByte, H-Net), kopírování, formální gramatika a slabiny SSM.  
> **BibTeX klíče:** `vaswani2017attention`, `gu2023mamba`, `dao2024mamba2`, `lahoti2026mamba3`, `waleffe2024empirical`, `arora2024zoology`, `jelassi2024repeat`, `merrill2024illusion`, `sarrof2024expressive`, `grazzi2025negative`, `wang2024mambabyte`, `hwang2025hnet`, `haller2024babyhgrn`, `salhan2025babylm`, `you2024shortcuts`, `chen2024stuffed`.

---

## 1. Evoluce Mamba-1 → Mamba-2 → Mamba-3

* **Gu & Dao (2023) – *Mamba* (`gu2023mamba`, `arXiv:2312.00752`):** Selektivní stavový prostor – parametry $(\Delta_t, B_t, C_t)$ závisí na vstupu $x_t$, lineární složitost $\mathcal{O}(L)$ a konstantní paměť stavu $\mathcal{O}(1)$.
* **Dao & Gu (ICML 2024) – *Mamba-2 / SSD* (`dao2024mamba2`, `arXiv:2405.21060`):** Formální dualita (*Structured State Space Duality*) mezi SSM a strukturovanou lineární pozorností; blokové maticové násobení (2–8× rychlejší trénink, větší dimenze stavu).
* **Lahoti, Li, Chen, Wang, Bick, Kolter, Dao & Gu (ICLR 2026) – *Mamba-3* (`lahoti2026mamba3`, `arXiv:2603.15569`):** **Cílová architektura pro `DP_SLM`!** Zavádí:
  1. exponenciálně-lichoběžníkovou diskretizaci,
  2. **komplexní aktualizace stavu** (datově závislé fázové rotace řešící dřívější bariéru ve *state tracking*),
  3. **MIMO formulaci** (např. rank $R=4$) zvyšující expresivitu a využití tenzorových jader bez nárůstu latence.  
  Oficiální kód: `state-spaces/mamba` (`from mamba_ssm import Mamba3`).

---

## 2. Empirický konsenzus: Kde Mamba vyhrává a kde prohrává

* **Waleffe et al. (2024) – *An Empirical Study of Mamba-based LMs* (`waleffe2024empirical`, `arXiv:2406.07887`):** Rozsáhlé kontrolované srovnání na 8B parametrech: čistá Mamba drží krok v perplexitě, ale zaostává v přesném kopírování, few-shot ICL (MMLU) a long-context vyhledávání; **Mamba-2-Hybrid** (~7 % vrstev pozornosti) porazil čistý Transformer na všech 12 benchmarcích.
* **Arora et al. (ICLR 2024) – *Zoology* (`arora2024zoology`, `arXiv:2312.04927`) & Jelassi et al. (ICML 2024) – *Repeat After Me* (`jelassi2024repeat`, `arXiv:2402.01032`):** ~82 % rozdílu v perplexitě mezi SSM a Transformery plyne z asociativního vyhledávání (MQAR); v přesném kopírování potřebují Transformery řádově méně dat než čisté SSM.
* **Formální gramatika a stav:** *Merrill et al. (ICML 2024, `merrill2024illusion`, `arXiv:2404.08819`)* ukázali, že Mamba-1/2 leží stejně jako Transformery v $\mathsf{TC}^0$; *Sarrof et al. (NeurIPS 2024, `sarrof2024expressive`, `arXiv:2405.17394`)* odlišili výhodu SSM u *star-free* stavového sledování; *Grazzi et al. (ICLR 2025, `grazzi2025negative`, `arXiv:2411.12537`)* dokázali, že záporná/komplexní vlastní čísla bariéru prolamují (přímý předchůdce Mamba-3).

---

## 3. Znakové modely, malá data (BabyLM) a specifické slabiny SSM

* **Wang et al. (COLM 2024) – *MambaByte* (`wang2024mambabyte`, `arXiv:2401.13660`) & Hwang, Wang & Gu (2025) – *H-Net* (`hwang2025hnet`, `arXiv:2507.07955`):** Mamba má silný induktivní bias pro lokální znakové/bajtové vzory (*MambaByte* od 353M poráží bajtové Transformery na $L=8192$; *H-Net* používá Mambu jako bajtový kodér/dekodér).
* **Salhan et al. (EMNLP 2025 BabyLM) (`salhan2025babylm`, `arXiv:2510.19493`) & Haller et al. (BabyLM 2024) (`haller2024babyhgrn`, `arXiv:2412.15978`):** **Klíčová opora pro `DP_SLM`!** Na 10M–100M slov BabyLM dosahuje Mamba (125M) na gramatických testech BLiMP svého maxima právě na **krátkých až středních sekvencích (128–512 tokenů)** – což vědecky legitimizuje srovnání induktivního zkreslení na krátkých sekvencích toki pona (nikoli srovnání rychlosti/VRAM!).
* **Patologie Mamby na malých datech:** *You et al. (2024, `you2024shortcuts`, `arXiv:2410.15678`)* popsali sklon Mamby k lokálním zkratkám (*local pattern shortcuts*) a *Chen et al. (2024, `chen2024stuffed`, `arXiv:2410.07145`)* problém přehlceného stavu (*Stuffed Mamba*).
* **Mezera v literatuře pro `DP_SLM`:** Systematické, statisticky replikované srovnání **Transformer vs. Mamba-3** v mikro-škále ($10^5\text{–}10^7$ parametrů) napříč znakovou, podslovní a slovní tokenizací dosud nebylo publikováno.
