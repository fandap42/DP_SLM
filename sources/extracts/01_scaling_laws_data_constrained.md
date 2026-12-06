# Výtažky z literatury: Škálovací zákony, omezená data a více-epochové přeučení

> **Téma:** Zákony škálování jazykových modelů (2020–2026), více-epochové přeučení ($R_{\text{crit}}$), identifikovatelnost parametrů v malém měřítku a rozvrh učení WSD.  
> **BibTeX klíče:** `kaplan2020scaling`, `hoffmann2022training`, `muennighoff2023scaling`, `xue2023repeat`, `besiroglu2024chinchilla`, `pearce2024reconciling`, `porian2024resolving`, `hagele2024wsd`, `wen2024rivervalley`, `akimoto2024m3`, `chang2024parameter`, `wang2024scalingarch`, `bryant2026practical`, `yang2026multiepoch`.

---

## 1. Základní zákony škálování a rozvrh WSD

* **Kaplan et al. (2020) – *Scaling Laws for Neural Language Models* (`kaplan2020scaling`, `arXiv:2001.08361`):** Mocninný pokles křížové entropie v $N_{\text{non-emb}}$, $D$ a $C$ v 1-epochovém režimu.
* **Hoffmann et al. (2022) – *Training Compute-Optimal LLMs / Chinchilla* (`hoffmann2022training`, `arXiv:2203.15556`):** Parametrický zákon $\mathcal{L}(N, D) = E + A N^{-\alpha} + B D^{-\beta}$; při $C \approx 6ND$ doporučuje $D/N \approx 20$ tokenů/parametr (1 epocha, fixní anglické BPE).
* **Hägele et al. (NeurIPS 2024) – *Scaling Laws Beyond Fixed Training Durations (WSD)* (`hagele2024wsd`, `arXiv:2405.18392`) & Wen et al. (ICLR 2025) – *River Valley Loss Landscape* (`wen2024rivervalley`, `arXiv:2410.05192`):** Rozvrh **WSD (Warmup–Stable–Decay)** umožňuje odvětvovat krátký cooldown z jedné stabilní trajektorie za zlomek nákladů oproti nezávislým cosine běhům. **Pravidlo pro `DP_SLM`:** validační ztrátu pro epochu $e$ nikdy neměřit bez cooldownu; cooldown větvit před $e$ tak, aby skončil přesně na $e$, a ověřit 2–3 body proti Cosine Decay.

---

## 2. Datově omezený režim a skutečné přeučení (U-křivka)

* **Muennighoff et al. (NeurIPS 2023) – *Scaling Data-Constrained Language Models* (`muennighoff2023scaling`, `arXiv:2305.16264`):** Zavádí efektivní data $D' = U_D + U_D R_D^*(1 - e^{-R_D/R_D^*})$. **Kritická matematická poznámka z auditu:** Protože $\frac{\partial L}{\partial R_D} < 0$ pro každé $R_D \ge 0$, modeluje tato formule **výhradně monotónní saturaci, nikoli U-křivku přeučení** (růst validační ztráty)!
* **Xue et al. (NeurIPS 2023) – *To Repeat or Not To Repeat* (`xue2023repeat`, `arXiv:2305.13230`):** Systematicky mapuje *multi-epoch degradation* (skutečný růst validační ztráty) – bod přeučení je silně řízen velikostí datasetu $U_D$ a kapacitou $N$ (větší model na menším datasetu se přeučí podstatně dříve).
* **Akimoto, Miyagawa & Oyamada (2024, rev. 2026) – *$M^3$ Scaling Law* (`akimoto2024m3`, `arXiv:2410.12325`) & Yang, Miao & Bordelon (2026) – *A Scaling Theory of Multi-Epoch Pretraining* (`yang2026multiepoch`, `arXiv:2611.03590`):** Optimální počet epoch do přeučení $k^*$ není univerzální konstanta, ale klesá s poměrem kapacity a velikosti korpusu ($N/U_D$); na malých korpusech nastává přeučení výrazně dříve.

---

## 3. Identifikovatelnost v malém měřítku a architektonická specifika

* **Besiroglu et al. (2024) – *Chinchilla Scaling: A Replication Attempt* (`besiroglu2024chinchilla`, `arXiv:2404.10102`) & Bryant & Liu (2026) – *Practical Scaling Laws* (`bryant2026practical`, `arXiv:2605.09189`):** Dokumentují silnou kolinearitu a **„identifiability collapse“** asymptoty $E$ vůči $(\alpha, \beta)$ na omezeném rozsahu škál. **Důsledek pro `DP_SLM`:** Na 2 řádech v $N$ a 1 řádu v $D$ nepoužívat 6parametrový globální fit jako hlavní test H2, nýbrž **linearizovanou log-log regresi s interakcemi** (lokální škálovací elasticity) + bootstrap přes běhy.
* **Pearce & Song (TMLR 2024) (`pearce2024reconciling`, `arXiv:2406.12907`) & Porian et al. (NeurIPS 2024) (`porian2024resolving`, `arXiv:2406.19146`):** Ukazují, že v malých měřítkách dramaticky ovlivňují exponenty tři faktory: počítání $N_{\text{non-emb}}$ vs. $N_{\text{total}}$, zahrnutí FLOPs výstupní vrstvy a ladění hyperparametrů (LR, $\beta_2$) pro každou škálu zvlášť.
* **Wang et al. (EMNLP 2024) (`wang2024scalingarch`) & Chang et al. (EMNLP 2024) (`chang2024parameter`):** Škálovací exponenty i optimální hyperparametry jsou závislé na architektuře (podklad pro samostatné ladění LR pro Transformer a Mambu-3) a u malých modelů zásadně rozhoduje žánrová kvalita a diverzita dat (podklad pro doménové dělení korpusu).
