# Neparametrické metody a analýza přežívání (propojení s 4ST508)

> **Zdroj:** Export z NotebookLM (`Sources/Semestrální práce 4ST508 pro diplomku.html`, 29. 11. 2026) + **aktualizace po dokončení a auditu semestrální práce** (`fandap42/neparametricke_metody`, 12/2026).  
> **Předmět:** 4ST508 – Neparametrické metody a analýzy přežívání (KSTP FIS VŠE, doc. RNDr. Ivana Malá, CSc. & Mgr. Ing. MUDr. Lubomír Štěpánek, Ph.D., ZS 2026/2027).

> [!IMPORTANT]
> **Aktuální stav (prosinec 2026):** Semestrální práce byla realizována **čistě v Pythonu** v samostatném repozitáři `fandap42/neparametricke_metody` (36 běhů faktorového pokusu + 9 běhů 45epochových U-křivek na toki pona). Celý forenzní audit jejích výsledků a přesný seznam metod + kódu přenášených do diplomky je shrnut v sekci 5 dokumentu [`audit_varianta2_sota_2026.md`](audit_varianta2_sota_2026.md).
>
> **Co z 4ST508 přebíráme do diplomky `DP_SLM` (čistý Python):** kvantilovou regresi a analýzu chvostu ($Q_{0.90}, Q_{0.95}$) s klastrovým bootstrapem, dvoucestný blokový bootstrap (dokumenty × běhy), párový Wilcoxonův test + Hodges–Lehmann jako citlivostní kontrolu, robustní M-regresi s klastrovými SE, kubický vyhlazovací splin pro lokalizaci $R_{\text{crit}}$ a analýzu přežití (`lifelines`).  
> **Co zůstává výhradně v semestrálce 4ST508:** ověřování axiomů jader/KDE, DKW vs. Čebyšev/Markov, 1D GMM dekompozice, samostatná MC simulace síly a srovnávání 3 vyhlazovačů U-křivky.

Původní pracovní poznámka z NotebookLM níže mapovala předběžné nápady pro R:

---

## 1. Přímé mapování metod 4ST508 na experiment `DP_SLM`

### A. Neparametrické testy hypotéz (srovnání tokenizérů a architektur)
* **Test normality (`shapiro.test`):** Ověření, že testovací BPC po jednotlivých větách (nebo rezidua přes seedy) nemají normální rozdělení → formální motivace pro neparametrické metody.
* **Friedmanův test (`friedman.test`):** Bloková neparametrická alternativa ANOVA pro porovnání 3 tokenizérů (`CHAR` vs. `BPE` vs. `WORD`) nebo 3 architektur (`Transformer` vs. `Mamba-3` vs. `Hybrid`), kde **každá testovací věta představuje jeden blok** (závislá pozorování na totožném testovacím korpusu).
* **Wilcoxonův párový test (`wilcox.test(..., paired = TRUE)`):** Post-hoc párové porovnání dvou nejlepších konfigurací na shodných testovacích větách (s korekcí pro vícenásobné testování, např. Holm/Bonferroni); případně **Mannův–Whitneyův test** pro nezávislé běhy přes náhodné seedy.
* **Exaktní binomický / znaménkový test (`binom.test`):** Přirozené testování pro binární (0/1) výsledek gramatických minimálních párů **BLiMP-Toki Pona** – ověření, zda model statisticky významně překonává náhodný tip ($H_0: p = 0{,}5$), a párové srovnání úspěšnosti dvou modelů (resp. McNemarův test).

### B. Nelineární regrese (`nls`), delta metoda a neparametrický bootstrap
* Na empirický škálovací zákon $\text{BPC}(N, D) = E + A/N^\alpha + B/D^\beta$ (příp. verzi s $D_{\text{eff}}$) aplikovat v R:
  1. **Nelineární nejmenší čtverce (`nls`)** + kovarianční matice parametrů (`vcov`) + **95% konfidenční intervaly z delta metody**.
  2. **Neparametrický párový bootstrap** (např. 1 000 iterací s ošetřením nekonvergence přes `tryCatch`) pro robustní odhad rozdělení a konfidenčních intervalů škálovacích exponentů $\alpha, \beta$ bez předpokladu normality chyb.

### C. Odhady distribuční funkce a hustoty (EDF + DKW pásy, KDE, normální směsi)
* **Empirická distribuční funkce (EDF) + 95% Dvoretzky–Kiefer–Wolfowitzovy (DKW) pásy spolehlivosti:** Distribution-free srovnání kumulativního rozdělení větného BPC mezi modely/tokenizéry a vizuální průkaz stochastické dominance.
* **Jádrový odhad hustoty (KDE) a konečné normální směsi (`mclust`):** Rozdělení chyby (BPC) po větách bývá **multimodální** (jednoduché krátké věty z Tatoeby vs. delší věty s částicemi *la*/*pi* či cizími jmény v out-of-domain datech). Dekompozice směsi odhalí podskupiny „snadných“ a „obtížných“ vět, které prostý průměrný BPC zakrývá.

### D. Analýza přežívání (Survival Analysis) – čas do konvergence
* Definice události (*event*): **počet trénovacích kroků (nebo zpracovaných znaků/tokenů) do dosažení cílového prahu** (např. $\text{BPC} < 1{,}20$ nebo $\text{BLiMP} \ge 90\,\%$).
* **Pravostranné cenzorování:** Běhy, které prahu v rámci daného výpočetního rozpočtu nedosáhnou, jsou přirozeně pravostranně cenzorované.
* **Metody:** **Kaplan–Meierovy křivky přežití** a **log-rank test** (případně Coxův model proporcionálních rizik) pro porovnání rychlosti konvergence mezi tokenizéry, architekturami nebo optimalizátory (**Muon vs. AdamW** – přímo navazuje na Variantu 3 v [`varianty_diplomove_prace_akademicke.md`](../zadani/varianty_diplomove_prace_akademicke.md)!).

---

## 2. Doporučené datové exporty z pipeline `DP_SLM` pro R

Aby bylo možné všechny výše uvedené analýzy přímo reprodukovat v R, je vhodné vedle souhrnných metrik ukládat tři čisté CSV tabulky:
1. `sentence_bpc.csv` – hodnota BPC pro každou testovací větu, doménu a konfiguraci modelu (vstup pro Shapiro–Wilk, Friedman, Wilcoxon, EDF/DKW, KDE a `mclust`).
2. `blimp_results.csv` – binární výsledek `0/1` pro každý minimální pár a pravidlo (již částečně existuje jako `results/metrics/grammar_item_eval.csv`).
3. `runs_summary.csv` & `training_trajectories.csv` – souhrnné metriky pro `nls` + bootstrap a trajektorie po krocích pro výpočet času do prahu (Kaplan–Meier / log-rank).
