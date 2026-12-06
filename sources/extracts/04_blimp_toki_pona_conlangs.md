# Výtažky z literatury: BLiMP, Toki Pona, umělé jazyky a evaluační metodika

> **Téma:** Syntaktické minimální páry (BLiMP), délkové zkreslení a SLOR, stávající NLP výzkum toki pona a umělých jazyků (*conlangs*), problém *translationese* a vnější validity.  
> **BibTeX klíče:** `warstadt2020blimp`, `lau2017grammaticality`, `lang2014toki`, `eldan2023tinystories`, `huang2026tokipona`, `huang2025tokiponachange`, `jeong2026conlangbench`, `alper2026conlangcrafter`, `kallini2024impossible`, `cotterell2018all`, `doshi2024translationese`.

---

## 1. Syntaktické minimální páry (BLiMP) a délkové zkreslení

* **Warstadt et al. (TACL 2020) – *BLiMP* (`warstadt2020blimp`, `arXiv:1912.00582`):** 67 000 minimálních párů pro zero-shot vyhodnocení gramatické přijatelnosti autoregresivních LM ($P(S^+) > P(S^-)$). Přímý metodický vzor pro `src/evaluation/grammar_generator.py`.
* **Lau, Clark & Lappin (Cognitive Science 2017) – *Grammaticality, Acceptability, and Probability* (`lau2017grammaticality`):** Ukazují, že nenormalizované $\log P(S)$ systematicky penalizuje delší věty (přímá příčina délkového zkreslení odhaleného v našem pilotu na `mandatory_e_marker`!). Zavádějí délkovou/frekvenční normalizaci **MeanLP** a **SLOR**: $\text{SLOR}(S) = \frac{\log P_{\text{LM}}(S) - \log P_{\text{unigram}}(S)}{|S|}$.
* **Dopad na `DP_SLM`:** Místo binární accuracy (která naráží na strop 99,6 % u `WORD`) používáme jako hlavní odezvu pro H3 **spojitý délkově normalizovaný rozdíl $\Delta_{\text{char}}$** (a $\Delta\text{SLOR}$ jako citlivostní kontrolu) v lineárním smíšeném modelu s dvoucestným bootstrapem.

---

## 2. Toki Pona a umělé jazyky (conlangs) v NLP (2023–2026)

* **Sonja Lang (2014) – *Toki Pona: The Language of Good* (`lang2014toki`):** Kanonický základ *pu* (~120 slov, později *ku suli* ~137 slov) s pravidelnou analytickou SVO syntaxí (*li, e, pi, la*).
* **Huang & Wu (SCiL 2026) – *Examining the Limits of Word2Vec with Toki Pona* (`huang2026tokipona`, `arXiv:2606.17299`) & Huang & Joo (2025) (`huang2025tokiponachange`, `arXiv:2508.10246`):** Zatím jediné recenzované NLP práce přímo na toki pona (statické 24D embeddingy na Discord korpusu ~7,95M tokenů s ~23 % jazykového šumu a diachronní korpusová analýza). **Potvrzuje, že dosud neexistuje recenzovaná studie srovnávající autoregresivní Transformer vs. Mamba na toki pona.**
* **Conlangy jako kontrolované laboratoře (2024–2026):** *Jeong et al. (2026, `jeong2026conlangbench`, `arXiv:2608.03505`)* (*ConlangBench*, 21 conlangů včetně toki pona), *Alper et al. (ACL 2026, `alper2026conlangcrafter`)* (*ConlangCrafter*), *Kallini et al. (ACL 2024, `kallini2024impossible`, `arXiv:2401.06416`)* (*Mission: Impossible Language Models*) a *Eldan & Li (2023, `eldan2023tinystories`)* (*TinyStories*).

---

## 3. Meze vnější validity a *translationese*

* **Cotterell et al. (NAACL 2018) – *Are All Languages Equally Hard to Language-Model?* (`cotterell2018all`, `arXiv:1806.03743`):** Flektivní morfologie je klíčovým zdrojem obtížnosti jazykového modelování – toki pona bez flexe tedy nereprezentuje morfologicky bohaté jazyky.
* **Doshi, Dabre & Bhattacharyya (2024) (`doshi2024translationese`, `arXiv:2403.13638`):** Překladový jazyk (*translationese*, typický pro Tatoebu a *Lipu Sewi*) mění syntaktickou i lexikální distribuci oproti nativním textům → v `DP_SLM` vyhodnocujeme **nativní vs. překladové zdroje odděleně**.
