# Přenos nálezů ze semestrální práce 4ST508 (`neparametricke_metody`) do `DP_SLM`

> **Stav:** Aktuální souhrn propojení mezi dokončenou semestrální prací (`fandap42/neparametricke_metody`, 4ST508) a diplomovou prací `DP_SLM`.  
> **Podrobný audit:** Viz sekce 5 v [`audit_varianta2_sota_2026.md`](audit_varianta2_sota_2026.md) a `docs/audit_nalezy.md` v repozitáři `neparametricke_metody`.

---

## 1. Klíčová empirická zjištění z pilotu 4ST508 (36 + 9 běhů na toki pona)

1. **Silná pravostranná šikmost dokumentového BPB (`skew ~ 2.6`, `kurt ~ 10.5`, rozdíly `kurt > 50`):** `WORD` vyhrává v průměru i mediánu, ale má **nejhorší 95. percentil (`2.094` vs. `2.045` CHAR)**. Pro srovnání Transformer vs. Mamba-3 je proto důležité hodnotit nejen průměr, ale i pravý chvost ($Q_{0.90}, Q_{0.95}$).
2. **`4.29×` podhodnocení SE bez blokového bootstrapu a `2–2.7×` dominance variability seedů:** Naivní i.i.d. směrodatné chyby při opakovaném hodnocení stejných dokumentů silně podhodnocují nejistotu; u $R_{\text{crit}}$ navíc trénovací rozptyl 3 seedů převyšuje evaluační nejistotu 600 dokumentů. V diplomce proto používáme **dvoucestný bootstrap (dokumenty/položky × běhy)** a cílíme na **5 seedů**.
3. **Ostrá U-křivka přeučení na toki pona:** Na všech 9/9 bězích nastal jednoznačný zlom (`WORD`/`BPE` kolem ep. 8, `CHAR` kolem ep. 10 a pomalejší memorizace).
4. **Silná interakce `tokenizace × měřítko`:** Výhoda `WORD` nad `CHAR` klesla **5×** mezi `micro/25 %` a `mini/100 %`, což potvrzuje nutnost interakčních modelů (H1, H2).

---

## 2. Co převzít do `DP_SLM` (100 % čistý Python, bez R)

### Neparametrické metody zařazené do diplomky
* **Dvoucestný blokový bootstrap** (`SciPy`/NumPy) – nahrazuje naivní parametrické CI u H2 a H3.
* **Kvantilová regrese** (`statsmodels.QuantReg` + klastrový bootstrap SE) a $Q_{0.90}, Q_{0.95}$ – rozšíření H1/H2 pro chování v chvostu.
* **Párový Wilcoxonův test + Hodges–Lehmann + $r_{\text{rb}}$** (`SciPy`) – citlivostní kontrola primárních kontrastů Transformer vs. Mamba-3.
* **Robustní M-regrese** (Huber/Tukey s klastrovým bootstrapem SE) – kontrola odolnosti vůči 3–5 % odlehlých dokumentů.
* **Kubický vyhlazovací splin** (`SciPy`) – čisté určení bodu přeučení $\hat{R}_{\text{crit}}$ pro následnou **analýzu přežití** (`lifelines`).

### Nepřenášet do diplomky (patří jen do 4ST508)
* Ověřování axiomů jader / srovnávání 4 jader KDE, DKW vs. Čebyšev / Markov / Bernoulli factory, 1D GMM dekompozice domén, samostatná MC simulace síly a srovnání 3 vyhlazovačů U-křivky (`KernelReg`, lineárně interpolovaný LOWESS).

### Technické prvky kódu k převzetí z `neparametricke_metody/src/experiment/`
* **Bezztrátová tokenizace s 0 % OOV + `verify_roundtrip`** (opravit „separate-space tax“ přilepením úvodní mezery styl GPT-2 `Ġ` a logovat byte-fallback rate).
* **Group-aware split po `source_id` + leakage asserty** (náhrada za současný `DP_SLM/src/data/downloader.py`).
* **Nulová truncace, moderní Transformer (RoPE, SwiGLU, svázané embeddingy, oddělený weight decay, `bf16` trénink, `fp32` evaluace)** + `drop_last=True` a reportování jak micro (korpusového), tak macro (dokumentového) BPB.
