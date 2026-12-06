# Externí zdroje a ověřená literatura (`sources/`)

Tato složka obsahuje **ověřené vědecké zdroje, aktuální výtažky z primárních článků a BibTeX bibliografii** sladěnou se zvoleným tématem diplomové práce (**Varianta 2: Transformer vs. Mamba-3 na toki pona**).

> Interní specifikace a audit metodiky jsou ve složce [`docs/`](../docs/README.md) (hlavní zdroj pravdy: [`docs/zadani/specifikace_diplomove_prace.md`](../docs/zadani/specifikace_diplomove_prace.md)).

---

## Struktura složky `sources/`

| Soubor | Obsah a účel | Stav |
| :--- | :--- | :--- |
| [`references.bib`](references.bib) | **Ověřená BibTeX databáze** (primární články z původního NotebookLM + 2023–2026 články z prosincového auditu Varianty 2) připravená pro citování v `thesis/` | **Aktuální bibliografie** |
| [`extracts/01_scaling_laws_data_constrained.md`](extracts/01_scaling_laws_data_constrained.md) | **Škálovací zákony, omezená data a přeučení:** Kaplan (2020), Chinchilla (2022), Muennighoff (2023), Xue (2023), Besiroglu/Pearce/Porian (2024), WSD Hägele (2024) & Wen (2025), $M^3$ Akimoto (2024/2026), Bryant & Liu (2026), Yang et al. (2026) | Aktuální výtažek |
| [`extracts/02_tokenization_vocabulary_bytes.md`](extracts/02_tokenization_vocabulary_bytes.md) | **Tokenizace, slovník a bajtové škálování:** Sennrich (2016), Wies (2021), Mielke (2021), Tao (2024), Dagan (2024), Huang Over-Tokenized (2025), Pagnoni BLT (2025), Limisiewicz (2026), Chowdhury & Woolf (2026) | Aktuální výtažek |
| [`extracts/03_ssm_mamba3_vs_transformer.md`](extracts/03_ssm_mamba3_vs_transformer.md) | **Mamba-1/2/3 vs. Transformer:** Gu & Dao (2023), Dao & Gu (2024), Lahoti Mamba-3 (2026), Waleffe (2024), Arora (2024), Jelassi (2024), Merrill (2024), Sarrof (2024), Grazzi (2025), MambaByte (2024), H-Net (2025), BabyLM Haller (2024) & Salhan (2025), You/Chen (2024) | Aktuální výtažek |
| [`extracts/04_blimp_toki_pona_conlangs.md`](extracts/04_blimp_toki_pona_conlangs.md) | **BLiMP, Toki Pona, conlangy a vnější validita:** Warstadt BLiMP (2020), Lau SLOR (2017), Lang (2014), Eldan TinyStories (2023), Huang & Wu (2026), Huang & Joo (2025), ConlangBench (2026), ConlangCrafter (2026), Kallini (2024), Cotterell (2018), Doshi (2024) | Aktuální výtažek |
| [`audit_pravosti_zdroju.md`](audit_pravosti_zdroju.md) | Původní audit pravosti 90 zdrojů exportovaných z NotebookLM (vyloučené SEO/CAPTCHA položky, ověření arXiv ID) | Historický auditní log |

---

## Pravidla citování v diplomové práci
1. **Tier 1 (Recenzované konference / primární arXiv preprinty):** Citujte přímo přes klíče v [`references.bib`](references.bib) (a přeneste použité položky do [`thesis/DP_reference.bib`](../thesis/DP_reference.bib)).
2. **Tier 2 (Oficiální repozitáře a dokumentace):** `state-spaces/mamba`, `alexwarstadt/blimp`, dokumentace `statsmodels`, `SciPy`, `lifelines`.
3. **Tier 3 (Vyloučené / SEO / neověřené zdroje):** **Necitovat!** (Seznam v [`audit_pravosti_zdroju.md`](audit_pravosti_zdroju.md).)
