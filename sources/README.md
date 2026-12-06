# Externí zdroje a ověřená literatura (`sources/`)

Tato složka obsahuje **externí vědecké zdroje, tematické výtažky z primárních článků, audit pravosti a ověřenou BibTeX bibliografii** extrahovanou a ověřenou z exportu NotebookLM (`Takeout/NotebookLM/Diplomka`, prosinec 2026).

> Interní poznámky, zadání v InSIS, metodické návrhy a prezentace jsou odděleny ve složce [`docs/`](../docs/README.md).

---

## Struktura složky `sources/`

| Soubor | Obsah a účel |
| :--- | :--- |
| [`audit_pravosti_zdroju.md`](audit_pravosti_zdroju.md) | **Kompletní audit pravosti všech 90 zdrojů z NotebookLM (+ 236 nalezených odkazů):** ověření existence, autorů a arXiv/ACL ID, odhalené faktické chyby (např. mylné označení Mamba-3 za halucinaci, kolize s CERN fyzikou u Muonu, záměna Moonlight vs. Kimi K2), seznam rozbitých OpenReview CAPTCHA stránek a vyloučených nekvalitních/SEO/off-topic zdrojů. |
| [`references.bib`](references.bib) | **Ověřená BibTeX databáze (41 primárních akademických a technických referencí)** připravená k přímému citování v `thesis/` (kompatibilní s `thesis/DP_reference.bib`). |
| [`extracts/01_scaling_laws_data_constrained.md`](extracts/01_scaling_laws_data_constrained.md) | **Škálovací zákony a datově omezený režim:** Kaplan (2020), Chinchilla/Hoffmann (2022), Muennighoff (2023), Chang et al. (2024), Wang et al. (2024 Dense vs. MoE), Kiyomaru et al. (EACL 2026 Synthetic Data), ATLAS (Longpre et al., 2025). |
| [`extracts/02_tokenization_vocabulary_bytes.md`](extracts/02_tokenization_vocabulary_bytes.md) | **Tokenizace, velikost slovníku a bajtové škálování:** Sennrich BPE (2016), Tao et al. (NeurIPS 2024 Vocabulary Scaling), Pagnoni et al. BLT (ACL 2025), Limisiewicz et al. Compute Optimal Tokenization (2026, ~60 bajtů/parametr), Yu Vocabulary Curriculum (2025), Chowdhury & Woolf BPB (MeLLM @ ACL 2026). |
| [`extracts/03_ssm_mamba3_mla_hybrids.md`](extracts/03_ssm_mamba3_mla_hybrids.md) | **Stavové modely (Mamba-1/2/3), MLA, hybridy a interpretovatelnost:** Gu & Dao (2023), Dao & Gu Mamba-2/SSD (ICML 2024), Lahoti, Dao, Gu et al. Mamba-3 (`arXiv:2603.15569`), DeepSeek-V2 MLA (`arXiv:2405.04434`), Meng et al. TransMLA (`arXiv:2502.07864`), Jafari et al. MambaLRP (NeurIPS 2024), Paulo et al. Skip Transcoders (`arXiv:2501.18823`). |
| [`extracts/04_muon_matrix_optimization.md`](extracts/04_muon_matrix_optimization.md) | **Maticová optimalizace (rodina Muon):** Keller Jordan Muon (2024) & Bernstein *Deriving Muon*, Liu et al. / Moonshot AI *Muon is Scalable* (`arXiv:2502.16982`), Page et al. MuonAll (`arXiv:2511.06086`), Du & Su Newton-Muon (`arXiv:2604.01472`), Tri Dao Gram Newton-Schulz (2026), AdaMuon (`arXiv:2507.11005`), Gauss-Newton (ICLR 2026). |
| [`extracts/05_blimp_conlangs_low_resource.md`](extracts/05_blimp_conlangs_low_resource.md) | **Lingvistická evaluace (BLiMP), umělé jazyky a nízkozdrojová adaptace:** Warstadt et al. BLiMP (TACL 2020), Lang Toki Pona (*pu*, 2014), Alper et al. ConlangCrafter (ACL 2026), Wang & Wen AI-Centric Language (2025), Imani et al. Glot500 (ACL 2023), Parmar et al. *Reuse, Don't Retrain* (2024), Xie et al. (2023), Faroz SLM CPT (2025), Touchent et al. CLM Detour (2026). |
| [`extracts/06_frontier_adjacent_2025_2026.md`](extracts/06_frontier_adjacent_2025_2026.md) | **Kontextový přesah (mimo hlavní jádro DP, vhodné do Úvodu / Diskuze):** Test-Time Scaling (Snell et al., ICLR 2025; Bi et al. Forest-of-Thought, ICML 2025; Hariri et al., `arXiv:2608.04001`; Jeong et al. SpecScale, `arXiv:2609.39334`), Next-Concept Modeling (Kumbong & Ré, `arXiv:2610.14162`), MiMo-V2.6 RL Scaling (Xiaomi, 2026). |

---

## Pravidla citování v diplomové práci

1. **Tier 1 (Recenzované konference / primární arXiv preprinty):** Citujte přímo pomocí klíčů v [`references.bib`](references.bib) (a přeneste použité položky do [`thesis/DP_reference.bib`](../thesis/DP_reference.bib)).
2. **Tier 2 (Kvalitní technické blogy a oficiální repozitáře):** Používejte jako doplňkové implementační/didaktické odkazy (Keller Jordan Muon blog, Jeremy Bernstein, Tri Dao *Gram Newton-Schulz*, Sebastian Raschka MLA, `state-spaces/mamba`, `alexwarstadt/blimp`).
3. **Tier 3 (Vyloučené / SEO / YouTube / neověřené zdroje):** **Necitujte v textu diplomové práce!** Kompletní seznam a zdůvodnění vyloučení jsou v [`audit_pravosti_zdroju.md`](audit_pravosti_zdroju.md).
