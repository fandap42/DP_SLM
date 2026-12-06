# Ověřování teoretických odvození a volba infrastruktury

> **Zdroj:** Export z NotebookLM (`Sources/Využití Leanu v diplomové práci.html`, `Sources/GitHub vs. Hugging Face pro kódbase.html`, `Sources/Co je Hugging Face_.html`).  
> Shrnutí dvou praktických rozhodnutí pro psaní teoretické části a publikaci výsledků diplomové práce.

---

## 1. Ověřování matematických odvození (SymPy/NumPy vs. Lean 4)

### Kdy Lean 4 **nedává** smysl
* Pro standardní algebraická odvození v diplomové práci ze statistiky a ML (invariance BPC vůči velikosti slovníku, odvození lokální chyby diskretizace, maticové rovnosti v MLA nebo Newton–Schulzově iteraci) je formalizace v **Lean 4 / Mathlib** neúměrně nákladná (často 5–10× více času než LaTeX + analytický přepis).
* **Slepá skvrna autoformalizace s AI:** Při generování Lean důkazů pomocí LLM sice Lean ověří formální platnost důkazu, ale nezaručí, že AI přeložila do Leanu **stejné tvrzení** jako v textu práce (riziko nenápadného zesílení předpokladů, zúžení definičního oboru, skrytého `sorry` nebo sporných předpokladů).

### Doporučené ověřovací workflow
1. **Symbolické a numerické ověření (Python: `SymPy` + `NumPy`):** Pro všechny vzorce, derivace, logaritmy, maticové rovnosti a přepočty BPC/BPB/FLOPs napsat krátký, čitelný ověřovací skript (přístup *Program-of-Thoughts*), jehož zadání lze zkontrolovat během několika sekund.
2. **Nezávislá oponentní kontrola:** Oddělit generování teoretického textu od nezávislé revize notace, předpokladů a správnosti citací (nejčastější chyby AI v teorii jsou záměny notace mezi zdroji a chybné přiřazení citace, nikoli prostá algebra).
3. **Lean 4 pouze výběrově:** Pouze pokud by práce obsahovala vlastní netriviální teoretický důkaz (např. novou informačně-teoretickou nerovnost) a formální verifikace byla přiznána jako součást metodiky (včetně kontroly v CI).

---

## 2. Rozdělení infrastruktury: GitHub vs. Hugging Face

| Součást projektu `DP_SLM` | Primární platforma | Odůvodnění |
| :--- | :--- | :--- |
| **Zdrojový kód (`src/`, `experiments/`, `tests/`)** | **GitHub** (`fandap42/DP_SLM`) | Verzování Python balíčku, CLI nástroje (`slm-run`, `slm-analyze`), standard pro oponenty a komisi FIS VŠE |
| **Text diplomové práce (`thesis/` – LaTeX)** | **GitHub** | Automatická kompilace PDF (`DP_pavlik_SLM.pdf`) přes GitHub Actions (`.github/workflows/build-thesis.yml`) |
| **Dokumentace a ověřené zdroje (`docs/`, `sources/`)** | **GitHub** | Přímá návaznost na kód, experimenty a BibTeX citace |
| **Výsledky a grafy (`results/figures/`, `results/metrics/`)** | **GitHub** | Přímé linkování vektorových PDF/PNG grafů do LaTeXu |
| **Korpus a checkpointy (`*.tar.gz`)** | **GitHub Releases** (primárně) / **HF Hub** (volitelně) | Pro mikro-SLM velikosti jsou archivy malé (~13 MB celkem) a plně stačí GitHub Releases; HF Datasets/Models je volitelný bonus pro otevřenou komunitu |
| **Živá interaktivní ukázka k obhajobě** | **Hugging Face Spaces** (volitelně) | Jednoduchá Gradio/Streamlit aplikace pro živé srovnání generování a BLiMP skórování modelů během obhajoby |
