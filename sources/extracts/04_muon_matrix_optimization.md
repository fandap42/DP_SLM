# Výtažky z literatury: Maticová optimalizace (rodina Muon)

> **Téma:** Teoretické základy, škálování a vývoj optimalizátoru **Muon** (*MomentUm Orthogonalized by Newton-Schulz*) a příbuzných metod (2024–2026) oproti AdamW.  
> **BibTeX klíče:** `jordan2024muon`, `liu2025muon`, `page2025muonall`, `du2026newtonmuon`, `dao2026gramns`, `yang2022mup`.

---

## 1. Vznik a matematická definice optimalizátoru Muon

### Jordan et al. (2024) – *Muon: An optimizer for hidden layers in neural networks* (`jordan2024muon`)
* **Zdroj:** Technická zpráva (`kellerjordan.github.io/posts/muon/`), oficiální repozitář (`github.com/KellerJordan/muon`, `KellerJordan/modded-nanogpt`) a teoretické odvození J. Bernsteina (`jeremybernste.in/writing/deriving-muon`).
* **Motivace:** Prvkové adaptivní optimalizátory (AdamW) ignorují 2D maticovou strukturu vah skrytých vrstev, což vede ke koncentraci aktualizací do několika dominantních singulárních směrů. Muon provádí **nejstrmější sestup ve spektrální normě** – aktualizační krok je nejbližší semi-ortogonální matice vůči Nesterovově hybnosti $M_t$.
* **Algoritmus pro 2D matici $W_{t-1} \in \mathbb{R}^{n \times m}$:**
  1. Nesterovova hybnost:
     $$M_t = \mu M_{t-1} + \nabla \mathcal{L}_t(W_{t-1})$$
  2. Aproximace polárního faktoru $O_t = UV^\top$ (kde $M_t = U\Sigma V^\top$) přes 5 kroků Newton–Schulzovy iterace pátého stupně (stabilní v `bfloat16`):
     $$X_0 = \frac{M_t}{\|M_t\|_F}, \qquad X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k \quad (k = 0,\dots,4)$$
     s koeficienty $a = 3{,}4445$, $b = -4{,}7750$, $c = 2{,}0315$.
  3. Aktualizace vah s váhovým úbytkem a úpravou podle poměru stran matice:
     $$W_t = W_{t-1} - \eta_t \left(\gamma_t O_t + \lambda W_{t-1}\right)$$
* **Hybridní dělení parametrů:** Muon se aplikuje na 2D skryté matice (projekce Attention, MLP), zatímco 1D parametry (RMSNorm, biasy) a embeddingy / LM head používají AdamW.
* **Paměť a režie:** U 2D vrstev vyžaduje pouze 1 stavový buffer ($M_t$, bez druhého momentu $v_t$ → úspora ~50 % paměti stavu optimalizátoru oproti AdamW); výpočetní režie 5 NS kroků tvoří typicky $< 1\,\%$ FLOPs při dostatečné velikosti dávky.
* **Původní výsledky:** Nové rekordy v *CIFAR-10 Speedrun* a *NanoGPT / Modded-NanoGPT* (1,35–2× vyšší výpočetní efektivita oproti vyladěnému AdamW).

---

## 2. Průmyslové škálování a novější varianty (2025–2026)

### Liu et al. / Moonshot AI (2025) – *Muon is Scalable for LLM Training* (`liu2025muon`)
* **Identifikátor:** `arXiv:2502.16982` (únor 2025)
* **Hlavní technické přínosy:**
  1. Zavedení explicitního **weight decay** a **sladění RMS velikosti aktualizace** (*update RMS matching*) vůči AdamW, čímž se stabilizovalo trénování ve velkém měřítku bez nutnosti zcela přelaďovat hyperparametry.
  2. Trénink modelu **Moonlight** (3B aktivních / 16B celkových parametrů MoE na 5,7T tokenech), který prokázal **~2× vyšší výpočetní efektivitu** oproti AdamW v compute-optimálním režimu.
  3. **Důležitá limitace (*Pretraining–Finetuning Mismatch*):** Přechod z modelu předtrénovaného pomocí AdamW na Muon až ve fázi SFT přináší menší zisk než konzistentní použití Muonu již od pre-trainingu.

> [!NOTE]
> **Ověřovací poznámka:** Článek `arXiv:2502.16982` uvádí model **Moonlight (3B/16B MoE)**. Pozdější 1T model Kimi K2 (léto 2025, s technikou MuonClip) je samostatná navazující technická zpráva, nikoli obsah tohoto únorového preprintu.

### Page et al. (2025) – *MuonAll: Muon Variant for Efficient Finetuning of LLMs* (`page2025muonall`)
* **Identifikátor:** `arXiv:2511.06086`
* **Princip:** Přetváří 1D parametry do 2D maticových tvarů tak, aby bylo možné optimalizovat celou síť jednotně pomocí Muonu (bez hybridní kombinace s AdamW), a vyhodnocuje jeho chování při finetuningu.

### Du & Su (2026) – *The Newton-Muon Optimizer* (`du2026newtonmuon`)
* **Identifikátor:** `arXiv:2604.01472` (University of Pennsylvania)
* **Princip:** Teoreticky interpretuje Muon jako implicitní Newtonovu metodu bez pravostranného předpodmínění a navrhuje **Newton-Muon** s pravostranným předpodmíněním inverzním druhým momentem aktivací $(ZZ^\top)^{-1}$. Na *Modded-NanoGPT* dosahuje cílové ztráty o ~6 % kroků dříve (~4 % kratší wall-clock čas) než standardní Muon.

### Tri Dao (2026) – *Gram Newton-Schulz* (`dao2026gramns`)
* **Zdroj:** Technický blog (`tridao.me/blog/2026/gram-newton-schulz/`)
* **Princip:** Hardwarově uvědomělá varianta Newton–Schulzovy iterace prováděná nad menší symetrickou Gramovou maticí $X X^\top \in \mathbb{R}^{n \times n}$ místo obdélníkové matice $X \in \mathbb{R}^{n \times m}$, čímž dramaticky snižuje FLOPs a využívá rychlé symetrické GEMM operace.

### Yang et al. (2022) – *Tensor Programs V ($\mu$P)* (`yang2022mup`)
* **Identifikátor:** `arXiv:2203.03466`
* **Význam pro `DP_SLM`:** Teoretický rámec pro přenos optimální rychlosti učení napříč šířkami sítě – klíčový pro férové srovnání `Muon + AdamW` vs. `AdamW` napříč škálo-úrovněmi $N$ ve **Variantě 3** (`docs/zadani/varianty_diplomove_prace_akademicke.md`, kap. 4.6).
