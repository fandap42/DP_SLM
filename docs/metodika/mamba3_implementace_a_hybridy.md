# Technické poznámky: Implementace Mamba-3 a zvažované hybridní architektury

> **Zdroj:** Export z NotebookLM (`Sources/Trénování modelů Mamba-3.html` a `Notes/Hybridní modely Mamba-3.html`).  
> Obsahuje ověřené technické detaily knihovny `state-spaces/mamba` pro mikro-modely na toki pona (Varianta 2) i archivovaný návrh většího hybridního experimentu (Mamba-3 + MLA na 500M–2.8B parametrech).

---

## 1. Oficiální implementace Mamba-3 (`state-spaces/mamba`)

* **Repozitář:** `https://github.com/state-spaces/mamba`
* **Článek:** Lahoti et al. (2026), *Mamba-3: Improved Sequence Modeling using State Space Principles* (`arXiv:2603.15569`).
* **Modul:** `mamba_ssm/modules/mamba3.py`, exportovaný přímo jako `from mamba_ssm import Mamba3`. Podporuje režimy SISO i MIMO (`is_mimo=True`, `mimo_rank=4`).

### Instalace ze zdrojových kódů (Linux + NVIDIA CUDA 11.6+)
Protože stabilní wheel na PyPI nemusí vždy obsahovat nejnovější Mamba-3 jádra, README doporučuje instalaci přímo z GitHub repozitáře:
```bash
# Základní instalace bez CUDA selective_scan (čistší pro rychlý start):
pip install git+https://github.com/state-spaces/mamba.git --no-build-isolation

# Plná kompilace s CUDA selective_scan jádry:
MAMBA_KEEP_CUDA_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE pip install git+https://github.com/state-spaces/mamba.git --no-build-isolation
```

### Minimální příklad vrstvy Mamba-3 v PyTorchi
```python
import torch
from mamba_ssm import Mamba3

batch, seq_len, dim = 4, 1024, 768
x = torch.randn(batch, seq_len, dim, dtype=torch.bfloat16, device="cuda")

layer = Mamba3(
    d_model=dim,
    d_state=128,          # Dimenze skrytého stavu SSM
    headdim=64,           # Dimenze hlav
    is_mimo=True,         # Aktivace MIMO režimu
    mimo_rank=4,          # Rank pro MIMO
    chunk_size=16,        # 64 / mimo_rank pro bfloat16 (resp. 32 / mimo_rank jinak)
    is_outproj_norm=False,
    dtype=torch.bfloat16,
).to("cuda")

out = layer(x)
```

### Důležitá technická specifika pro mikro-modely na Toki Pona
1. **Datový typ `bfloat16` a AMP:** Jádra Mamba-3 jsou optimalizována pro `torch.bfloat16` na GPU (Ampere/Hopper/Blackwell). Parametry je vhodné držet v `fp32` s PyTorch AMP (`bf16`), protože rekurentní dynamika SSM je citlivá na numerickou přesnost.
2. **Malé dimenze (`d_model`):** Oficiální CUDA/Triton jádra předpokládají hardwarové velikosti bloků (typicky `headdim=64`, `chunk_size=16`). Při $d_{\text{model}} = 128$ vycházejí 2 hlavy (`128 / 64`), což funguje; pro ještě menší dimenze (např. `d_model=64`) je nutné v pilotu ověřit podporu jader, případně pro nejmenší běhy použít čistou PyTorch implementaci.
3. **Vyrovnání parametrů ($N_{\text{non-emb}}$):** Blok Mamba-3 má jinou strukturu než blok Transformeru (MHA + MLP). Pro férové srovnání je nutné sladit $N_{\text{non-emb}}$ na $\pm 1\,\%$ (např. úpravou počtu vrstev nebo šířky MLP u Transformeru – v originální Mamba-1/2/3 literatuře odpovídají ~2 SSM bloky jedné Transformer vrstvě).
4. **Délka kontextu při tréninku:** Věty v toki pona jsou krátké – trénink musí probíhat na spojených souvislých blocích/odstavcích (např. 128–512 tokenů, s ekvivalentním počtem znaků napříč `CHAR`/`BPE`/`WORD`), aby se projevily rozdíly v modelování sekvenčních závislostí.
5. **Předtrénované váhy:** Oficiální checkpointy `state-spaces` na Hugging Face zahrnují Mamba-1 a Mamba-2 (130M–2.8B). Komunitní model `RtaForge/Mamba3-2.7B` na HF je pouze komunitní konverze/adaptace, nikoli oficiální checkpoint autorů. Pro diplomovou práci na toki pona se stejně trénuje **od nuly (from scratch)**.

---

## 2. Archivovaný alternativní návrh: Hybrid Mamba-3 + MLA pro větší SLM (500M–2.8B)

> [!NOTE]
> Tento návrh byl v NotebookLM připraven jako alternativa pro případ opuštění toki pona a využití 100 GB VRAM GPU (Colab A100/H100) na anglických korpusech s dlouhým kontextem. **Pro hlavní toki pona mikro-experimenty se MLA nepoužívá.**

* **Pracovní název:** *Škálování a paměťová efektivita hybridních architektur Mamba-3 a Multi-Head Latent Attention (MLA) u malých jazykových modelů.*
* **Koncept hybridního bloku:** Střídání 3 bloků Mamba-3 (MIMO $R=4$, $\mathcal{O}(L)$) a 1 bloku MLA (down-projection $c_t^{KV} \in \mathbb{R}^{d_c}$ s $d_c \in \{256, 512\}$, decoupled RoPE $d_R = 64$, absorb operace $W_{QK} = W_{UQ} W_{UK}^\top$ pro dekódování).
* **Faktorová mřížka (alternativní):**
  * Architektura: Transformer (GQA) vs. Mamba-3 vs. Hybrid 3:1 vs. Hybrid 7:1
  * Velikost modelu: ~500M vs. ~1.5B parametrů
  * Délka kontextu: 8k, 32k, 128k tokenů
  * Latentní dimenze MLA: $d_c \in \{256, 512\}$
* **Trénink / konverze:** Pre-training od nuly (20–50B tokenů SlimPajama / FineWeb-Edu) nebo rychlejší konverze existujících GQA modelů (SmolLM2 / Qwen2.5) metodou **TransMLA** (Meng et al., 2025; SVD dekompozice + ~6B tokenů doladění).
* **Evaluace:** Perplexita, MMLU, GSM8K, ARC-Challenge, BLiMP, *Needle In A Haystack* (NIAH 8k–128k), nekomutativní *State Tracking* (Shell Game / permutační grupy), reálná alokace VRAM pro KV cache a propustnost (tokens/s).
