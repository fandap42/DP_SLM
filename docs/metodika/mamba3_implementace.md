# Technické poznámky: Implementace Mamba-3 pro mikro-modely na toki pona

> **Stav:** Aktuální technická reference pro realizaci experimentu **Transformer vs. Mamba-3** (viz [`specifikace_diplomove_prace.md`](../zadani/specifikace_diplomove_prace.md)).

---

## 1. Oficiální implementace Mamba-3 (`state-spaces/mamba`)

* **Repozitář:** `https://github.com/state-spaces/mamba`
* **Článek:** Lahoti, Li, Chen, Wang, Bick, Kolter, Dao & Gu (2026), *Mamba-3: Improved Sequence Modeling using State Space Principles* (`arXiv:2603.15569`).
* **Modul:** `mamba_ssm/modules/mamba3.py`, exportovaný přímo jako `from mamba_ssm import Mamba3`. Podporuje režimy SISO i MIMO (`is_mimo=True`, `mimo_rank=4`).

### Instalace ze zdrojových kódů (Linux + NVIDIA CUDA 11.6+)
```bash
# Základní instalace bez CUDA selective_scan:
pip install git+https://github.com/state-spaces/mamba.git --no-build-isolation

# Plná kompilace s CUDA selective_scan jádry:
MAMBA_KEEP_CUDA_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE pip install git+https://github.com/state-spaces/mamba.git --no-build-isolation
```

### Minimální příklad vrstvy Mamba-3 v PyTorchi
```python
import torch
from mamba_ssm import Mamba3

batch, seq_len, dim = 4, 256, 128
x = torch.randn(batch, seq_len, dim, dtype=torch.bfloat16, device="cuda")

layer = Mamba3(
    d_model=dim,
    d_state=64,           # Dimenze skrytého stavu SSM
    headdim=64,           # Dimenze hlav
    is_mimo=True,         # Aktivace MIMO režimu
    mimo_rank=4,          # Rank pro MIMO
    chunk_size=16,        # 64 / mimo_rank pro bfloat16
    is_outproj_norm=False,
    dtype=torch.bfloat16,
).to("cuda")

out = layer(x)
```

---

## 2. Praktická pravidla pro mikro-škálu ($10^5\text{–}10^7$ parametrů)

1. **Datový typ `bfloat16` a evaluace v `fp32`:** Jádra Mamba-3 jsou optimalizována pro `torch.bfloat16` (Ampere/Hopper/Blackwell). Parametry držet v `fp32` s PyTorch AMP (`bf16`) při tréninku; referenční evaluaci BPC/BPB a gramatických párů spouštět v čistém `fp32`.
2. **Malé dimenze (`d_model`):** CUDA/Triton jádra předpokládají hardwarové velikosti bloků (např. `headdim=64`, `chunk_size=16`). Při $d_{\text{model}} = 128$ vycházejí 2 hlavy; pro nejmenší modely ($d_{\text{model}} = 64$) je nutné v pilotu ověřit podporu jader a mít čistě PyTorch referenční fallback pro ladění na CPU/ROCm.
3. **Vyrovnání parametrů ($N_{\text{non-emb}} \pm 1\,\%$):** Blok Mamba-3 má jinou parametrickou strukturu než Transformer (MHA + SwiGLU MLP) – typicky ~2 bloky SSM odpovídají 1 vrstvě Transformeru. Párovat vždy na $N_{\text{non-emb}}$ (bez matice vnoření) a reportovat také exaktní FLOPs (ne aproximaci $6ND$).
4. **Délka kontextu a trénink od nuly:** Trénovat od nuly (*from scratch*) na stejném objemu znaků na krok a stejném znakovém kontextu napříč `CHAR`, `BPE` a `WORD` (nulová truncace, `drop_last=True`).
5. **MLA se nepoužívá:** Multi-Head Latent Attention (DeepSeek-V2/V3) je relevantní až pro dlouhé kontexty (8k–128k) a velké modely – v mikro-experimentu na toki pona se vynechává.
