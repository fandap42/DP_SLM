# Pravidla gramatiky Toki Pona pro tvorbu evaluačních testů

Toki pona je umělý jazyk navržený kanadskou lingvistkou Sonjou Lang v roce 2001 (oficiální kniha *Toki Pona: The Language of Good*, zkráceně *pu*).

## 1. Syntaktická struktura
Jazyk je přísně izolační se slovosledem SVO:
- `[Subjekt] + li + [Predikát] + e + [Objekt]`
- Pokud je subjektem pouze samotné zájmeno `mi` (já) nebo `sina` (ty), částice `li` se **vynechává**:
  - `mi moku.` (Správně) vs. `*mi li moku.` (Chybně)
  - `sina lape.` (Správně) vs. `*sina li lape.` (Chybně)
- U všech ostatních podmětů (3. osoba, jména, složené podměty) je `li` **povinné**:
  - `soweli li moku.` (Správně) vs. `*soweli moku.` (Chybně)

## 2. Přechodná slovesa a částice `e`
- Přímý předmět je vždy uvozen částicí `e`:
  - `ona li moku e kili.` (Správně) vs. `*ona li moku kili.` (Chybně)

## 3. Skupinová částice `pi`
- Přívlastek stojí vždy za řídícím jménem: `tomo telo` = dům vody (koupelna).
- Pokud je přívlastek složený ze dvou a více slov, používá se `pi`:
  - `tomo pi telo nasa` = dům bláznivé vody (hospoda)
- Použití `pi` před jediným slovem je hrubou gramatickou chybou:
  - `*tomo pi telo` (Chybně) -> správně je `tomo telo`.

## 4. Kontextová spojka `la`
- Kontextový člen, podmínka nebo časové určení se odděluje spojkou `la`:
  - `tenpo ni la mi toki.` (Nyní mluvím.)

---

## 5. Metodická pravidla pro skórování párů (po auditu 12/2026)
- **Prevence délkového zkreslení:** Páry v toki pona se často liší o jedno slovo/částici (`li`, `e`, `pi`). Nesmí se používat surový součet $\log P(S)$ – skóre se normalizuje na znak $\Delta_{\text{char}} = \frac{\log P(S^+)}{|S^+|_c} - \frac{\log P(S^-)}{|S^-|_c}$ (příp. kontrolní $\Delta\text{SLOR}$, *Lau et al., 2017*).
- **Prevence stropového efektu:** Stávající jednoduché páry vedou u `WORD` modelů k 98–99,6 % binární přesnosti. Proto je hlavní odezvou **spojitý rozdíl $\Delta_{\text{char}}$** a sadu je nutné rozšířit o délkově vyrovnané a těžší konstrukce (vnořené `pi`, delší vzdálenost podmětu a `li`, kontextová disambiguace slovních druhů) s ověřením zkušeným mluvčím.
