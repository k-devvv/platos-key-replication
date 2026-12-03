# Layer-Depth Sweep Profile (`Qwen/Qwen2.5-0.5B` -> `Qwen/Qwen2.5-1.5B`)

Both models share 24 or 28 transformer blocks:
- Donor `Qwen/Qwen2.5-0.5B`: `24` decoder layers (`d = 896`), layers `2–18` = `8%–75%` depth.
- Recipient `Qwen/Qwen2.5-1.5B`: `28` decoder layers (`d = 1536`), layers `2–18` = `7%–64%` depth.

Validation transfer accuracy (`1,619` val pairs, Fit A `N_train = 998`, seed `42`) across **layers `2–18`** (`17 x 17 = 289` pairs):

## Peak & Plateau
- **Peak `(\ell_A, \ell_B)`**: `(5, 9)` and `(5, 14)` both hit `34.47%` validation transfer accuracy (`558 / 1,619`).
  - Near-peak plateau for donor `\ell_A = 5`:
    - `\ell_B = 2`: `25.57%`
    - `\ell_B = 3`: `28.54%`
    - `\ell_B = 4`: `28.91%`
    - `\ell_B = 5`: `32.67%`
    - `\ell_B = 6`: `32.37%`
    - `\ell_B = 7`: `34.28%`
    - `\ell_B = 8`: `33.79%`
    - **`\ell_B = 9`: `34.47%`**
    - `\ell_B = 10`: `33.72%`
    - `\ell_B = 11`: `32.80%`
    - `\ell_B = 12`: `33.97%`
    - `\ell_B = 13`: `34.10%`
    - **`\ell_B = 14`: `34.47%`**
    - `\ell_B = 15`: `33.35%` (falloff begins)
    - `\ell_B = 16`: `31.44%`
    - `\ell_B = 17`: `30.88%`
    - `\ell_B = 18`: `30.51%`

## Donor Depth Sensitivity (fixed `\ell_B = 9`)
- `\ell_A = 2`: `14.27%`
- `\ell_A = 3`: `20.82%`
- `\ell_A = 4`: `29.46%`
- **`\ell_A = 5`: `34.47%`** (`~21%` of 24-layer donor depth)
- `\ell_A = 6`: `33.35%`
- `\ell_A = 7`: `31.75%`
- `\ell_A = 8`: `31.75%`
- `\ell_A = 9`: `31.56%`
- `\ell_A = 10`: `32.06%`
- `\ell_A = 11`: `32.30%`
- `\ell_A = 12`: `31.93%`
- `\ell_A = 13`: `31.44%`
- `\ell_A = 14`: `30.88%`
- `\ell_A = 15`: `29.40%`
- `\ell_A = 16`: `29.03%`
- `\ell_A = 17`: `31.81%`
- `\ell_A = 18`: `30.27%`

## Guidance for Other Model Pairs
- Sweeping early-to-mid-late layers (**~15% to 55% depth**, every 1–2 layers) captures the donor enrichment peak and the recipient injection plateau without wasting GPU time on layer `>60%` depth.
- If running a tighter sweep on 24–32 layer models, `--layers 4-14` catches the optimal region directly.
