# Experimental Pitfalls & Diagnostic Results (Seed 42 Full CounterFact)

## 1. Copy-Prone Subjects (`answer` inside `subject`)
- **Rule used**: `answer.strip().lower() in subject.lower()`
- In CounterFact, manufacturer/creator relations often embed the gold answer inside the subject string:
  - **`P176` (manufacturer)**: `735/911` total, `286/313` jointly recalled, **`51/59` test facts** are copy-prone (e.g., `"Fiat Idea" -> "Fiat"`, `"Toyota Corolla E140" -> "Toyota"`). Excluding them drops `P176` from `1,180` pairs to `16`.
  - **`P178` (developer/creator)**: `220/579` total, `170/305` jointly recalled, **`34/64` test facts** are copy-prone (e.g., `"Apple A5" -> "Apple"`, `"Microsoft Visual Studio" -> "Microsoft"`). Excluding them drops `P178` from `1,280` to `241` pairs.
  - **`P159` (headquarters)**: `21/80` jointly recalled (`4/22` test facts, e.g., `"Boston Bolts" -> "Boston"`), dropping `440 -> 291` pairs.
- **Hypothesis**: Overwriting only the last subject token leaves earlier brand/city tokens intact in `prompt_i`'s prefix; causal attention in subsequent recipient layers can still copy from those earlier subject tokens or clash with the injected key (explaining low `P176` self-swap before exclusion).
- **Headline impact (Seed 42)**:
  - Pre-exclusion (`6,023` pairs): Fit A transfer = `30.67%`, self-swap = `34.72%`, retention = `88.33%`.
  - Post-exclusion (`3,545` pairs): Fit A transfer = `43.92%`, self-swap = `45.75%`, retention = `96.00%`.

## 2. Specific Before vs After Numbers for `P30` and `P178` (Seed 42)
- **`P30` (continent)**:
  - Before (`441` pairs): Fit A `Trans=34.5% (152)`, `Self=34.9% (154)`, `Rand=4.5%`, `Shuf=20.4%`, `MuB=4.1%`, `NoSwap=0.0%`; Fit B `Trans=38.3% (169)`, `Self=45.8% (202)`, `Rand=2.5%`, `Shuf=7.0%`, `MuB=3.6%`.
  - After excluding 1 copy-prone test fact (`400` pairs): Fit A `Trans=35.2% (141)`, `Self=33.8% (135)`, `Rand=4.2%`, `Shuf=21.8%`, `MuB=4.2%`, `NoSwap=0.0%`; Fit B `Trans=39.8% (159)`, `Self=45.0% (180)`, `Rand=2.2%`, `Shuf=7.8%`, `MuB=3.0%`.
  - Why Fit A `P30` `Shuf=20.4% -> 21.8%`? **`P30` has only ~6–7 continent answers**, and `scale` preserves radial/centroid structure after centering; in Fit A's small train set (`998` facts) a shuffled orthogonal matrix still pushes predictions into a small frequent-continent subspace (`hypothesis`: Fit B's `4.9x` larger train matrix dilutes spurious alignment, dropping `Shuf` to `7.0%–7.8%`).
- **`P178` (developer/creator)**:
  - Before (`1,280` pairs): Fit A `Trans=24.0% (307)`, `Self=36.8% (471)`, `Rand=2.3%`, `Shuf=1.2%`, `MuB=1.7%`; Fit B `Trans=26.0% (333)`, `Self=40.2% (514)`, `Rand=1.4%`, `Shuf=0.9%`, `MuB=0.0%`.
  - After (`241` pairs): Fit A `Trans=25.3% (61)`, `Self=44.4% (107)`, `Rand=2.9%`, `Shuf=1.7%`, `MuB=2.5%`; Fit B `Trans=28.2% (68)`, `Self=46.5% (112)`, `Rand=2.5%`, `Shuf=1.7%`, `MuB=0.0%`.
  - Notice `P178` self-swap rises (`36.8% -> 44.4%` Fit A; `40.2% -> 46.5%` Fit B) after removing copy-prone items, while transfer improves slightly (`24.0% -> 25.3%`).

## 3. Small / Zero-Pair Relations
- Two relations passing `>=5%` joint recall had **1 or 0 testable pairs**:
  - `P140` (`10` test facts -> `0` different-answer test pairs; dominated by a single religion answer or incompatible test subset) and `P641` (`2` test facts -> `0` different-answer pairs).
  - `P1303` (`8` test pairs) had `Rand=37.5%`, `Shuf=62.5%`, `MuB=50.0%` post-exclusion; `P36` (`6` test pairs) had `Trans=0.0%`, `Self=16.7%`.
- Therefore, **macro-averaging must filter to relations with `>= 100` pairs** (`7` relations post-exclusion: `P103`, `P159`, `P178`, `P27`, `P30`, `P364`, `P37`).

## 4. Seed Sanity & Variance Across Seeds `42–49` (Fit A, Unfiltered Test Pairs)
- Each seed independently rebuilt the 60/20/20 subject split and sampled val/test partner pairs; off-diagonal test `case_id` overlap across all pairs of seeds `42..49` is `57–79` facts (consistent with independent 20% subject draws).
  - `42 vs 43`: `75` shared test facts (`330` vs `354`)
  - `42 vs 44`: `70` shared test facts (`330` vs `340`)
  - `43 vs 44`: `67` shared test facts (`354` vs `340`)
- Per-seed Fit A results (`layers 2–12` val sweep):
  - `seed=42`: `L=(5,9)`, `1847/6023` (`30.67%`), self-swap `34.72%`
  - `seed=43`: `L=(5,10)`, `1885/6122` (`30.79%`), self-swap `36.21%`
  - `seed=44`: `L=(8,7)`, `1831/5968` (`30.68%`), self-swap `39.33%`
  - `seed=45`: `L=(5,12)`, `1650/5872` (`28.10%`), self-swap `33.94%`
  - `seed=46`: `L=(5,12)`, `1767/5566` (`31.75%`), self-swap `36.22%`
  - `seed=47`: `L=(5,10)`, `1495/5633` (`26.54%`), self-swap `34.35%`
  - `seed=48`: `L=(5,12)`, `2015/5868` (`34.34%`), self-swap `36.66%`
  - `seed=49`: `L=(5,12)`, `1798/5606` (`32.07%`), self-swap `39.51%`
- **8-seed summary**: `mean = 30.62%`, `std(sample, ddof=1) = 2.40%` (`std(pop, ddof=0) = 2.24%`), `range = [26.54%, 34.34%]`. The tight `30.67%–30.79%` clustering on seeds `42–44` was a small-sample coincidence; full seed spread aligns with the `±3%` fact-clustered bootstrap 95% CI.
