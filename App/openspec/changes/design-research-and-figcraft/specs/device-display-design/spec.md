## ADDED Requirements

### Requirement: Single-Screen Dark TFT Hardware Layout (Locked v6)
The prototype display SHALL use a single-screen `B1` Soft Charcoal outer bezel (`#262626` housing, `#171717` recess/footer/seat, `#404040` borders; `680×416`) framing a `3:2` logical dark TFT (`#0A0A0A`, `480×320`). It MUST use `App/Pix32.ttf` strictly at native `12 px` / `24 px` with zero lowercase `g`, `p`, or `q` characters, and SHALL remain free of multi-page navigation, `SOURCE` dropdown clutter, auth, cloud UI, or SaaS chrome.

#### Scenario: Display proportions, typography, and pixel parity
- **WHEN** any of the 8 runtime state frames is rendered at `2×` PNG or scaled to `>= 170 mm` 2-column essay width
- **THEN** the display preserves `680×416` / `480×320` proportions, native `12/24 px` `Pix32.ttf` sharpness, zero lowercase `g`/`p`/`q`, and zero clipping or overlap

#### Scenario: No final hardware BOM claim
- **WHEN** `480×320` or `RGB565` even-`g6` quantization notes are referenced
- **THEN** they describe logical layout proportions and future MCU porting cautions only, without claiming finalized hardware BOM

### Requirement: Single-Mode 8-Sector Colored Ring (`Grid`, `S1`–`S8`)
The prototype SHALL render a single low-resolution colored **8-Sector Ring (`Grid` only)** without a `Heat` toggle. Sectors MUST be 1-indexed as **`S1`–`S8`** (`display_sector = sec8 + 1`, CCW from `0° / E1`), pairing `#38BDF8` solid (`HIGHER COND.`) against `#F97316` with `#0A0A0A` diagonal hatch (`LOWER COND.`) and the micro-label `Orientation unverified` outside the ring.

#### Scenario: Conductive vs resistive CVD and grayscale separation
- **WHEN** an anomaly frame (`Borderline`, `AnomalyResistive`, `AnomalyConductive`, `OverflowCap`) is converted to grayscale
- **THEN** users can still distinguish `Conductive` (`#38BDF8` solid, `HIGHER COND.`, `S3`) from `Resistive` (`#F97316` hatched, `LOWER COND.`, `S1`) via hatch pattern, legend swatch, and text label

#### Scenario: Honest unverified orientation
- **WHEN** the ring visual renders any `ring_g2a` anatomy
- **THEN** `E1` marks `0°` (`idx 0`, CCW) and `Orientation unverified` appears beneath the legend with no fabricated `Anterior`/`Posterior`/`L`/`R` labels

### Requirement: `F1` `ΔL` Margin Band (`SIGNAL`)
The `Card_Score` readout SHALL display a piecewise logit-margin bar `pw[-3.0, +6.0]` on a `200 px` track (`ΔL = logit(s) − logit(th_val)`) with NO ratio `×` multiplier and NO `%` confidence text inside the device. Given `ΔL`, `ΔL <= 0` MUST map to `100 * clamp((ΔL + 3.0) / 3.0, 0, 1)` (`LIMIT` at exact `100 px / 50%`) and `ΔL > 0` MUST map to `100 + 100 * clamp(ΔL / 6.0, 0, 1)` (`NEAR [0, +1.5)` = `25 px`; `MAX >= +6.0` = `200 px` with `>` chevron).

#### Scenario: Borderline band framing
- **WHEN** `ΔL = +0.75` (`QUICK-EIT_v6_Borderline`)
- **THEN** the bar fills to `113 px` inside the `100..125 px` `NEAR` band, `Score_Hero` reads amber `NEAR LIMIT`, the banner reads `POSSIBLE ANOMALY`, and the `S1` ring pill shows a solid `1 px` `#F0B100` border

#### Scenario: Overflow clamp behavior
- **WHEN** `ΔL >= +6.0` (`QUICK-EIT_v6_OverflowCap`)
- **THEN** the hatched fill clamps cleanly to `200 px` with an explicit `>` chevron at `MAX` while `Score_Hero` reads `ABOVE LIMIT`

#### Scenario: Invalid calibration and fault guards
- **WHEN** `th_val <= 0`, non-finite values occur, or loose-electrode contact fault is detected
- **THEN** the bar hides (`bar_w = 0`) and displays `INVALID CAL.` / `LIMIT INVALID` (`State=Locked` keycap, hollow amber `NO CAL`) or `NO DATA` / `CHECK ELECTRODES` (amber `FAULT`, `State=Fault` keycap with amber LED) without rendering a bogus score

### Requirement: Uppercase TA2 Anatomical Labels and 8 Runtime States
The `SCAN AREA` readout SHALL display uppercase *Terminologia Anatomica* (`TA2` / `FIPAT`) labels: `REGIO FEMORALIS`, `REGIO CRURALIS`, `REGIO ANTEBRACHII`, `REGIO THORACIS`, and `REGIO CRANII`. The design SHALL define all `8` runtime states (`Standby`, `NoAnomaly`, `Borderline`, `AnomalyResistive`, `AnomalyConductive`, `OverflowCap`, `SensorFault`, `InvalidCal`).

#### Scenario: Header status and tactile keycap state coupling
- **WHEN** scanning is active (`NoAnomaly`, `Borderline`, `AnomalyResistive`, `AnomalyConductive`, `OverflowCap`)
- **THEN** the header renders solid `#4ADE80` `● SCANNING` identically across all 5 active result states, paired with the `Button/StartStop` `State=Stop` keycap (centered `▷`, `#4ADE80` LED), while `Standby` renders hollow `○ Ready` with `State=Start` (`▷`, hollow LED), `SensorFault` renders amber `FAULT` with `State=Fault` (`▷`, `#F0B100` LED), and `InvalidCal` renders hollow amber `NO CAL` with `State=Locked` (dim `▷`, hollow `#F0B100` LED)

### Requirement: Tokenized FigCraft Variables and Reusable Components
`App/design/quick-eit-base-layout.figcraft` SHALL maintain the `quick-eit` Variable collection (`27` variables, `dark` mode, `codeSyntax.WEB` CSS properties) and `7` reusable Components / Component Sets (`ChassisFooter`, `Card/ScanArea`, `BezelStatus`, `Button/StartStop`, `StatusBanner`, `Card/Location`, `Card/Type`; `22` variants, `56` live instances on Page 1; mains on Page 2 `Components`).

#### Scenario: Component parity and clean reference preservation
- **WHEN** all `8` frames are audited after binding Variables and Components
- **THEN** `Button/StartStop` renders icon-only (centered `▷` + top-right LED across all 4 variants, no text label, vertical divider, or `□` icon), node `[88]` (`ui.shadcn.com_`) remains untouched, `design.audit` reports `0 high` and `0 medium`, and the `8` exported `2×` PNG previews remain current inside `App/design/`

### Requirement: Two-Tier `§5` Scientific Honesty Split
The device chassis footer SHALL display only `PROTOTYPE · NON-CLINICAL` to avoid cluttering doctors and patients. Every exported figure used in essays or reports MUST carry an external caption containing full `App/Rules/AGENTS-App.md` §5 scope badges, footprint metrics, raw `ΔL`/`score`/`th_val` values, the ratio-ceiling rationale, and `MOCKUP_ILLUSTRATIVE` disclosure where sample values appear.

#### Scenario: Static screenshot paired with essay caption
- **WHEN** a locked v6 preview PNG is placed inside a written paper or presentation
- **THEN** the chassis footer remains calm (`PROTOTYPE · NON-CLINICAL`) and the accompanying essay caption states all `§5` tags, footprint, raw `ΔL`/`score`/`th_val`, and illustrative disclosure
