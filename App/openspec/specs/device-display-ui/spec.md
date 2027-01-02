# device-display-ui Specification

## Purpose

Defines the pixel-faithful locked v6 `680×416` (`480×320` dark TFT) QUICK-EIT device display in `App/frontend/`, including the `27` CSS variables matching FigCraft, `Pix32.ttf` `12/24px` typography with zero lowercase `g`/`p`/`q`, single `Grid` 8-sector SVG ring (`S1`–`S8`), `"SIGNAL"` `F1` `ΔL` bar, icon-only `Button/StartStop`, and quiet `PROTOTYPE · NON-CLINICAL` chassis footer.

## Requirements

### Requirement: Pixel-Faithful Locked v6 Hardware Chassis (`680×416` / `480×320`)
`App/frontend/` SHALL render the locked v6 `B1` Soft Charcoal chassis (`680×416`, `border-radius: 12px`) and embedded `3:2` logical dark TFT display (`480×320`, `border-radius: 4px`) using vanilla HTML/CSS/SVG/JS with CSS custom properties matching all `27` `quick-eit` Variables (`codeSyntax.WEB` from `App/openspec/changes/design-research-and-figcraft/design.md`). The chassis MUST remain pure — containing zero replay controls, upload inputs, or developer metrics inside its bounds.

#### Scenario: Font serving and zero glyph-quirk typography
- **WHEN** the browser loads the app from localhost
- **THEN** `App/Pix32.ttf` is loaded via `@font-face` (`font-display: block`), rendered strictly at `12px` (`1×`) and `24px` (`2×`) with `font-smooth: never` / crisp pixel rendering, and all displayed labels contain zero lowercase `g`, `p`, or `q` characters

#### Scenario: Quiet in-frame chassis footer
- **WHEN** any of the 8 runtime states is displayed
- **THEN** the bottom chassis strip (`680×36`) displays strictly `PROTOTYPE · NON-CLINICAL`

### Requirement: Single `Grid` 8-Sector Ring (`S1`–`S8`) and CVD/Grayscale Separation
The display SHALL render a single 8-sector SVG ring (`Grid` mode only, zero `Heat` toggle) indexed `S1`–`S8` (`display_sector = sec8 + 1`, CCW from `0° / E1`), with `Orientation unverified` beneath solid/hatched vector legend swatches (`HIGHER COND.` `#38BDF8` solid vs `LOWER COND.` `#F97316` with `#0A0A0A` diagonal SVG `<pattern>` hatch).

#### Scenario: Active wedge styling across anomaly states
- **WHEN** the backend reports `AnomalyConductive` (`S3`), `AnomalyResistive` (`S1`), `Borderline` (`S1`), or `OverflowCap` (`S1`)
- **THEN** only the predicted sector renders its semantic fill/hatch and centered pill (`Borderline` pill carries a solid `1px` `#F0B100` border), while inactive wedges remain `#262626` with `#525252` hairline dividers

#### Scenario: Uniform ring in non-anomaly and fault states
- **WHEN** the backend reports `Standby`, `NoAnomaly`, `SensorFault`, or `InvalidCal`
- **THEN** all 8 wedges render uniform inactive dark surfaces with zero colored fills and zero sector pills

### Requirement: `"SIGNAL"` `F1` `ΔL` Margin Band and Uppercase TA2 Cards
The right-column readout cards SHALL match locked v6 labels exactly: `TYPE`, `LOCATION`, `"SIGNAL"`, and `SCAN AREA`. `"SIGNAL"` MUST render the `200px` `pw[-3.0, +6.0]` track with exact `LIMIT` divider at `100px`, `NEAR` band (`100..125px`, `#1E1E1E`), zero `×` ratios, and zero `%` confidence strings. `SCAN AREA` MUST display uppercase TA2/FIPAT labels (`REGIO FEMORALIS`, `REGIO CRURALIS`, `REGIO ANTEBRACHII`, `REGIO THORACIS`, `REGIO CRANII`).

#### Scenario: All 8 runtime states render without drift or overflow
- **WHEN** the frontend receives backend payloads for each of the `8` states (`Standby`, `NoAnomaly`, `Borderline`, `AnomalyResistive`, `AnomalyConductive`, `OverflowCap`, `SensorFault`, `InvalidCal`)
- **THEN** header `BezelStatus`, `StatusBanner`, `Card/Type`, `Card/Location`, `"SIGNAL"` bar + hero/sub-labels, `Card/ScanArea`, and `Button/StartStop` all switch cleanly in lockstep with zero layout shift, clipping, or overlapping text

### Requirement: Icon-Only `Button/StartStop` Physical Control
The right-bezel keycap SHALL render strictly icon-only across all `4` variants (`Start`, `Stop`, `Fault`, `Locked`): centered `▷` SVG icon + top-right LED indicator (no text label, no vertical divider, and no `□` icon).

#### Scenario: State transitions via button click
- **WHEN** the user clicks `Button/StartStop` in `Start` (`Standby`)
- **THEN** the app begins scanning / replay inference and transitions the button to `Stop` (`#4ADE80` LED, header `● SCANNING`)
- **WHEN** the user clicks `Button/StartStop` in `Stop`
- **THEN** scanning stops and returns to `Standby` (`Start` hollow LED, header `○ Ready`)
- **WHEN** the user clicks `Button/StartStop` in `Fault` (`SensorFault`)
- **THEN** the app triggers a single-frame re-check (or stops to `Standby` if fault clears/user toggles)
- **WHEN** the state is `Locked` (`InvalidCal`)
- **THEN** the button is disabled (`aria-disabled="true"`, dim `▷`, hollow `#F0B100` LED) and ignores clicks without throwing errors
