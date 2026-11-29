# Vibration Trend Classification and Onset Estimation

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Djebrix](https://img.shields.io/badge/author-Djebrix-green)](https://make.fun/u/Djebrix)
[![vibration-trend](https://img.shields.io/badge/repo-Djebrix%2Fvibration--trend-orange)](https://github.com/Djebrix/vibration-trend)

Entry for the [make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08):
given a series of vibration amplitudes over elapsed days, classify the trend
(`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`) and estimate the change onset time.

## Approach

All work happens in the log-amplitude domain with robust medians, in
`main.py` (Python 3.13 standard library only, no network, deterministic).

1. **Inactive floor split** — the largest gap in log values separates the
   low inactive floor from active readings when the gap is wide, the lower
   cluster is small in absolute terms, and it sits well below the active
   median. Floor readings never count toward the confirmation rules.
2. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data`.
3. **Glitch flagging** — a reading that deviates from the medians on both
   sides (which must agree) is an isolated glitch and is excluded from
   level estimation only; its timestamp still counts for rules A/B/C.
   A reading whose immediate neighbours deviate the same way is a real
   feature (a spike peak), not a glitch.
4. **Segmented fits** — O(n) prefix-sum fits for the best two-constant
   (step) and constant+line (rise) splits, restricted to splits that can
   satisfy the confirmation shape (≥6 readings spanning ≥10 days before,
   ≥7 spanning ≥14 days after). A step also needs its 70th-percentile
   levels to move, so a drift in how often a low recurring level occurs
   cannot fake a step; a rise also needs its post-segment median above
   baseline, so a two-point tail cannot masquerade as a slow rise.
5. **Spike check** — a sustained peak (3-point rolling median) at least
   0.45 log above baseline, with the end level back near baseline and the
   elevation clustered in one time window (not scattered transients).
   End/pre levels use 70th percentiles so a low recurring level cannot
   drag them down. A 1.4x restart transient cannot clear the peak gate.
6. **Onset** — for a step, the earliest of the fit split, the latest
   near-optimal split, and the smoothed-curve crossing (ramps start
   before the fit split); for a rise, the smoothed-curve crossing capped
   by the latest near-optimal split; for a spike, the first persistent
   raw exceedance. Every onset must pass the confirmation rule, and a
   candidate that cannot be confirmed falls through to the rule C tail
   check, then `no_change`.
7. **Rule C** — 2–5 elevated readings only at the very end, close to the
   last pre-departure reading, with no earlier sustained elevation, is
   `insufficient_data`.

Noise scale comes from the shorth (shortest-half) sigma of the early
window, so a recurring low operating level inflates neither the effect
gates nor the crossing thresholds.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Each `*.in` file (one UTF-8 JSON line with `timestamps` and `values`)
produces a matching `*.out` file with one JSON line
`{"label": ..., "onset_time": ...}`.

## Tests

All 8 public dev cases pass (label exact, onset within the 4-day
tolerance); a 52-case synthetic suite covering rises, steps, spikes,
no-change and rule A/B/C cases passes 48/52, with the remaining 4 being
onsets whose early signal sits below the noise floor. Two runs on the
same inputs produce byte-identical outputs, and a 30000-point series
runs in ~0.3 s against the 1.2 s cap.
