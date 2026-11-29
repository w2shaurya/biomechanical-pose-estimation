# Golden Dataset Audit Report

> **Path-redacted historical audit evidence.** This report records the original private dataset audit, before public-release path sanitization and portability changes. Its 17,010 results, byte sizes, timestamps, and SHA-256 fingerprints refer to those original private inputs, not to the sanitized release files. Private filesystem prefixes are redacted here; the original report is preserved unchanged in the research workspace.
>
> The raw videos, original auditor, frozen inventories, and private diagnostic snapshots are not distributed. This is not a new audit or certification of the release copy. Use the repository-root release_checksums.sha256 to verify the public files.

Overall status: **PASS**

Started (UTC): 2026-11-10T04:57:32.145185+00:00
Finished (UTC): 2026-11-10T05:05:51.934497+00:00

Checks: 17010; failures: 0; protected inputs: 7598.
Independent arithmetic tolerance: absolute 1e-10, relative 1e-10.

## Interpretation and audit boundaries

Overall PASS requires every mandatory source, data, mathematical, preservation, and documentation check to pass. Known scientific exclusions and review flags are retained, not counted as corruption. A missing source drive or a documentation/code conflict causes overall FAIL.

Source-video fingerprints establish the bytes visible during this audit, not proof of unchanged acquisition bytes. No video decoder, pose extraction, pipeline import, analysis regeneration, independent PCHIP replay, or anatomical ground-truth verification is performed. CMC is reconstructed from saved distribution moments; error aggregates are checked from saved repetition-level errors. No independent reconstruction of those individual phase-waveform errors is claimed.

## Failures

None.


## Scientific exclusions and observations

- participant17/Lighting2: 1/2 accepted; 1 of 2 expected repetitions accepted; peak 37: no_pre_descent_upright_plateau
- participant19/Baggy: 0/2 accepted; 0 of 2 expected repetitions accepted; peak 111: insufficient_knee_excursion
- participant2/Base5: 2/2 accepted; first repetition uses a short pre-descent upright anchor
- participant3/Distance2: 1/2 accepted; 1 of 2 expected repetitions accepted; peak 25: no_pre_descent_upright_plateau
- participant5/Height2: 1/2 accepted; 1 of 2 expected repetitions accepted; peak 100: insufficient_knee_excursion
- participant5/Lighting2: 1/2 accepted; 1 of 2 expected repetitions accepted; peak 106: insufficient_knee_excursion
- participant9/Base2: 0/2 accepted; 0 of 2 expected repetitions accepted; peak 35: no_return_to_upright_plateau; peak 62: no_pre_descent_upright_plateau; peak 122: no_return_to_upright_plateau; peak 145: no_pre_descent_upright_plateau
- Four protocol recordings are absent: participant8/Base5, participant8/Base6, participant9/Base5, participant9/Base6.
- Independent straight_on/right_knee ICC(A,1): n=20, value=0.9021656690331569.
- Independent straight_on/left_knee ICC(A,1): n=20, value=0.886692730876696.
- Independent straight_on/right_hip ICC(A,1): n=20, value=0.8387047129863084.
- Independent straight_on/left_hip ICC(A,1): n=20, value=0.8519383908876037.
- Independent straight_on/trunk_inclination ICC(A,1): n=20, value=0.8131071195398051.
- Independent straight_on/squat_depth ICC(A,1): n=20, value=0.9846947817212516.
- Independent 45_degree/right_knee ICC(A,1): n=19, value=0.9668879716812759.
- Independent 45_degree/left_knee ICC(A,1): n=19, value=0.9774088963847605.
- Independent 45_degree/right_hip ICC(A,1): n=19, value=0.9863479437614929.
- Independent 45_degree/left_hip ICC(A,1): n=19, value=0.9857219429368778.
- Independent 45_degree/trunk_inclination ICC(A,1): n=19, value=0.9707613185110271.
- Independent 45_degree/squat_depth ICC(A,1): n=19, value=0.9841626665559776.
- Mathematical scope: raw accepted baseline peaks and ICC are reconstructed from CSV; CMC is reconstructed from saved pointwise moments; error count/mean/sample SD are reconstructed from saved per-repetition errors. Individual PCHIP waveforms and per-repetition waveform errors are not independently regenerated. Normalization implementation is inspected statically and saved artifacts are compared to their hash baseline.
- Discovered 27 pre-existing active source/utility Python files, 7 test files, and 9 archived diagnostic Python files. Historical diagnostic snapshots and this new standalone auditor are excluded from active inventory; the requested historical count of 41 is not the present active-file count.
- Upright duration constants use the frozen sample-count convention ceil(seconds × fps), with minima of two standard or three short-anchor samples. At 30 fps, six and three sample timestamps span 0.1667 and 0.0667 seconds respectively; the audit does not silently replace this with a different elapsed-endpoint threshold.
- The printed architecture ICC formula in the laboratory section uses two methods; smartphone cohort ICC independently uses three baseline trials as occasions, with separate straight-on and 45-degree participant subsets.

## Public-release omissions

Raw filenames, private file inventories, source-video listings, and detailed per-file fingerprints are omitted from this public account. Historical totals remain 17,010 checks, zero failures, and 7,598 protected inputs. These historical fingerprints do not certify the sanitized release. Use the root release checksum manifest to verify distributed files.
