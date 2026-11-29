# squats1 v3-to-v4 Knee Transformation Diagnostic

## Scope and comparison design

This diagnostic compares the immutable schema-v3 `squats1` trial artifacts
with the schema-v4 artifacts for all 45 subject-camera pairs.  It does not
recalculate kinematics or alter either pipeline output.

The v4 synchronization correction is a material comparison constraint.  The
best offset changed in 25 of 45 pairs.  Four additional pairs retained the
same offset but changed their held-out score boundary under the ordinal
30/70-rule correction.  Consequently, only 16 pairs have the same offset,
score time range, and score-frame count.  In all 16 of these controlled pairs,
the scoring CSV frame/timestamp rows and both laboratory knee trajectories are
identical between versions.  The controlled set is therefore used for the
geometry-specific assessment below; the other 29 pairs are reported as
synchronization-affected and are not used to assign a knee difference to the
geometry correction.

## What changed, and why the curves differ

The v3 knee calculation used the bilateral hip midpoint as the proximal point
for both knees.  Schema v4 instead uses the same-side hip landmark, matching
the laboratory `R_HJC/L_HJC -> knee -> ankle` definition.  This changes the
proximal femur vector at the knee.  It does **not** transform or replace the
shank vector: the knee-to-ankle vector is unchanged.

At deeper flexion, an oblique camera's uncertain depth and side-specific hip
placement can change the angle between that fixed shank vector and the newly
side-specific femur vector appreciably.  The old midpoint also coupled each
knee to the contralateral hip, which was anatomically inconsistent with the
laboratory definition.  Hip calculation was not changed, and neither was the
MediaPipe torso construction used by the supplementary lumbar-flexion proxy.
For the 16 controlled pairs, all reported hip metric cells and the v3-primary
trunk/v4-supplementary-lumbar-proxy metric cells are exactly unchanged.  The
more planar shoulder-to-hip torso relationship is consequently not subject to
this knee-specific proximal-vector replacement.

## Laboratory-reference result in controlled held-out windows

The table reports unweighted means of each subject-camera metric over the 16
controlled pairs.  Lower MAE/RMSE is better; correlation and ICC are included
as supporting agreement measures.

| Measurement | v3 MAE (deg) | v4 MAE (deg) | v3 RMSE (deg) | v4 RMSE (deg) | v3 r | v4 r | v3 ICC(A,1) | v4 ICC(A,1) | MAE improved / worsened |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Right knee | 36.68 | 37.97 | 38.47 | 40.10 | 0.9759 | 0.9734 | 0.6442 | 0.6470 | 6 / 10 |
| Left knee | 45.22 | 37.48 | 47.10 | 39.26 | 0.9712 | 0.9740 | 0.5337 | 0.6603 | 11 / 5 |

Relative to the identical laboratory trajectories, v4 improves the left-knee
result in most controlled pairs and worsens the right-knee MAE/RMSE in most
controlled pairs.  It therefore does **not** support a claim that v4 is a
uniform accuracy improvement.  The high correlations in both versions show
that this is a change in the reconstructed knee trajectory/offset agreement,
not a wholesale loss of squat-cycle tracking.

## Recommendation

Retain the v4 same-side hip transformation.  Its decisive justification is
definition matching: it compares the same anatomical geometry as the
laboratory HJC-knee-ankle reference, whereas v3 does not.  Document it as a
schema-v4 anatomical and methodological correction, not as an accuracy-tuned
pipeline optimization.  Future reporting should retain the camera- and
side-specific raw agreement values and should not generalize the controlled
left-knee improvement to every view or side.
