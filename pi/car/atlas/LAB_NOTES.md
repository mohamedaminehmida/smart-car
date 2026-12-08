# ATLAS hardening - lab notebook (Dec 2026)

## Baseline (commit ed9209c), safety 50 / top 40, seeds 0,1, dt 0.05
| track | s0 | s1 |
|---|---|---|
| straight | finishes, rms 10.8 max 23.8, 6 lost (overshoots end) | max 8.4 |
| s_curve | OK 2.9/5.3 | FALSE END mid-track |
| corner | OK 1.5/5.1 | FALSE END 1.32 m left |
| zigzag90 | 3.6/10.8 | lost 3, not finished |
| zigzag120 | lost 3, fail | lost 14, fail |
| holes | lost 1, max 9.6 | OK |
| loop | OK | OK |
CPU single process (s_curve): vision 4.0, map 2.6, path 1.9, head 0.2 -> 9.0 ms; pilot 0.34 ms.
(with 2 parallel jobs the measured engine time doubles: CPU contention; measure F with --jobs 1)

## Root causes found (round 1)
1. Registration slid the car BACKWARDS along straights (1 m over 3 m, straight s1): it scored raw evidence; the
   window reflection (tape-like to the vision, travels with the car) + stronger near evidence pulled it back.
   -> point-to-line ICP against the previous path, outliers > 5 cm dropped, truncated eigen solve (no along-slide),
   no registration when nothing moved (lead item 1, real 153145: still-slide 15 cm -> 0).
2. Map half-pixel offset (cv2 pixel index = centre, camera model centre = i+0.5): map tape ~1 cm off, path wobble.
3. Width measured with a threshold: 2..7 cm -> ridge filter killed the tape (corner s0: false end).
   -> equivalent-box width of the profile (map band 3.5-4.5 cm in the sim).
4. False ends mid-track: far tape (a bend going sideways, 1 px tall at 60 cm in 160x120) written as floor.
   -> floor evidence weighted by resolvability; 'seen' for the end test only where resolvable.
5. End of line: end flag flickered, path vanished when the nose passed the end, ±75 deg fan never fully seen.
   -> end_state (end / check / open + inspect points for the head), latched end in the pilot, path kept at the car,
   no credit for predictions over seen floor.
Result (A, seeds 0,1): straight, corner, holes OK; s_curve, zigzags, loop(1/2) not yet.

## Round 2 (commit 5404a85)
- tried and REVERTED (worse on the bench, noted for the record): floor-only brightness scale in vision (detects
  dull far tape but makes window reflections tape: car followed reflections past the end); image wide-blob filter
  (reflections are only ~2 tape widths near the car: not separable); two-sided ridge filter; vision-trust gate on
  negative evidence; stop-and-look before believing an end (end never confirmed -> 'lost'); inspect priority.
- kept: cold-start width search, kept path yields to a line ahead (real replay 43 -> 61 %), prediction kappa <= 4,
  slowest speed at the steering lock, tests/test_atlas.py (12 pass, 3 closed-loop xfail).
- real replay (20 sessions): tape found 60.9 % (base 66.0), new false lines 2 (base 10), still-slide 0 (base 16 cm).

## Round 3 (lead: never-starts bug, tally)
- 'never starts' (C: corner/zigzag120/loop rms 0.2): they DID start (v 0.33 m/s) and stopped on a false 'end' after
  4-7 s on the first straight. No separate gate bug.
- tally of 24 failed runs (A 3 seeds + C 2 seeds, 5404a85): false END mid-track 12, reached the real end but never
  confirmed it (lost) 7, wander at the real end 2, left the tape in a 120 deg corner 2, limits only 1.
- film zigzag120 C s1: the tape 35-55 cm ahead on a STRAIGHT is not detected (p < 0.5): the vision's brightness scale
  (98th pct of the whole frame) is the lit wall / a reflection on the tape -> plain tape dull -> map writes floor ->
  end_state 'end'. Fix: hi = 92nd pct of the lower two thirds; gap_m 0.18 (holes <= 16 cm, less hopping onto
  reflections after the end). A, 3 seeds: 18/21 finish, 0 losses; remaining: wander after the end (4), zigzags.
- after the vision fix, tally (A, 3 seeds, 6663074): wander at/after the real end 4, false END 6 (all at the first
  zigzag corners: the car is pulled off the corner by a window REFLECTION the path follows, then the map 'ends'),
  limits only 2. Films (s_curve s1 16.5 s, zigzag90 s0 15.5 s): the path runs straight through the reflection
  rectangle while the real tape is clearly visible beside it. Reflections are as bright as the tape in this
  simulator (L 0.65 vs 0.63-0.80) and only ~2 tape widths wide near the car.
- tried, reverted: two-sided ridge (again), cap of the learned band width at 1.5 x setting + 1 cm (width crept to
  6-8 cm for a 3 cm tape, but capping it made straight / holes worse).
- NOT done: the lead's structural idea (steer on the current frame's tape near the car, map only for the rest);
  it would not by itself separate the reflection from the tape in the current frame either.

## Final tables (6663074 + test fix 2a?, worst over seeds 0,1 x dt 0.05,0.07)
A 50/40: straight 4/4 (max 19.6), s_curve 3/4 (90.6), corner OK 4/4, zigzag90 2/4 (66.6), zigzag120 1/4 (21.6, 1 loss),
  holes 3/4 (37.7), loop OK 4/4.
B 80/30: corner OK, loop OK, straight 3/4 (37), s_curve 4/4 (30.6), zz90 0/4, zz120 1/4, holes 1/4.
C 20/70: straight 4/4 (24), s_curve 1/4, corner 2/4, zz90 0/4, zz120 1/4 (3 losses), holes 2/4, loop 4/4 (38.6).
D refl off (s0,1): straight/corner/holes/loop OK; s_curve 0/2, zz90 0/2, zz120 0/2.
E 10 cm / 20 deg beside: joins in 6/6, finishes 5/6, max 10.3 cm at the start, 0-2 losses.
F single job: engine 11.5 ms median (limit 9), pilot 0.36 ms (limit 0.4).
Real: 20 sessions 62.8 % tape found (base 66.0), new false lines 1 (base 10), still-slide 0-1.9 cm (base 16).
  153351/153810/153145: nominal 75.1 %, pitch +3: 60.6 %, pitch -3: 78.2 % (base 80.0 / 62.4 / 76.0 approx).
