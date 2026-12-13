# Cold starts, continuation and ground heatmaps · 2026-12-12

Code: `5c2a02e` (core), `01ac028` (CLI), `681ac89` (cross-ROS regression). Release build,
Jammy x86-64, CPUs 0/2/4/6, stock installed small_gicp. The comparison below
uses the saved pre-experiment working build and the R8 candidate, **not** two
Git tags. Candidate Humble core SHA-256:
`d7b8c9aed9ba959759acfa4556aba7aac40df91c38e63e1fb59df91c4fce4803`.

## Which results transferred?

- On 176 supported positions × four headings in the two-floor map, the starting
  build produced 336 correct locks, 16 wrong and 352 unlocked. R8 produced
  704 correct, including all 336 common successes. Their total search time
  fell from 501.28 to 108.27 s; CPU time from 1,058.07 to 133.13 core-seconds.
  The separate four-post mask also gave 704 correct locks. These are
  **map-derived** observations, not a hardware accuracy estimate.
- The recorded 598-frame segment **began after** the original field lock.
  On replay, first lock moved from frame 5 to 3. Of 54 further masked windows
  (six segments × nine masks), 53 vs 54 locked. Median cumulative backend
  time to lock on the common 53 fell from 1.871 to 0.262 s.
- SpRobo: all 14 static starts locked (position P95 1.33 cm), as did three
  distinct routes. In a separate paired continuation replay R6 and R8 each
  added 57 keyframes. Peak R8 online and saved error was 2.49 cm; CPU rose
  from 130.7 to 134.3 core-seconds. This is not a uniform speedup.
- All 272 repeated-structure negatives stayed unlocked. A 346-frame ambiguous
  route also stayed unlocked but averaged 1.34 CPU cores, above the 0.5 goal.
- A deformed corridor map gave 15 global errors among 63 **selected** starts.
  Thirteen were previously unlocked. The map lost most of a 19.95 m motion
  between two keyframes; local agreement alone cannot establish the global
  coordinate. Replaying the same 15 against an independent map gave 3 correct
  and 12 unlocked. Do not transfer the good-map result to a distorted map.

## Heatmap checks

Use the [grid commands](../../docs/getting_started.md#analyze-where-a-map-can-relocalize)
with the same sites and seeds, 0.53 m sensor height, four headings, at most
ten frames, lock margin 0.25 and four threads. Map SHA-256:
`3dadc6c25ab89b4d6b63817a4bb7e442439a795cb5fd6d3565e3670b31887c37`.
The 550-site input used external floor support, not just the automatic grid.

- Before final reader consolidation: 2,184 correct, 16 unlocked, zero wrong
  across 2,200 trials. Serial and position-parallel runs of the same 44-site
  subset took 137.79 and 48.77 s, with 137.1 and 281.9 MiB peak RSS respectively.
  Parallelism trades memory for elapsed time, not a comparable CPU saving.
- After consolidation: the full fast JSON, an automatic no-Atlas preview and
  the original keyframe JSON matched byte for byte. Rechecking all 16 unlocked
  trials and 32 successful controls retained every outcome, decision, frame
  count, supporting keyframe and registration count. No trial was filtered by
  the preview score.

## Native regressions

The previous 60 s Humble CTest limit covered eight serial route cases together;
only that test process now has 180 s. No online timeout or acceptance criterion
changed. The new CLI test compares independent cold starts in serial and
parallel mode using the same seed at several positions.

Humble passed 61/61 (121.36 s); the full route test took 61.86 s.
The Noetic image initially passed 58/59: JsonCpp serialized 6.0 as 6 and
the test compared JSON storage types. Comparing the numeric values exactly
and requiring the known correct locks passed on both distributions. Humble
reran the affected CLI case (1.51 s); the offline Noetic container reran
all 59/59 (133.13 s), including the route test (62.82 s). Both distributions
passed the native ROS map-extension E2E. No robot installation was changed.

The [release CI](https://github.com/Killow1998/n3mapping/actions/runs/49081027814)
passed both distributions. The [initial development CI](https://github.com/Killow1998/n3mapping/actions/runs/49081027852)
failed only in the Humble research evaluation suite: its fake producer read
Git metadata from the enclosing checkout, which the container did not own.
Running that suite outside any checkout reproduced the five metadata errors.
The fixture now commits its generated producer in its own temporary repository
and checks the recorded revision and clean status. All 51 cases passed both
inside and outside a checkout, without changing Git trust or the evaluator.
