# Section 3 observations — GEN-06

## Windows campaign, 2026-12-16

Command: `python tools/benchmark_matrix.py --matrix --output build/gen06`.
One interior vector per family/variant, BREP, MSH 4.1, relative size 0.15,
sampled deviation budget 0.01, one thread, both orders, CalculiX for solids.
The matrix ran sequentially. Separate regression probes ran during some
matrix rows, not during the scaling sweep. Timeouts include process startup.
The recorded script hash identifies the measured revision before adding
full-profile orbit reporting. All numbers below are observations, not targets.

Of 28 requests, 15 reopened. Eight passed the measured checks, seven missed
percentiles, nine failed generation or verification and four timed out.
No published hybrid row used tet fallback. Both block trims reached a hex
volume fraction of 1 at both orders. The manifold timeouts provide no
interface evidence, and shell rejection leaves wall resolution unverified.
The channel's linear hybrid mesh had four intervals on its narrow boundary
traces but missed quality percentiles. Both growth ratios passed; relative
time MAD exceeded 0.10 at 180 and 567 cells. **Scaling failed.**

Not exercised here: endpoint or held-out mesh campaigns, STEP/IGES, MSH 2.2,
full transformation orbits, transport, negative controls, three-run canonical
reproducibility, independent intersection and continuous distance proofs.
The generated JSON stores per-entity quantiles and individual misses. The
scaling record includes every warm-up and all 15 measured fresh processes.

Profile: `matrix`; seed 1706; Windows-11-10.0.26200-SP0; Intel64 Family 6 Model 141 Stepping 1, GenuineIntel.
Python 3.13.5; {'gmsh': '4.15.2', 'numpy': '2.5.4', 'scipy': '1.18.1'}. Generator SHA-256: `88eb431f1bc334d5a3a7bc02bbf50f028ce4053dd3e137ac9879ebdd8a954880`.

**Not release qualified.** PASS covers measured checks only. Failed generation has no inferred metrics.
Misses are raw nearest-rank SJ/SICN failures (mesh/include); minima and maxima span both readbacks.
Sampled deviation and pipeline distortion are not continuous Hausdorff and independent min/max proofs.
Intervals count prescribed boundary traces, not an interior thickness or clearance proof.

| CAD | Strategy | Order | MSH | Cells | Hex volume | SJ / SICN / distortion minima | Measure error / residual | Misses | Observed checks / fallback |
|---|---|---:|---|---:|---:|---|---|---|---|
| loft-interior.brep | tet | 1 | 4.1 | 12455 | 0.0 | 0.13809504010909812 / 0.37920900185626194 / 1.0 | 0.0002114670267483465 / 3.3186157454083685e-14 | 1/1 | FAIL: percentiles  |
| loft-interior.brep | tet | 2 | 4.1 | 12455 | 0.0 | 0.1375089430595363 / 0.37457853557175697 / 0.9386675802328217 | 9.467060912982106e-09 / 3.3186157454083685e-14 | 1/1 | FAIL: percentiles  |
| loft-interior.brep | hex-dominant | 1 | 4.1 | 7488 | 1.0 | 0.8903916196539523 / 0.9204308415492994 / 0.9981412977450436 | 0.00022076322367614587 / 3.3186157454083685e-14 | 0/0 | PASS  |
| loft-interior.brep | hex-dominant | 2 | 4.1 | 7488 | 1.0 | 0.8905518848851282 / 0.9204536605130724 / 0.9872497851678964 | 3.307404017327542e-09 / 3.3186157454083685e-14 | 0/0 | PASS  |
| sheet-interior.brep | tri | 1 | 4.1 | — | — | — | — / — | — | FAIL: generation/verification MesherError: Sampled CAD deviation/h exceeds budget (0.01028409418401097) |
| sheet-interior.brep | tri | 2 | 4.1 | — | — | — | — / — | — | FAIL: generation/verification MesherError: Sampled CAD deviation/h exceeds budget (0.01028409418401097) |
| sheet-interior.brep | quad-dominant | 1 | 4.1 | 133 | — | 0.49246213316211196 / 0.49057607923022223 / 1.0 | 7.469658194647621e-05 / 1.7435447357125034e-15 | 0 | PASS  |
| sheet-interior.brep | quad-dominant | 2 | 4.1 | 133 | — | 0.49207096819047463 / 0.490077601288727 / 0.3921392822081756 | 1.9057829214741417e-06 / 1.7435447357125034e-15 | 0 | PASS  |
| shell-interior.brep | tet | 1 | 4.1 | — | — | — | — / — | — | FAIL: generation/verification MesherError: Chord budget exceeded on CAD entity (2, 1) |
| shell-interior.brep | tet | 2 | 4.1 | — | — | — | — / — | — | FAIL: generation/verification MesherError: Chord budget exceeded on CAD entity (2, 1) |
| shell-interior.brep | hex-dominant | 1 | 4.1 | — | — | — | — / — | — | FAIL: generation/verification MesherError: Chord budget exceeded on CAD entity (2, 1) |
| shell-interior.brep | hex-dominant | 2 | 4.1 | — | — | — | — / — | — | FAIL: generation/verification MesherError: Chord budget exceeded on CAD entity (2, 1) |
| manifold-interior.brep | tet | 1 | 4.1 | — | — | — | — / — | — | FAIL: timeout Timeout after 120 seconds |
| manifold-interior.brep | tet | 2 | 4.1 | — | — | — | — / — | — | FAIL: timeout Timeout after 120 seconds |
| manifold-interior.brep | hex-dominant | 1 | 4.1 | — | — | — | — / — | — | FAIL: timeout Timeout after 120 seconds |
| manifold-interior.brep | hex-dominant | 2 | 4.1 | — | — | — | — / — | — | FAIL: timeout Timeout after 120 seconds |
| channel-interior.brep | tet | 1 | 4.1 | — | — | — | — / — | — | FAIL: generation/verification MesherError: Invalid tri3 97 on entity 1, SJ=0.018179347199389434, SICN=0.03148233920923421, determinant=0.002928470468696197 |
| channel-interior.brep | tet | 2 | 4.1 | — | — | — | — / — | — | FAIL: generation/verification MesherError: Quadratic projection outside trimmed CAD face 1 |
| channel-interior.brep | hex-dominant | 1 | 4.1 | 64 | 1.0 | 0.9996875162756856 / 0.03411264620495354 / 0.9995721009839301 | 0.00041661458652342276 / 1.15116853239932e-14 | 15/15 | FAIL: percentiles  |
| channel-interior.brep | hex-dominant | 2 | 4.1 | — | — | — | — / — | — | FAIL: generation/verification MesherError: Quadratic projection outside trimmed CAD face 1 |
| block-interior.brep | tet | 1 | 4.1 | 495 | 0.0 | 0.15009317995956395 / 0.4136400914211144 / 1.0 | 0.00037214693185716463 / 9.724700078411993e-15 | 2/2 | FAIL: percentiles  |
| block-interior.brep | tet | 2 | 4.1 | 495 | 0.0 | 0.15009317995956262 / 0.4130299878715919 / 0.9459510435141782 | 1.4456349006763958e-08 / 9.724700078411993e-15 | 2/2 | FAIL: percentiles  |
| block-interior.brep | hex-dominant | 1 | 4.1 | 54 | 1.0 | 0.8972787195629294 / 0.6950574296996616 / 0.9930585507618866 | 1.804427496310268e-09 / 9.724700078411993e-15 | 0/0 | PASS  |
| block-interior.brep | hex-dominant | 2 | 4.1 | 54 | 1.0 | 0.897278719562929 / 0.6950574296996604 / 0.9762746179012189 | 4.660716257376407e-13 / 9.724700078411993e-15 | 0/0 | PASS  |
| split-interior.brep | tet | 1 | 4.1 | 500 | 0.0 | 0.15009317995956328 / 0.4136400914211137 / 1.0 | 0.00036942374511639287 / 1.2232650020231529e-14 | 1/1 | FAIL: percentiles  |
| split-interior.brep | tet | 2 | 4.1 | 500 | 0.0 | 0.15009317995956392 / 0.413029987871592 / 0.9491698750998504 | 1.1473653582783072e-08 / 1.2232650020231529e-14 | 2/2 | FAIL: percentiles  |
| split-interior.brep | hex-dominant | 1 | 4.1 | 54 | 1.0 | 0.8939107487578707 / 0.5693950177935935 / 0.984674377924699 | 1.4311123871513232e-06 / 1.2232650020231529e-14 | 0/0 | PASS  |
| split-interior.brep | hex-dominant | 2 | 4.1 | 54 | 1.0 | 0.893928724151322 / 0.5693950177935907 / 0.976262359934742 | 3.324225339440545e-10 / 1.2232650020231529e-14 | 0/0 | PASS  |

## Scaling

Fixed block, order 1, hex-dominant, MSH 4.1 with include. Fresh processes, one warm-up per level.
Elapsed seconds from mesh request through verified reopen. Peak bytes: maximum sampled sum of tree RSS (20 ms polling delay).
MAD/median and peak spread/median must each be ≤ 0.10. At least five measurements required.

~~~json
{
  "fixture": {
    "dimension": 3,
    "regions": 1,
    "sha256": "b19b43105b1487322125e31a13e73468bb85179259be5bd21a834cb7fcfc5049",
    "incidence": {
      "1": [
        1,
        2,
        3,
        4,
        5,
        6
      ]
    }
  },
  "spec": {
    "shear": 0.1,
    "twist": 0.0,
    "length": 1.0
  },
  "levels": [
    {
      "size": 0.16,
      "warmup": {
        "cells": 48,
        "seconds": 1.5256365002132952,
        "peak": 193220608,
        "processes": 4,
        "failed": []
      },
      "runs": [
        {
          "cells": 48,
          "seconds": 1.6152709000743926,
          "peak": 191332352,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 48,
          "seconds": 1.559706900268793,
          "peak": 192720896,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 48,
          "seconds": 1.7350878003053367,
          "peak": 192942080,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 48,
          "seconds": 1.476095300167799,
          "peak": 193069056,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 48,
          "seconds": 1.4539338001050055,
          "peak": 188313600,
          "processes": 4,
          "failed": []
        }
      ],
      "stable": true,
      "cells": 48,
      "peak": 193069056,
      "median": 1.559706900268793,
      "mad": 0.053607251520516354,
      "spread": 0.024675352277316105
    },
    {
      "size": 0.1,
      "warmup": {
        "cells": 180,
        "seconds": 1.8216103999875486,
        "peak": 194797568,
        "processes": 4,
        "failed": []
      },
      "runs": [
        {
          "cells": 180,
          "seconds": 1.6130944001488388,
          "peak": 193540096,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 180,
          "seconds": 1.9992553000338376,
          "peak": 193609728,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 180,
          "seconds": 1.6672461000271142,
          "peak": 193650688,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 180,
          "seconds": 2.0697976001538336,
          "peak": 193945600,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 180,
          "seconds": 1.467201399616897,
          "peak": 193925120,
          "processes": 4,
          "failed": []
        }
      ],
      "stable": false,
      "cells": 180,
      "peak": 193945600,
      "median": 1.6672461000271142,
      "mad": 0.11998510622214906,
      "spread": 0.0020939972080037225
    },
    {
      "size": 0.065,
      "warmup": {
        "cells": 567,
        "seconds": 1.6162133002653718,
        "peak": 195112960,
        "processes": 4,
        "failed": []
      },
      "runs": [
        {
          "cells": 567,
          "seconds": 1.9952747002243996,
          "peak": 200101888,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 567,
          "seconds": 2.3954251003451645,
          "peak": 195264512,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 567,
          "seconds": 2.74994989996776,
          "peak": 194232320,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 567,
          "seconds": 3.7473932998254895,
          "peak": 194883584,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 567,
          "seconds": 3.220119900070131,
          "peak": 194142208,
          "processes": 4,
          "failed": []
        }
      ],
      "stable": false,
      "cells": 567,
      "peak": 200101888,
      "median": 2.74994989996776,
      "mad": 0.17097402396599415,
      "spread": 0.030580718384161078
    }
  ],
  "pairs": [
    {
      "growth": 3.75,
      "memory": 1.00454005431093,
      "memory_bound": 4.6875,
      "time": 1.0689483387806955,
      "time_bound": 7.482711010183151,
      "passed": true
    },
    {
      "growth": 3.15,
      "memory": 1.0317423442449842,
      "memory_bound": 3.9375,
      "time": 1.649396510762891,
      "time_bound": 5.759953215602886,
      "passed": true
    }
  ],
  "qualified": false,
  "envelope": false,
  "unverified": [
    "predicate/projection/cavity work counters",
    "swap exclusion",
    "between-sample RSS peaks"
  ]
}
~~~

## Fixture parameters

- loft-interior.brep: {'twist': 1.3089969389957472, 'taper': 1.025, 'offset': 0.175, 'sections': 5}
- sheet-interior.brep: {'thickness': 0.041, 'modulation': 0.3, 'curvature': 1.0}
- shell-interior.brep: {'thickness': 0.041, 'modulation': 0.3, 'curvature': 1.0}
- manifold-interior.brep: {'regions': 3, 'angle': 5, 'fillet': 0.0415, 'bore': 0.0275}
- channel-interior.brep: {'ratio': 135.0, 'aspect': 6.5, 'bend': 0.8}
- block-interior.brep: {'shear': 0.44999999999999996, 'twist': 0.5235987755982988, 'length': 6.5}
- split-interior.brep: {'shear': 0.44999999999999996, 'twist': 0.5235987755982988, 'length': 6.5}

## Windows regression checks

- Targeted dependency, marker, GEN-06 and hybrid tests: 382 passed in 295.38s (0:04:55).
- Sequential full suite: 853 passed, 7 skipped in 635.68s (0:10:35).
  Six skips lacked Netgen; one lacked saved recovery archives. No WSL run.
- One-sided planar, annular and matched planar partitions kept their
  face ownership, region Euler characteristic and at least 90% hex volume
  in both orders, including all three rotated/translated scales.
  The adjacent solids chose ranks (0, 1) and reached 100% hex volume.

## Raw mesh percentile misses

| Case | Strategy | Order | Family | Entity | Metric | Rank | Target | Observed |
|---|---|---:|---|---:|---|---:|---:|---:|
| loft | tet | 1 | tet4 | 1 | sj | 0.5 | 0.45 | 0.3968478223528906 |
| loft | tet | 2 | tet10 | 1 | sj | 0.5 | 0.45 | 0.3965586406735265 |
| channel | hex-dominant | 1 | quad4 | 1 | sicn | 0.01 | 0.1 | 0.03411264620496289 |
| channel | hex-dominant | 1 | quad4 | 1 | sicn | 0.05 | 0.2 | 0.03411264620496434 |
| channel | hex-dominant | 1 | quad4 | 1 | sicn | 0.5 | 0.45 | 0.03414176042751131 |
| channel | hex-dominant | 1 | quad4 | 3 | sicn | 0.01 | 0.1 | 0.03411264620495354 |
| channel | hex-dominant | 1 | quad4 | 3 | sicn | 0.05 | 0.2 | 0.034112646204955195 |
| channel | hex-dominant | 1 | quad4 | 3 | sicn | 0.5 | 0.45 | 0.034141760427511034 |
| channel | hex-dominant | 1 | quad4 | 5 | sicn | 0.01 | 0.1 | 0.0768094534711963 |
| channel | hex-dominant | 1 | quad4 | 5 | sicn | 0.05 | 0.2 | 0.0768094534711963 |
| channel | hex-dominant | 1 | quad4 | 5 | sicn | 0.5 | 0.45 | 0.0768094534711964 |
| channel | hex-dominant | 1 | quad4 | 6 | sicn | 0.01 | 0.1 | 0.07680945347116014 |
| channel | hex-dominant | 1 | quad4 | 6 | sicn | 0.05 | 0.2 | 0.07680945347116014 |
| channel | hex-dominant | 1 | quad4 | 6 | sicn | 0.5 | 0.45 | 0.07680945347117912 |
| channel | hex-dominant | 1 | hex8 | 1 | sicn | 0.01 | 0.1 | 0.046737745062256045 |
| channel | hex-dominant | 1 | hex8 | 1 | sicn | 0.05 | 0.2 | 0.0467377450622583 |
| channel | hex-dominant | 1 | hex8 | 1 | sicn | 0.5 | 0.45 | 0.046771065054484195 |
| block | tet | 1 | tet4 | 1 | sj | 0.05 | 0.2 | 0.19743454263905838 |
| block | tet | 1 | tet4 | 1 | sj | 0.5 | 0.45 | 0.36572432254123816 |
| block | tet | 2 | tet10 | 1 | sj | 0.05 | 0.2 | 0.19743454263905738 |
| block | tet | 2 | tet10 | 1 | sj | 0.5 | 0.45 | 0.3646004371737784 |
| split | tet | 1 | tet4 | 1 | sj | 0.5 | 0.45 | 0.3688138201918458 |
| split | tet | 2 | tet10 | 1 | sj | 0.05 | 0.2 | 0.19893122088467322 |
| split | tet | 2 | tet10 | 1 | sj | 0.5 | 0.45 | 0.36659298629322357 |
