# Section 3 observations

## GEN-08 · Windows campaign, 2026-12-16

**28 of 36 requests passed the measured checks.** All 36 published and
reopened with verified assets. Eight missed raw SJ or SICN percentiles.
There were no other failures, timeouts or tetrahedral fallbacks. The
quadratic tetrahedral manifold completed in 84.18 s this time. Its nine
misses on each readback replace the GEN-07 timeout. The pass count is
unchanged. These samples do not qualify Section 3.

`python tools/benchmark_matrix.py --matrix --output build/gen08` used the
default pyramid-free policy, seed 1706, one meshing thread, interior BREP
vectors, relative size 0.15, deviation/h limit 0.01, both orders, MSH 4.1,
solid INP includes and the existing 120 s process deadline. The environment
was Windows 11, Python 3.13.5, Gmsh 4.15.2, NumPy 2.5.4 and SciPy 1.18.1.
The campaign recorded generator SHA-256
`e3d30901ad4426646dd086b8a4601a07e82fdaec579cfe0435ef49ccc1443857`.
The generated Markdown title was subsequently made version neutral.
Timing overlapped development checks. A single completed run gives no
evidence of a repeatable speedup.

The columns compare **pass / percentile miss / other failure / timeout**.
Cells count the requested dimension and were identical across orders.
Times in seconds cover the request through verified reopen, in order
1 / 2. The simplex strategies were `tri` and `tet`, and the mixed
strategies were `quad-dominant` and `hex-dominant`.

| Family | GEN-07 | GEN-08 | Simplex cells | Simplex s | Mixed cells | Mixed s |
|---|---|---|---:|---:|---:|---:|
| loft | 4 / 0 / 0 / 0 | 4 / 0 / 0 / 0 | 89,856 | 32.39 / 74.56 | 7,488 | 8.13 / 26.85 |
| sheet | 4 / 0 / 0 / 0 | 4 / 0 / 0 / 0 | 242 | 3.22 / 3.56 | 121 | 3.46 / 3.61 |
| shell | 4 / 0 / 0 / 0 | 4 / 0 / 0 / 0 | 26,244 | 11.35 / 23.53 | 507 | 2.21 / 3.12 |
| manifold | 0 / 3 / 0 / 1 | 0 / 4 / 0 / 0 | 86,339 | 50.62 / 84.18 | 23,579 | 14.24 / 64.95 |
| channel | 4 / 0 / 0 / 0 | 4 / 0 / 0 / 0 | 55,312 | 18.63 / 45.08 | 9,216 | 5.54 / 37.52 |
| block | 4 / 0 / 0 / 0 | 4 / 0 / 0 / 0 | 8,880 | 4.73 / 9.30 | 54 | 2.00 / 2.65 |
| split | 4 / 0 / 0 / 0 | 4 / 0 / 0 / 0 | 10,656 | 4.11 / 10.90 | 54 | 3.07 / 3.92 |
| tjunction | 4 / 0 / 0 / 0 | 4 / 0 / 0 / 0 | 108 | 3.59 / 2.66 | 54 | 2.45 / 3.00 |
| ribbed_housing | 0 / 4 / 0 / 0 | 0 / 4 / 0 / 0 | 47,117 | 35.72 / 74.26 | 12,870 | 17.70 / 50.66 |

### Opt-in comparison on the two remaining families

Four additional jobs set `allow_pyramids=True` on the same BREP inputs.
All retained their sweeps. For each pair the MSH and INP files were
byte-identical across policies. The new core path therefore cannot improve
the existing scores on these inputs. Each tet row missed 6 targets per
readback on the housing and 9 on the manifold. The table gives the mixed
results. Percentage is integrated hex volume. Misses count per-entity
nearest ranks at 1%, 5% and 50%, with thresholds 0.10, 0.20 and 0.45.

| Family | Order | Swept regions | Hex / wedge | Hex volume | Opt-in s | Min SJ / SICN / distortion | MSH / INP misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| ribbed_housing | 1 | 1 | 12,272 / 598 | 92.6239% | 15.43 | 0.38870 / 0.09220 / 0.26852 | 10 / 10 |
| ribbed_housing | 2 | 1 | 12,272 / 598 | 92.6239% | 50.67 | 0.38870 / 0.09220 / 0.27665 | 10 / 10 |
| manifold | 1 | 3 | 22,933 / 646 | 98.1497% | 20.05 | 0.08716 / 0.06804 / 0.29159 | 23 / 23 |
| manifold | 2 | 3 | 22,933 / 646 | 98.1497% | 71.02 | 0.08716 / 0.06804 / 0.29138 | 23 / 23 |

Across the eight standard rows for these two families the largest sampled
deviation/h was 0.006217 rounded up. Maximum relative CAD measure errors
were below 0.000104 at order 1 and 6.45e-9 at order 2. The manifold kept
two interfaces. All six seeded housing traces kept three intervals. The
housing's three interior segments crossed 3 / 3 / 4 cells on sweeps and
3 / 3 / 7 on tet fills. These segments sample only part of the wall.

To reproduce the four opt-in jobs after a fresh matrix run, execute from
the repository root with the same interpreter.

```python
from pathlib import Path
from tools import benchmark_matrix as matrix

folder = Path("build/gen08")
for name in ("manifold", "ribbed_housing"):
    source = folder / f"{name}-interior.brep"
    spec = matrix.parameters(name, [.5] * 4)
    for order in (1, 2):
        job = matrix._job(source, name, spec, "hex-dominant", order, suffix="-allowed")
        job["allow_pyramids"] = True
        row = matrix.isolated(job, monitor=False)
        print(name, order, row.get("methods"), row["failed"], row.get("error"))
```

### Why a uniform layer change falls short

On the saved linear sweeps, exclude cap faces and measure orthogonal wall
quads. With axial step $z$ and rim chord $c$, their SICN is
$2cz/(c^2+z^2)$. The nearest-rank median on every wall matched the report
within 1e-7 at the actual step. Re-evaluating those same chords with
1 through 400 uniform depth intervals gave the following sensitivity.
This calculation holds the cap mesh fixed and predicts wall quality only.

| Family | Actual layers | Lowest wall median | Best layers for that minimum | Best minimum |
|---|---:|---:|---:|---:|
| ribbed_housing | 13 | 0.22983 | 14 | 0.23289 |
| manifold | 17 | 0.15447 | 32 | 0.28184 |

Reaching 0.45 on a uniformly spaced wall requires an aspect ratio at
most 4.21. Two such walls sharing a step can accommodate a chord ratio
of at most about 17.7. The housing has constant-pitch walls with chords
0.002867 and 0.183333 in fixture units, a ratio near 64. The manifold
has 0.001371 and 0.065179, a ratio near 48. The manifold's 5-degree
corner also limits incident cap and wedge SJ to about 0.08716. Joint
rim grading and conformal changes of layer count across patches need
further work. We kept the percentile and incidence gates unchanged.

### Unsweepable interior probes

Separate order-1 BREP probes used seed 17, deviation/h limit 0.02 and
the INP writer. The stock spans 8 × 6 × 5. A 3 × 2 rectangular cut starts
at (2, 2, 3) and extends through the top. The blind bore instead starts
at (3, 3, 2) with radius 1 and extends through the top. These are extra
tests outside the 36 rows. The 90% sweep target does not apply.

| Probe | Relative size | MSH | Skin Tri3 | Hex8 / Pyramid5 / Tet4 | Hex volume | Tet4 median SJ | MSH misses |
|---|---:|---|---:|---:|---:|---:|---:|
| Pocket, default | 0.12 | 4.1 | 464 | 0 / 0 / 776 | 0% | 0.40615 | 1 |
| Pocket, opt-in | 0.12 | 4.1 | 464 | 3 / 14 / 864 | 3.1776% | 0.42026 | 1 |
| Pocket, opt-in | 0.08 | 4.1 | 940 | 88 / 166 / 3,042 | 27.6174% | 0.41788 | 2 |
| Blind bore, opt-in | 0.12 | 2.2 | 3,354 | 6 / 22 / 6,353 | 6.2837% | 0.24187 | 4 |

The coarser pocket retained all classified triangles and boundary node
coordinates. Its 14 pyramid bases paired with hexes and 56 sides with
tetrahedra. Stage 4 changed the Tet4 count from 865 to 864. Minimum
pyramid SJ and SICN were 0.45970 and 0.83205. Refining the pocket raised
the hex fraction but left the Tet4 median below 0.45 and the first
percentile at 0.09881. The bore missed the Tri3 median and three Tet4
SJ ranks. A verified package can still miss benchmark targets. The
C3D5 checks cover INP round-trip geometry only. Stock CalculiX 2.24
cannot consume that section.

For a compatibility check, the GEN-07 base
`82554d385a0edc518e1fe3ce7a2c8cdc68ecf2c4` generated the same pocket at
size 0.12 in both MSH formats with INP enabled. GEN-08 reopened both
original packages with asset verification. Regeneration with the default
pyramid policy produced identical summaries and byte-identical MSH and
INP files, including the 2.2 metadata companion.

An additional pocket run used the public sizing and seed defaults
(`h_max_rel=0.04`, seed 0) with pyramids enabled and no INP. MSH 4.1
reopened with 1,680 Hex8, 1,084 Pyramid5 and 12,284 Tet4, giving 65.9052%
hex volume. Tet4 median SJ was 0.43975. The different seed and surface
mesh preclude attributing the change to pitch alone.

For the size-0.12 pocket, a separate regeneration check crossed the six
rotations, three shifts and three scales from `benchmark_matrix.frames(1706)`.
Translations used the scaled stock diagonal. The 54 BREP inputs alternated
between MSH 4.1 and 2.2 with the INP enabled. All 54 reopened and retained
the same counts, labelled topology and `hex_core` method. Against the
identity frame the largest absolute SJ, SICN or distortion quantile
difference was 2.74e-11 rounded up. The largest relative normalized
determinant quantile difference was below 3.75e-11. Sampled deviation/h
was unchanged. All 54 still missed the Tet4 median target.

The curved blind bore also reopened at scales 0.01, 1 and 100 after a
0.713 radian rotation around (1, 2, 3) and a scaled translation of
(3000, −5000, 7000). Each MSH 4.1 result retained the original MSH 2.2
counts and passed the regeneration comparison. Each retained the four
percentile misses. A separate pocket with region size bounds 0.06–0.08
kept its nine prescribed intervals on a protected edge and selected
pitch 0.08. Forcing minimum and maximum pitch to 0.4 left no room for
a core. The request failed without publishing a package.

### Scaling and outstanding evidence

One warm-up and five measured processes per fixed block resolution gave
the following observations. All three samples met the stability limits
and both successive ratios stayed inside the measured envelope.

| Cells | Median s | Relative MAD | Sampled peak bytes | Peak spread |
|---:|---:|---:|---:|---:|
| 48 | 3.0524 | 0.0145 | 193,667,072 | 0.0227 |
| 180 | 3.0268 | 0.0294 | 192,208,896 | 0.0109 |
| 567 | 3.3128 | 0.0273 | 196,653,056 | 0.0170 |

Work counters, swap exclusion, between-sample peaks, continuous geometric
error bounds and the full endpoint, held-out, format and transformation
matrix remain unverified. The following GEN-07 record is preserved for
comparison, including its original timeout.

---

## GEN-07 · Windows campaign, 2026-12-16

`python tools/benchmark_matrix.py --matrix --output build/gen07` ran the
interior vector of each family in BREP, both strategies and orders, MSH 4.1
and CalculiX for solids. Each job used one meshing thread, relative target
0.15, sampled deviation budget 0.01 and a 120 s process deadline. The
scaling sweep is part of this command. No row was retried to select a score.

The columns count **pass / percentile miss / other failure / timeout**.
A pass requires all measured checks. Percentile misses were published and
reopened with asset verification. The baseline is the GEN-06 report at
`c801917aff7cf43b71629ebe113a37c9c0221000`.

| Family | GEN-06 | GEN-07 |
|---|---:|---:|
| loft | 2 / 2 / 0 / 0 | 4 / 0 / 0 / 0 |
| sheet | 2 / 0 / 2 / 0 | 4 / 0 / 0 / 0 |
| shell | 0 / 0 / 4 / 0 | 4 / 0 / 0 / 0 |
| manifold | 0 / 0 / 0 / 4 | 0 / 3 / 0 / 1 |
| channel | 0 / 1 / 3 / 0 | 4 / 0 / 0 / 0 |
| block | 2 / 2 / 0 / 0 | 4 / 0 / 0 / 0 |
| split | 2 / 2 / 0 / 0 | 4 / 0 / 0 / 0 |
| tjunction | — | 4 / 0 / 0 / 0 |
| ribbed_housing | — | 0 / 4 / 0 / 0 |
| Original seven | 8 / 7 / 9 / 4 | 24 / 3 / 0 / 1 |
| All nine | — | 28 / 7 / 0 / 1 |

Of 36 requests, 35 reopened within the deadline. No published hybrid row
fell back to tetrahedral fill. The manifold and ribbed housing missed
per-entity percentiles in every completed row. The remaining 28 rows
passed the measured checks.

## What changed

- Curved sheet triangles reached deviation/h 0.00589555 at both orders,
  down from 0.01028409. The entity size cap stayed fixed through refinement.
- The interior shell (thickness 0.041, modulation 0.3) retained three
  intervals along each cross-wall trace. The channel (ratio 135, aspect 6.5)
  retained four. Both hybrid meshes reached unit hex fraction at both orders.
  Narrow-wall resolution increases cell counts, especially for tetrahedra.
- Outside the matrix, the high shell vector (thickness 0.08, modulation
  0.6) initially fell back on both hybrid requests and missed a wall
  percentile on both tetrahedral requests. After splitting the sag budget
  between the two surface directions and balancing the extreme intervals,
  all four passed without fallback. Deviation/h was 0.003651 on 12,996
  tetrahedra and 0.008773 on 507 hexahedra at both orders. Two low
  channel probes (linear tet and quadratic hybrid) retained four intervals
  on each of eight cross-section edges. These checks cover individual
  endpoint cases only.
- At thickness 0.002 the linear hybrid probe timed out at 120 s alongside
  pytest. A separate isolated run passed with 103,230 hexahedra, three
  intervals on each prescribed trace, deviation/h 0.00001731 and 98.54 s
  through verified reopen. The other three low-shell combinations remain
  unmeasured. The small transverse spacing can make a tensor grid expensive.
- Body-centred subdivision recovered all six tetrahedral percentile misses
  on loft, block and split. Linear cell counts rose from 12,455 to 89,856
  on loft, from 495 to 8,880 on block and from 500 to 10,656 on split.
- The three-panel junction shared five segments with six linear or eleven
  quadratic nodes. Each panel used the same complete chain. The housing
  preserved its bore and six three-interval wall-end traces. The three
  interior probes counted [3, 3, 7] cells in tetrahedral meshes and
  [3, 3, 4] in hybrid meshes at both orders.

### Manifold profile

A diagnostic run before directional sizing produced 346,942 tetrahedra.
The bore alone had 63,852 triangles and the fillet had 10,488. The two
shared interfaces had 154 and 372. Native generation took about 47.5 s
and Stage 4 about 38 s before later checks. Isotropic sampling propagated
the fine circumferential pitch along straight rulings and into the volume.
Separate ruling spacing and graded rim fields reduced the tetrahedral
count to 86,339. Completed rows retained three regions, two shared
interfaces and region Euler characteristics 0, 1 and 1. The quadratic tet
job reopened in 63.25 s in the first campaign. The final campaign timed
out at 120 s. Its late worker log reports 132.06 s through reopen. The
matrix awards no metrics to that row. Independent development probes of
quadratic tetrahedra also timed out under concurrent load.

The remaining misses include low tetrahedral SJ quantiles in the
multi-region fill and low SICN on swept surface patches. Across the two
campaigns all 35 requests that completed in both had identical cell
counts, minima, sampled deviation, hex fractions and percentile misses.

## Scaling comparison

Each level used one warm-up and five new measured processes. The first
GEN-07 run overlapped some regression tests during the geometry rows.
It preceded the final division and chart safeguards. The final campaign
ran between test runs. Neither scaling sweep ran alongside the regression suite.
The earlier run reopened all 36 rows with 28 passes and eight percentile
misses. Its generator SHA-256 was `a707c67140e2823f3904b6c117b185f6d3869adf314f6174a584d9ab92b4f57a`.

| Cells | GEN-06 relative MAD | First GEN-07 relative MAD | Final relative MAD | Final median s | Final peak spread | Stable |
|---:|---:|---:|---:|---:|---:|---|
| 48 | 0.053607 | 0.024467 | 0.045606 | 1.560133 | 0.009675 | True |
| 180 | 0.119985 | 0.094916 | 0.070948 | 2.104951 | 0.007038 | True |
| 567 | 0.170974 | 0.045723 | 0.095543 | 3.901204 | 0.019295 | True |

The final measured scaling envelope **passed**.
The 0.10 limits and the fresh-process clock stayed unchanged. Simple
equalities now use the exact component solution without starting a mixed
integer solver. Complete grid products skip unused surface triangulation.
Process startup and OS scheduling still affect these small meshes. These
runs cannot isolate the contribution of each change or establish a speedup.

Endpoint and held-out campaigns, STEP/IGES, the full 54-frame orbits,
both MSH encodings across all fixtures, transport, independent intersection
and continuous distance proofs, reproducibility, swap exclusion and work
counters remain outside this profile. The results do not qualify Section 3.

## Final measurements

Profile `matrix`, seed 1706, Windows-11-10.0.26200-SP0, Intel64 Family 6 Model 141 Stepping 1, GenuineIntel.
Python 3.13.5 with {'gmsh': '4.15.2', 'numpy': '2.5.4', 'scipy': '1.18.1'}. Generator SHA-256 `3f326551f1720818ace3b3f9ea63502be26b4a761cd7825b6345e555c8c0cb5c`.

**Not release qualified.** PASS covers measured checks only. Failed generation has no inferred metrics.
Misses count raw nearest-rank SJ/SICN failures (mesh/include). Minima and maxima span both readbacks.
Continuous Hausdorff and independent distortion bounds remain unverified.
Seconds cover the mesh request through verified reopen. The timeout also includes process startup.
Intervals count prescribed boundary traces. Housing probes count corner-mesh cells
along three interior segments. These samples do not certify the entire wall.

| CAD | Strategy | Order | MSH | Cells | Seconds | Deviation/h | Hex volume | SJ / SICN / distortion minima | Measure error / residual | Misses | Observed checks / fallback |
|---|---|---:|---|---:|---:|---:|---:|---|---|---|---|
| loft-interior.brep | tet | 1 | 4.1 | 89856 | 33.09652090026066 | 0.003147176950213174 | 0.0 | 0.31280836291181285 / 0.6268980811861037 / 1.0 | 0.000625461584633058 / 3.3186157454083685e-14 | 0/0 | PASS  |
| loft-interior.brep | tet | 2 | 4.1 | 89856 | 79.83100969996303 | 0.003147176950213174 | 0.0 | 0.31280836291178665 / 0.6268980811861015 / 0.9616257154003475 | 2.2736013960411583e-08 / 3.3186157454083685e-14 | 0/0 | PASS  |
| loft-interior.brep | hex-dominant | 1 | 4.1 | 7488 | 7.293626899830997 | 0.0017779571472210476 | 1.0 | 0.8903916196539523 / 0.9204308415492994 / 0.9981412977450436 | 0.00022076322367614587 / 3.3186157454083685e-14 | 0/0 | PASS  |
| loft-interior.brep | hex-dominant | 2 | 4.1 | 7488 | 26.062269000336528 | 0.0017779571472210476 | 1.0 | 0.8905518848851282 / 0.9204536605130724 / 0.9872497851678964 | 3.307404017327542e-09 / 3.3186157454083685e-14 | 0/0 | PASS  |
| sheet-interior.brep | tri | 1 | 4.1 | 242 | 4.039588499814272 | 0.005895554227386973 | — | 0.6956559869840077 / 0.8519087749961209 / 1.0 | 0.00010601691677092351 / 1.7381215663209796e-15 | 0 | PASS  |
| sheet-interior.brep | tri | 2 | 4.1 | 242 | 4.224822400137782 | 0.005895554227386973 | — | 0.6931561153663448 / 0.8519017185869846 / 0.9903635515537158 | 1.8907145848956475e-09 / 1.7381215663209796e-15 | 0 | PASS  |
| sheet-interior.brep | quad-dominant | 1 | 4.1 | 121 | 4.201653900090605 | 0.006632745404789471 | — | 0.9994859414575267 / 0.9994859442374155 / 1.0 | 0.00010601691677103453 / 1.7381215663209796e-15 | 0 | PASS  |
| sheet-interior.brep | quad-dominant | 2 | 4.1 | 121 | 4.496940199751407 | 0.006632745404789471 | — | 0.9989804506379669 / 0.999270798798453 / 0.9939484445926351 | 3.923388169901898e-09 / 1.7381215663209796e-15 | 0 | PASS  |
| shell-interior.brep | tet | 1 | 4.1 | 26244 | 16.070990100037307 | 0.0009793048273736833 | 0.0 | 0.28779083851328624 / 0.5512678052959945 / 1.0 | 1.759502305220817e-05 / 2.3551899288521238e-14 | 0/0 | PASS  |
| shell-interior.brep | tet | 2 | 4.1 | 26244 | 32.62579990038648 | 0.0009793048273736833 | 0.0 | 0.2842154392986778 / 0.5496540689303046 / 0.982769232750927 | 2.439731749959151e-10 / 2.3551899288521238e-14 | 0/0 | PASS  |
| shell-interior.brep | hex-dominant | 1 | 4.1 | 507 | 5.612961399834603 | 0.0047521231815031584 | 1.0 | 0.9532682885210523 / 0.5545689452906207 / 0.9662320005918029 | 7.590303242521745e-05 / 2.1906550812224347e-14 | 0/0 | PASS  |
| shell-interior.brep | hex-dominant | 2 | 4.1 | 507 | 7.364987599663436 | 0.0047521231815031584 | 1.0 | 0.9486805535216375 / 0.5489995366852131 / 0.9394366593684182 | 2.349704542048414e-09 / 2.1906550812224347e-14 | 0/0 | PASS  |
| manifold-interior.brep | tet | 1 | 4.1 | 86339 | 64.8653102000244 | 0.006216359983405871 | 0.0 | 0.035905767039018856 / 0.11345159592795417 / 1.0 | 0.00010360814672760732 / 6.612221619923627e-13 | 9/9 | FAIL — percentiles  |
| manifold-interior.brep | tet | 2 | 4.1 | — | — | — | — | — | — / — | — | FAIL — timeout Timeout after 120 seconds |
| manifold-interior.brep | hex-dominant | 1 | 4.1 | 23579 | 23.123094500042498 | 0.006216359983405871 | 0.9814965385067989 | 0.08715574274765814 / 0.06804143338702069 / 0.2915902621118008 | 0.00010360814672782936 / 6.612221619923627e-13 | 23/23 | FAIL — percentiles  |
| manifold-interior.brep | hex-dominant | 2 | 4.1 | 23579 | 81.8645162996836 | 0.006216359983405871 | 0.9814965603077955 | 0.08715574274765756 / 0.06804143338698852 / 0.29137915922403057 | 6.440269983976066e-09 / 6.612221619923627e-13 | 23/23 | FAIL — percentiles  |
| channel-interior.brep | tet | 1 | 4.1 | 55312 | 21.67434150027111 | 1.9290120367148252e-05 | 0.0 | 0.16222997280883836 / 0.414639321489248 / 1.0 | 1.2860078039134137e-06 / 1.3017099736442625e-14 | 0/0 | PASS  |
| channel-interior.brep | tet | 2 | 4.1 | 55312 | 57.21730670006946 | 1.9290120367148252e-05 | 0.0 | 0.1622299728088163 / 0.41463932148838906 / 0.9980774749954131 | 1.9950707752514063e-13 / 1.3017099736442625e-14 | 0/0 | PASS  |
| channel-interior.brep | hex-dominant | 1 | 4.1 | 9216 | 8.571868699975312 | 1.9290120367148252e-05 | 1.0 | 0.9999990354939807 / 0.5613680099217099 / 0.9995721009834582 | 1.286007804024436e-06 / 1.3017099736442625e-14 | 0/0 | PASS  |
| channel-interior.brep | hex-dominant | 2 | 4.1 | 9216 | 45.86896899994463 | 1.9290120367148252e-05 | 1.0 | 0.9999990354939784 / 0.5613681032846597 / 0.9986614080423826 | 1.999511667349907e-13 / 1.3017099736442625e-14 | 0/0 | PASS  |
| block-interior.brep | tet | 1 | 4.1 | 8880 | 8.305839499924332 | 0.000781023318745469 | 0.0 | 0.31165255841244566 / 0.6293517355902152 / 1.0 | 8.283232989159117e-05 / 1.0053941085975808e-14 | 0/0 | PASS  |
| block-interior.brep | tet | 2 | 4.1 | 8880 | 12.376586299855262 | 0.000781023318745469 | 0.0 | 0.311652558412445 / 0.6293517355902085 / 0.9832346153160765 | 1.9204149381835123e-10 / 1.0053941085975808e-14 | 0/0 | PASS  |
| block-interior.brep | hex-dominant | 1 | 4.1 | 54 | 3.3619560999795794 | 8.907084528267262e-15 | 1.0 | 0.8972787195629294 / 0.6950574296996616 / 0.9930585507618866 | 1.804427496310268e-09 / 9.724700078411993e-15 | 0/0 | PASS  |
| block-interior.brep | hex-dominant | 2 | 4.1 | 54 | 3.272294500377029 | 8.907084528267262e-15 | 1.0 | 0.897278719562929 / 0.6950574296996604 / 0.9762746179012189 | 4.660716257376407e-13 / 9.724700078411993e-15 | 0/0 | PASS  |
| split-interior.brep | tet | 1 | 4.1 | 10656 | 7.017248500138521 | 0.0006508923633065132 | 0.0 | 0.2901708781117851 / 0.5966287102309137 / 1.0 | 8.283232989159117e-05 / 1.2232650020231529e-14 | 0/0 | PASS  |
| split-interior.brep | tet | 2 | 4.1 | 10656 | 11.473544500302523 | 0.0006508923633065132 | 0.0 | 0.28712104067139765 / 0.5966287102309145 / 0.9808734931700845 | 1.7785861672336978e-10 / 1.2232650020231529e-14 | 0/0 | PASS  |
| split-interior.brep | hex-dominant | 1 | 4.1 | 54 | 3.232427400071174 | 0.00015924549785382405 | 1.0 | 0.8939107487578707 / 0.5693950177935935 / 0.984674377924699 | 1.4311123871513232e-06 / 1.2232650020231529e-14 | 0/0 | PASS  |
| split-interior.brep | hex-dominant | 2 | 4.1 | 54 | 3.1837277999147773 | 0.00015924549785382405 | 1.0 | 0.893928724151322 / 0.5693950177935907 / 0.976262359934742 | 3.324225339440545e-10 / 1.2232650020231529e-14 | 0/0 | PASS  |
| tjunction-interior.brep | tri | 1 | 4.1 | 108 | 2.3839191999286413 | 0.0 | — | 0.6528792586418377 / 0.8906243144034107 / 1.0 | 1.0021617979916186e-09 / 4.633506936680372e-09 | 0 | PASS  3 panels share 5 segments and 6 nodes |
| tjunction-interior.brep | tri | 2 | 4.1 | 108 | 2.2253628000617027 | 0.0 | — | 0.6528792586418374 / 0.89062431440341 / 0.9999999999999926 | 1.0021619090139211e-09 / 4.633506936680372e-09 | 0 | PASS  3 panels share 5 segments and 11 nodes |
| tjunction-interior.brep | quad-dominant | 1 | 4.1 | 54 | 4.3037127000279725 | 0.0 | — | 0.5637293388454433 / 0.5561416310727314 / 1.0 | 1.0021617979916186e-09 / 4.633506936680372e-09 | 0 | PASS  3 panels share 5 segments and 6 nodes |
| tjunction-interior.brep | quad-dominant | 2 | 4.1 | 54 | 4.202836399897933 | 0.0 | — | 0.5637293388454432 / 0.5561416310727312 / 0.4219286897215041 | 1.0021622420808285e-09 / 4.633506936680372e-09 | 0 | PASS  3 panels share 5 segments and 11 nodes |
| ribbed_housing-interior.brep | tet | 1 | 4.1 | 47117 | 37.63256839988753 | 0.006216359983682269 | 0.0 | 0.055216433787502114 / 0.1524160839387779 / 1.0 | 0.00010360814672683016 / 2.457536022204474e-13 | 6/6 | FAIL — percentiles  wall probes [3, 3, 7], edge intervals [3, 3, 3, 3, 3, 3] |
| ribbed_housing-interior.brep | tet | 2 | 4.1 | 47117 | 45.04777880012989 | 0.006216359983682269 | 0.0 | 0.05521643378746074 / 0.15233065319440509 / 0.940085634795963 | 6.440010635877513e-09 / 2.457536022204474e-13 | 6/6 | FAIL — percentiles  wall probes [3, 3, 7], edge intervals [3, 3, 3, 3, 3, 3] |
| ribbed_housing-interior.brep | hex-dominant | 1 | 4.1 | 12870 | 10.587982399854809 | 0.006216359983682269 | 0.9262390492017536 | 0.388700505404293 / 0.09219922180810655 / 0.26851899965151627 | 0.00010360814672727425 / 2.457536022204474e-13 | 10/10 | FAIL — percentiles  wall probes [3, 3, 4], edge intervals [3, 3, 3, 3, 3, 3] |
| ribbed_housing-interior.brep | hex-dominant | 2 | 4.1 | 12870 | 30.750892099924386 | 0.006216359983682269 | 0.9262393774354131 | 0.38870050540429035 / 0.09219922180812902 / 0.27664783206161836 | 6.4402692068199485e-09 / 2.457536022204474e-13 | 10/10 | FAIL — percentiles  wall probes [3, 3, 4], edge intervals [3, 3, 3, 3, 3, 3] |

## Scaling

Fixed block, order 1, hex-dominant, MSH 4.1 with include. Fresh processes, one warm-up per level.
Peak bytes measure the maximum sampled sum of process-tree RSS with a 20 ms polling delay.
MAD/median and peak spread/median must each be ≤ 0.10. At least five measurements required.

~~~json
{
  "fixture": {
    "dimension": 3,
    "regions": 1,
    "length": 1.6881943016134133,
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
        "seconds": 1.9314985000528395,
        "peak": 191094784,
        "processes": 5,
        "failed": []
      },
      "runs": [
        {
          "cells": 48,
          "seconds": 1.80278310040012,
          "peak": 190693376,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 48,
          "seconds": 1.8754567997530103,
          "peak": 191373312,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 48,
          "seconds": 1.4889817000366747,
          "peak": 190943232,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 48,
          "seconds": 1.5601331000216305,
          "peak": 191803392,
          "processes": 5,
          "failed": []
        },
        {
          "cells": 48,
          "seconds": 1.5181534998118877,
          "peak": 189956096,
          "processes": 4,
          "failed": []
        }
      ],
      "stable": true,
      "cells": 48,
      "peak": 191803392,
      "median": 1.5601331000216305,
      "mad": 0.04560598065893821,
      "spread": 0.009674582233948988
    },
    {
      "size": 0.1,
      "warmup": {
        "cells": 180,
        "seconds": 1.5204801000654697,
        "peak": 193544192,
        "processes": 4,
        "failed": []
      },
      "runs": [
        {
          "cells": 180,
          "seconds": 1.678127100225538,
          "peak": 192348160,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 180,
          "seconds": 1.9556089998222888,
          "peak": 190996480,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 180,
          "seconds": 2.1049512000754476,
          "peak": 191803392,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 180,
          "seconds": 2.250050500035286,
          "peak": 192057344,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 180,
          "seconds": 3.1762517001479864,
          "peak": 192249856,
          "processes": 5,
          "failed": []
        }
      ],
      "stable": true,
      "cells": 180,
      "peak": 192348160,
      "median": 2.1049512000754476,
      "mad": 0.07094805820097205,
      "spread": 0.007037898014459682
    },
    {
      "size": 0.065,
      "warmup": {
        "cells": 567,
        "seconds": 3.5380226001143456,
        "peak": 194256896,
        "processes": 4,
        "failed": []
      },
      "runs": [
        {
          "cells": 567,
          "seconds": 3.528470900375396,
          "peak": 192462848,
          "processes": 4,
          "failed": []
        },
        {
          "cells": 567,
          "seconds": 4.392919400241226,
          "peak": 194514944,
          "processes": 5,
          "failed": []
        },
        {
          "cells": 567,
          "seconds": 3.656235700007528,
          "peak": 193998848,
          "processes": 5,
          "failed": []
        },
        {
          "cells": 567,
          "seconds": 4.56459640013054,
          "peak": 194449408,
          "processes": 5,
          "failed": []
        },
        {
          "cells": 567,
          "seconds": 3.901203599758446,
          "peak": 196214784,
          "processes": 5,
          "failed": []
        }
      ],
      "stable": true,
      "cells": 567,
      "peak": 196214784,
      "median": 3.901203599758446,
      "mad": 0.09554300098721558,
      "spread": 0.019295178311882544
    }
  ],
  "pairs": [
    {
      "growth": 3.75,
      "memory": 1.002840241740876,
      "memory_bound": 4.6875,
      "time": 1.3492125768283894,
      "time_bound": 7.482711010183151,
      "passed": true
    },
    {
      "growth": 3.15,
      "memory": 1.0201022146507666,
      "memory_bound": 3.9375,
      "time": 1.853346338679308,
      "time_bound": 5.759953215602886,
      "passed": true
    }
  ],
  "qualified": false,
  "envelope": true,
  "unverified": [
    "predicate/projection/cavity work counters",
    "swap exclusion",
    "between-sample RSS peaks"
  ]
}
~~~

## Fixture parameters

- `loft-interior.brep` — `{'twist': 1.3089969389957472, 'taper': 1.025, 'offset': 0.175, 'sections': 5}`
- `sheet-interior.brep` — `{'thickness': 0.041, 'modulation': 0.3, 'curvature': 1.0}`
- `shell-interior.brep` — `{'thickness': 0.041, 'modulation': 0.3, 'curvature': 1.0}`
- `manifold-interior.brep` — `{'regions': 3, 'angle': 5, 'fillet': 0.0415, 'bore': 0.0275}`
- `channel-interior.brep` — `{'ratio': 135.0, 'aspect': 6.5, 'bend': 0.8}`
- `block-interior.brep` — `{'shear': 0.44999999999999996, 'twist': 0.5235987755982988, 'length': 6.5}`
- `split-interior.brep` — `{'shear': 0.44999999999999996, 'twist': 0.5235987755982988, 'length': 6.5}`
- `tjunction-interior.brep` — `{'panels': 3, 'width': 1.0, 'height': 0.425, 'angle': 1.3089969389957472, 'offset': 0.5}`
- `ribbed_housing-interior.brep` — `{'wall': 0.1, 'fillet': 0.07, 'bore': 0.057499999999999996, 'depth': 0.32}`

## Individual percentile misses

The two observed columns report separate saved-mesh and CalculiX readbacks.
Rows are grouped only when the entity, family, metric, rank and target match.

| Fixture | Strategy | Order | Family | Entity | Metric | Rank | Target | MSH | Include |
|---|---|---:|---|---:|---|---:|---:|---:|---:|
| manifold | tet | 1 | tri3 | 3 | sj | 0.5 | 0.45 | 0.3214564983599598 | 0.3214564983599598 |
| manifold | tet | 1 | tri3 | 12 | sj | 0.5 | 0.45 | 0.3164920818021818 | 0.3164920818021818 |
| manifold | tet | 1 | tet4 | 1 | sj | 0.01 | 0.1 | 0.07473126606618057 | 0.07473126606618057 |
| manifold | tet | 1 | tet4 | 1 | sj | 0.05 | 0.2 | 0.09677908892197229 | 0.09677908892197229 |
| manifold | tet | 1 | tet4 | 1 | sj | 0.5 | 0.45 | 0.317881444496255 | 0.317881444496255 |
| manifold | tet | 1 | tet4 | 2 | sj | 0.01 | 0.1 | 0.07416768780588484 | 0.07416768780588484 |
| manifold | tet | 1 | tet4 | 2 | sj | 0.05 | 0.2 | 0.09035880864406402 | 0.09035880864406402 |
| manifold | tet | 1 | tet4 | 2 | sj | 0.5 | 0.45 | 0.3451288265766369 | 0.3451288265766369 |
| manifold | tet | 1 | tet4 | 3 | sj | 0.5 | 0.45 | 0.3849674978588368 | 0.3849674978588368 |
| manifold | hex-dominant | 1 | quad4 | 1 | sicn | 0.05 | 0.2 | 0.1784957970567667 | 0.1784957970567667 |
| manifold | hex-dominant | 1 | quad4 | 2 | sicn | 0.05 | 0.2 | 0.1804383472441386 | 0.1804383472441386 |
| manifold | hex-dominant | 1 | quad4 | 3 | sicn | 0.5 | 0.45 | 0.22781594980511488 | 0.22781594980511488 |
| manifold | hex-dominant | 1 | tri3 | 4 | sj | 0.01 | 0.1 | 0.08715574274765872 | 0.08715574274765872 |
| manifold | hex-dominant | 1 | tri3 | 4 | sj | 0.05 | 0.2 | 0.08715574274765872 | 0.08715574274765872 |
| manifold | hex-dominant | 1 | tri3 | 4 | sicn | 0.05 | 0.2 | 0.15036777608536575 | 0.15036777608536575 |
| manifold | hex-dominant | 1 | tri3 | 5 | sj | 0.01 | 0.1 | 0.08715574274765815 | 0.08715574274765815 |
| manifold | hex-dominant | 1 | tri3 | 5 | sj | 0.05 | 0.2 | 0.08715574274765815 | 0.08715574274765815 |
| manifold | hex-dominant | 1 | tri3 | 5 | sicn | 0.05 | 0.2 | 0.15036777608536475 | 0.15036777608536475 |
| manifold | hex-dominant | 1 | quad4 | 7 | sicn | 0.05 | 0.2 | 0.19085843811235503 | 0.19085843811235503 |
| manifold | hex-dominant | 1 | quad4 | 9 | sicn | 0.05 | 0.2 | 0.1980130835909987 | 0.1980130835909987 |
| manifold | hex-dominant | 1 | quad4 | 12 | sicn | 0.05 | 0.2 | 0.15446872360863148 | 0.15446872360863148 |
| manifold | hex-dominant | 1 | quad4 | 12 | sicn | 0.5 | 0.45 | 0.15446872360864317 | 0.15446872360864317 |
| manifold | hex-dominant | 1 | hex8 | 1 | sicn | 0.05 | 0.2 | 0.1531504990790464 | 0.1531504990790464 |
| manifold | hex-dominant | 1 | hex8 | 1 | sicn | 0.5 | 0.45 | 0.42472045342259707 | 0.42472045342259707 |
| manifold | hex-dominant | 1 | wedge6 | 1 | sj | 0.01 | 0.1 | 0.08715574274765814 | 0.08715574274765814 |
| manifold | hex-dominant | 1 | wedge6 | 1 | sj | 0.05 | 0.2 | 0.08715574274765817 | 0.08715574274765817 |
| manifold | hex-dominant | 1 | wedge6 | 1 | sicn | 0.05 | 0.2 | 0.16209214226774005 | 0.16209214226774005 |
| manifold | hex-dominant | 1 | hex8 | 2 | sicn | 0.01 | 0.1 | 0.08339627385162919 | 0.08339627385162919 |
| manifold | hex-dominant | 1 | hex8 | 2 | sicn | 0.05 | 0.2 | 0.1221663904971636 | 0.1221663904971636 |
| manifold | hex-dominant | 1 | hex8 | 2 | sicn | 0.5 | 0.45 | 0.3897648235676106 | 0.3897648235676106 |
| manifold | hex-dominant | 1 | wedge6 | 2 | sicn | 0.05 | 0.2 | 0.15008935637925802 | 0.15008935637925802 |
| manifold | hex-dominant | 1 | wedge6 | 2 | sicn | 0.5 | 0.45 | 0.19583316022259084 | 0.19583316022259084 |
| manifold | hex-dominant | 2 | quad8 | 1 | sicn | 0.05 | 0.2 | 0.17849579705676047 | 0.17849579705676047 |
| manifold | hex-dominant | 2 | quad8 | 2 | sicn | 0.05 | 0.2 | 0.18043834724413818 | 0.18043834724413818 |
| manifold | hex-dominant | 2 | quad8 | 3 | sicn | 0.5 | 0.45 | 0.22781594980510103 | 0.22781594980510103 |
| manifold | hex-dominant | 2 | tri6 | 4 | sj | 0.01 | 0.1 | 0.08715574274765828 | 0.08715574274765828 |
| manifold | hex-dominant | 2 | tri6 | 4 | sj | 0.05 | 0.2 | 0.08715574274765828 | 0.08715574274765828 |
| manifold | hex-dominant | 2 | tri6 | 4 | sicn | 0.05 | 0.2 | 0.15036777608536497 | 0.15036777608536497 |
| manifold | hex-dominant | 2 | tri6 | 5 | sj | 0.01 | 0.1 | 0.0871557427476576 | 0.0871557427476576 |
| manifold | hex-dominant | 2 | tri6 | 5 | sj | 0.05 | 0.2 | 0.0871557427476576 | 0.0871557427476576 |
| manifold | hex-dominant | 2 | tri6 | 5 | sicn | 0.05 | 0.2 | 0.1503677760853638 | 0.1503677760853638 |
| manifold | hex-dominant | 2 | quad8 | 7 | sicn | 0.05 | 0.2 | 0.19085843811235478 | 0.19085843811235478 |
| manifold | hex-dominant | 2 | quad8 | 9 | sicn | 0.05 | 0.2 | 0.1980130835909984 | 0.1980130835909984 |
| manifold | hex-dominant | 2 | quad8 | 12 | sicn | 0.05 | 0.2 | 0.1544687236085994 | 0.1544687236085994 |
| manifold | hex-dominant | 2 | quad8 | 12 | sicn | 0.5 | 0.45 | 0.15446872360862451 | 0.15446872360862451 |
| manifold | hex-dominant | 2 | hex20 | 1 | sicn | 0.05 | 0.2 | 0.15315049907904443 | 0.15315049907904443 |
| manifold | hex-dominant | 2 | hex20 | 1 | sicn | 0.5 | 0.45 | 0.42472045342260045 | 0.42472045342260045 |
| manifold | hex-dominant | 2 | wedge15 | 1 | sj | 0.01 | 0.1 | 0.08715574274765814 | 0.08715574274765814 |
| manifold | hex-dominant | 2 | wedge15 | 1 | sj | 0.05 | 0.2 | 0.08715574274765822 | 0.08715574274765822 |
| manifold | hex-dominant | 2 | wedge15 | 1 | sicn | 0.05 | 0.2 | 0.16209214226773958 | 0.16209214226773958 |
| manifold | hex-dominant | 2 | hex20 | 2 | sicn | 0.01 | 0.1 | 0.08339627385159958 | 0.08339627385159958 |
| manifold | hex-dominant | 2 | hex20 | 2 | sicn | 0.05 | 0.2 | 0.12339811475038667 | 0.12339811475038667 |
| manifold | hex-dominant | 2 | hex20 | 2 | sicn | 0.5 | 0.45 | 0.3897648235676377 | 0.3897648235676377 |
| manifold | hex-dominant | 2 | wedge15 | 2 | sicn | 0.05 | 0.2 | 0.14856887302160815 | 0.14856887302160815 |
| manifold | hex-dominant | 2 | wedge15 | 2 | sicn | 0.5 | 0.45 | 0.19583316022258512 | 0.19583316022258512 |
| ribbed_housing | tet | 1 | tri3 | 4 | sj | 0.5 | 0.45 | 0.3249227326554141 | 0.3249227326554141 |
| ribbed_housing | tet | 1 | tri3 | 14 | sj | 0.5 | 0.45 | 0.4352054091145984 | 0.4352054091145984 |
| ribbed_housing | tet | 1 | tri3 | 16 | sj | 0.5 | 0.45 | 0.3222816983734332 | 0.3222816983734332 |
| ribbed_housing | tet | 1 | tet4 | 1 | sj | 0.01 | 0.1 | 0.07871169543247249 | 0.07871169543247249 |
| ribbed_housing | tet | 1 | tet4 | 1 | sj | 0.05 | 0.2 | 0.09735334531998999 | 0.09735334531998999 |
| ribbed_housing | tet | 1 | tet4 | 1 | sj | 0.5 | 0.45 | 0.3393916233338533 | 0.3393916233338533 |
| ribbed_housing | tet | 2 | tri6 | 4 | sj | 0.5 | 0.45 | 0.324865983230343 | 0.324865983230343 |
| ribbed_housing | tet | 2 | tri6 | 14 | sj | 0.5 | 0.45 | 0.4352054091145981 | 0.4352054091145981 |
| ribbed_housing | tet | 2 | tri6 | 16 | sj | 0.5 | 0.45 | 0.32223987910625035 | 0.32223987910625035 |
| ribbed_housing | tet | 2 | tet10 | 1 | sj | 0.01 | 0.1 | 0.07866670667605331 | 0.07866670667605331 |
| ribbed_housing | tet | 2 | tet10 | 1 | sj | 0.05 | 0.2 | 0.09726395116951185 | 0.09726395116951185 |
| ribbed_housing | tet | 2 | tet10 | 1 | sj | 0.5 | 0.45 | 0.3393600516328471 | 0.3393600516328471 |
| ribbed_housing | hex-dominant | 1 | quad4 | 4 | sicn | 0.5 | 0.45 | 0.2738218540034464 | 0.2738218540034464 |
| ribbed_housing | hex-dominant | 1 | quad4 | 9 | sicn | 0.5 | 0.45 | 0.4189542100387583 | 0.4189542100387583 |
| ribbed_housing | hex-dominant | 1 | quad4 | 11 | sicn | 0.5 | 0.45 | 0.4210879722878517 | 0.4210879722878517 |
| ribbed_housing | hex-dominant | 1 | quad4 | 12 | sicn | 0.5 | 0.45 | 0.25025261037582447 | 0.25025261037582447 |
| ribbed_housing | hex-dominant | 1 | quad4 | 13 | sicn | 0.5 | 0.45 | 0.31959845322543484 | 0.31959845322543484 |
| ribbed_housing | hex-dominant | 1 | quad4 | 15 | sicn | 0.5 | 0.45 | 0.26377629740931224 | 0.26377629740931224 |
| ribbed_housing | hex-dominant | 1 | quad4 | 16 | sicn | 0.5 | 0.45 | 0.22982830535246718 | 0.22982830535246718 |
| ribbed_housing | hex-dominant | 1 | hex8 | 1 | sicn | 0.05 | 0.2 | 0.19104179668359755 | 0.19104179668359755 |
| ribbed_housing | hex-dominant | 1 | hex8 | 1 | sicn | 0.5 | 0.45 | 0.4263922777261167 | 0.4263922777261167 |
| ribbed_housing | hex-dominant | 1 | wedge6 | 1 | sicn | 0.5 | 0.45 | 0.29684822351712004 | 0.29684822351712004 |
| ribbed_housing | hex-dominant | 2 | quad8 | 4 | sicn | 0.5 | 0.45 | 0.27382185400338355 | 0.27382185400338355 |
| ribbed_housing | hex-dominant | 2 | quad8 | 9 | sicn | 0.5 | 0.45 | 0.41895421003875744 | 0.41895421003875744 |
| ribbed_housing | hex-dominant | 2 | quad8 | 11 | sicn | 0.5 | 0.45 | 0.42108797228785144 | 0.42108797228785144 |
| ribbed_housing | hex-dominant | 2 | quad8 | 12 | sicn | 0.5 | 0.45 | 0.25025261037582397 | 0.25025261037582397 |
| ribbed_housing | hex-dominant | 2 | quad8 | 13 | sicn | 0.5 | 0.45 | 0.3195984532254332 | 0.3195984532254332 |
| ribbed_housing | hex-dominant | 2 | quad8 | 15 | sicn | 0.5 | 0.45 | 0.2637762974093112 | 0.2637762974093112 |
| ribbed_housing | hex-dominant | 2 | quad8 | 16 | sicn | 0.5 | 0.45 | 0.22982830535242185 | 0.22982830535242185 |
| ribbed_housing | hex-dominant | 2 | hex20 | 1 | sicn | 0.05 | 0.2 | 0.19151496121261025 | 0.19151496121261025 |
| ribbed_housing | hex-dominant | 2 | hex20 | 1 | sicn | 0.5 | 0.45 | 0.42639227772628385 | 0.42639227772628385 |
| ribbed_housing | hex-dominant | 2 | wedge15 | 1 | sicn | 0.5 | 0.45 | 0.29501428435125027 | 0.29501428435125027 |
