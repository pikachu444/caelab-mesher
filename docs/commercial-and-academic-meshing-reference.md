# CAD meshing controls and solver-oriented quality criteria

[GEN-03, Track 1 / PR-A](https://github.com/pikachu444/caelab-mesher/issues/7) extends
the [six-stage design](general-mesher-architecture.md) from
[issue 4](https://github.com/pikachu444/caelab-mesher/issues/4) and the
[linear pipeline](https://github.com/pikachu444/caelab-mesher/issues/6).

An engineer can prescribe a shared edge chain, target a region, limit curvature
sampling, refine a circular rim and identify protected CAD entities. The engine
resolves those requests once per import. The published report records the
controls that took effect and the elements that failed the chosen screen.
Every published mesh still passes the linear geometry, signed quality, topology
and saved-asset checks. A stricter profile can block publication.

[GEN-05 PR-C1](general-mesher-architecture.md#phase-3--general-hybrid-generation-and-curved-release)
adds signed quadratic checks on the saved Tri6 and Tet10 maps and on the
rounded C3D10 include. The screen uses the minimum corner and Gauss SJ,
the minimum sampled SICN and the whole-cell Bernstein lower bound.
Length, altitude, aspect, angle, skew and warpage use the corner skeleton.
PR-C2 applies the same screen to generated Quad4/8, Hex8/20 and Wedge6/15
blocks. The per-entity summary concatenates metrics and IDs from every family
on the entity before computing ranks and Off counts. A prescribed division
or washer count is fixed during integer propagation. A contradictory product
releases its interface component to the conformal tetrahedral fill. Reopening
checks explicit counts and inferred sweep counts on the saved line elements.

For a proposed linear column the ratio of its Bernstein determinant lower
bound to its mean determinant must reach 0.10. Its longest edge must be at
most 100 times its shortest edge. Both are project screening limits.
The quadratic distortion statistic uses the minimum divided by the maximum
at the declared integration points. Solver selection, loads and adoption
remain downstream.

## Feature-to-stage mapping

| Workflow | PR-A implemented | Phase 2 engine and follow-up work | Phase 3 queue | Downstream responsibility |
|---|---|---|---|---|
| Geometry cleanup and shared perimeters | Stage 1 validates entity tags and records crease and lock sets. Stage 2 shares and checks ordered traces. | Virtual edge toggle, zone cuts, cleanup and reversible defeaturing with ancestry and clearance checks | Propagate labels through hybrid partitions | Preprocessor picks entities and previews changes |
| CAD controls and batch scenarios | Stages 1–2 resolve `MeshControls`, size cones, exact edge divisions, curvature and washer fields on planar and OCC charts | Re-resolve changed topology, protected local remeshing | Structured washer rows, quad fronts, hex cores and layer transitions | Preprocessor control tree and saved selections, workbench batch scheduling |
| Quality legend and solver profiles | Shared linear metrics and `QualityCriteria`, weighted QI, Off IDs and optional Stage 6 gate for saved Tri3/Tet4 blocks | PR-B1 implements Stage 4 `reconstruct_cavity` and `fix_quality` for Tet4, including flips, insertion, untangling and chart-constrained barrier smoothing | PR-C1 implements quadratic Gauss and Bernstein certification. PR-C2 checks mixed generated families and sums their measures per CAD entity. | Preprocessor highlights IDs and owns adoption, solver binding and undo. Workbench owns runs and results. |
| Interfaces and export | One conformal CAD complex, opposite interface uses, MSH 4.1, optional C3D4 read-back and bound reports | PR-B1 protects each oriented material skin and shared interface through every transaction | PR-C2 shares edge nodes and polygon cycles, then reads typed CalculiX sections including continuations | Hosts resolve application identities and solver-specific sets |

[PR-B1 for GEN-04](https://github.com/pikachu444/caelab-mesher/issues/10)
implements the second part of the [local quality workflow](https://github.com/pikachu444/caelab-mesher/issues/7).
`fix_quality` uses the selected profile's fail levels and includes every affected
star in the comparison. `reconstruct_cavity` limits edits to a face-connected
selection plus a requested number of neighboring rings. It pins the perimeter
and commits only if the entire selected patch improves. Selection indices and
mesh locks use zero-based local connectivity. The CAD worker resolves dimension
and tag pairs separately before fixing its whole skin. The local result reports
QI before and after, failed IDs, work and operation counts. QI is advisory.
Admission compares validity, failure count, worst normalized deficit and mean
energy in that order. See the [Stage 4 record](general-mesher-architecture.md#phase-2--one-optimizer-and-retirement-of-special-routes).

**GEN-04 PR-B2 completes Phase 2 for the Tet4 engine.** The nine compatibility
passes now share signed quality, constrained star trials, incidence and
transactions where applicable. Fixed-facet limits return sizing feedback.
Explicit tolerance studies retain their original-reference and CAD checks.
Automatic dispatch excludes two-face, revolved and ruled templates.
`tests/test_phase2_consolidation.py` exercises frozen decisions, transformed
stars and edge IDs, rollback and explicit replay. See the
[consolidation table](general-mesher-architecture.md#phase-2-consolidation-of-the-nine-repair-passes).
Interactive selection, undo, virtual topology and reversible defeaturing
remain separate work.

The numerical layer accepts all six **linear** families for analysis. Generation
remains limited to triangles and tetrahedra. All controls describe the current
CAD, with no persistent identity guarantee across revisions. No SDK or GUI
object crosses the worker boundary.

## Sources and the decisions they inform

These are public workflow concepts and published mathematics. The JSON schema,
penalty function, thresholds and CAD tests below are project definitions.
No proprietary file parser, internal algorithm or vendor-equivalence claim is
part of the contract.

### Commercial workflows

- **Altair HyperMesh.** [Geometry editing and edge suppression](https://2022.help.altair.com/2022/hwdesktop/hm/topics/tutorials/hm/hm_2060_creating_and_editing_solid_geometry_c.htm)
  distinguishes a shared construction edge from an analysis boundary.
  [BatchMesher](https://www.2022.help.altair.com/2022.1/hwdesktop/hm/topics/tutorials/hm/hm_3140_batch_meshing_c.htm)
  couples cleanup, small-feature removal, washer splits and meshing parameters
  with a quality policy. [Quality Index calculations](https://2022.help.altair.com/2022.2/hwdesktop/hm/topics/pre_processing/meshing/element_quality_calculations_r.htm)
  describe weighted penalties. The `.criteria` workflow motivates independent
  profiles. [Element checks](https://2024.help.altair.com/2024/hwdesktop/hwx/topics/pre_processing/meshing/element_quality_calculations_hypermesh_r.htm)
  and [alternate checks](https://2023.help.altair.com/2023/hwdesktop/hwx/topics/pre_processing/meshing/element_quality_calculations_hypermesh_alt_r.htm)
  distinguish warpage, skew, aspect, Jacobian and minimum length or normalized
  height. Keep minimum edge, height and signed validity visible separately.
- **BETA CAE ANSA.** [Shell Mesh release notes](https://www.beta-cae.com/news/20210319_announcement_suite_21.0.3.pdf#page=2)
  relate Perimeters, Macros, segmentation and Reconstruct. Model the perimeter
  as a shared ordered edge chain, the macro as a bounded patch and the zone as
  a set of labelled patches. G. Nikolaidis and D. Zafeiropoulos,
  [Building Discipline Specific FE-Models with the Common Model Concept](https://www.beta-cae.com/events/c2pdf/H2-1-1.pdf#page=7)
  (§§2.1–2.4), describe Batch Mesh scenarios pairing parameters and criteria.
  K. Kiouptsidis, [Latest developments in ANSA](https://www.beta-cae.com/events/c5pdf/1A_3_kiouptsidis.pdf#page=7)
  (slide 7), illustrates the Off legend, Reconstruct and Fix Quality.
  The original conference links can redirect to the vendor's current product page.
  [Frozen edge distributions](https://www.beta-cae.com/news/20241030_announcement_suite_25.0.1.htm)
  motivate protecting a neighboring mesh. For Phase 2, require an identical
  oriented exterior chain on each local edit and rollback on any failed test.
- **Altair SimLab.** [Mesh Controls](https://help.altair.com/simlab/help/en_us/topics/meshing/meshcontrols.htm)
  associate parameters with CAD entities. Body and Face become dimensioned size
  constraints, Edge supplies a chain, Fillet and Cylinder motivate curvature
  caps. [Circle and Washer](https://help.altair.com/simlab/help/en_us/topics/meshing/Mesh_2DCreate_MeshControl_CircleAndWasher.htm)
  motivates radius filtering, perimeter counts and radial spacing. Volume Layer
  needs a collision-limited normal field. [Defeaturing holes](https://help.altair.com/simlab/help/en_us/topics/meshing/Mesh_2DCreate_MeshControl_Holes.htm)
  needs an explicit topology change. [Matching surface meshes](https://help.altair.com/simlab/help/en_us/topics/meshing/mesh.htm)
  depend on CAD connectivity. Our conformal contract requires one shared face
  complex with opposite uses on adjacent solids.

### Mathematical anchors

| Published result | Use and proof obligation |
|---|---|
| P. M. Knupp, [Algebraic Mesh Quality Metrics](https://doi.org/10.1137/S1064827500371499) and [target-matrix paradigm](https://doi.org/10.1007/s00366-011-0230-1) | Compare the actual map $J$ to a target $W$ via $JW^{-1}$. Keep scale, shape, skew and sign distinct. Use an untangling objective until all determinants are positive, then a log barrier. |
| A. Johnen, J.-F. Remacle and C. Geuzaine, [Geometrical validity of curvilinear finite elements](https://doi.org/10.1016/j.jcp.2012.08.051) | A Bernstein polynomial lies in its coefficient hull. Subdivide ambiguous subcells. Phase 3 needs outward enclosures, an explicit unresolved outcome, exact signs at declared quadrature points and separate boundary injectivity tests. |
| J. R. Shewchuk, [constrained Delaunay tetrahedralization](https://people.eecs.berkeley.edu/~jrs/papers/cdtbasic.pdf) and H. Si, [TetGen](https://doi.org/10.1145/2629697) | Use robust orientation and in-sphere predicates on the labelled boundary. Steiner recovery that splits a shared facet must return to all its owners. A radius-edge filter can miss slivers. Check dihedrals independently of polygon angles. |
| L. Freitag and C. Ollivier-Gooch, [Tetrahedral mesh improvement using swapping and smoothing](https://doi.org/10.1002/%28SICI%291097-0207%2819971115%2940%3A21%3C3979%3A%3AAID-NME251%3E3.0.CO%3B2-9) | Couple connectivity changes and nonsmooth worst-cell relocation. In our Stage 4 design, pull proposed steps back to CAD parameters, enforce the barrier and check every changed star in the same transaction. |
| D. Bommes, H. Zimmer and L. Kobbelt, [Mixed-Integer Quadrangulation](https://cgg.unibe.ch/publications/miq/) and N. Ray, D. Sokolov and B. Lévy, [Practical 3D Frame Field Generation](https://doi.org/10.1145/2980179.2982408) | Transport cross and frame fields modulo their symmetries. Check singular graphs, integer transitions and block injectivity before accepting a hex-dominant layout. |
| T. Blacker and M. Stephenson, [paving](https://doi.org/10.1002/nme.1620320410), S. J. Owen et al., [Q-Morph](https://doi.org/10.1002/%28SICI%291097-0207%2819990330%2944%3A9%3C1317%3A%3AAID-NME532%3E3.0.CO%3B2-N), [Owen and Saigal on pyramid transitions](https://doi.org/10.1016/S0045-7825%2800%2900330-3) and W. R. Quadros, [LayTracks3D](https://doi.org/10.1016/j.cad.2015.08.002) | Distinguish direct front paving, triangle-to-quad fronts, mixed transition cells and medial-axis corridors. Front collision or incompatible parity requires a new partition or conformal fallback. A quad touching two unconnected triangles leaves a hanging interface. |

## Stage 1–2 control contract

Use frozen tuples in Python and arrays in JSON. Each record implements
`to_dict()` and `from_dict()`. Unknown fields, invalid scalar types, nonfinite
values, repeated tags and ambiguous selectors fail before generation. Tags are
positive integers in the worker's **conformalized** import. A missing entity
returns `invalid_request` with its dimension and tag. CAD matching and SDK
operations stay inside the isolated worker. The prior advanced CAD adapter
retains its separate settings.

The physical diameter $L$ is the maximum vertex separation on straight
polyhedra and the sampled support diameter on curved CAD. With area centroid
$c$, perform sizing in $\hat x=(x-c)/L$. The proper chart frame uses independent
chords. All lengths below are normalized unless explicitly identified as physical.

| Record | Selection and resolution |
|---|---|
| `EdgeDivisionControl` | Nonempty `edge_tags`. Supply exactly one of `divisions` (integer at least 1) or positive `h_rel`. Compute $n=\max(1,\operatorname{roundEven}((\ell/L)/h_{\rm rel}))$ using OCC arc length $\ell$. `uniform` requires unit bias. `progression` and `bump` take a positive factor along the CAD parametrization. |
| `EntitySizingControl` | Dimension 2 or 3 and nonempty `entity_tags`. Positive `h_max_rel`, optional positive `h_min_rel` no greater than the cap, optional positive `gradation`. Propagate caps, floors and slopes through the boundary to vertices. On shared entities take the smallest cap, highest floor and tightest incident slope. Reject an empty interval. |
| `CurvatureControl` | Omit both selectors for a global rule, or provide tags and dimension 1 or 2. Specify at least one of `max_angle_deg` in $(0,90]$, integer `min_elements_per_circle` at least 3, or positive `chord_over_h`. Global and local rules intersect. Flat supports add no curvature term. |
| `WasherControl` | Specify `edge_tags`, one or both inclusive positive radius bounds, or their intersection. An explicitly named edge must be circular even if filtered out. Omit `circumferential_divisions` or use JSON `null` for automatic even spacing. An explicit integer must be at least 6. Use one or more layers, default width $0.5R$. An empty radius selection is recorded as an empty match list. |
| `FeatureProtectionControl` | `feature_angle_deg` in $(0,180)$, default 30. Each `locked_entities` pair names a vertex, edge or face. The original CAD topology remains fixed. Record locks and protected edges, and exclude protected edge chains from optional acute-sector redistribution. |

**One chain per edge.** The [Gmsh mesh API](https://gmsh.info/doc/texinfo/gmsh.html#Namespace-gmsh_002fmodel_002fmesh)
uses $n+1$ transfinite points for $n$ segments. The last point on a periodic
edge identifies the first. A second assignment, including one from a matched
washer, fails. A collapsed trim cannot own segments. On a ruled polar chart,
derive ring fractions from the seeded straight generator in pole-to-rim order.
The saved line block must have exactly $n$ ordered segments and every owner
must reuse the chain, including both uses of a periodic seam.

**Sizing.** Let $K=L|\kappa|$ use the existing regular median curvature estimate
and $H$ be the global relative target. Set $\eta$ to the smaller of the global
and requested chord ratios. With absent constraints omitted, use

$$
\theta=\min(0.10,5\eta,\pi\,\mathrm{maxAngle}/180,2\pi/N),\qquad
u=\min(H,\hat h_{\rm entity},\sqrt{8H\eta/K},\theta/K).
$$

Apply the same turning formula first to global rules alone. For curved CAD
set [Gmsh curvature sizing](https://gmsh.info/doc/texinfo/gmsh.html#Specifying-mesh-element-sizes)
(`Mesh.MeshSizeFromCurvature`) to $\lceil 2\pi/\theta_{\rm global}\rceil$.
This lets the SDK reduce spacing where local curvature exceeds the sampled
median. Tagged rules tighten only their selected supports and shared traces.

The square root follows from the second-derivative interpolation estimate
$K\ell^2/8$ in normalized coordinates. The extra turning cap reserves margin for
facet error. At zero curvature omit both curvature terms. A field source of
cap $u$, slope $g$ and plateau width $w$ contributes
$\min(H,u+g\max(0,d-w))$ using the SDK's sampled distance to the curve or face.
Combine contributions by minimum. Clamp on each entity to its admissible
interval. A volume cap applies inside the region and extends from its boundary
faces. The bounds govern target sizes. Measured lengths may differ, especially
along a prescribed trace. Explicit curvature limits on fixed edges also check
endpoint tangent turn. Verify sampled chord midpoints and projected triangle
centroids against the local cap and requested ratio. These checks leave
continuous extrema and exact gradation uncertified.

**Circular traces.** Evaluate 65 parameters including both endpoints. Fit the
least-squares plane of the 64 nonduplicated samples by SVD. In its orthonormal
basis solve $2u_i\cdot a+b=\|u_i\|^2$ by least squares. Require full rank.
Take $\hat R$ as the mean distance to $a$. Closure gap, maximum distance to
the plane, maximum absolute radial residual and $|\ell/L-2\pi\hat R|$ must
each be below $10^{-5}\hat R$. The length test rejects multiple traversals.
This is a sampled circle test for one closed edge. It does not join separate arcs.
A radius match can select an exterior rim as well as a hole.

The washer plateau extends $w=\mathrm{widthOverRadius}\,\hat R$ from the
trace. Clip $w/\mathrm{layers}$ to the edge's size interval. Distance to a
circle in its plane is the absolute radial offset, so the field has concentric
level sets. Unstructured triangles can cross a level set. No CAD split or
fixed count of aligned rows is implied. The report lists each matched tag,
incident faces, radius, width, effective step and circumference count under
`support.applied_controls.washers`.

**Automatic circumference.** Reserve each matched edge before sizing to catch
conflicts. Wait for incident face and region caps to reach the edge. Let $u_e$
be its final relative cap and $\eta_e,\theta_e$ its chord and turning limits.
For $n$ equal segments the normalized sag is
$\hat R(1-\cos(\pi/n))=2\hat R\sin^2(\pi/(2n))$. Invert the sine form to
avoid cancellation at small angles. The smallest even count satisfying both
the turn and sag budgets is

$$
\theta_s=4\arcsin\sqrt{\min(1,\eta_e u_e/(2\hat R))},\qquad
n=2\max\left(3,\left\lceil\frac{\pi}{\min(\theta_e,\theta_s)}\right\rceil\right).
$$

All terms are invariant under proper similarities. For $u_e=0.1\hat R$,
$\eta_e=0.02$ and $\theta_e=0.1$ rad, this gives 64 segments. The request
retains `null` and the applied controls record the resolved integer. Verification
recomputes the count and checks the saved chain and sampled sag. An explicit
integer, even or odd, stays fixed. A coarse count such as 16 fails the default
turning budget without publishing a mesh.

**Protection.** At nine interior curve parameters evaluate oriented CAD face
normals for each distinct pair in a common region, including the sign of the
region use. Protect the edge if any
$\operatorname{atan2}(\|n_1\times n_2\|,n_1\cdot n_2)$ reaches the threshold.
A periodic self-use alone creates no crease. Record the sorted set and locks
in `support.applied_controls.protection`. Unsampled turns can be missed.

## Linear quality definitions

`evaluate_quality_criteria(family, points, *, element_ids=None, normal=None,
h_ref=1.0, criteria="general_linear", top_k=10)` accepts one element or an
$(n,v,3)$ array in Gmsh order. Give a reference normal per surface element
or a common normal. Orientation cannot be inferred from the cell itself when
testing for reversals. IDs default to $1,\ldots,n$. Pass the desired positive
physical reference size $h$ and scale it with the geometry. The pipeline uses
$h=LH$ for comparisons across entities, including locally refined zones.

### Signed measures

Translate each cell to its first vertex and divide all offsets by $h$. Reuse
`linear_quality.element_quality` on those coordinates. In a volume the corner
score is the oriented triple product of unit incident vectors. On a surface
it is their cross product dotted with the unit reference normal. `sj` takes
the smallest **corner** value, including all four one-sided apex frames. For
the ideal-corrected derivative $A=JW^{-1}$, take the smallest SICN over the
kernel's corner and interior samples. In the projected tangent plane and in
three dimensions respectively,

$$
q_2=\frac{2\det A}{\|A\|_F^2},\qquad
q_3=\frac{3\det A}{\|A\|_F\|\operatorname{cof} A\|_F}.
$$

At the ideal shape the corrected map is an isometry up to scale and both
scores equal one. Raw SJ retains the angle between incident rays.

`det_over_h_dim` is the kernel's whole-cell lower bound in the normalized
chart. `determinant_lower` restores the physical factor $h^d$, $d=2$ or $3$.
Affine simplices have constant determinants. The oriented bilinear surface
and the desingularized pyramid use corner extrema. Wedges and bricks use
floating Bernstein lower bounds. Nonpositive bounds indicate an invalid or
unresolved cell. They force failure even when the profile omits Jacobians.
For reporting a singular batch, undefined signed ratios contribute zero.
The generation gate still rejects singular input.

### Geometry and reference checks

Let $m,M$ be shortest and longest **topological** edges. Exclude face and body
diagonals. For a polygon use the minimum distance of each vertex to the
supporting lines of its nonincident edges. For a volume use distances to the
planes of all nonincident faces. For a quad face take the four triangles
from both diagonal splits. This defines a conservative plane-based height
$a$ even for a warped face. With edge vector $v$, point offset $r$ and
triangle normal $n$, the respective distances are
$\|v\times r\|/\|v\|$ and $|n\cdot r|/\|n\|$.

`min_length_over_h`, `max_length_over_h` and `min_altitude_over_h` are
$m/h,M/h,a/h$. `min_edge_length` reports $m$ in the input unit. For ideal
unit-edge height $a_*$ define

$$
\mathrm{aspect\_ratio}=\max(1,M/m,a_* M/a).
$$

Every ideal has $m=M=1$ and $a=a_*$, hence aspect exactly one. The triangle
height follows by bisecting a unit edge, the tetrahedral height by subtracting
the squared base circumradius $1/3$ from one, and the pyramid height by
subtracting $1/2$. The pyramid side-plane distances from opposite base
vertices are $\sqrt{2/3}$, larger than the apex height. The prism minimum is
the smaller of the triangle height and the axial interval. A zero denominator
uses $1/\epsilon_{\rm machine}$ as a finite diagnostic sentinel.

| Family | $a_*$ | Raw SJ | Ideal lower determinant at $h=1$ | Min / max angle |
|---|---:|---:|---:|---:|
| Tri3 | $\sqrt{3}/2$ | $\sqrt{3}/2$ | $\sqrt{3}/2$ | 60° / 60° |
| Quad4 | 1 | 1 | 1 | 90° / 90° |
| Tet4 | $\sqrt{2/3}$ | $1/\sqrt2$ | $1/\sqrt2$ | 60° / 60° |
| Hex8 | 1 | 1 | 1 | 90° / 90° |
| Wedge6 | $\sqrt{3}/2$ | $\sqrt{3}/2$ | $\sqrt{3}/2$ | 60° / 90° |
| Pyramid5 | $1/\sqrt2$ | $1/\sqrt2$ | $1/\sqrt2$ | 60° / 90° |

For nonzero rays $u,v$ use
$\alpha(u,v)=\operatorname{atan2}(\|u\times v\|,u\cdot v)$.
Evaluate every boundary polygon and report degrees.

- `min_angle_deg` and `max_angle_deg` are the extrema of $\alpha$ at each
  vertex between the previous and following rays. The reported angle is
  unsigned in $[0,180]$. The signed kernel checks folds separately.
- `skew_deg` takes the maximum of
  $\operatorname{atan2}(|u\cdot v|,\|u\times v\|)$, the complement of the
  acute line angle. On a triangle, for each vertex with incident rays $b,c$,
  use $u=b+c$ along its median and $v=b-c$ along the adjacent midpoint
  connector. On a quad use the two opposite-edge midpoint connectors.
  The dot product vanishes for the equilateral and square references, so
  all six ideal shapes have zero skew. Parallel lines give 90°.
- `warpage_deg` is the larger $\alpha$ between consistently oriented triangle
  normals across each of the two diagonal splits, maximized over all quads.
  A planar convex face has parallel concordant normals and zero warpage.
  Opposed normals give 180°. With no quads the value is zero.

The implementation canonicalizes roundoff within 32 floating-point spacings
at 180° of a 30° multiple and within 16 machine epsilons of unit aspect.
No such rounding changes determinant acceptance. Under $x'=sRx+t$ and
$h'=sh$, normalized offsets transform by $R$. Dot products, cross-product
norms, oriented triple products and the corrected map norms are invariant
when normals rotate with the mesh. Physical length and determinant acquire
$s$ and $s^d$. Only dimensionless metrics or angles may enter a threshold.

## Quality index and publication

A `CriterionThreshold` gives one metric, direction, strictly ordered finite
levels and positive finite weight. For `max`, large values are worse.
For `min`, small values are worse. Negate both measurement and levels in the
latter case. In this increasing severity coordinate let $I<G<W<F$ be the
four levels. The penalty is zero through $I$, linear through
$(I,0),(G,0.25),(W,0.75),(F,1)$, then
$\min(10,1+0.25(x-F)/(F-W))$. This continues the last slope without a jump.
The intervals $x<G$, $G\le x<W$, $W\le x<F$, $F\le x$ are respectively
`ideal`, `good`, `warn` and `fail`. Status takes the worst active level.

The cell penalty is the weighted arithmetic mean over active metrics.
A nonpositive determinant bound forces status `fail` and penalty 10.
Mesh QI is the arithmetic mean over cells, so changing the number of CAD
blocks alone cannot change a score. A low QI can coexist with failures.
`off_count` counts distinct failing cells and `failing_element_ids` is sorted.
`worst_elements` sorts by descending penalty then ascending ID. Report each
metric's minimum, median, maximum and count failing its own rule. Compute
the global statistics from aligned samples, including the true global median.
`per_entity` uses the same definitions for each top-dimensional tag.

### Built-in profiles

These are transparent starting policies for geometric screening. All three
default to advisory mode. The following table gives `general_linear` and all
overrides, in the order ideal, good, warn, fail.

| Metric | Direction | General levels | Weight | Override |
|---|---|---|---:|---|
| SJ | min | 0.70, 0.45, 0.20, 0.10 | 2 | |
| SICN | min | 1, 0.80, 0.35, 0.10 | 2 | Structural uses 1, 0.80, 0.50, 0.20 |
| Aspect | max | 1, 2, 3, 8 | 1 | Structural fails at 5 |
| Skew | max | 0, 15, 35, 60 | 1 | |
| Warpage | max | 0, 5, 10, 20 | 1 | |
| Minimum angle | min | 60, 40, 25, 10 | 1 | |
| Maximum angle | max | 90, 110, 135, 160 | 1 | |
| $m/h$ | min | inactive | 2 | Explicit adds 1, 0.60, 0.30, 0.15 |
| $a/h$ | min | inactive | 3 | Explicit adds 0.70, 0.40, 0.20, 0.10 |

`radioss_explicit` gives short and flat cells extra weight. The
[Radioss element time step](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/element_time_step_r.htm)
depends on the formulation's characteristic length and wave speed. For a
[three-node shell](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/theory_element_3_node_shell_elems_r.htm)
$2A/M$ equals the minimum altitude. A shortest edge alone cannot predict
stable time increment, contact or evolving material response.
`calculix_structural` screens shape more tightly. The
[CalculiX manual, §6.2.6](https://www.dhondt.de/ccx_2.24.pdf#page=99)
warns about stiffness of coarse C3D4 discretizations. A geometry screen
leaves convergence, element formulation and solution accuracy to model
verification. Neither profile makes a native solver acceptance claim.

### Reproducible use

`MeshRequest` accepts `controls` and `criteria` as optional records or mappings.
A criteria string selects a preset. The CLI accepts `--controls-file` and a
choice of `--criteria-profile` or `--criteria-file`. For example, a custom
file can enforce a single normalized height limit.

```json
{"name":"height","strict":true,"thresholds":[
  {"metric":"min_altitude_over_h","direction":"min","ideal":0.7,
   "good":0.4,"warn":0.2,"fail":0.1,"weight":1.0}
]}
```

Malformed requests return `invalid_request` (CLI 2). A strict failure returns
`verification_failed` (CLI 3) with IDs and metric statistics before publication.
An advisory failure adds `criteria_off`. The report stores expanded options,
applied CAD constraints and `summary.criteria_evaluation`. The optional rounded
CalculiX include gets a separate evaluation. Reopening verifies the same
canonical manifest and detached hash with or without these optional fields.

### Verification scope

`test_quality_criteria.py` checks ideal, warped, sheared, collapsed and reversed
cells, penalty knots, weights and ranking. Similarity tests compare all six
families at scales 0.01, 1 and 100 under oblique rotations and large translations.
`test_mesh_controls.py` measures saved near-rim edge lengths against both distant
elements and a mesh with the same perimeter counts and curvature settings but
no washer. `test_invariance_laws.py` regenerates controlled planar skins, solids
and periodic fans. `test_general_pipeline.py` compares API and CLI manifests,
advisory warnings, strict rejection and malformed files. The dependency and
marker suites enforce the clean-room boundary. These finite tests do not
establish the full [release matrix](general-mesher-architecture.md#3-benchmark-and-invariance-matrix).
