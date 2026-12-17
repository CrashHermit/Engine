### Research goal: topology known by construction

Build continuous geological properties and derived elevation together. Each operation must either preserve topology or supply the exact change: critical point identities, positions, heights, and which components meet at each pass. Retain those relationships as world data. Derive connectivity at a chosen water level from them, not from material labels or elevation sign alone.

**No terrain mesh, global sampling, numerical root finding, continuation or post-generation topology discovery to establish these facts.** Closed-form evaluation, sampling for display and independent checks of predictions are fine. Earlier numerical experiments are comparisons, not the intended generator. An invertible warp moves existing features; an arbitrary additive field can create unrecorded ones. Require a preservation argument or an explicit update before allowing any modifier to change authoritative elevation.

[Constructive crust trial](../experiments/ocean-first/constructive.py): `uv run --extra viewer python experiments/ocean-first/track-globe.py --constructive`. Each step adds one thickened or thinned patch in its own longitude strip. In local slope coordinates the stationary radii inside the patch are `(5 - sqrt(21))/8` and `3/4`. Thickness increases and density decreases with the same scalar, so dry equilibrium elevation is strictly increasing in it. The invertible globe warp moves the points without changing their connections. Each pass connects its local extremum to the background component containing the corresponding pole. This gives two simple trees, not arbitrary overlapping provinces. A low isolated below zero is not necessarily a lake.

[Recursive crust trial](../experiments/ocean-first/recursive_crust.py): `uv run --extra viewer python experiments/ocean-first/track-globe.py --recursive`. Four root patches each carry two smaller patches on opposite flanks, repeated for three generations. The cross-slope taper is a squared cosine, so child coordinates map back to the sphere with a square root and arccosine, not a numerical inverse. A child uses the parent's modified height as its slope. Its entire relief stays between the parent pass and extremum. This preserves older connections and permits same-sign branches, not arbitrary overlapping edits or opposite-sign basins inside ridges.

**Mixed trial:** `uv run --extra viewer python experiments/ocean-first/track-globe.py --mixed`. Keep the same roots. One flank reinforces its parent and the other reverses it, allowing a depression on a high or a peak in a basin. The parent identifies the hosting contour branch, not a drainage destination. Split that branch at the new pass and attach the new extremum. Count connected regions on either side of zero from vertices minus edges in each remaining forest. No flood fill or numerical inversion is involved.

**Spatial flexibility trial:** `uv run --extra viewer python experiments/ocean-first/track-globe.py --flexible`. Hold all three mixed generations fixed. In each parent chart, twist the two flanks inside offset ellipses of varying aspect ratio. The angle depends only on normalized radius and fades to zero at the edge. Reverse the angle to place known child points. The supports miss the parent axis and patch boundaries. This moves and bends descendants without changing critical heights or the contour tree; it does not preserve geographic area or water storage.

**Irregular planetary trial:** `uv run --extra viewer python experiments/ocean-first/track-globe.py --provinces`. Compare seeds 17, 42 and 93 with the same reduced spherical twist. Place compact patches largest first in longitude and sine latitude, correcting their aspect ratio for latitude. A separating axis keeps patches disjoint across the longitude seam. Each contributes one extremum and one pass with closed-form positions. This isolates parent placement from recursive detail. The background still slopes between two poles, and isolated highs are not yet merged continental provinces.

**Shared saddle trial:** `uv run --extra viewer python experiments/ocean-first/track-globe.py --connected`. Keep the irregular footprints and give larger raised patches two or three highs. The slider raises the intervening troughs, not the summits. Each trough supplies a shared pass and a submerged minimum. Each exposed pass joins two neighbors in an acyclic chain, so landmass count is the number of exposed highs minus exposed passes. This rule does not extend to loops. Separate footprints cannot join one another.

**Branching trial:** `uv run --extra viewer python experiments/ocean-first/track-globe.py --branching`. Press N to hide or show exposed and submerged links. Grow groups of highs on the sphere. The largest dot product with their weighted directions defines a continuous field with sharp slope changes at ties. Project a pair onto its tie plane for a candidate pass; keep it only if both highs dominate there and the projection is between them. Three-way ties enclosing the normal give lows. These are geometric constructions, not terrain samples. Unlike chains, a new link can close a loop without joining separate landmasses, so count connected components of the exposed graph. This is a weighted spherical Voronoi construction, not smooth geology or a drainage model.

**Rounded neighbors:** `uv run --extra viewer python experiments/ocean-first/track-globe.py --smooth`. Release the slider to compare seams at fixed buoyancy. For unit direction `p`, use `(1 - distance(p, sK)) / s`, where `K` is the convex hull of the weighted high vectors and `s` keeps it strictly inside the sphere. At zero use the original maximum dot product. Closest points on this small generator hull are unique, so slopes join continuously. At a stationary point the nearest point must be radial, hence `s r p` with `r p` supported by `p` on the original hull. Conversely every such foot stays nearest, with unchanged field value `r`. Thus smoothing preserves the critical points and their levels without a terrain mesh or root search. Coastlines and area can still change. Links show connectivity, not gradient trajectories.

**Multiscale highs:** `uv run --extra viewer python experiments/ocean-first/track-globe.py --multiscale`. Release the slider at 0, 1 or 2 to add regional and then local highs at roughly 14° and 6° from their parents. Press N for the graph and critical points. Choose each child's weight so every summit still dominates at its own center. Recompute passes and lows from the enlarged set of generators, not from terrain samples. Unlike smoothing, this can connect landmasses. Adding only highs favors expansion, not erosion or new rifts.

**Signed relief:** `uv run --extra viewer python experiments/ocean-first/track-globe.py --signed`. Compare the moderately rounded planet with regional and then smaller uplifts and depressions. N toggles critical points. Around each original high, alternate broad and narrow sectors. Limit each sector to where that high is the closest hull vertex. Here the original height is a monotone radial coordinate, so the signed insertion chart and its two stationary radii apply directly. Opposing patches have opposite signs, not necessarily equal volumes. The sectors are disjoint, not nested. This trial knows the added extrema and passes, not a complete drainage graph or lake fill.

**Dual network:** `uv run --extra viewer python experiments/ocean-first/track-globe.py --dual`. Compare all candidate edges, selected paths, paths over terrain and bare terrain. Start with jittered sites whose spherical Delaunay faces contain their Voronoi junctions. Route the junctions to one ocean low by least cost. At each crossing, keep either a descending valley or a ridge with a pass. Set bed heights from path costs before raising the passes and summits. Each face interpolates from the junction to its shared edge profile, giving continuous heights but angular slopes. This uses a coarse generator triangulation, not a sampled terrain mesh or numerical critical-point search. Cyan paths include submerged connections; they are potential drainage, not simulated rivers. One outlet deliberately excludes endorheic basins. Descending paths alone do not establish that all slopes drain to those paths.

## Building blocks of a geographic feature

Use three representations together: **fields, graphs and geometry**. Transformations operate on them, constraints state what must remain true, and entities give features persistent identity. These are design distinctions, not six required classes or a new framework.

| Role | Question | River example |
|---|---|---|
| Field | What value can we query here? | Bed elevation along a reach, water depth or terrain influence at a surface position |
| Graph | What connects to what? | Tributaries join at a confluence and share a downstream reach to an outlet |
| Geometry | Where is it and what shape does it have? | A spherical curve locates the channel between junctions; it need not be a chain of mesh edges |
| Transformation | How does its shape or position change? | Bend the course while keeping shared endpoints fixed |
| Constraint | What must remain true? | Beds descend downstream, agree at junctions and remain traversable by water after terrain detail is applied |
| Entity | Which feature is this? | A river retains its ID across changes in sampling density; a player can refer to it independently of how it is rendered |

A graph can record that two basins connect through a pass, geometry can locate the pass, and an elevation field can give its spill height. **Recording a connection does not prove that the final surface realizes it.** A smooth invertible deformation of the whole surface preserves threshold connectivity. Moving a curve alone or adding relief afterward does not offer that guarantee. State which relationships are guaranteed by construction and which have only been checked at sampled positions.

For each feature, decide which facts are generated first, which are derived and which must be preserved. A temperature query may need only a field. An ocean identity needs a rule for connected marine water, not just a negative elevation. This distinction leaves open whether geology or topology should lead planetary generation.

## Research question: global surface connectivity without a mesh

**Can we tell whether two arbitrary surface points share an ocean or a landmass without tessellating the planet?** Distinguish recovering connectivity from an existing elevation field from constructing a field whose connectivity is known. A successful construction would be useful even if general detection remains unsolved.

At sea level $S$, query the final ground elevation $E$ on the unit sphere. Two points are connected below sea level if there is a path between them entirely in $E < S$. Use $E > S$ for exposed land and treat equality as shoreline or threshold contact, not an open passage. A submerged component containing a designated marine reference point is ocean-connected. An isolated depression needs a separate water supply to fill. Neither crust composition nor the sign of elevation alone gives a component ID.

### Detect connectivity from the field

For a smooth Morse surface, connectivity can change only at critical elevations. Find zeros of the **surface** gradient, classify them with the tangent Hessian, and determine which basins meet at each saddle. Sweep upward from minima to build a merge tree of submerged components; repeat on $-E$ for exposed land. A saddle need not join two distinct components. Retain the relationships, not just a list of heights.

A point query still needs to locate its branch, for example by tracing descent to a minimum and following merges strictly below the requested level. Handle points on divides explicitly. The first merge of two basin branches gives their spill elevation. This is a sparse global calculation, not a local gradient test.

**Unsolved:** how to certify that no relevant critical point or connection was missed. Seeded gradient searches can miss a narrow pass. Engine's derivative APIs do not establish smoothness, nondegeneracy or completeness. Without a proof for a restricted field family, report an approximation and its limits, not exact detection.

### Construct connectivity and preserve it through deformation

Start with a simple spherical elevation field with known basins, passages, divides and a rule mapping positions to components. A graph of intended connections alone cannot rule out accidental shortcuts. Define the world field by $E_{\text{world}}(x) = E_{\text{base}}(W(x))$, where $W$ is a smooth, invertible sphere-to-sphere map with smooth inverse. Every path maps to a path and back, so **all threshold connections and spill heights are preserved**. Query the base component at $W(x)$; move feature locations into world space with the inverse.

A concrete first warp is a twist around a fixed axis: rotate each point by an angle that varies smoothly with its projection onto that axis. The projection is unchanged, so negating the angle gives the inverse. Do not assume the existing geological warp has this property. Adding relief afterward can close a strait or breach a divide; the guarantee applies only to the transformed field unless later operations also preserve it.

### Small mesh-free experiment

1. Choose an analytic spherical fixture with two minima separated by a known merging saddle. Designate one minimum as marine. Derive the expected components independently of the detection algorithm.
2. Give the detector only field values and derivatives. Check basin IDs and spill height below, exactly at and above the saddle level. Repeat for the inverted field to test land connectivity.
3. Apply invertible twists about different axes. Compare detected relationships with the known base answers at corresponding points, including a narrow passage and points on the divide. Require unchanged connectivity and spill heights within a declared numerical tolerance, independent of query order and display frequency.
4. Deliberately raise the passage enough to block it at the test level. The detector must report the changed connection or mark it unresolved, not reuse the original graph. Record missed critical points and field evaluations. No mesh or raster may supply the answers.

Passing this fixture would demonstrate the method on a known surface, not on arbitrary Engine terrain. The [ocean-first experiment](../experiments/ocean-first/oceans.py) uses sampled adjacency for comparison; it is not a mesh-free detector or ground truth for narrow passages.

### Mesh-free trial results: two basins on a sphere

Run `uv run python experiments/ocean-first/topology.py` from the repository root. The [standalone detector](../experiments/ocean-first/topology.py) receives only height and gradient evaluations. It searches for zeros of the tangent gradient from 48 independent random directions, classifies roots by a numerical surface Hessian, then follows both downhill branches of each saddle. It repeats the branch analysis on negated elevation for exposed land. No mesh, pixel adjacency or warp inverse enters detection.

**Independent check.** On the unit sphere let $E=-x^2+z/2$. The two minima lie at $x=\pm\sqrt{15}/4$, $y=0$, $z=-1/4$. Every connecting path crosses $x=0$, where the lowest point is the south pole at $-0.50$. The short arc through that pole attains this bound. Raising the southern cap by $0.04\max(0,(-z-0.6)/0.4)^3$ moves the spill to $-0.46$ without moving the minima. At a fixed datum of $-0.48$ the detector correctly switched from **connected to isolated**. Twisting coordinates alone never changed the answer.

All four cases passed for search seeds 7, 42 and 123. Each run found two minima, one saddle and one maximum, with no missing or extra roots. Maximum unit-sphere position error was below $2\times10^{-13}$ and spill error below $2\times10^{-16}$. The basins stayed separate at the spill and joined $10^{-8}$ above it (height tolerance $10^{-10}$). Point labels matched the analytic reference, including divide probes and shuffled batches. Exposed land remained one component throughout.

| Surface | Mean field calls to build both graphs | Mean calls for point checks |
|---|---:|---:|
| Original | 1,906 | 1,664 |
| Twist about X | 2,112 | 1,744 |
| Tilted-axis twist | 5,638 | 9,097 |
| Tilted twist with raised pass | 8,430 | 12,767 |

Point checks cover 21 directions, four levels, both land and water, and two query orders per run. Once all minima are connected, membership needs only a height comparison. Otherwise descent can be expensive even when the number of features is unchanged.

**Limit:** these are three search initializations on each known surface, not independent generated planets. Random starts give no completeness guarantee. The next test should introduce a small, independently known basin and saddle pair and measure missed pairs as their footprint shrinks. Missing both can leave the sphere's critical-point count balance unchanged while giving a wrong ocean ID.

### Constructive trial: insert one known critical pair at a time
Run `uv run python experiments/ocean-first/insertion.py` from the repository root. The [insertion experiment](../experiments/ocean-first/insertion.py) starts with height $z$ on the unit sphere. Each feature occupies a separate longitude strip away from the poles. In a strip, let $u$ be longitude offset divided by width, $v=z/b$ for vertical scale $b$, and $r=\sqrt{u^2+v^2}$. For $r<1$ set
$$
E=z+s\,b\,\frac{2}{3}(1-r)^3(1+3r)
$$
where $s=-1$ inserts a basin and $s=1$ inserts a peak. Elsewhere retain $E=z$. The adjustment and its first two derivatives vanish at the rim.

**Why exactly two points?** The longitude derivative forces $u=0$ inside the patch. The vertical derivative then requires $v=s\,r$ and $8r(1-r)^2=1$. The only roots inside are $(3-\sqrt{5})/4$ (extremum) and $1/2$ (saddle). There are no new stationary points on the rim. The saddle height is $s\,17b/24$. To escape a basin, every path must cross the circle $r=1/2$, whose lowest point is the saddle. The central meridian attains that bound and continues downhill to the south pole. Reverse heights for a peak. Twisting longitude by $kz$ moves each predicted longitude by $-kz$ in world coordinates without changing the threshold connections.

**Results.** Seeds 7, 42 and 123 each exercised the bare sphere, one basin, one peak, and seven basins plus five peaks at three twist strengths. Each mixed sphere had eight minima, six maxima and twelve saddles. Given the analytic locations, numerical classification and downhill tracing agreed with all 114 inserted pairs' predicted polar connections just below, at and just above their thresholds. The detector also traced every complete independently recovered set. Finite differences checked gradients at independent points.

| Mixed spheres, three seeds per row | Missed out of 78 with 48 random starts per sphere | Missed out of 78 with 768 Fibonacci directions per sphere |
|---|---:|---:|
| Untwisted | 68 | 0 |
| Twist 0.8 | 54 | 12 |
| Twist 2.0 | 51 | 0 |

Seed 123's untwisted 48-start search found only the poles, a plausible but wrong result even by the Euler count. The two searches differ in both distribution and budget. More deformation did not consistently cause more misses. **Use construction for completeness in this family, not blind search.** Disjoint supports and a known background slope are essential here. The trial does not establish that overlapping patches, arbitrary geological relief or several nested basin connections preserve the predictions.

### Nested trial: a basin inside an existing basin

Run `uv run python experiments/ocean-first/nested.py` from the repository root. The [nested experiment](../experiments/ocean-first/nested.py) uses the **modified parent height** $H$ as a local coordinate. In the previous insertion formula replace the background $z$ with $H$, and use $v=(H-H_0)/d$ with child scale $d$. Keep normalized longitude as the other coordinate. The child now follows the parent's contours rather than assuming a flat slope.

On the chosen strip, $-0.15 < z/b < -0.03$, the parent derivative with respect to $z$ is at least $0.133$. The height coordinate is therefore invertible at fixed longitude. Bounds at both edges keep the entire child disk inside the strip. The same two roots apply in these coordinates, and the new saddle height is $H_0-17d/24$. A bracketed one-dimensional solve converts each known root to world XYZ. No global search or mesh is needed.

**Result:** seeds 7, 42 and 123 at twist strengths 0, 0.8 and 2 passed all nine trials. The four original critical points retained their heights and gradients. The new minimum joined the parent before either joined the polar ocean. For seed 7 the thresholds were −0.408225471 and −0.394910710. At each exact threshold the corresponding passage was still closed. A separate search from 64 starts inside the known patch recovered both new points in every trial.

The original numerical tracer jumped across the child rim to a lower endpoint. Limiting step length to half the distance to the nearest known minimum and adapting the step after backtracking resolved these fixtures, not arbitrary terrain. The construction depends on a bounded patch with an invertible height coordinate and a known downhill connection to the parent. It does not justify inserting across an existing saddle or blindly adding overlapping relief.

### Recursive trial: five generations on one continent

Run `uv run --with pillow python experiments/ocean-first/recursive.py`. The [experiment](../experiments/ocean-first/recursive.py) constructs a continuous surface before producing the [seed 42 diagnostic](../experiments/ocean-first/recursive.png). The left panel is a world-coordinate crop. The other panels use the two children's local coordinates and separate elevation scales, not geographic zooms.

**How placement works.** Multiply the compact insertion profile by four to leave more vertical room for descendants. Orient each patch toward its extremum (up for peaks, down for basins). On each flank the parent's height varies strictly with distance from its central axis. Use that height and position along the axis as the next coordinate pair. Bound the height range available across the entire candidate strip, then sample a center that keeps the child's relief between the parent pass and extremum. The two children occupy opposite sides, inside the parent's saddle ring and away from its axis. This preserves the old critical points and their escape paths. The first split puts a depression on one flank and a ridge on the other. Later splits keep the branch's sign. Placement is seeded, but the binary branching rule and eligible strips are prescribed.

**Result.** Five generations gave 31 extremum–saddle pairs per surface. For seeds 7, 42 and 123 at twists 0, 0.8 and 2, all 279 pair checks passed. On the final composed field, finite differences in local coordinates checked stationarity and Hessian type. The largest absolute height error at predicted points was $1.11\times10^{-16}$. For each pass, the best crossing of a surrounding ring agreed with the limiting height along a route out of the feature within $10^{-10}$. These are sampled checks of the construction, not independent global discovery. Rendering pixels never supply connectivity.

**Scale is the limiting factor.** For seed 42 at twist 0.8, median angular separation between each extremum and its saddle fell from 0.336 radians at generation one to 0.00000783 at generation five. At Earth radius that is roughly 2,140 km down to 50 m. The small features look pinched in the overview. Choose a physical footprint and measure available space before splitting again. This is not yet a natural mountain range, a drainage network or a way to insert features into arbitrary geology.

### Terrain trial: elongated and curved ridges and basins

Run `uv run --with pillow python experiments/ocean-first/curved.py`. The [experiment](../experiments/ocean-first/curved.py) applies the five-generation field once upright and once inverted on the same slope. The [comparison](../experiments/ocean-first/curved.png) holds the patch origins, elevation profiles and along-slope extent fixed. The lower view shows the curved ridge from the side. Colors represent height, not water occupancy.

Narrowing the longitude span by a factor of five elongates each feature. Translating each cross-section by a smooth seeded function of its along-slope position bends it. The inverse subtracts that shift and divides by the width. No nearest-curve search is needed, and the unchanged slope coordinate keeps the insertion rim on the background. These shapes can bend but cannot double back along the slope. Bounds keep the two supports disjoint.

Seeds 7, 42 and 123 passed all three shapes. Across 558 extremum–saddle pairs, normalized height error at predicted points stayed below $8\times10^{-13}$. Sampled saddle rings and escape segments retained their thresholds within $10^{-8}$. The curved feature still has one dominant smooth summit. To make a mountain range, give multiple summits and intervening passes meaningful spacing and relief along the crest. A narrower profile also steepens the flanks; choose physical widths and slope limits before interpreting the relief as terrain in meters.

### Regional trial: a mountain range above a coastal plain

Run `uv run --with pillow python experiments/ocean-first/region.py`. This [standalone regional field](../experiments/ocean-first/region.py) uses a planar 260 × 160 km window and meter elevations, not Engine's spherical geology. Seed 42: [overhead map](../experiments/ocean-first/region.png) and [oblique view from the sea](../experiments/ocean-first/region-relief.png) with exaggerated relief. The grid samples the field for display only. Colors indicate height, not climate or vegetation.

A shape-preserving cubic crest connects alternating summit and pass heights. Positive relief profiles of different widths decrease away from the crest, forming secondary ridges. Two coordinate shears bend the range and the paths across it. Two compact depressions sit beyond the mountain profiles. Their shared scale and background grade give the same 82.35 m spill elevation; the illustration sets both water surfaces 6 m below it. Neither water supply nor discharge is simulated.

Seeds 7, 42 and 123 passed checks at eight interior summits, nine passes and two closed basins per seed. All 27 prescribed downhill routes decreased at 841 samples per route, crossed sea level and continued below it. A sampled ring and a descending escape path agreed on each basin's spill. Some paths extend beyond the displayed crop. These blue lines are possible routes, not rivers inferred from gradient flow or carved channels. No erosion or terrain noise was used.

The spurs are visible, but the shared deformation makes neighboring valleys bend together. The coastal plain lacks tributaries and floodplains. A useful next comparison is to keep the peaks, passes and outlets fixed and give adjacent catchments distinct tributary networks and divides.

### Regional trial: river-first valleys on continuous terrain

Run `uv run --with pillow python experiments/ocean-first/river-region.py`. Compare [the same 120 × 92 km crop without river lines](../experiments/ocean-first/river-comparison.png) and [the full network](../experiments/ocean-first/river-region.png) for seed 42. The [combined experiment](../experiments/ocean-first/river-region.py) retains the regional crest, pass locations, nine coastal outlets and two enclosed depressions. The mountain front changes; the opposite slope and coastal plain do not.

Borrow the river-first idea of defining downstream parents, junctions and reach curves before shaping the ground. Instead of competing on a triangulation and relaxing a raster, assign each outlet the space between adjacent summit divides. Place tributaries in order between trunk and divide. A tributary's fractional separation from its parent goes to zero at the junction. Bend each side independently with an invertible lateral stretch. Use the same coordinates for river paths and ground queries. Bed heights interpolate between descending trunk and divide profiles. Raise ground between adjacent channels in proportion to their separation, so a ridge ends at its confluence.

Across seeds 7, 42 and 123 all 27 trunks and 286 tributaries descended at the sampled positions. Junction heights agreed with the parent bed. All 10,647 tested cross-section midpoints between channels separated by more than 10 m in the regional coordinate were above both beds. Single-point and batched queries agreed at the probes. The blue lines indicate the selected active reaches, not simulated discharge.

The bare comparison shows valleys even without overlays, but the ordered branches still produce parallel grooves. The surface is continuous, not necessarily differentiable at channels. These checks do not establish that every hillside drains to its assigned outlet, exclude additional critical points, or demonstrate tributaries competing across the prescribed divides.

### Network-first trial: outlet competition without fixed strips

Run `uv run --with pillow --with shapely python experiments/ocean-first/network.py`. The [seed 42 comparison](../experiments/ocean-first/network.png) holds the crest boundary, coastline, nine outlets and two excluded basin footprints fixed. The shaded inland band is beyond the crest. Gold dots mark outlets. Line density is not matched: the lower panel shows branches supported by at least eight upstream sites. Neither line width nor site count is measured discharge.

The [network experiment](../experiments/ocean-first/network.py) scatters candidate locations between crest and coast. Connect nearby pairs whose diameter disk contains no other site, excluding segments through closed basins. Run a shared least-cost search from all mouths with spatially varying resistance. Each site takes one downstream parent. This is a sparse routing graph in regional coordinates, not a sampled elevation surface. Round bends between junctions within local clearance, then apply the regional coordinate transform.

| Seed | Visible reaches between junctions or endpoints | Active non-root sites outside their outlet's old strip |
|---|---:|---:|
| 7 | 694 | 39.6% |
| 42 | 699 | 30.3% |
| 123 | 706 | 50.4% |

All nine mouths retained branches in each trial. Parent costs decreased toward the sea, rounded paths shared endpoints without crossings, and the two basin footprints stayed clear. For seed 42 the smallest outlet collected 76 sites and the largest 1,766. No summit heights or downhill beds were fitted. The next test is to hold the network fixed, assign descending beds from the mouths inland, and find where close parallel channels leave too little room for a divide.

### Continuous relief around the competing trees

Run `uv run --with pillow --with shapely python experiments/ocean-first/network-relief.py`. The [field experiment](../experiments/ocean-first/network-relief.py) keeps the previous network, including its rounded bends. Seed 42: [bare ground](../experiments/ocean-first/network-ground.png), [river overlay](../experiments/ocean-first/network-rivers.png), [oblique relief](../experiments/ocean-first/network-oblique.png). The view covers 320 × 136 km. Vertical relief is exaggerated in the oblique view.

Start each mouth at zero and assign bed heights upstream, sharing one height at each junction. Grades increase inland and decrease with upstream site count. At a query, project onto nearby segments and blend the projected heights with weights that increase toward the bed and taper to zero at 7 km in regional coordinates. Raise ground with distance from the closest channel and with the spread in nearby bed heights. Blend back to the original surface at the crest, shoreline and closed-basin boundaries. Tile lists only accelerate segment lookup; there is no elevation raster in the query. This constructs a continuous value, not a globally smooth slope or a complete critical-point inventory.

| Seed | Reaches | Both sides higher at 375 m | Higher ground between outlets' channels |
|---|---:|---:|---:|
| 7 | 694 | 1,545 / 1,567 | 177 / 177 |
| 42 | 699 | 1,567 / 1,578 | 251 / 251 |
| 123 | 706 | 1,524 / 1,549 | 176 / 176 |

Five probes per segment across 48,185 segments matched descending beds within 0.00001 m, including shared endpoints. Crest anchors, sea outlets, basin transects, single versus batched samples and both tile-edge directions passed. The bank test uses midpoints of segments longer than 750 m in regional coordinates at least 1 km inland, probing perpendicular to the local world-space channel. The gap test takes 33 samples along the shortest line to a nearest reach of another outlet where the two influence bands overlap. It asks whether any interior sample exceeds both bed heights. Neither test proves watershed ownership. Inspect the 58 lower-bank cases and trace off-channel flow before treating the network as the drainage of the finished surface.

### Spherical water trial: a coast, a lake and a dry depression
Run `uv run --with pillow python experiments/ocean-first/water.py`. The [water fixture](../experiments/ocean-first/water.py) queries the same warped spherical terrain at [two sea levels](../experiments/ocean-first/water.png). All three floors lie below zero. Each basin has a known enclosing ring with a single pass to the southern ocean. Its interior is isolated until sea level strictly exceeds that pass. An isolated basin receives water only if given an inland level.

At 0 m the western basin is marine, the middle lake has an assigned surface at −65 m, and the eastern basin is dry. At +70 m the sea overtops the middle pass (+35 m) but not the eastern one (+120 m). The old lakeshore is now submerged. A sea-level contour inside an isolated depression is not a coast.

The checks compare the ring minimum with the escape route, probe below, at and above each spill, and distinguish coast from inland shoreline. Point queries use no mesh or flood fill. This tests instantaneous equilibrium for disjoint basins with known outlets, not detection on arbitrary terrain, water conservation, or retention after sea level falls.

### Planetary water trial: hierarchical filling and spill
Run `uv run --with pillow python experiments/ocean-first/planet-water.py`. The [experiment](../experiments/ocean-first/planet-water.py) uses eight basins in a ring on a continuous sphere. Each sector rises from a floor toward its two neighboring passes and both poles. Area-preserving spherical twists change the coast shapes without changing capacities or connections. The [four inventories](../experiments/ocean-first/planet-water.png) use identical terrain. Blue is ocean-connected, turquoise is inland water and orange is exposed ground below ocean level. The left and right map edges meet.

Sort the passes by height to construct a merge tree. Fill the source side first, spill excess into the neighboring basin, then raise their shared level when both sides are full. The final pass opens a second marine route and cuts the last land bridge; it does not merge two water bodies. Keep the original adjacency graph as well as the tree.

In the second scenario three inland basins share a surface at +111.71 m while the ocean is at +78.27 m. They connect above +185 m. The final bridge submerges above +460 m. Tests cover partial overflow, exact pass contact, mergers and the final passage. Volume is the integral of depth over a reference sphere of radius 6,371 km, not spherical shell volume. Reintegrating with 128 instead of 64 quadrature points changed the balance by less than 0.00001 global equivalent meters. No terrain mesh or raster supplies connectivity.

Each scenario starts dry with specified amounts delivered to one inland and one marine source. This is not a time simulation, and total inventory alone need not determine which isolated basins fill. The ring geometry and spill heights are prescribed, not inferred from arbitrary terrain.
