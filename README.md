# World generation

The world is defined by continuous fields in Cartesian 3D. The globe and hex mesh are sampling and presentation surfaces; neither defines the underlying geology.

## Generation model

`generate_world_field(config)` builds mesh- and planet-radius-independent fields. `WorldField.sample_world(points)` returns geology and climate results for nonzero Cartesian XYZ positions; latitude is undefined at the origin. `generate_world(config)` samples those fields on an icosphere. Queries are deterministic, batch-independent, and do not mutate NumPy's global random state.

The common coordinate frame is the centered Cartesian cube `[-1, 1]³`. The planet is a sampling surface in that volume. The shared shear warp maps world queries into source coordinates for region ownership, profile distances, and source noise. Before resolving geological interactions, velocities, boundary normals, and polarity-preference vectors are transported into the world frame:

```text
source_position = W(world_position)
world_elevation = geology.elevation.sample(world_position)
```

Terrain variation is intentionally sampled in world coordinates after the geological warp. Geometry is not projected onto the sphere during field construction. `WorldField.sample_elevation_meters(points, radius_m=...)` converts the radius-fraction elevation into meters.

`RegionRotationField` owns an unwarped source partition. Both `sample(source_positions)` and `sample_regions(source_positions, region_ids)` evaluate velocity at those same source coordinates; neither method applies a warp. World-coordinate transformation belongs to the outer composition.

For a world point $\mathbf p$, source point $\mathbf q=W(\mathbf p)$, and inverse-map Jacobian $\mathbf K(\mathbf q)=\partial W^{-1}/\partial\mathbf q$, the compared inputs are

$$
\mathbf v_i^{\text{world}}(\mathbf p)
=\mathbf K(\mathbf q)(\boldsymbol\omega_i\times\mathbf q),
\qquad
\mathbf n^{\text{world}}(\mathbf p)
=\frac{\mathbf K(\mathbf q)^{-T}\mathbf n^{\text{source}}}
{\left\lVert\mathbf K(\mathbf q)^{-T}\mathbf n^{\text{source}}\right\rVert}.
$$

Both sides' velocities and the ordered pair normal use the same transport. Opening/closing signs are preserved, while normal-motion magnitude and shear can change. These transported velocity fields are no longer rigid rotations in world coordinates; the source Euler model remains unchanged. This is a static procedural input, not movement of the regions.

`GeologyField` is the configured, world-coordinate public collection for the complete geology domain. It exposes independently queryable partitions, categorical crust, structured material, continuous continental weight, density, erodibility, transported region velocity and subduction preference, interaction channels, and named relief contributions. `geology.elevation` is the geology-owned total-height field; `WorldField` composes `geology`, `climate`, and `hydrology`.

All public geology field queries take world Cartesian XYZ. The canonical configured `geology.warp` is available for explicit coordinate inspection; source-coordinate process objects and preparation records remain private implementation details. Continuous scalar fields retain analytic gradient/Hessian sampling, while categorical ownership returns IDs and labels without fictitious derivatives. Structured material sampling preserves the material value and derivative contract.

`GeologyField.sample(points)` deliberately evaluates the grouped geology result. Its flat readonly `GeologySample` contains the geological diagnostics and all named elevation channels, including the authoritative `.elevation` array. `WorldSample` contains peer `.geology` and `.climate` records. `GeneratedWorld` stores `.geology`, `.climate`, and the reusable `.field`; it has no parallel elevation or surface result container. Use `world.geology.elevation` for sampled total-height values and `sample_components*()` for named contribution records.

Each process owns its configuration and numerical laws within `geology/`: crust, material, plates, density, erodibility, subduction preference, interpreted interactions, coast, convergence, divergence, faults, ridge detail, volcanism, impacts and terrain variation. `GeologyConfig` aggregates these settings under the single `WorldgenConfig.geology` branch. Convergence composes collision and subduction settings; divergence owns rift/ridge settings; fault owns transform/shear profiles and motion smoothing. `motion_response_scale` is one shared geology setting.

The geology domain shares query preparation, aligned sparse pair context and detail evaluation. Independent interaction/material queries do not evaluate elevation; individual relief views evaluate only their response family. The grouped query shares preparation and preserves pair totals before scatter and the configured elevation accumulation order. Source-space widths, coastal profiles, overlaps and signed pair distances retain their existing parameterization, while motion, normals and preference use the existing world-frame transport. Volcanic rods, impacts and terrain variation remain unwarped world-space contributions.

World orchestration builds one shared geological warp and constructs geology, climate and hydrology independently. `WorldField.sample_elevation_meters()` and its derivative methods are unit-conversion conveniences over `world.geology.elevation`; the viewer's `elevation` layer retains its height-oriented name.

Configured field dependencies are passed as coherent provider objects, not
separate value/derivative callbacks. Vector compositors take `transform` or
`mapping` and `source` objects; each provider owns its related sampling methods.
Fields and response providers use explicit `sample(...)` entry points rather
than `__call__`. Plain numerical equations remain ordinary functions; viewer
event callbacks are not field interfaces.

```python
field = generate_world_field(WorldgenConfig(seed=123))
sample = field.geology.elevation.sample_with_hessian(points)  # points: (N, 3) world XYZ
# sample.values: (N,), sample.gradients: (N, 3), sample.hessians: (N, 3, 3)
components = field.geology.elevation.sample_components_with_hessian(points)
meters = field.sample_elevation_meters_with_hessian(points, radius_m=6_371_000.0)
```

### Stages

1. Generate independent Cartesian seed clouds for the tectonic and crust partitions. The crust partition labels its seeds continental or oceanic; it is independent of the tectonic partition.
2. Give each tectonic seed an Euler rotation and evaluate its local rotational velocity at the source query point in 3D.
3. Derive smooth regional memberships from Voronoi seed-distance comparisons. Pairwise regional overlap supplies boundary orientation and the two region identities without clipped boundary meshes.
4. Transport the selected region velocities, pair normals, and polarity-preference vectors into the world frame, then resolve relative motion into independent convergence, divergence, and shear channels. The opening split uses SciPy smooth minimum/maximum functions, preserving the signed opening difference while allowing a narrow neutral transition. Tangential magnitude is regularized with exact zero at zero tangential motion. Crust influence and transported preference remain separate inputs to later response profiles.
5. Evaluate continuous coastal, collision/subduction, rift/ridge, transform, and shear relief in the warped geological composition. These components remain named and independently sampleable.
6. Add world-space volcanic rods, meteor impacts, and finally general terrain variation. Volcanic placement uses independent hotspot suitability and warped tectonic suitability, but the resulting mound shapes are never warped. The complete elevation is continuous; mesh vertices only sample it.
There is no derived surface stage. Optional geometry operations (for example radial slope and normals) consume analytic meter-valued elevation samples only when requested. They do not infer land/water categories or calculate local relief or roughness.

The engine produces a static procedural snapshot; plate rotation is a kinematic input, not a time simulation. The current continuous pipeline includes prevailing zonal circulation, a fixed Earthlike ascent/precipitation belt pattern, tilt-aware annual-average solar exposure, and a potential ocean-volume field, but not eruption/activity states, physical precipitation, connected water filling, or erosion.

### Planetary axis and prevailing circulation

`PlanetConfig.rotation_axis` defines planetary north independently of plate Euler poles. It defaults to `(0, 0, 1)`; the generic `AxialCoordinateField` normalizes this nonzero direction once. Its scalar coordinate is the dot product of axis and position. On the unit sphere this equals sine latitude; elsewhere it remains an unbounded linear Cartesian coordinate, including at the origin.

`climate/circulation.py` composes that coordinate with a sinusoidal five-zone direction-and-strength field and the generic `RotationField`. For axial coordinate $s=\mathbf a\cdot\mathbf p$, the signed coefficient is

$$
b(\mathbf p)=-\text{cos}(2\pi s^2),
\qquad
\nabla b(\mathbf p)=4\pi s\,\text{sin}(2\pi s^2)\,\mathbf a.
$$

On the unit sphere, tropics and polar regions flow westward; the two middle-latitude zones flow eastward. Reversals occur at ±30° and ±60°, with coefficient extrema at the equator, ±45°, and the poles. Strength varies throughout each band instead of forming plateaus with narrow transitions. The squared axial coordinate supplies north/south symmetry without an absolute-value kink. These are volumetric fields, with no surface projection or geological warp; beyond the unit sphere the wave continues oscillating rather than clamping to a polar band. The scalar wave is smooth to all derivative orders in real arithmetic; sampling exposes analytic first derivatives.

`config.climate.circulation` owns `base_speed_m_s=10`. The raw rotational cross
product supplies both direction and a distance-from-axis speed envelope:

$$
\mathbf v(\mathbf p)=U\,b(\mathbf p)(\mathbf a\times\mathbf p),
\qquad
\lVert\mathbf v(\mathbf p)\rVert
=U\,|b(\mathbf p)|\,r_{\perp},
\qquad
r_{\perp}=\lVert\mathbf a\times\mathbf p\rVert.
$$

Here $\mathbf a$ is the unit planetary axis and $U$ is the reference speed in
m/s at one unit from the axis with unit band magnitude. On the unit sphere,
$r_{\perp}=\text{cos}(\phi)$ for latitude $\phi$, so the rotational envelope
weakens toward the poles and vanishes naturally on the axis. The signed wave
still supplies direction reversals and calm transitions at the same latitudes.
No vector normalization or separate polar smoothing is applied. Off-sphere
queries retain raw distance scaling and can exceed $U$; values are not capped.
The wind Jacobian differentiates both rotation and band strength with the product
rule. This is a procedural wind envelope, not the planet's physical surface
rotation speed. Changing planet radius does not change wind values in m/s.

`WorldField.climate.circulation.axis`, `.bands`, and `.wind` remain independently sampleable. Axis/band queries expose `sample_with_gradient()`; wind exposes `sample_with_jacobian()`, all analytically evaluated. `.circulation.sample(points)` returns immutable `axial_coordinate`, `band_strength`, and `wind_vectors_m_s` arrays; the same quantities are available through `WorldSample.climate.circulation` and `GeneratedWorld.climate.circulation`. This is a prevailing-wind component, not yet a full climate model: no meridional flow, seasons, terrain steering, or moisture transport.

```bash
uv run --extra viewer python -m src.worldgen_viewer --frequency 20 --field-frequency 100 \
  --layer wind-vectors --no-hex-edges
```

Use **Layers → Climate** to switch between circulation direction, wind vectors, wind speed, and axial coordinate. Blue bands are westward; red bands are eastward. Arrows are display-decimated only. `--rotation-axis 0 1 1` tilts the entire circulation pattern; `--wind-speed-m-s 20` changes its reference speed without altering geology or elevation.

### Tilt-aware annual-average solar exposure

`climate/solar_exposure.py` owns `SolarExposureField`, a dimensionless approximation
to annual-average exposure relative to the global mean. It uses the radial axial
coordinate $\mu=(\mathbf a\cdot\mathbf p)/\lVert\mathbf p\rVert$ and the tilt
$\theta=\text{arccos}(\mathbf a\cdot\hat{\mathbf n})$, where $\mathbf a$ is the normalized
spin axis and $\hat{\mathbf n}$ is the normalized orbital normal:

$$
P_2(x)=\frac{3x^2-1}{2},\qquad
Q(\mathbf p)=1-\frac{5}{8}P_2(\text{cos}\theta)P_2(\mu).
$$

The coefficient $P_2(\text{cos}\theta)$ is computed once. Radial normalization
makes the field invariant under positive rescaling of position. The implementation
provides analytic gradients and Hessians away from the origin; the origin is
excluded because latitude is undefined there. No clamping is applied. At zero
tilt, equatorial and polar values are $1.3125$ and $0.375$ respectively; at
90-degree tilt, equatorial and polar values are $0.84375$ and $1.3125$. Values
are normalized to a global mean of one, but are not bounded to $[0,1]$ and are
neither irradiance nor temperature.

This quadrupole profile approximates daily and annual averaging for a circular
orbit; it is not a physical orbit integral. Higher-order latitude structure is
omitted, so zero tilt does not produce exactly zero polar exposure. It has no
fixed sun direction, orbital phase, day/night cycle, or time/season
simulation. `PlanetConfig.rotation_axis` and `PlanetConfig.orbital_normal` are
independent inputs: the defaults `(0, 0, 1)` are aligned (zero tilt), while
changing only spin changes tilt relative to the unchanged orbit normal. It has
no Celsius response and does not affect circulation, ascent, precipitation, geology, or elevation.
`WorldSample.climate` and `GeneratedWorld.climate` expose readonly
`solar_exposure`, `precipitation_tendency`, and `circulation` results.

```bash
# Default: aligned spin and orbit (zero tilt)
uv run --extra viewer python -m src.worldgen_viewer --frequency 20 --field-frequency 100 \
  --layer solar-exposure --no-hex-edges

# Earthlike axial tilt against the default orbital normal
uv run --extra viewer python -m src.worldgen_viewer --frequency 20 --field-frequency 100 \
  --layer solar-exposure --rotation-axis 0 0.3977885074 0.9174771405 --no-hex-edges
```

Select **Layers → Climate → Solar Exposure**. The viewer uses a stable color
range of `(0.375, 1.3125)` across tilts so comparisons use a common scale.
Both continuous and hex sampling modes query the same radially invariant field.

### Ascent and precipitation-tendency baseline

`climate/ascent.py` provides `AscentField`, a procedural proxy for broad
atmospheric ascent and descent over an Earthlike ocean planet. For sine latitude
$\mu=(\mathbf a\cdot\mathbf p)/\lVert\mathbf p\rVert$, its signed dimensionless
tendency is

$$
A(\mu)=1-18\mu^2+48\mu^4-32\mu^6.
$$

Positive values indicate rising tendency and negative values indicate sinking
tendency. The sequence at latitudes $0^\circ,30^\circ,60^\circ,90^\circ$ is
$1,-1,1,-1$, with zeros at $15^\circ,45^\circ,75^\circ$. The polynomial is
even in latitude and bounded by $[-1,1]$. This is a prescribed broad belt
pattern, not physical vertical velocity. It is radially invariant, so scaling
any non-origin position by a positive radius leaves the result unchanged.
Latitude is undefined at the origin, which is excluded.

Ascent exposes `sample()`, `sample_with_gradient()`, and
`sample_with_hessian()` with analytic Cartesian derivatives away from the
origin, and `sample_from_latitude(mu)` for direct composition. Its signed
dimensionless ascent tendency is distinct from vertical speed in physical units.

`climate/precipitation.py` provides a broad precipitation-tendency response,
not measured rainfall or actual surface wetness:

$$
P(\mathbf p)=b+cA(\mathbf p),
$$

where `config.climate.precipitation` has `background=0.5` and `contrast=0.4`.
Thus default values are $0.9$ in rising belts, $0.1$ in sinking belts, and
$0.5$ where ascent tendency is zero. The bounded default settings keep $P$ in
$[0,1]$ without clipping. `--precipitation-background` and
`--precipitation-contrast` configure these values; they compose into
`config.climate.precipitation`. The precipitation field accepts any analytic
scalar ascent input and exposes `sample()`, `sample_with_gradient()`,
`sample_with_hessian()`, and `sample_from_ascent(values)` for sharing sampled
ascent arrays. Samples are readonly float64 arrays.

The circulation result exposes `ascent_tendency` alongside the existing axial
coordinate, band strength, and wind vectors. Grouped climate sampling shares
that array with precipitation sampling. Precipitation responds to ascent, not wind
speed, solar exposure, or water supply. Changing only `orbital_normal` updates
solar exposure without altering circulation or precipitation. Changing
`rotation_axis` reorients all three, but does not adapt the prescribed circulation
belts to the new axial tilt. This remains an Earthlike circulation approximation.
There is no moisture transport, rain shadow, or measured rainfall, and precipitation
tendency does not describe actual surface wetness.

```bash
# Display default precipitation tendency (brown dry, green wet).
uv run --extra viewer python -m src.worldgen_viewer --frequency 20 --field-frequency 100 \
  --layer precipitation-tendency --no-hex-edges

# Display signed ascent tendency, positive for rising and negative for sinking.
uv run --extra viewer python -m src.worldgen_viewer --frequency 20 --field-frequency 100 \
  --layer ascent-tendency --no-hex-edges

# Increase the precipitation baseline while retaining the same belt pattern.
uv run --extra viewer python -m src.worldgen_viewer --frequency 20 --field-frequency 100 \
  --layer precipitation-tendency --precipitation-background 0.55 \
  --precipitation-contrast 0.35 --no-hex-edges
```

Select **Layers → Climate → Precipitation Tendency** or **Ascent Tendency**.
Both continuous and hex sampling modes query the same radially invariant fields.

### Tectonic motion-to-relief response

Relief amplitudes use a smooth bounded response rather than multiplying height directly by arbitrarily strong transported motion:

$$
r(m;\sigma)=\frac{m}{\sqrt{m^2+\sigma^2}},
\qquad
\frac{\partial r}{\partial m}
=\frac{\sigma^2}{(m^2+\sigma^2)^{3/2}}.
$$

`config.geology.motion_response_scale` supplies the positive motion scale \(\sigma\), defaulting to `1.0`. This is in motion units, not a percentage of radius or a spatial width. Larger scales weaken the response at a given motion strength; smaller scales approach saturation earlier. At \(m=\sigma\), the response is \(1/\sqrt{2}\); near zero it is approximately \(m/\sigma\).

Convergence controls collision/subduction amplitude, divergence controls rift/ridge amplitude, and the raw obliquity decomposition supplies signed transform and nonnegative shear amplitudes. Each amplitude is saturated once, before profile/detail/overlap modulation. Raw velocities, opening, convergence, divergence, shear, material interpretation, volcanic placement, and all spatial widths are unchanged. Analytic gradients include the response derivative in both independent and combined relief paths.

Only the motion multiplier is bounded. Configured profile shapes, crest/detail amplification, and overlapping contributions can still combine above a single profile's reference height; final elevation is not clamped. The separate `motion_smoothing_width` still controls the regularized transform/shear decomposition, not this amplitude response.

```bash
uv run --extra viewer python -m src.worldgen_viewer --seed 123 --frequency 20 \
  --field-frequency 160 --layer elevation --terrain-relief --water \
  --tectonic-motion-response-scale 1 --vertical-exaggeration 25
```


### Noise primitive

OpenSimplex2S is the standard coherent-noise primitive. Production noise is composed through `field/noise.py`: scalar fBm, normalized values, vector channels, and parameter modulation share that backend. Octave layering and the invertible shear warp remain separate operations, rather than alternative noise algorithms.

### Differentiability

The source profile algebra uses piecewise closed-form functions with continuous first derivatives (`C1`) for valid positive smoothing scales, ridge sharpness at least one, and rod profile power at least two. Analytic first-order derivatives are propagated through the continuous elevation composition. This does not make the field globally real analytic: compact supports are piecewise smooth, and floating-point evaluations remain finite precision.

- Collision crests and distributed ridge-detail peaks flatten smoothly at their centers; continental rift shoulders also have a zero center slope.
- Shear uses a zero-preserving regularized norm. Oblique transform and pure-shear response denominators use a smooth normal magnitude, so zero relative motion is nonsingular. At small motions this intentionally replaces the former exact shear partition and scale homogeneity with smooth responses. `GeologyConfig.fault.motion_smoothing_width` owns the positive response-smoothing scale and passes it through independent and combined relief paths.
- `utilities/curves.py` owns the clamped quintic transition $S(t)=6t^5-15t^4+10t^3$ on $[0,1]$, with constant zero and one outside. `smoothstep` / `smoothstep_scalar` and their first- and second-derivative helpers share this C2 contract. Saturating the transition coordinate defines its support; it is not input validation. Regional membership, material/polarity blends, relief profiles, and rod axial gates use this law rather than independent polynomial copies.
- Compact supports are retained. Smoothstep transitions, rod axial gates, and the default cubic rod radial falloff have zero first and second derivatives at their support joins. `rod_relief` and `RodScalarField` default to `profile_power=3.0`; custom radial powers greater than two retain C2 joins. The center height and footprint radius are unchanged, but the cubic profile concentrates relief toward the center.
- Volcanic rod strengths use a C2 quartic upper cap instead of hard clipping. Hotspot and tectonic rod contributions are added before the combined output is capped exactly once; placement suitability is not multiplied into queried mound shapes. The independent intraplate diagnostic caps its own output and is not fed back into this composition. `VolcanismConfig.saturation_half_width` defaults to `0.05`: the cap leaves inputs through `0.95` unchanged and reaches the exact ceiling of one at `1.05`. Its first and second derivatives match the identity and constant branches at both joins. `utilities/curves.py` owns the cap, `smooth_upper_bound_derivative`, and `smooth_upper_bound_second_derivative`. The amplitude knee is dimensionless, independent of spatial widths and planet radius.

Engine pins [our PyFastNoiseLite fork](https://github.com/CrashHermit/PyFastNoiseLite/tree/analytic-opensimplex2s-third-derivatives) version `0.0.8.dev3` to commit `c8978da84b4455a7894c1e380a69bddd9f4f4e92`, which pins [our native FastNoiseLite fork](https://github.com/CrashHermit/FastNoiseLite/tree/analytic-opensimplex2s-third-derivatives) to `2d6eb4f7d406617b3f0320af2c751ba90753d0e7`. The raw 3D OpenSimplex2S API provides analytic Cartesian gradients through `get_open_simplex2s_with_gradient(x, y, z)` and `gen_open_simplex2s_with_gradient_from_coords(coords)`. The batch API accepts float32 XYZ rows `(3, N)` and returns values `(N,)` plus gradients `(N, 3)`, including configured frequency and internal orientation. The corresponding `get_open_simplex2s_with_hessian()` and `gen_open_simplex2s_with_hessian_from_coords()` additionally return symmetric Cartesian Hessians `(N, 3, 3)`. The `get_open_simplex2s_with_third_derivatives()` and `gen_open_simplex2s_with_third_derivatives_from_coords()` APIs return all lower orders plus third derivatives `(N, 3, 3, 3)` in one native pass. Lower-order entry points do not calculate third tensors.

The corrected 3D OpenSimplex2S kernel includes every positive compact-support corner contribution. Four opposite-corner pairs on each of two cubic lattices give eight provably sufficient candidates; pair switches occur only where both contributions are zero. This previously removed the inherited corner-selection discontinuities. Contributions and derivatives through order three join continuously in real arithmetic; finite-precision coordinate quantization and rounding remain. The third-derivative addition preserves existing scalar values, gradients and Hessians. Two-dimensional OpenSimplex2S and the other noise algorithms are unchanged.

`field/differential.py` defines immutable `ScalarSample(values, gradients)` with shapes `(N,)` and `(N, 3)`, and `VectorSample(values, jacobians)` with shapes `(N, 3)` and `(N, output_axis, input_axis)`. Query methods take arbitrary XYZ positions; they do not require a region ID, mesh, resolution, or probing neighborhood.
`field/protocols.py` defines structural scalar, vector and coordinate-field contracts. A scalar field provides `sample`, `sample_with_gradient`, and `sample_with_hessian`; scalar responses provide value, first derivative and second derivative. `ConstantScalarField`, `ScaleScalarField`, `ProductScalarField`, and `ResponseScalarField` compose these contracts without runtime capability checks or eager higher-order work.
`ScalarHessianSample` adds Hessians `(N, 3, 3)`; `VectorHessianSample` adds map/vector Hessians `(N, output_axis, input_axis, input_axis)`. `ScalarThirdDerivativeSample` and `VectorThirdDerivativeSample` add a third input axis. Third derivatives of normalized noise and forward/inverse shear coordinate maps differentiate transported kinematics twice without numerical probes. Continuous geology, relief contributions and final elevation expose analytic Hessians; ownership labels and diagnostic extrema are not advertised as differentiable fields.

- Noise fBm and normalized noise expose analytic derivatives through third order; parameter multipliers expose gradients and Hessians. Normalization uses the backend's trusted raw range and the fixed octave-amplitude bound, without query-dependent extrema or clipping. The forward and inverse shear transforms expose chain-rule Jacobians, Hessians and third tensors; inverse shears run in reverse order. `NoiseShearField` supplies one coherent offset/derivative implementation to `ShearWarpField`; each query requests only its required order.
- Regional memberships, pair overlap, Euler motion, material and polarity, coastal relief, tectonic responses, world-space volcanic rods and impacts, and final terrain variation propagate analytic Hessians. `GeologyField.elevation.sample_components_with_hessian()` shares geological preparation and exposes named contributions; world-space components are added after scalar pullback, including coordinate-map curvature.
- `RodScalarField.sample_with_hessian(points)` returns immutable values, gradients, and Cartesian Hessians. `field/rod.py` owns analytic coordinate, axial-gate, and relief Hessian functions; `field/differential.py` owns reusable scalar product and chain rules. Its `width_multiplier`, `length_multiplier`, and `height_multiplier` inputs are complete scalar field objects; `None` explicitly means the identity multiplier. Each query requests only its derivative order. Contributions are accumulated one rod at a time without a query-by-rod Hessian tensor. Existing compiled value and gradient paths are unchanged; the Hessian path uses vectorized per-rod composition.
- `VolcanicField.sample_with_hessian(points)` returns `VolcanicHessianSample`, with independently accessible `strength` and radius-fraction `relief` as `ScalarHessianSample` records. It combines hotspot and tectonic rod derivatives, including `intraplate_strength`, then applies the shared amplitude cap once via the scalar Hessian chain rule. The cap's second-derivative gradient-outer-product term is included before relief scaling. Existing value and gradient paths remain separate and do not calculate Hessians. All queries use world XYZ; no numerical probing, vector transport, or warp third derivatives are needed for this component.
- For the world-to-source coordinate map, scalar gradients and normals use the transposed Jacobian; normals are then normalized. Source vectors use an inverse-Jacobian solve, not the same transformation as normals. `geometry/differential.py` supplies forward and reverse transport for vectors, covectors, and normals.
- `TransportedBoundaryVectorField` composes source pair selection with vector/normal transport. Those same transport laws drive generated geological interactions and are exposed by `WorldField.geology.region_velocity.sample()` and `WorldField.geology.sample_boundary_vectors()`. Owner-selected velocity reuses `RegionRotationField` through `PushforwardVectorField` and `ReparameterizedVectorField`, rather than duplicating owner lookup and transport inside boundary fields. `geology.region_velocity.sample_with_jacobian()` also exposes world-coordinate velocity derivatives.
`WorldField.geology.elevation.sample_with_gradient()` and `sample_with_hessian()` return radius-fraction heights and derivatives with respect to normalized Cartesian inputs. The corresponding meter APIs scale values, gradients and Hessians linearly by the requested radius; they do not change the input-coordinate units. `geometry.height.radial_surface_slope()` and `radial_surface_normals()` derive geometry from the analytic meter gradient on demand; no neighborhood probing or water classification is involved.

Kinematic value queries evaluate only the warp Jacobians required for transport. Gradient queries additionally use analytic warp Hessians; Hessian queries use warp third derivatives. Transported normals differentiate the inverse-transpose solve and normalization, not the vector pushforward equation. `PushforwardVectorField` changes vector components while retaining source query coordinates; `ReparameterizedVectorField` composes coordinates without transporting components a second time.

Inputs and outputs are trusted. Static field/provider protocols replace scalar and vector callback bundles without runtime capability checks. Field construction and derivative sampling add no validation, retries, numerical fallback, or repair logic. Compact supports, amplitude caps and identity operators are deliberate mathematical definitions.

Float32 noise coordinates, particularly the large per-octave offsets, limit finite-difference diagnostics at tiny step sizes. Analytic gradients describe the underlying smooth noise composition; they do not differentiate floating-point rounding. Categorical ownership, ownership-selected velocity jumps, and diagnostic extrema are not globally differentiable terrain inputs.


## Configuration and APIs

Configuration is separated from results:

`WorldgenConfig` controls seed, mesh subdivision frequency, planetary settings, warp, geology, and climate.
- `GeologyConfig` aggregates plate, crust, boundary-motion, material-blend, polarity, density, erodibility, coastal, convergence, divergence, fault, ridge-detail, volcanism, impacts, variation and shared motion-response settings.
- `--opening-smoothing-width` sets the positive SciPy smooth-extrema transition for convergence/divergence. The default `0.01` creates a narrow neutral blend; the former width-zero hard split has been removed. `GeologyConfig.boundary_motion.shear_smoothing` independently controls tangent-magnitude regularization in motion units.
- `config.geology.fault.motion_smoothing_width` controls transform/shear response regularization in motion units, defaulting to `0.01`. It is independent of the geological tangent-magnitude smoothing above. Collision/subduction and rift/ridge profiles are owned by convergence and divergence settings respectively.
`PlanetConfig.radius_m` sets the output scale. Elevation heights are configured as percentages of radius; source-space profile widths use unit-radius fractions or percentages as named by their configuration field.
- The CLI takes its generation defaults from `WorldgenConfig`. `--frequency` controls the generated mesh; `--field-frequency` controls the display mesh.

Example arbitrary-point query:

```python
import numpy as np

from src.worldgen.config import WorldgenConfig
from src.worldgen.generate import generate_world_field

config = WorldgenConfig(seed=2026)
field = generate_world_field(config)
points = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
sample = field.sample_world(points)
continental_weight = sample.geology.continental_weight
height = field.sample_elevation_meters_with_gradient(
    points, radius_m=config.planet.radius_m
)
elevation_m = height.values
gradient_xyz = height.gradients  # meters per unit Cartesian coordinate
divergence = field.geology.divergence.sample_with_gradient(points)
erodibility = field.geology.erodibility.sample_with_gradient(points)
precipitation = field.climate.precipitation.sample_with_hessian(points)
coordinates = field.geology.warp.sample_with_jacobian(points)
original_points = field.geology.warp.inverse(coordinates.values)
region_velocities = field.geology.region_velocity.sample(points)
boundary_pairs = field.geology.sample_boundary_vectors(points)
```

The array fields on `WorldSample.geology` are read-only and aligned with the query positions. The flat sample contains plate and crust ownership, continuous continental weight, subduction-preference strength, region overlap, convergence, divergence, shear, coastal elevation, volcanic strength and relief, convergent, divergent, transform, shear and total tectonic relief, impact relief, terrain variation, and total elevation.

`GeneratedWorld` holds the sampled mesh artifact (`mesh`, `geology`, and `climate`) alongside the reusable `field`. The continuous field can therefore be sampled again at finer or irregular coordinates without regenerating the seed layout.

### Spherical volume influence

`field/volume.py` owns `SphericalVolumeConfig` and `SphericalVolumeField`.
The field is defined throughout Cartesian space: one in the interior, zero
outside, with a C2 quintic transition centered on the configured radius.
`radius`, full `transition_width`, and `center` use the query coordinate units,
not meters or percentages. Supply a positive width smaller than twice the radius
so the center lies in the constant interior. The radius itself has influence 0.5;
full influence ends at `radius - transition_width / 2`, and support ends at
`radius + transition_width / 2`.

The primitive exposes `sample`, `sample_with_gradient`, and `sample_with_hessian`
with readonly arrays, including zero derivatives at the center and support joins.
It composes with existing scalar-field tools without a mesh or numerical probing.
Hydrology uses it as an unwarped sea-level volume. It does not establish exposed
water, ocean connectivity, or lake extent.

### Sea-level reference and water

`hydrology/sea_level.py` owns `SeaLevelConfig` and construction of the reference
volume. Its settings live at `config.hydrology.sea_level`. Hydrology exposes
`sea_level` as reference geometry and `water` as the independently composable
water result. Initially both share the same immutable spherical field: the full
sea-level volume is filled without a continental/oceanic-crust mask.
No elevation queries, ground subtraction or connectivity searches are performed.

`world.hydrology.coastal_margin` and `ocean_influence` sample the existing warped
continental weight on the unit sphere in the query's direction. The signed
margin is positive on the marine side of `config.geology.coastal.coastline_weight`.
Ocean influence rises from zero to one over `config.hydrology.ocean_transition_width`
in continental-weight units. Both fields are independent of radius for nonzero
XYZ queries and do not sample terrain height. Neither changes the water volume yet.
Later water exclusions can be composed without changing the reference.

```python
world = generate_world_field(WorldgenConfig(seed=2026))
reference = world.hydrology.sea_level.sample(points)
water = world.hydrology.water.sample(points)
derivatives = world.hydrology.water.sample_with_hessian(points)
```

`height_percent` defaults to zero and `transition_width_percent` to
2 percent of planet radius. Construction uses normalized radius one plus the
configured height fraction; changing physical planet radius scales these lengths
in meters without changing normalized geography. Influence is 0.5 at the sea-level
surface. The reference is a 0–1 volume influence, not signed distance, elevation,
or proof of water presence. Values, gradients and Hessians are independently
queryable and readonly for both fields.

This is potential volume, including portions inside solid terrain, not actual
exposed water or depth. It includes the space over continental shelves, bays and
inland depressions alike; no basin exclusion is performed yet. Hydrology remains
demand-driven through `world.hydrology`; `WorldSample` and `GeneratedWorld` retain
geology/climate snapshots without eagerly sampling or storing this volume.
The viewer's water toggle is still only a sea-level reference and does not render
the composed water field or use its configured reference height.

### Material erodibility

`geology/erodibility.py` owns `ErodibilityConfig` and `ErodibilityField`, reusing
the existing OpenSimplex2S normalized noise and analytic gradients. Erodibility
is dimensionless: zero means resistant material, one means easily eroded.
`config.geology.erodibility` supplies a midpoint (default `0.5`), variation
strength (`0.35`), and an ordinary `NoiseConfig` (three octaves, base frequency
`2.0`, lacunarity `2.0`, persistence `0.5`). The mapping is
$e(\mathbf p)=m+a[2N(\mathbf p)-1]$, with configured range $[m-a,m+a]$;
the midpoint is not a guaranteed spatial average. Valid settings are trusted
to keep this range within $[0,1]$. Zero variation produces constant material
erodibility and zero gradients.

`field.geology.erodibility` is an independently sampleable world-coordinate
view over its source process and shared warp. It supports values, gradients,
and Hessians at arbitrary volumetric positions and returns
read-only arrays. Its independent random stream preserves existing geography
and volcanic placement.

This is a material property, not erosion activity or an elevation adjustment.
It has no slope, sea-level, or continental/oceanic bias and does not currently
modify elevation. Weathering and later surface processes can consume its
samplers without depending on the full geological field.


## Visualization

Run the interactive viewer with its optional graphics dependencies:

```bash
uv run --extra viewer python -m src.worldgen_viewer --seed 2026 --frequency 20 --layer elevation
```

The desktop viewer uses a native Qt window (`PySide6` + `pyvistaqt`), with no buttons or sliders drawn over the globe:

- **Layers** groups diagnostics into Geography, Tectonic relief, Motion, Partitions and material, Volcanism, Geometry, and Climate. Geometry slope is computed on demand; no surface-measurement layers are stored. Exactly one layer is selected at a time.
- **View** toggles terrain relief, water, hex outlines, continuous-field sampling, and the dockable Settings panel. **Reset camera** (`Home`) fits the globe.
- **Settings → Display** adjusts vertical exaggeration using a numeric input or slider. These changes do not regenerate the world.
- **Settings → Generation** changes plate count. Click **Rebuild world**, or use **Generation → Rebuild world** (`Ctrl+R`), to apply it. Merely editing the count does not start expensive generation.
- **File → Save screenshot** (`Ctrl+S`) exports the globe without the surrounding window controls.

By default, scalar layers sample the continuous field on the dense display mesh. Use `--hex-samples`, or disable **View → Continuous field**, to use generated hex samples. Categorical layers always use hex samples; slope follows the selected sample positions and obtains an analytic meter gradient only when selected.

Rebuilding retains the seed, other generation settings, selected layer, camera,
and display toggles. Generation, display-update, and total elapsed seconds appear
in the Settings panel and status bar and are printed to the terminal.
The rebuild remains synchronous, with a busy cursor while it runs. Automatic
elevation color limits are recalculated; explicit CLI color limits remain fixed.

`src/worldgen_viewer/viewer.py` owns the rendering scene and accepts an injected plotter;
`src/worldgen_viewer/window.py` owns native menus and controls; `src/worldgen_viewer/rebuild.py` owns
toolkit-independent regeneration and timing. Off-screen screenshots and rotation
GIFs use the scene directly without creating a Qt application. The sibling
`src/worldgen` engine exposes `generate_world_field` and `generate_world` without
importing graphics libraries. The viewer extra is not required for programmatic generation.

Try it at a known generation and display resolution:

```bash
uv run --extra viewer python -m src.worldgen_viewer --seed 123 --frequency 20 --field-frequency 120 \
  --layer elevation --water --vertical-exaggeration 25 --no-hex-edges
```

Display radial relief with the water surface:

```bash
uv run --extra viewer python -m src.worldgen_viewer --layer elevation --water \
  --vertical-exaggeration 25 --no-hex-edges
```

`--water` displays a sea-level reference sphere while enabling radial terrain relief; it does not classify water or infer depth. `--sea-level` remains an alias.

Render a screenshot without opening a window:

```bash
uv run --extra viewer python -m src.worldgen_viewer --frequency 20 --field-frequency 80 \
  --layer elevation --water --vertical-exaggeration 25 \
  --off-screen --screenshot /tmp/world-water.png
```

`--frequency` sets generated hex resolution; `--field-frequency` sets the dense visualization mesh resolution. `--radius-m` controls the physical planet radius. `--elevation-min` and `--elevation-max` set color limits in meters without changing the generated field. `--rotation-gif PATH` renders the selected layer as an off-screen rotating GIF. Run `uv run --extra viewer python -m src.worldgen_viewer --help` for the full configuration and display options. Layer names are defined in `src/worldgen_viewer/layers.py`.

Subduction trench depth is scaled independently from the convergence field and overriding arc. The default `--subduction-trench-depth-multiplier 0.5` halves the previous trench depth without changing the arc or the shared interaction width; use `1.0` to render the previous trench strength.

Inspect volcanic relief with a denser display mesh and an explicitly stronger preview amplitude:

```bash
uv run --extra viewer python -m src.worldgen_viewer --seed 123 --plate-count 64 \
  --frequency 40 --field-frequency 240 \
  --plate-transition-half-width-percent 25 --terrain-variation-percent 0.012 \
  --volcanic-height-percent 0.0314 --terrain-relief \
  --vertical-exaggeration 25 --no-hex-edges
```

Use `volcanic-strength` and `volcanic-relief` to inspect the placed mounds. The default maximum height remains `0.0047%` of radius; the preview above uses `0.0314%`.

`config.geology.volcanism` configures the two volcanic populations, candidate selection, suitability, and rod dimensions. Their rods are sampled directly in world XYZ; suitability is used for construction only. See `GeologyConfig.volcanism` and the CLI controls below.

CLI controls are `--hotspot-count`, `--tectonic-volcano-count`, `--volcanic-candidate-count`, `--hotspot-placement-bias`, `--tectonic-placement-bias`, and `--volcanic-height-percent`. Python configuration separately controls each population's `*_width_min_percent`, `*_width_max_percent`, `*_length_percent`, and amplitude range. Spatial and elevation percentages scale with planet radius. Set either count to zero without changing the other population's random stream.

`field.seeds.select_weighted_seeds(candidates, weights, count, rng=...)` selects without replacement from trusted nonnegative weights and knows nothing about fields or volcanism. Callers generate candidates, normalize direction seeds before sampling suitability, then compose selection with any scalar field. `VolcanicField.hotspot_suitability()` and `tectonic_suitability()` expose world-coordinate placement values and have matching `_with_gradient()` methods. The tectonic guide queries warped geology; selection happens once during construction.

`WorldField.geology.volcanism` owns `hotspots` and `tectonic_rods`, both reusable `RodScalarField` instances with fixed per-rod dimensions and amplitudes. `VolcanismConfig.rod_profile_power` defaults to `3.0` for C2 radial support joins. Elevation queries sample these rods directly at world XYZ without suitability queries, shape-noise modulation, or geological warping. `sample_intraplate(points)` exposes the bounded hotspot contribution.

### Meteor impacts

`geology/impact.py` colocates `ImpactConfig`, the crater profile, and the independently sampleable `ImpactField`. Origin-based, one-sided rods use the same direction-seed and rod-coordinate tools as volcanic placement, but are evaluated in world coordinates, not stretched with source geology. Each rod contributes a negative bowl and raised annular rim, then returns exactly to zero outside its footprint. Overlapping impacts add.

`WorldField.geology.impact_relief.sample(points)` returns radius-fraction relief; `sample_with_gradient(points)` returns its analytic Cartesian gradient through the existing `ScalarSample` contract. The radial profile and shared axial smoothstep taper have C2 joins. `WorldSample.geology.impact_relief` exposes the sampled contribution.

Configure `config.geology.impacts`: `count` defaults to 16; `radius_min_percent` / `radius_max_percent` to 0.8 / 3.0; `depth_min_percent` / `depth_max_percent` to 0.003 / 0.02; `rim_height_min_percent` / `rim_height_max_percent` to 0.0005 / 0.004. These are percentages of planet radius. `rim_width_fraction=0.25`, `length_percent=180`, and `taper_fraction=0.1` control the rim and axial support. Set `count=0` to disable impacts without changing any other generation stream.

Inspect the contribution independently, then select `elevation` in the viewer to see the composed result:

```bash
uv run --extra viewer python -m src.worldgen_viewer --seed 123 --frequency 20 \
  --field-frequency 160 --layer impact-relief --terrain-relief \
  --vertical-exaggeration 25 --no-hex-edges
```

Small craters can be missed by coarse display meshes; increasing display resolution samples the same field, rather than regenerating impacts.


## CPU field execution

Regional membership values, analytic membership gradients, and sparse overlap extraction parallelize over query positions using Numba. Each query retains the original region-pair arithmetic order; overlap records remain ordered by query, then region pair. This changes execution only, not the continuous field definitions or sampling resolution.

Small queries use serial compiled kernels to avoid thread-launch overhead. Both paths share the same numerical implementation and have separate compiled cache entries. No worker settings belong to geological configuration, and the package does not change process-wide thread counts.

Tectonic relief gradients also use compiled numerical kernels for collision/subduction, rift/ridge, and transform/shear responses. Large batches parallelize over independent region-pair records, not over their final reduction into query totals. Small batches stay serial. Profile equations, value-only evaluation, analytic chain rules, and pair-reduction order remain unchanged; no numerical differentiation is introduced.

Volcanic rod fields use compiled value-only and analytic-gradient kernels. Large workloads parallelize over query positions while each position accumulates rods in their original order. Width, length, and height modifier fields are evaluated once per query batch outside the kernels; no query-by-rod temporary arrays are constructed. Shared rod geometry helpers used by impacts remain available.

Numba chooses the available worker count by default. To limit it, set `NUMBA_NUM_THREADS` before starting Python:

```bash
NUMBA_NUM_THREADS=4 uv run --extra viewer python -m src.worldgen_viewer --seed 123 --frequency 20
```

Use `NUMBA_NUM_THREADS=1` for single-worker execution. Worker-count performance depends on the machine and workload; more workers are not always faster. First use of a new kernel signature includes compilation, so compare warmed rebuilds separately from startup.


## Verification

```bash
uv run pytest --import-mode=importlib --assert=plain test/worldgen
uv run --extra viewer pytest --import-mode=importlib --assert=plain test
uv run ruff check src/worldgen src/worldgen_viewer test/worldgen test/worldgen_viewer
uv run ruff format --check src/worldgen src/worldgen_viewer test/worldgen test/worldgen_viewer
```
