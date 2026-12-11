# Changelog

## 0.5.0 (2026-12-11)

Adds ground fog indoors, independent outdoor/indoor look presets with a reorganised SKSE Menu Framework page, the
stylized layered fog mix plus optional 2D brush mask & 3-band tone ramp textures, and a Skyrim VR build from the same
source. Replace `GroundFog.dll`, `GroundFog.ini`, the `presets` folder (3 preset inis), the `GroundFogShaders` folder
(now 57 files, split into outdoor and indoor variants), and the new `GroundFogTextures` folder (`stylized_mask.png`,
`stylized_lut.png`) together.

### New
- Indoor ground fog (`[Interior]`): `Style` `1` / `2` / `3`, a hybrid that replaces the game's own floor mist
  (`VanillaMist`), residential cells gated by `ResidentialFog`, and 3D wisps, flow and swirls indoors.
- Three finalised presets (`1. Skyrim Vanilla`, `2. Realistic Nature`, `3. Cartoon`), available as inis in
  `SKSE/Plugins/presets` and as independent **Outdoor** / **Indoor** / **Apply both** controls on the SKSE Menu
  Framework page (36 keys total: 24 outdoor + 12 indoor, so e.g. outdoor Realistic Nature + indoor Cartoon can be mixed
  freely; the page also auto-detects the live outdoor/indoor preset match).
- The SKSE Menu Framework page is reorganised into 6 symmetric tabs (`Presets & Shared`, `Outdoor`, `Interior`,
  `Reactions`, `Light & Colour`, `Quality & Debug`, English and Korean).
- Independent stylized look settings for outdoors (`[Render]`) and indoors (`[Interior]`): `StylizedMix` (`0` to `2`,
  blending toward Zelda-style layered silk sheets), `StylizedMaskStrength` (`GroundFogTextures/stylized_mask.png`,
  seamless 4-channel brush/swirl/wisp/crevice mask), and `StylizedLutStrength` (`GroundFogTextures/stylized_lut.png`,
  luminance-preserving 3-band day/dungeon/dusk hue ramp; Cartoon defaults: mask `0.55`, outdoor LUT `0.25`, indoor LUT
  `0.20`). Hot-reloaded on ini reload; missing textures fall back cleanly to procedural shading.
- `[Render] HandParting`: a 3D toroidal curl that parts the mist around the player's hands, forearms and drawn weapons;
  `[Wind] ActorEddies`: eddies behind moving actors.
- Outdoors: `[Wind] SlopeFlow` (fog flowing down slopes) and `[Wind] CliffCascade` (fog spilling over cliff edges).
- `[Render] FineDetail` and `DomainWarp`: fine wisps and wind-shear curl from the 4-channel RGBA8 noise volume, with no
  extra texture reads.
- `[Weather] CsAutoCompat`: harmonises with Community Shaders Exponential Height Fog and Volumetric Fog.
- Skyrim VR: built from the same source (`build-vr.cmd`) with the same 57 shaders (the eye is chosen through
  `Stereo.x`) and a temporal history per eye.
- Lossless GPU optimisations & LowSpec 0.5.0 update: split outdoor and indoor pixel shaders at compile time
  (`GF_INDOOR`, cutting indoor shader bytecode to ~1/3–1/4 and trimming outdoor register pressure with identical
  output), removed duplicate per-step `SettledRatio`/`CarryCols` fetches, duplicate `exp(-tau)`, and redundant
  intermediate RTV rebinds, skipped indoor Carry passes when `FlowNoise = 0`, and added `interior|stylizedmix`,
  `wind|cliffcascade`, and `render|flownoise` to `[General] LowSpec = 1` (18 entries total).

### Fixed
- Low-gain magenta / purple fog colour: a guard pulls chroma toward neutral grey above `kMaxMagentaDip = 0.35`, and
  indoor fog chroma is clamped (`FogLight.h`).
- Indoor fog glowing edges: removed indoor top-edge `surfCap` density boost, reduced indoor positive rim highlights and
  clamped indoor `baseBright <= 1.0`, bracketed openness along the ray across wall-side navmesh holes instead of
  snapping to `1.0`, scaled Style 2/3 floor `lift` by wall openness, and added one-way indoor foreground-bleed gating in
  half-resolution upsampling.
- A dark contour ring indoors around holes in the navmesh.
- Skyrim VR: the vtable slots of the projectile impact and explosion hooks (`0xBE` / `0xA3`, used with
  `[Wind] VRProjectileHooks = 1`).
- Changes to the Community Shaders height fog and the indoor settings are now picked up while the game runs, and the
  indoor `OpacityCap` is clamped.
- Edge cases in the `HandParting`, `CliffCascade` and `SunShadow` shaders.

## 0.4.2 (2026-11-30)

Rolls up the 0.4.1 low-spec test build and adds softer near-fog tops, Bottled Shaders / CS 2.0 Linear Lighting detection,
major GPU and CPU optimisations, and a fix for neon purple / electric blue fog colour runaway. Run by the author on
Skyrim SE 1.6.1170 only; replace `GroundFog.dll`, `GroundFog.ini` and the `GroundFogShaders` folder (now 37 files) together.

### New
- `[Render] FarFogHalfRes` (default `1`, also on the SKSE Menu Framework page): computes the far fog layer and far pools
  at the march's half resolution (MRT colour + SunShadow backlit share) and upsamples them with depth/sky matching,
  falling back to full resolution on foreground edges and thin silhouettes (`Split B`).
- Optional fog detail settings ported from roxorvic's `fluid-field/fog-v3` (with permission; all `0` / off by default):
  `[Render] FlowNoise`, `FlowNoiseSpeed`, `BillowShade`, `TopClumps` (`1` / `2`), and `NoiseType` (`1` = alternate 3D
  Perlin-Worley volume, built in the background once).
- Profiler (`[General] EnableProfiler = 1`): adds `[CPU-PARTS]` per-stage CPU timing (`place`, `wind`, `cols`, `sight`,
  `ray`, `lights`, fire/hazard scans) and `[WIND]` `landCache hit/miss` counts; `AutoBench` adds the `far pass` timer and
  a `far fog at full resolution` comparison phase.

### Changed
- The near fog thins out toward its top (`[Render] BodyProfile = 2`, the new default): its density falls to nothing at
  the layer's top, as the far fog's does, instead of being cut off there, with the same amount of fog in each column.
  Chosen by the author after a blind judging of game shots (2026-11-29). `BodyProfile = 0` gives the 0.4.1 look;
  `1` is roxorvic's soft top. Thickness and Opacity are unchanged (they were fitted with the old profile), so the fog near
  the ground and at the player's height gets denser where the layer is tall (at the ground about 1.36 x at the default
  `ProfileSteepness 1.5`; higher up, over about 0.44 of the layer's height, thinner), and `[Gameplay] FogSight` hides actors
  slightly more. Over a soft top the wisps now fade in from nothing, and the light halos of local lights no longer step
  at the layer's plain top (that step was there with the old profile too).
- Compiled shaders shipped in `SKSE/Plugins/GroundFogShaders` grew from 33 to 37 files (adding the half-resolution far
  fog pass and split-composite variants).

### Fixed
- **Purple / blue fog colour runaway (0.4.0 report)**: at night, dawn, or in shade, very dark saturated ambient or
  low-luminance sunlight from weather/shader mods could amplify fog chroma 10x+ when normalised to target brightness, and
  negative/non-finite channels passed through `ToWorking` (`copysign`) or `FillLocalLights` could turn the fog neon
  magenta or electric blue. Negative and non-finite lighting inputs (ambient, sunlight, distance fog colours, sun colour,
  local lights) are now sanitised, corrupted lights fall back to neutral grey chroma, and chroma amplification is smoothly
  capped while preserving fog luminance (`ColorSpace 0`: max gain `3.0`, Linear Lighting `ColorSpace 1`: `5.5`, single-channel
  peak `3.5`). Verified offline (4 regression checks) and on dawn transitions in game (`gain 36.1 / 12.1 / 89.5` clamped
  cleanly); direct reproduction with the reporter's exact weather/shader mod stack is unverified.
- **Bottled Shaders 2.0.3 and Community Shaders builds after PR 3212**: with `[Render] ColorSpace = -1` (the default)
  GroundFog read Linear Lighting as off, because these builds no longer have its switch: Linear Lighting follows the
  post-processing mode (on with Post Processing, off with Vanilla; with Effects 11 only when Bottled's "Use Linear
  Lighting with Effects 11" is on), and GroundFog now reads it that way, so the fog colours are converted to linear, as
  the scene is. The Community Shaders dev builds between 2026-10-19 and PR 3212 (`1.9.0.0`, `1.10.0-rc.1`, `2.0.0-rc.1`)
  are read by their own rule (the switch, on unless turned off, and the mode), taken from their source only. Which
  rule applies is told by the settings names inside the loaded `CommunityShaders.dll`, not by its version (the fork Open
  Shaders is `2.13` to `2.19` and keeps the old switch). An unsaved mode is resolved as CS does, with the Effects 11
  preset looked up on disk. The log line `CS Linear Lighting on/off (...)` names the rule, how it was found, the CS
  version and what the files could not show. Open Shaders, CS up to 1.9.1, ENB and no CS: no change; a `ColorSpace` of
  `0` or `1` still wins. Verified in game on Bottled Shaders 2.0.3 (`ColorSpace 1` active); the fog's brightness is still
  not matched to these builds' pre-exposure.

### Performance (lossless + conservative GPU/CPU optimisations)
- **GPU**:
  - `CSLandCache`: caches per-column terrain height, hollow and slope attenuation (replacing 84 `InHeight` loads per thread
    per frame with 1 cache load, invalidated only on height texture upload/recreation; bit-identical `WindSim` output).
  - `kFarThin1` lossless early-out in `FarLayerTau` and `FarPoolTau` once distance thinning reaches zero (`>= 30000` units).
  - `FarFogHalfRes = 1`: cuts composite cost in half (`-53%`) with visually indistinguishable silhouettes (`r1`/`r4` 6x diff
    check) and only `+0.02%p` extra `Split B` fallback (`0.51% -> 0.53%`).
  - Lossless `SunCols` rebuild caching, `kTemporalPS` zero-fog clamp skip, shader branch/split trims, and lazy
    `NoiseCorr` table creation.
- **CPU / D3D**:
  - `WindSim::StepMulti` batches multi-substep wind work under one `ComputeGuard` and hoists invariant `CSPressure` bindings.
  - `FogSight` 3-slot staging buffer pool, single-pass actor + held-torch scan, `Terrain::HeightRange` dirty cache, and
    `ColumnResolution` cache.
- **Measured cost** (author's laptop, RTX 3070, scene `853 x 533` upscaled, Riverwood `r1` in fog weather at `06:00`,
  `ALL` features on):
  - `AutoBench` (32-frame medians): total GPU (`fog draw + wind step`) `1.627 -> 1.410 ms (-13.3%)` from the 0.4.2-item1
    baseline (`fog draw 1.153 -> 0.989 ms`, `wind step 0.474 -> 0.421 ms` with `landCache` 100% hit, `far + composite`
    `0.496 -> 0.380 ms`). From pre-optimisation 0.4.2 (`5242d91`), profiler `fog draw` dropped from `1.587 ms` to
    `0.802 - 0.841 ms` (`~-48%`).
  - CPU draw call: average `0.61 -> 0.34 - 0.41 ms (-33 to -45%)`, max spike `6.8 -> 1.15 - 2.50 ms`.

## 0.4.1 (test build: the optional Nexus file "GroundFog 0.4.1 low-spec test", 2026-11-28)

A hotfix for slow PCs. Run by the author on Skyrim SE 1.6.1170 only.

### New
- Low-spec mode: [General] LowSpec, also on the SKSE Menu Framework page (Quality, first line). 1 = low:
  RaymarchSteps 18, RaymarchScale 0.375, EdgeTolerance 0.15, [Wind] PressureIterations 8, [Wind] Resolution 256 with
  [Terrain] HeightResolution 129, LocalLights 8, [FarFog] Pools 0, [Wind] SingleStepFps 20. 2 = lower: the same and
  [FarFog] Enable 0. A setting still at its shipped value takes the low value; a setting you changed keeps yours (the
  two grid sizes change only together, when both are at their shipped values). While it is on, the settings page says
  so under the choice. Switching it in game rebuilds the fog field for a few seconds.
- [Wind] SingleStepFps: frames a second down to which the wind takes one step a frame. Below it a frame takes two
  steps, so under 30 fps a slow PC ran the wind simulation step twice a frame (the column build once); 30 keeps
  that as before, low-spec mode sets 20 (wakes then up to 0.035 off the 60 fps run in the offline check, against its
  0.02 tolerance for the default).

### Fixed
- With `[FarFog] Enable = 0` (low-spec mode 2 sets it) the fog's 3D clumps stood still instead of drifting with the
  wind: the wind's travel reached the shader only while the far fog was on. In 0.4.0 too, for anyone who had turned
  the far fog off. Found in the roxorvic port (2026-11-27).

### Changed
- The lights' glow pass skips a fog texel with no field fog at once (it added nothing there; same picture).
- Profiler: a [WIND] line every 10 s with the frames stepped, the frames that took two steps, the steps and the
  frames skipped by StepEvery.

### Cost (author's laptop, RTX 3070, scene 853 x 533 upscaled, Riverwood in fog weather at 06:00, about 23 fps;
profiler medians of 10 s lines, 0.4.0 and 0.4.1 run with the same steps at the same game clock and weather)
- Fog draw + wind step: 0.4.0 1.52 ms; low-spec mode 1 0.86 ms (-43 %); 2 0.66 ms (-55 %; against 1.49 ms for 0.4.0 at its own slot). By other baselines 40 - 46 % and 54 - 58 %.
- Off (0): the pictures match 0.4.0 (0.4.1 off differs from one 0.4.0 run less than two 0.4.0 runs differ from each
  other). The glow pass, the only graphics-card code changed at 0, measures the same (AutoBench: 0.091 against 0.093
  ms). The whole cost in two pairs of runs: equal in one (fog draw 0.95 against 0.95 ms, wind step 0.53 against 0.54
  ms; profiler medians over the same minutes after arrival), 6 - 9 % higher in the other (1.45 - 1.60 against
  1.33 - 1.50 ms for both together), where the wind step, whose code is the same, read 2 - 5 % higher too. Which
  of the two is right is not settled.
- Mode 1 halves the wind's cost mostly by one step a frame: at about 23 fps the wind took two steps on 97 - 100 % of
  frames with mode 0 and on about 4 % with mode 1.
- The frame rate did not change on this PC (the fog is not what limits it here); a PC whose graphics card is the
  limit gains up to the time above per frame.

## 0.4.0 (not released; prepared 2026-11-22)

Run by the author on Skyrim SE 1.6.1170 only.

### New
- The fog has a shape in depth: a billowing top, clumps and wisps that drift with the wind and rise where the air is
  stirred, and it shades itself against the sky (`[Render] FluffAmount`, `SkySelfShade`, `BankDensity`,
  `EdgeTolerance`). After roxorvic's fog-v3, with permission.
- Arrows and spell projectiles in flight cut a groove into the fog along their path (`[Wind] ProjectileTrails`, radii
  and duration) and push the air aside (`ProjectilePush`); fire spells thin the fog along their path
  (`ProjectileFireThin`). As a test, off by default: a round tunnel with a ragged wall instead of the groove
  (`ProjectileTunnel`, `ProjectileTunnelNoise`).
- Trees, terrain and actors shade the fog by day, read from the game's own sun shadow map (`[Render] SceneShadow`).
- Local lights: the glow of torches, fires and spells held ready is computed through the fog that is actually there
  (a light no longer tints the whole fog), spell lights can be left out (`LocalLightSpells`), and the glow is computed
  at the fog's own resolution (`LocalLightHalfRes`; `0` = per screen pixel, as in 0.3).
- `[Gameplay] FogSight` (off by default): an actor seen through the fog is seen in less light, by the fog on the line
  between observer and target, so fog helps sneaking as darkness does. `FogSightStrength` 0 - 1. Only the light the
  game uses for detection changes; hearing, movement, skill and the line of sight are the game's own. The hook is
  installed at game start when the setting (or `[Debug] FogSightProbe`) is 1; after that the setting is followed
  while playing. No effect in full darkness, indoors, or outside the fog field around the player.
- Settings page: fog sight, the half-resolution glow, and "Reset all settings to defaults" (two clicks; puts the
  shipped ini back, keeps the menu language, saves the old ini as `GroundFog.ini.bak`).
- Compiled shaders ship in `SKSE/Plugins/GroundFogShaders` (33 files, both FogSampling variants) and are read at
  start instead of compiled (8 to 12 minutes on the author's PC, which held the main menu back; now 0.01 s). Without
  them the game is not held: no fog until the background compile is done, then the result is kept in
  `Documents/My Games/Skyrim Special Edition/SKSE/GroundFogShaderCache`.
- `[Render] CompositeSplit` (1): the composite in two passes where the picture is the same (pixels whose fog comes
  from the lower-resolution fog first, then the rest): about 0.5 ms less with the look of 2026-11-22 (Thickness 126,
  Opacity 0.18); the whole composite is 0.31 ms with the shipped look. Menu checkbox.
- `[Wind] StepEvery` (test, 1): 2 computes the wind field every other frame at 48 frames a second or more.
- `[Debug] AutoBench`: every 5 minutes the plugin measures the GPU cost of each feature on alternating frames and
  writes it to the log (the fog flickers for about 15 s while it measures). Off by default.
- More fog in hollows and less on slopes (`[Placement] HollowGain`, `SlopeAttenuation`).

### Changed
- The far fog (beyond the wind field) fades out toward its top instead of ending at a level edge: its density now
  reaches zero at the top of the layer (it stepped down from 22 % of the ground's), as shallow fog is denser at the
  ground and more diffuse with height. The same amount of fog per column, so the far fog is somewhat denser near the
  ground (about a third at the ground with the default steepness) and thinner near its top; seen from the side over
  a lake the line across the top is gone (Lake Ilinalta, 2026-11-24).
- Frost spells no longer thin the fog along their path (cold air evaporates nothing); they still push the air.
  Fire thins it as before. Checked in review and by the build only: no frost spell was cast in the test runs.
- The wisps of steam over rivers and lakes belong to clear nights: the night's cold now follows the sky (the full
  `[Conditions] NightCold` under a clear sky, half under cloud), as the dawn fog already did.
- `[HeightFog] GameFogScale` is written to the weather records on the game's main thread, from the fog's own frame hook
  (it was an SKSE task, which the game may run on another thread while the sky reads the records).
- `[Wind] PressureIterations` 20 -> 10: the wind step costs 0.11 to 0.15 ms less (four in-game measurements); the
  offline wake checks stay within their tolerances (runner's lane 0.473 against 0.484, tolerance 0.02).
- Community Shaders builds that pre-expose the scene (dev builds with `PreExposure.hlsli`, with Linear Lighting on):
  the log says so once. The fog's brightness is not matched to such a build yet (the factor has no public read).
- The march stops behind fog that already hides all but 0.5 % of the scene.
- Default look (2026-11-23), after a comparison with real fog footage and measured values: a taller and much
  thinner layer, `[Render] Thickness` 126 -> 420, `Opacity` 0.18 -> 0.04, `ProfileSteepness` 3 -> 1.5 (the old layer
  was about ten times denser per metre than the densest real fog and read as a white sheet from near the water).
  `[Wind] ProjectileArrowRadius` 60 -> 150 and `ProjectileSpellRadius` 80 -> 200, so a groove takes the same share
  of the taller layer. In the thin fog a groove barely shows from above (measured in game); fog hides actors
  more than before, standing or crouched (`[Gameplay] FogSight`).
- `[Gameplay] FogSight` installs only where the game's code looks like 1.6.1170's (checked 2026-11-25): each of its
  calls in the detection function must match one of two call shapes read from 1.6.1170 (the arguments loaded into
  registers in the same instruction forms, and right after the call the game reading back the float whose address
  it passed), and one of them must be the light call. Which registers hold the actors may differ. Otherwise it stays
  off and one log line gives the runtime, the function's size, the call offsets and the bytes around the first call
  that did not match (or says no call is the light call), so a new shape can be added. Expected: on for 1.6.1170 and
  for builds compiled the same way; off for builds whose code differs, which may include 1.5.97 and 1.7.x (an
  expectation, not tested). Run in game on 1.6.1170 only.

### Cost (author's laptop, RTX 3070, scene 1280 x 800 upscaled; AutoBench medians)
- With the shipped settings (2026-11-24, the thin tall layer): the fog draw with everything on is 0.69 ms (march 0.20,
  glow pass 0.08, composite 0.31). The wind step: 0.64 ms with 20 pressure sweeps at Riverwood, 0.39 ms with 10 at
  Lake Ilinalta (two places, so not a like-for-like pair; the same-place difference is 0.11 to 0.15 ms). Far layer
  off saves 0.13 ms, far pools 0.09, local lights 0.10, the fog's shape 0.07. CPU time was not measured.
- With the look before 2026-11-23 (Thickness 126, Opacity 0.18) on this version's code (Riverwood, 2026-11-22): fog
  draw 1.38 ms (march 0.33, glow pass 0.13, composite 0.82), wind step 0.58 ms with 20 pressure sweeps.
- The same look before the two-pass composite and the half-resolution glow (2026-11-22): fog draw 2.23 ms (march 0.45, glow
  pass 0.35, composite 1.32). With a thick fog (Thickness 472, Opacity 0.579): 3.26 ms.

### Thanks
- roxorvic: the fog's shape in depth, the air pushed by projectiles, the scene shadows (Community Shaders fork,
  fog-v3; with permission).
- NearMidnightNow (Dynamic Terrain Deformation): heat sources, as in 0.3.
- powerofthree (Enhanced Invisibility, Papyrus Extender): where the game computes detection.

## 0.3.1
- The dynamic-resolution ratios are found after the TAA table (a 21:9 report: the fog was drawn into a part of the screen).
