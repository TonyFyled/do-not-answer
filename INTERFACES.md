# DO NOT ANSWER - module contracts

30 s photoreal-leaning gothic horror short, 1080p60, Python only. A lone hooded person with a lantern wades
through a flooded cathedral at night; a 2.85 m pale thin figure is never seen moving, only closer each time.

Hard rules: everything originates from Python code in this folder. No downloaded/AI-generated assets, no samples,
no external 3D apps. numpy/scipy/scikit-image/numba/opencv/moderngl/embreex are fine. Deterministic (seed from
config). `config.py`, `meshlib.py`, `preview.py`, `INTERFACES.md`, `renderer.py`, `main.py`, `camera.py`, `post.py`,
`lighting.py` belong to the ORCHESTRATOR: do not edit them (ask in your final report if you need a change).
Only write the files you own + files in `cache/` prefixed with your module name + test images in `log/<module>_*.png`.
The machine has 4 CPU cores and NO GPU, shared by 5 workers: keep tests short, use <=1-2 threads for long jobs.
Final picture is DARK, foggy, with shallow depth of field: put effort into silhouette, proportion, secondary
detail and believable surfaces; skip details nobody will see.

Coordinates, layout, timing, blocking, material ids: `config.py` (read it fully first). Metres, +Y up, nave along Z,
altar at -Z, water plane y=0, flooded floor y=FLOOR_Y=-0.42. Facing yaw: 0 = -Z, +90 = -X, 180 = +Z.
Matrices are column-vector convention `M @ [x,y,z,1]`, numpy (4,4).
`meshlib.Mesh`: pos,nrm,uv(metres; zero = triplanar),mat,ao(+bones,weights when skinned). CCW = outside.
`preview.render(items, eye, target, path, vfov)` writes a neutral PNG: LOOK at your work with the Read tool.
Magenta = back faces seen (inverted winding). Film lenses are 35-50 mm equiv (vfov 32 - 23 deg, 16:9).

## environment.py  (Agent A)
build_environment(seed=config.SEED) -> SimpleNamespace(
   protos: dict[str, Mesh],                  # object-space prototypes (bake_self_ao'd)
   instances: dict[str, (K,4,4) float array],# every placement of that prototype
   windows: list[dict(origin(3), u(3), v(3), layer:int)],  # glass quads: origin=lower-left corner seen from inside,
                                              #  u/v = full width/height edge vectors (metres); normal of u x v points INSIDE
   obstacles: list[tuple]                     # what pierces the water: ('circle',x,z,r) or ('box',x0,z0,x1,z1)
)
build_glass_textures() -> uint8 (L, 2048, 512..1024, 4)  one layer per distinct window design, row 0 = BOTTOM.
   RGB = sRGB-encoded transmitted colour of the glass, A = 255 where glass, 0 where opaque (lead came / outside opening).
load_environment() -> same as build_environment, from cache/env_*.npz if present (build is allowed ~2 min).
Budget: <= ~1.6M triangles counting instances; any one proto <= 60k. Prefer many instanced protos so they can be frustum-culled:
keep single protos/instances spatially compact (one bay long at most).

## materials.py + water.py  (Agent B)
materials.build_textures() -> dict name -> dict(albedo=uint8 (N,N,3) sRGB, nrh=uint8 (N,N,4), size=metres per tile)
   nrh = normal.x, normal.y (0..255 -> -1..1, tangent space, +x = +column, +y = +row), roughness, height/cavity (0 low..255 high).
   Must tile seamlessly. Names: stone_carved, stone_ashlar (masonry with mortar joints), wood_old, metal_old, cloth_wet,
   skin_pale, grime (generic multi-scale blotch/streak mask, 4 independent channels in nrh, albedo ignored).
materials.build_noise3d(n=64) -> uint8 (n,n,n,4) tileable fbm noises. materials.load_textures() cached in cache/materials_*.npz
water.ambient_tile(t) -> (height f4 (512,512) metres, size metres) tileable still-water micro waves at film time t.
water.simulate(shot) -> writes cache/water_shot{n}.npz(meta) + .npy float16 (frames,H,W) heights in METRES, sampled at
   film times t0 + k/60 for k=0..360 (inclusive, 361 frames); meta: x0,z0,cell. axis0 of a frame = z increasing, axis1 = x increasing.
water.load(shot) -> memmap + meta.   water.splash_particles(t) -> (P,8) f4 [x,y,z, radius, vx,vy,vz, kind] alive at film time t.

## characters.py, animation.py  (Agent C)
characters.build_protagonist() -> Mesh skinned (bones/weights, NB<=48) in bind pose; characters.build_lantern() ->
   dict(body=Mesh, glass=Mesh, flame_pos=(3,), handle_pivot=(3,)) in lantern space (pivot = top of the bail/ring = origin, hangs along -Y).
characters.build_entity(pose) -> Mesh static ("stand" | "loom"), origin between its feet, facing yaw 0 (-Z).
animation.protagonist(t) -> (NB,4,4) f4 world skinning matrices (world_from_bind) or None when not on screen.
animation.lantern(t) -> dict(M=(4,4) world_from_lantern, flame=(3,) world, intensity=float ~1, visible=bool) or None
animation.entity(t) -> dict(pose=str, M=(4,4)) or None    (uses config.ENTITY windows; perfectly static)
animation.mouth(t) -> (3,) world mouth position + (3,) forward, or None  (for breath puffs)
animation.legs(t) -> list of 2 dicts(x,z,r, vx,vz, y_foot) : where each shin crosses the water plane y=0
animation.events() -> list of dicts sorted by t: {t, type, x, z, strength 0..1, foot?}; types: footstep (foot plants),
   footlift (foot leaves floor), stop, turn, gasp, breath_out, breath_in, cloth, lantern_swing (extremes), lantern_release,
   lantern_impact, entity_reveal. animation.write_events() -> cache/events.json (audio + water read this file).
All functions are pure functions of film time t (valid for any t, cheap: < 5 ms).

## audio.py  (Agent D)
audio.render(path=out/soundtrack.wav) -> 48 kHz 24-bit stereo WAV, exactly 30.000 s, reads cache/events.json if present
   (else audio._placeholder_events()) and config.drips(), config.SHOTS, T_BLACK, T_WHISPER, T_IMPACT.
