# DO NOT ANSWER - production log

Pipeline: Python + GLSL compiled at run time through moderngl on Mesa llvmpipe (4 CPU cores, no GPU in this machine).
Started 2026-12-27 13:06 UTC.

## Phase 1: build

Corrections made while building (each one was found by looking at a rendered frame unless noted):

| # | Problem | Change | Result |
|---|---|---|---|
| 1 | Lantern staged on the wrong side of the body in the altar shot | Corrected the staging spec sent to the character and water modules | Lantern, water light and hand agree |
| 2 | NaN pixels around flame, fog and lantern glass | Epsilon on flame width, NaN guards in every lighting pass | No black or white speckle |
| 3 | Fog showed blocky steps and speckle | 1/3-res fog with depth-aware gaussian upsample, 26 steps, extra a-trous pass | Smooth shafts |
| 4 | Coat read as latex | Lower albedo, rougher, less wetness | Reads as wet wool |
| 5 | Splash droplets were opaque white | Clear-water droplet shading | Droplets catch light only at the edges |
| 6 | Hood was open at the top | Rebuilt the hood geometry | Closed hood |
| 7 | Lantern carried too high, arm hid it | Lowered the carry pose | Lantern visible in shots 2 and 4 |
| 8 | Shot 4 aisle staging hid both figures behind a pillar | Restaged behind the protagonist, camera slides to uncover the figure | Figure appears from behind the walker |
| 9 | Breath trailed over the walker's back | Puffs inherit body motion, shorter life, fainter | Breath leaves the mouth |
| 10 | Shot 5 over-lit, the whole creature visible | Per-shot light rig, less fog, darker | Only lamp-lit fragments show |
| 11 | Moonlight was pure blue | Steel/teal grade with shadow desaturation | Matches the cold palette |
| 12 | Creature's chest and face read as a puppet | Re-sculpt: sunken chest, no eyes, sealed mouth, stooped loom | See phase 2 |
| 13 | Creature faced away in shot 4 | Yaw -62 to -150 | Faces the walker |
| 14 | Film too dark once the real stained glass was in | Moon 26 to 40, sky 1.55 to 2.1, exposures raised | Architecture readable, blacks kept |
| 15 | Shot 3 framing cut off the lantern | Camera lowered and tilted | Lantern stays in frame through the walk (confirmed in phase 2) |
| 16 | Lantern splash looked like a sea anemone, then like paper | Closed-form crown sheet with tearing rim and translucent shading | Reads as water |
| 17 | Aisle pilaster obstacles had their coordinates in the wrong order (found by the water module's check) | Fixed the order; added `validate()` to every cathedral build | Ripples reflect from the right places |
| 18 | Possible light leak at a chapel seam (found by casting 800,000 test rays) | Closed the seam | No leak outside the windows |

## Phase 1 result: rough cut

`out/do_not_answer_rough_cut.mp4`, 960x540, 60 fps, 1,800 frames, 30.000 s, H.264 + stereo AAC. Its exact source is in `out/rough_cut_source/`.
1,701 picture frames were rendered in 22.0 minutes (3.11 s per frame per worker, 4 workers, 2 sub-samples per frame). The other 99 frames are the intentional black at the end.
Automated check: cuts at frames 360, 720, 1080 and 1440 as planned, no frozen frames, the silence before the whisper measures -140 dBFS. One fault: frame 0 was pure black (fixed in phase 2).

## Phase 2: refinement

One change at a time, re-rendered and compared. Before/after stills are in `stills/refine/`.

| Shot | Weakness seen in the frame | Change | Result | Kept |
|---|---|---|---|---|
| all | Rough used the interim cathedral and creature | Swapped in the finished cathedral and re-sculpted figure, re-ran water, light bake and sound | Vault ribs, carved pew ends, eyeless face | yes |
| 2 | Legs in the water were never shown | Camera now opens low on the water and rises to the figure and window | Lantern reflection bends through each step's ripples | yes |
| 2-4 | Lantern haze put a brown veil over the walker | Cut the lantern halo to 50-70 % | Contrast back, coat reads black | yes |
| 2-5 | Walker's silhouette melted into the dark | Cold back light on the walker only | Hood and shoulders separate | yes, at about 2/3 of the first strength |
| 5 | Figure too visible before the turn | Lantern light kept off it until 25.75 s, then climbs to the face | The reveal lands on the turn | yes |
| 5 | Splash looked like thorns | Rebuilt: smooth sheet, 21 uneven fingers with beads, holes only near the rim | Reads as water | yes, after a second pass on opacity |
| 5 | Sleeve hid the lantern as it slipped | Searched camera positions numerically, swung the camera to the side | Lantern clear from release to impact | yes |
| 5 | Face too small and dim at the reveal | Lens 66 to 80 mm, lantern on the face raised | Face fills almost half the frame height | yes |
| 5 | Breath looked like brown smoke near the lens | Gasp breath cut to 45 % | Thin mist | yes |
| 2, 3, 5 | Coat looked like patchy leather | Finer weave, rougher, far less shine | Reads as wool | yes |
| 5 | Creature's skin looked like clay | Mottling, veins, pores, darker recesses | Corpse-like skin | yes |
| 1 | Too dark on the right, first frame black | Exposure 2.0 to 2.5, fade starts from a faint image | Arches readable, no blank frame | yes |
| 3 | Figure only visible for a moment, nave lost in flat haze, cropped windows at the top edge | Haze 0.026 to 0.016, figure's own light raised, camera tilted down | Figure stands there from the start of its window, still faint | yes |
| 3 | Suspected woven pattern in the haze | Looked at the ungraded image with contrast raised | No pattern found, nothing changed | - |

Technical fixes in phase 2:

| Problem | Cause | Fix |
|---|---|---|
| Render processes died silently after shader changes | Mesa's 512-bit code path crashes when its shader cache is empty (reproduced 4 times out of 4; 256-bit never crashed) | 256-bit everywhere, one warm-up process, and dead workers are restarted. Also about 8 % faster |
| Final render estimated above two hours | Full shading of floor hidden by a metre of black water, and other wasted samples | Skipped it: 3.0 to 2.5 s per sample |
| Ghosted double edges on the falling lantern | Camera moves up to 30 px within one exposure, only 6 samples | 12 samples during the fall, 10 during the fast lantern swing in shot 3 (added in the last review), 6 in the rest of shot 5, 4 in the slow shots (4 and 6 looked the same there) |

### Review of the complete 1080p render

Every one of the 1,701 rendered frames was scanned for invalid pixels (none found) and for sudden local brightness changes. The largest jumps and a sheet of stills from every shot were then looked at by eye. This found four faults that single test stills had missed:

| Shot | Fault | Cause | Fix | Check |
|---|---|---|---|---|
| 2 | The lantern's reflection broke up for one frame (0368) and dipped slightly in about 18 others | The flame was treated as a point, so a thin cage wire could block its whole reflection on the water | The reflection is averaged over the real width of the flame. A first attempt changed the haze instead, did nothing, and was undone | Frames 367-369 and 375-377 now flow smoothly. Shot 2 re-rendered in full, plus frames 1655-1700 |
| 3 | The creature vanished in plain view at 15.90 s, its head still showing above the hood | The camera was slightly too high for the walker to cover it. The rough cut has the same fault | Camera sinks 15 cm during the turn, switch moved to 15.95 s | The switch frame rendered with and without the creature is identical in every pixel at 1080p |
| 4 | An orange breath cloud hung half a metre from the walker at 18.0 s | A breath from the end of shot 3 was carried across the cut | Breaths end at the cut | Frames 1080-1167 re-rendered |
| 2-5 | In about 220 frames a dark ray cut through the lantern's haze for a single frame, and wire shadows jumped on the coat | Same root cause as the broken reflection: a point flame, nudged at random in every frame | The flame has its real width on surfaces, haze and water, and its sample points no longer move from frame to frame | Same scan on the new frames: shot 2 went from 33 flagged frames to 0, shot 3 from 99 to 17, shot 4 from 73 to 10. The strongest of those left in shots 3 and 4 were looked at one by one and are the lantern itself swinging. Shot 5 still flags 24: the ones looked at are the lantern passing a bright reflection and the flame guttering out in the splash, both intended. All of shots 2-5 re-rendered (this replaced the partial re-renders above) |
| 2-5 | Left/right placement and loudness of footsteps, breaths and cloth were slightly out of date | The soundtrack was mixed before the last camera changes. Found by rebuilding everything from the bare source and comparing | Sound re-made with the final camera and put into the film. The video stream was copied, not re-encoded | Video checksum identical before and after. Soundtrack now equals the clean rebuild byte for byte |

The encoder is now capped at 48 Mbit/s. Without the cap the file was heading for over 100 Mbit/s, which many players cannot decode at 1080p60.

## Final film

`out/do_not_answer_final.mp4`. These values were read back from the finished file, not from the settings.

| Check | Result |
|---|---|
| Picture | H.264, yuv420p, 1920x1080, 60 fps, 1,800 frames, 30.000 s, 177 MB |
| Sound | AAC stereo, 48 kHz, 30.0 s |
| Cuts | Frames 360, 720, 1080 and 1440, as planned |
| Blank or frozen frames before the final black | None |
| Picture and sound | Sound sits at 0 samples offset from the mastered track. The splash starts within the same 1/50 s step as the lantern's contact with the water, 27.88 s |
| Silence after the splash | -141 dBFS |
| Whisper | -24.5 dBFS. A speech recogniser (Whisper base.en) given the finished file's sound returned "You answered" in 6 of 6 tries. **Nobody has judged it by ear** |
| Stills looked at | Sheets from all five shots at 1080p, and six frames decoded from the finished MP4 |

## Production numbers

| Metric | Value |
|---|---|
| Total production time | About 4 h 25 min, 13:06 to 17:31 UTC, checks and packaging included |
| Tokens used | Four helper agents: 981,273 as reported by the system. Whole session, read at 18:07 UTC after the film was finished: 913,940 output, 34,922 new input, 2,824,245 written to cache and 78,310,207 read from cache. The system does not say whether the session figures already include the helper agents |
| Lines of code | 5,904 lines of Python and embedded GLSL in 17 files |
| Prompts issued | 1 production brief from the user. The main session sent the four helper agents 11 (4 starts, 7 follow-ups) |
| Fixes recorded here | 18 while building, 13 visual changes kept in phase 2, 3 technical, 5 from the full-film review. The helper agents reported about 66 more inside their own modules |
| Frames rendered, rough cut | 1,701 at 960x540, 22.0 minutes |
| Frames rendered, final | 3,471 at 1920x1080, of which 1,701 are in the film. The other 1,770 were replaced by better versions. Test stills are not counted |
| Final rendering time | 648 worker-minutes over 4 parallel workers, between 14:18 and 17:14 UTC. The frames in the film took 11.4 s each per worker on average |
| Black frames | 99 at the end, written as pure black without rendering |
| Final resolution, frame rate, duration | 1920x1080, 60 fps, 30.000 s |

## Known limits

* Rendered on a CPU with 4 to 12 sub-samples per pixel. Light bounces come from a baked volume and reflections from a mirrored view, so this is not full path tracing.
* The two figures are sculpted from mathematical shapes. The walker's face is kept in the hood's shadow on purpose, because it would not hold up in a well-lit close-up.
* The rough cut still has the fault where the creature vanishes in view at 15.9 s. It was left as the record of phase 1.

## Rebuilding the film

    pip install numpy scipy numba moderngl opencv-python pillow embreex scikit-image      (plus ffmpeg and Mesa EGL)
    python3 main.py all

Geometry: `environment.py`, `characters.py`, `meshlib.py`, `splash.py`. Surfaces: `materials.py`. Water: `water.py`. Movement: `animation.py`, `camera.py`. Light and picture: `lighting.py`, `shaders.py`, `renderer.py`, `post.py`. Sound: `audio.py`. Checks: `qc.py`, `preview.py`. Settings: `config.py`.

Rebuild test: the source files alone were copied to an empty folder. `assets` took 160 s there and `audio` 11 s. Eight frames from all five shots (180, 440, 788, 957, 1410, 1600, 1640, 1682) were then rendered at 1920x1080 and matched the film's frames exactly. The full `main.py all` was not run from start to finish in one go.

Set `LP_NATIVE_VECTOR_WIDTH=256` when rendering on a CPU with Mesa (see the technical fixes).
