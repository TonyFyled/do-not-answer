# DO NOT ANSWER

A 30-second horror short made entirely in Python. A hooded figure wades through a flooded cathedral with a lantern. Something is already in there.

Every wall, window, ripple, footstep and whisper comes from the code in this repo. There are no imported models, textures, stock footage, recorded sounds or AI-generated images or video.

![The figure at the altar](stills/selected/final_s5_26.60.png)

| | |
|---|---|
| ![The flooded nave](stills/selected/final_s1_03.00.png) | ![The lantern over the water](stills/selected/final_s2_06.20.png) |
| ![Someone stands behind the walker](stills/selected/final_s3_13.90.png) | ![The figure is closer](stills/selected/final_s4_23.80.png) |

## Watch it

| File | What it is |
|---|---|
| `out/do_not_answer_final_small.mp4` | The film, 1920x1080 at 60 fps, compressed to fit GitHub's normal file limit. Start here |
| `out/full_quality/` | The full-quality film, 177 MB, split in two because GitHub refuses files over 100 MB |
| `out/do_not_answer_rough_cut.mp4` | The first complete version, 960x540 at 60 fps |

Wear headphones.

To put the full-quality film back together on Mac or Linux:

    cat out/full_quality/do_not_answer_final.mp4.part1 out/full_quality/do_not_answer_final.mp4.part2 > do_not_answer_final.mp4

On Windows, in Command Prompt:

    copy /b out\full_quality\do_not_answer_final.mp4.part1+out\full_quality\do_not_answer_final.mp4.part2 do_not_answer_final.mp4

SHA-256 of the joined file: `b9a731c7cdbe83a0b66ee86e2ffed6b71282a98e50893dabfaabebac54c05e87`

## How it works

The renderer is Python plus shaders that Python compiles as it runs. It ran on 4 CPU cores with no graphics card, at about 11 seconds per frame per core.

* **Cathedral and figures:** `environment.py`, `characters.py`, `meshlib.py`, `splash.py`
* **Surfaces:** `materials.py`
* **Water:** `water.py` simulates the ripples from every step
* **Movement and camera:** `animation.py`, `camera.py`
* **Light and picture:** `lighting.py`, `shaders.py`, `renderer.py`, `post.py`
* **Sound, including the whisper:** `audio.py`
* **Checks:** `qc.py`, `preview.py`
* **Settings:** `config.py`

`INTERFACES.md` describes how the modules fit together. `PRODUCTION_LOG.md` lists what went wrong, what fixed it and how long everything took. `stills/refine/` has the before and after frames.

## Build it yourself

You need Python 3, ffmpeg and OpenGL through EGL (Mesa works on a machine with no graphics card).

    pip install -r requirements.txt
    export LP_NATIVE_VECTOR_WIDTH=256
    python3 main.py all

On 4 CPU cores the final frames alone take about an hour and a half. The cache needs about 25 GB of disk space. To see one frame first:

    python3 main.py assets
    python3 main.py still 26.6

## Credits

Claude Code wrote the code from a written brief.
