#!/usr/bin/env python3
"""DO NOT ANSWER - production driver.

  python3 main.py assets                 build every procedural asset + caches (geometry, textures, GI, water, events)
  python3 main.py audio                  synthesise the soundtrack
  python3 main.py render --profile rough|final [--shots 1 3] [--frames a b]   render HDR frames (resumable, parallel)
  python3 main.py finish --profile rough|final      grade + encode + mux
  python3 main.py still 13.5 25.9 ...    quick graded stills into stills/
  python3 main.py all                    everything, ending in out/do_not_answer_final.mp4
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import config as C

def hdr_dir(p): d = os.path.join(C.CACHE, 'hdr_' + p); os.makedirs(d, exist_ok=True); return d
PROFILE = dict(rough=dict(C.ROUGH, crf=17, cap=[], out='do_not_answer_rough_cut.mp4'), final=dict(C.FINAL, crf=15, cap=['-maxrate', '48M', '-bufsize', '60M', '-profile:v', 'high', '-level:v', '4.2'], out='do_not_answer_final.mp4'))
WORKERS = int(os.environ.get('DNA_WORKERS', '4'))

def assets():
    import environment, materials, characters, animation, water; t = time.time(); environment.load_environment(); materials.load_textures(); characters.build_protagonist(); [characters.build_entity(p) for p in ('stand', 'loom')]; animation.write_events()
    for s in C.SHOTS: water.simulate(s)
    from renderer import Renderer; Renderer((480, 270)); print('assets ready in %.0f s' % (time.time() - t))

def _worker(profile, frames):
    from renderer import Renderer
    P = PROFILE[profile]; d = hdr_dir(profile); R = Renderer(P['size']); st = open(os.path.join(C.ROOT, 'log', 'render_times.jsonl'), 'a')
    for i in frames:
        f = os.path.join(d, '%04d.npy' % i)
        if os.path.exists(f): continue
        t = time.time(); n = P['samples'] or C.samples_for(i); h = R.frame(i, n); np.save(f + '.tmp.npy', np.minimum(h, 6e4).astype('f2')); os.replace(f + '.tmp.npy', f); st.write(json.dumps(dict(profile=profile, frame=i, samples=n, s=round(time.time() - t, 3), at=time.time())) + '\n'); st.flush()

def render(profile, shots=None, rng=None):
    d = hdr_dir(profile); env = dict(os.environ, LP_NUM_THREADS='1', OMP_NUM_THREADS='1', LP_NATIVE_VECTOR_WIDTH='256'); t = time.time(); done = 0
    # one process compiles every shader first; 256-bit vectors because Mesa's 512-bit path crashes on a cold shader cache
    subprocess.run([sys.executable, __file__, '_warm'], env=env, cwd=C.ROOT, check=True)
    for attempt in range(4):
        fr = [i for i in range(C.N_FRAMES) if i / C.FPS < C.T_BLACK and (not shots or C.shot_of(i / C.FPS) in shots) and (not rng or rng[0] <= i < rng[1]) and not os.path.exists(os.path.join(d, '%04d.npy' % i))]
        if not fr: print('all frames present, %.0f s' % (time.time() - t), flush=True); return
        k = min(WORKERS, len(fr)); jobs = []
        for w in range(k):
            lst = os.path.join(d, 'job%d.json' % w); json.dump(fr[w::k], open(lst, 'w')); jobs.append(subprocess.Popen([sys.executable, __file__, '_worker', profile, lst], env=env, cwd=C.ROOT))
        bad = [j.wait() for j in jobs]; print('pass %d: %d frames queued, %.0f s, exit codes %s' % (attempt, len(fr), time.time() - t, bad), flush=True)
    raise SystemExit('render incomplete')

def _grade(a):
    import cv2, post; cv2.setNumThreads(1); p, i = a; W, H = PROFILE[p]['size']
    if i / C.FPS >= C.T_BLACK: return bytes(W * H * 3)
    return post.finish(np.load(os.path.join(hdr_dir(p), '%04d.npy' % i)), i).tobytes()

def finish(profile):
    from multiprocessing import get_context
    P = PROFILE[profile]; W, H = P['size']; wav = os.path.join(C.OUT, 'soundtrack.wav'); out = os.path.join(C.OUT, P['out'])
    ff = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(C.FPS), '-i', '-', '-i', wav, '-map', '0:v', '-map', '1:a', '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-c:v', 'libx264', '-preset', 'slow', '-tune', 'grain', '-crf', str(P['crf']), *P['cap'], '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', '-c:a', 'aac', '-b:a', '320k', '-frames:v', str(C.N_FRAMES), '-t', '30', '-movflags', '+faststart', '-f', 'mp4', out + '.part'], stdin=subprocess.PIPE)
    with get_context('fork').Pool(3) as pool:
        for b in pool.imap(_grade, ((profile, i) for i in range(C.N_FRAMES)), chunksize=4): ff.stdin.write(b)
    ff.stdin.close(); assert ff.wait() == 0; os.replace(out + '.part', out); print('wrote', out); return out

def still(ts, size=(960, 540), samples=4, tag='', outdir=None):
    from renderer import Renderer; import post; from PIL import Image
    R = Renderer(size); fs = []
    for t in ts: a = time.time(); i = int(round(t * C.FPS)); h = R.frame(i, samples); f = os.path.join(outdir or C.STILLS, 'f%04d%s.png' % (i, tag)); Image.fromarray(post.finish(h, i)).save(f); fs.append(f); print(f, 'mean %.4f max %.1f  %.2fs' % (h.mean(), h.max(), time.time() - a), flush=True)
    return fs

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '_warm':
        from renderer import Renderer; R = Renderer((192, 108)); [R.frame(int(t * 60), 2) for t in (3, 9, 14, 22, 26.6, 28.1)]; sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == '_worker': _worker(sys.argv[2], json.load(open(sys.argv[3]))); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['assets', 'audio', 'render', 'finish', 'still', 'all']); ap.add_argument('t', nargs='*', type=float); ap.add_argument('--profile', default='rough'); ap.add_argument('--shots', nargs='*', type=int); ap.add_argument('--frames', nargs=2, type=int); ap.add_argument('--size', nargs=2, type=int, default=(960, 540)); ap.add_argument('--samples', type=int, default=4); ap.add_argument('--tag', default=''); ap.add_argument('--outdir'); a = ap.parse_args()
    if a.cmd in ('assets', 'all'): assets()
    if a.cmd in ('audio', 'all'):
        import animation, audio
        if not os.path.exists(os.path.join(C.CACHE, 'events.json')): animation.write_events()          # footsteps, breaths, splash times
        audio.render()
    if a.cmd == 'render': render(a.profile, a.shots, a.frames)
    if a.cmd == 'finish': finish(a.profile)
    if a.cmd == 'still': still(a.t, tuple(a.size), a.samples, a.tag, a.outdir)
    if a.cmd == 'all': render('final'); finish('final')
