#!/usr/bin/env python3
"""Quality control: container facts, blank/duplicate frames, picture cut, audio silence, section stills.
   python3 qc.py out/do_not_answer_final.mp4 [stills_prefix]"""
import json, subprocess, sys, os
import numpy as np
import config as C
KEY = {1: [.6, 3.0, 4.5, 5.9], 2: [6.2, 8.5, 10.5, 11.9], 3: [12.3, 13.9, 15.7, 17.6], 4: [18.3, 20.8, 22.6, 23.8], 5: [24.3, 26.6, 27.5, 28.1]}

def probe(f):
    j = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-show_format', '-of', 'json', f])); v = [s for s in j['streams'] if s['codec_type'] == 'video'][0]; a = [s for s in j['streams'] if s['codec_type'] == 'audio'][0]
    return dict(codec=v['codec_name'], pix=v['pix_fmt'], size=f"{v['width']}x{v['height']}", fps=v['avg_frame_rate'], frames=int(v['nb_read_frames']), vdur=float(v['duration']), acodec=a['codec_name'], ach=a['channels'], arate=a['sample_rate'], adur=float(a['duration']), dur=float(j['format']['duration']), mb=round(int(j['format']['size']) / 1e6, 1))
def luma(f, w=192, h=108):
    b = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', f, '-vf', f'scale={w}:{h}:flags=area,format=rgb24', '-f', 'rawvideo', '-']); return np.frombuffer(b, 'u1').reshape(-1, h, w, 3).astype('f4')
def audio(f):
    b = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', f, '-f', 'f32le', '-ac', '2', '-ar', '48000', '-']); return np.frombuffer(b, 'f4').reshape(-1, 2)
def run(f, tag=None):
    p = probe(f); print(p); L = luma(f); m = L.mean((1, 2, 3)); d = np.abs(np.diff(L, axis=0)).mean((1, 2, 3)); nb = int(round(C.T_BLACK * 60)); cuts = [int(C.SHOTS[s][0] * 60) for s in (2, 3, 4, 5)]
    print('frames', len(m), '| pure black before T_BLACK:', [i for i in range(nb) if L[i].max() < 3][:10], '| non-black after:', [i for i in range(nb, len(m)) if L[i].max() > 2][:10])
    j = [i + 1 for i in range(len(d)) if d[i] > 6 * np.median(d[max(0, i - 20):i + 20] + .05) and i + 1 < nb]; print('hard cuts found at', j, 'expected', cuts); print('frozen frames before black:', int((d[30:nb - 1] < 1e-4).sum())); print('mean luma per shot', {s: round(float(m[int(a * 60):int(min(b, C.T_BLACK) * 60)].mean()), 1) for s, (a, b) in C.SHOTS.items()})
    a = audio(f); db = lambda x: 20 * np.log10(max(float(np.sqrt((x ** 2).mean())), 1e-9)); s = lambda t0, t1: a[int(t0 * 48000):int(t1 * 48000)]; print('audio dBFS: film %.1f | silence %.1f | whisper %.1f | tail %.1f | peak %.3f' % (db(s(0, 28.3)), db(s(C.T_BLACK + .03, C.T_WHISPER - .03)), db(s(C.T_WHISPER, 29.9)), db(s(29.95, 30)), np.abs(a).max()))
    if tag:
        for sh, ts in KEY.items():
            for t in ts: subprocess.check_call(['ffmpeg', '-y', '-v', 'error', '-ss', '%.4f' % t, '-i', f, '-frames:v', '1', os.path.join(C.STILLS, f'{tag}_s{sh}_{t:05.2f}.png')])
    return p
if __name__ == '__main__': run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
