"""Deferred film renderer on (software) OpenGL. One film frame = N sub-samples, each with its own shutter time,
lens position, pixel offset, flame position and noise seed, accumulated in linear HDR."""
import os, numpy as np, moderngl
import config as C, shaders as S, lighting as L, camera as cam
from meshlib import Mesh, T as Tr, S as Sc

VFMT = '3f 3f 2f 1f 1f'; VATT = ('in_pos', 'in_nrm', 'in_uv', 'in_mat', 'in_ao')

def decimate(m, cell):
    """Vertex-cluster simplification for shadow / reflection passes."""
    k = np.floor(m.pos / cell).astype('i8'); _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); f = inv[m.idx]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2]); f = f[ok]; _, u = np.unique(np.sort(f, 1), axis=0, return_index=True)
    return Mesh(m.pos[first], f[u], m.nrm[first], m.uv[first], m.mat[first], m.ao[first], None if m.bones is None else m.bones[first], None if m.weights is None else m.weights[first])

def frustum_planes(M):
    p = np.stack([M[3] + M[0], M[3] - M[0], M[3] + M[1], M[3] - M[1], M[3] + M[2], M[3] - M[2]]); return p / np.linalg.norm(p[:, :3], axis=1, keepdims=True)

class Renderer:
    def __init__(self, size, half=2, mscale=0.5, verbose=False):
        self.W, self.H = size; self.ctx = moderngl.create_standalone_context(backend='egl', require=450); ctx = self.ctx
        self.fogs = (self.W // 3, self.H // 3); self.ms = (int(self.W * mscale), int(self.H * mscale)); self.mfogs = (self.ms[0] // 2, self.ms[1] // 2)
        self.progs = {}; self.pbuf = {}; self.fbs = {}; self.verbose = verbose
        ctx.enable(moderngl.DEPTH_TEST); ctx.enable_direct(0x3000)      # GL_CLIP_DISTANCE0
        self._programs(); self._targets(); self._assets(); self.shot_water = None

    # ------------------------------------------------------------ setup
    def _programs(self):
        P = lambda vs, fs: self.ctx.program(vertex_shader=vs, fragment_shader=fs)
        sk = S.GBUF_VS.replace(S.HEAD, S.HEAD + '#define SKINNED\n')
        self.p = dict(gs=P(S.GBUF_VS, S.GBUF_FS), gk=P(sk, S.GBUF_FS), ds=P(S.GBUF_VS, S.DEPTH_FS), dk=P(sk, S.DEPTH_FS), win=P(S.GLASS_VS, S.GLASS_GBUF_FS), gobo=P(S.GLASS_VS, S.GLASS_GOBO_FS),
                      shade=P(S.QUAD_VS, S.SHADE_FS), fog=P(S.QUAD_VS, S.FOG_FS), comb=P(S.QUAD_VS, S.COMBINE_FS), fblur=P(S.QUAD_VS, S.FBLUR_FS), water=P(S.QUAD_VS, S.WATER_FS), flame=P(S.FLAME_VS, S.FLAME_FS), lglass=P(S.GBUF_VS, S.LGLASS_FS), puff=P(S.PUFF_VS, S.PUFF_FS), crown=P(S.GBUF_VS, S.CROWN_FS), dof=P(S.QUAD_VS, S.DOF_FS))
        self.empty = {k: self.ctx.vertex_array(v, []) for k, v in self.p.items() if k in ('shade', 'fog', 'fblur', 'comb', 'water', 'flame', 'dof')}

    def _tex(self, size, comp=4, dt='f2', lin=True):
        t = self.ctx.texture(size, comp, dtype=dt); t.filter = (moderngl.LINEAR, moderngl.LINEAR) if lin else (moderngl.NEAREST, moderngl.NEAREST); t.repeat_x = t.repeat_y = False; return t
    def _depth(self, size, compare=False):
        t = self.ctx.depth_texture(size); t.repeat_x = t.repeat_y = False
        if compare: t.compare_func = '<='; t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        else: t.compare_func = ''; t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        return t
    def _targets(self):
        ctx = self.ctx; self.t = t = {}
        for n, sz in (('m', (self.W, self.H)), ('r', self.ms)):
            for g, dt in (('0', 'f4'), ('1', 'f2'), ('2', 'f2')): t[n + 'g' + g] = self._tex(sz, 4, dt, False)
            t[n + 'd'] = self._depth(sz); self.fbs[n + 'g'] = ctx.framebuffer([t[n + 'g0'], t[n + 'g1'], t[n + 'g2']], t[n + 'd'])
            t[n + 'c'] = self._tex(sz); self.fbs[n + 'c'] = ctx.framebuffer([t[n + 'c']]); t[n + 'f'] = self._tex(sz); self.fbs[n + 'f'] = ctx.framebuffer([t[n + 'f']]); self.fbs[n + 'x'] = ctx.framebuffer([t[n + 'f']], t[n + 'd'])
        t['fog'] = self._tex(self.fogs); self.fbs['fog'] = ctx.framebuffer([t['fog']]); t['mfog'] = self._tex(self.mfogs); self.fbs['mfog'] = ctx.framebuffer([t['mfog']])
        t['fog2'] = self._tex(self.fogs); self.fbs['fog2'] = ctx.framebuffer([t['fog2']]); t['mfog2'] = self._tex(self.mfogs); self.fbs['mfog2'] = ctx.framebuffer([t['mfog2']]); t['w'] = self._tex((self.W, self.H)); self.fbs['w'] = ctx.framebuffer([t['w']], t['md']); self.acc = self._tex((self.W, self.H), 4, 'f4'); self.fbs['acc'] = ctx.framebuffer([self.acc])
        self.lampS = 640; t['lamp'] = self._depth((self.lampS * 3, self.lampS * 2), True); self.fbs['lamp'] = ctx.framebuffer([], t['lamp'])
        t['moond'] = self._depth((1024, 1024), True); self.fbs['moond'] = ctx.framebuffer([], t['moond'])
        for k in ('sim', 'amb'): t[k] = None

    def _static_vb(self, m):
        v = np.concatenate([m.pos, m.nrm, m.uv, m.mat[:, None], m.ao[:, None]], 1).astype('f4'); return self.ctx.buffer(v.tobytes()), self.ctx.buffer(np.ascontiguousarray(m.idx, 'i4').tobytes())
    def _vao(self, prog, vb, ib, xb):
        p = self.p[prog]; att = [a for a in VATT if a in p]; fm = []; 
        for a, f in zip(VATT, VFMT.split()): fm.append(f if a in p else f"{int(f[0]) * 4}x")
        xf = '16f' if 'in_M' in p else '64x'; xa = ['in_M'] if 'in_M' in p else []; xf += ' 1f/i' if 'in_rnd' in p else ' 4x/i'; xa += ['in_rnd'] if 'in_rnd' in p else []
        return self.ctx.vertex_array(p, [(vb, ' '.join(fm), *att), (xb, xf, *xa)], ib)
    def _skin_vao(self, prog, m, vb, ib, bb):
        p = self.p[prog]; fm = []; att = []
        for a, f in zip(VATT, VFMT.split()): fm.append(f if a in p else f"{int(f[0]) * 4}x"); att += [a] if a in p else []
        return self.ctx.vertex_array(p, [(vb, ' '.join(fm), *att), (bb, '4i 4f', 'in_bones', 'in_w')], ib)

    def _assets(self):
        import environment, materials, characters, animation, water, splash; self.splash = splash
        self.anim, self.water = animation, water; ctx = self.ctx; env = self.env = environment.load_environment(); r = np.random.RandomState(3)
        self.obj = {}
        for k, m in env.protos.items():
            Ms = np.asarray(env.instances[k], 'f4').reshape(-1, 4, 4)
            if len(Ms) == 0: continue
            c = (m.pos.min(0) + m.pos.max(0)) / 2; rad = np.linalg.norm(m.pos - c, axis=1).max(); wc = Ms[:, :3, :3] @ c + Ms[:, :3, 3]; ws = np.linalg.norm(Ms[:, :3, :3], axis=1).max(1) * rad
            low = decimate(m, 0.03) if m.tris > 1500 else m; vlow = decimate(m, 0.085) if m.tris > 700 else m
            self.obj[k] = dict(vb=self._static_vb(m), lo=self._static_vb(low), vl=self._static_vb(vlow), n=len(Ms), sph=np.concatenate([wc, ws[:, None]], 1), inst=np.concatenate([Ms.transpose(0, 2, 1).reshape(-1, 16), r.uniform(0, 1, (len(Ms), 1))], 1).astype('f4'), tris=(m.tris, low.tris, vlow.tris))
        # stained glass
        gp = os.path.join(C.CACHE, 'renderer_glass.npy')
        if not os.path.exists(gp): np.save(gp, environment.build_glass_textures())
        G = np.load(gp); self.t['glass'] = g = ctx.texture_array((G.shape[2], G.shape[1], G.shape[0]), 4, G.tobytes()); g.build_mipmaps(); g.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); g.repeat_x = g.repeat_y = False
        def quads(ws):
            v = []; 
            for w in ws:
                o, u, h = (np.array(w[k], float) for k in ('origin', 'u', 'v')); q = [(o, 0, 0), (o + u, 1, 0), (o + u + h, 1, 1), (o, 0, 0), (o + u + h, 1, 1), (o + h, 0, 1)]; v += [[*p, a, b, w['layer']] for p, a, b in q]
            return ctx.buffer(np.array(v, 'f4').tobytes())
        self.win = ctx.vertex_array(self.p['win'], [(quads(env.windows), '3f 2f 1f', 'in_pos', 'in_uv', 'in_layer')])
        entry = [w for w in env.windows if np.dot(np.cross(w['u'], w['v']), C.MOON_DIR) < 0]
        self.gobo = ctx.vertex_array(self.p['gobo'], [(quads(entry), '3f 2f 1f', 'in_pos', 'in_uv', 'in_layer')])
        # materials
        M = materials.load_textures()
        def arr(names, key, N):
            import cv2
            a = np.stack([M[n][key] if M[n][key].shape[0] == N else cv2.resize(M[n][key], (N, N), interpolation=cv2.INTER_AREA) for n in names]); t = ctx.texture_array((N, N, len(names)), a.shape[-1], np.ascontiguousarray(a).tobytes()); t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); return t
        big, sm = ['stone_ashlar', 'stone_carved'], ['wood_old', 'metal_old', 'cloth_wet', 'skin_pale', 'grime']
        self.t.update(texA2=arr(big, 'albedo', 2048), texN2=arr(big, 'nrh', 2048), texA1=arr(sm, 'albedo', 1024), texN1=arr(sm, 'nrh', 1024))
        n3 = np.load(os.path.join(C.CACHE, 'materials_noise3d.npy')) if os.path.exists(os.path.join(C.CACHE, 'materials_noise3d.npy')) else materials.build_noise3d(64); self.t['noise3'] = t = ctx.texture3d((n3.shape[2], n3.shape[1], n3.shape[0]), 4, np.ascontiguousarray(n3).tobytes()); t.build_mipmaps(); t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        # moon maps (static)
        R = L.ortho_view(C.MOON_DIR); self.moonR = R; self.moonVP = L.fit_ortho(R, (-15.5, -.5, C.EAST_Z - 1), (15.5, 25, C.WEST_Z + 1)); N = 4096
        self.t['moon'] = self._depth((N, N), True); fb = ctx.framebuffer([], self.t['moon']); fb.use(); fb.clear(); self._draw_static('ds', 'moon', self.moonVP, cull=False)
        gt = ctx.texture((2048, 2048), 4); fb = ctx.framebuffer([gt]); fb.use(); fb.clear(); ctx.disable(moderngl.DEPTH_TEST); p = self.p['gobo']; self.t['glass'].use(0); p['glassTex'] = 0; self._u(p, 'VP', self.moonVP); self._u(p, 'clipY', -99.); self.gobo.render(); ctx.enable(moderngl.DEPTH_TEST); gt.build_mipmaps(); gt.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); gt.repeat_x = gt.repeat_y = False; self.t['gobo'] = gt
        gi = os.path.join(C.CACHE, 'lighting_gi.npz')
        g = dict(np.load(gi)) if os.path.exists(gi) else L.bake_gi(env, G, gi)
        for k in 'RGB': v = g[k].astype('f4'); t = ctx.texture3d((v.shape[2], v.shape[1], v.shape[0]), 4, v.tobytes(), dtype='f4'); t.filter = (moderngl.LINEAR, moderngl.LINEAR); t.repeat_x = t.repeat_y = t.repeat_z = False; self.t['sh' + k] = t
        self.gi = g
        # characters
        def skin(m):
            vb, ib = self._static_vb(m); w = m.weights / m.weights.sum(1, keepdims=True); b = np.zeros(len(m.pos), dtype=[('b', 'i4', 4), ('w', 'f4', 4)]); b['b'] = m.bones; b['w'] = w; bb = ctx.buffer(b.tobytes()); return vb, ib, bb, m
        P = characters.build_protagonist(); lo = self._lod(characters.build_protagonist, P, .014); self.prot = {}
        for q, m in (('hi', P), ('lo', lo)): vb, ib, bb, mm = skin(m); self.prot[q] = {k: self._skin_vao(k, mm, vb, ib, bb) for k in ('gk', 'dk')}
        self.bones = ctx.buffer(reserve=64 * 64)
        la = characters.build_lantern(); self.lan = la; self.dyn = {}; self.dyn_x = {}
        def dyn(name, m, progs):
            vb, ib = self._static_vb(m); xb = ctx.buffer(reserve=68); self.dyn[name] = (xb, {p: self._vao(p, vb, ib, xb) for p in progs})
        dyn('lantern', la['body'], ('gs', 'ds')); dyn('lglass', la['glass'], ('lglass',))
        for pose in ('stand', 'loom'):
            m = characters.build_entity(pose); dyn('ent_' + pose, m, ('gs', 'ds')); dyn('entlo_' + pose, self._lod(lambda lod: characters.build_entity(pose, lod=lod), m, .014), ('gs', 'ds'))
        from meshlib import from_sdf
        d = from_sdf(lambda p: np.linalg.norm(p, axis=-1) - 1, (-1.3,) * 3, (1.3,) * 3, .42, C.MAT['SPLASH']); vb, ib = self._static_vb(d); self.drop_xb = ctx.buffer(reserve=68 * 1500, dynamic=True); self.drop = self._vao('gs', vb, ib, self.drop_xb)
        i = splash._IDX; self.crown_vb = ctx.buffer(reserve=splash.NT * splash.NV * 40, dynamic=True); xb = ctx.buffer(np.concatenate([np.eye(4, dtype='f4').ravel(), [0.]]).astype('f4').tobytes()); self.crown = self._vao('crown', self.crown_vb, ctx.buffer(i.tobytes()), xb)
        self.puff_vb = ctx.buffer(reserve=32 * 256, dynamic=True); self.puff = ctx.vertex_array(self.p['puff'], [(self.puff_vb, '4f 4f/i', 'in_c', 'in_k')])
        self.t['ambN'] = None; self.breaths = [e for e in animation.events() if e['type'] in ('breath_out', 'gasp')]

    @staticmethod
    def _lod(fn, m, cell):
        try: return fn(lod=1)
        except TypeError: return decimate(m, cell)

    # ------------------------------------------------------------ helpers
    def _u(self, p, n, v):
        if n not in p: return
        a = np.asarray(v, 'f4')
        if a.shape == (4, 4) or a.shape == (3, 3): p[n].write(np.ascontiguousarray(a.T, 'f4').tobytes())
        elif a.ndim: p[n].write(a.astype('f4').tobytes())
        else: p[n].value = int(v) if isinstance(v, (int, np.integer)) else float(v)
    def _bind(self, p, **tx):
        for i, (n, t) in enumerate(tx.items()):
            if n in p: t.use(i); p[n].value = i
    def cull(self, name, VP, cull=True, maxr=None, minpx=None, eye=None, far_lo=None):
        """Select visible instances of every prototype for a pass and upload them."""
        out = []; pl = frustum_planes(np.asarray(VP, 'f8')) if cull else None
        for k, o in self.obj.items():
            s = o['sph']; ok = np.ones(o['n'], bool)
            if cull: ok = (s[:, :3] @ pl[:, :3].T + pl[:, 3] > -(s[:, 3:4] + .15)).all(1)
            if maxr is not None: ok &= np.linalg.norm(s[:, :3] - maxr[0], axis=1) - s[:, 3] < maxr[1]
            if minpx is not None: ok &= s[:, 3] / np.maximum(np.linalg.norm(s[:, :3] - eye, axis=1), .1) > minpx
            if not ok.any(): continue
            if far_lo is None: groups = [(0, ok)]
            else: dd = np.linalg.norm(s[:, :3] - eye, axis=1) - s[:, 3]; groups = [(0, ok & (dd < far_lo[0])), (1, ok & (dd >= far_lo[0]) & (dd < far_lo[1])), (2, ok & (dd >= far_lo[1]))]
            for g, sel in groups:
                if not sel.any(): continue
                key = (name, k, g)
                if key not in self.pbuf: xb = self.ctx.buffer(reserve=68 * o['n'], dynamic=True);  self.pbuf[key] = (xb, {})
                xb, va = self.pbuf[key]; xb.write(o['inst'][sel].tobytes()); out.append((key, int(sel.sum())))
        return out
    def _draw_list(self, prog, lst):
        for key, n in lst:
            xb, va = self.pbuf[key]
            if prog not in va: va[prog] = self._vao(prog, *self.obj[key[1]][('vb', 'lo', 'vl')[key[2]]], xb)
            va[prog].render(instances=n)
    def _draw_static(self, prog, name, VP, cull=True):
        self._u(self.p[prog], 'VP', VP); self._u(self.p[prog], 'clipY', -99.); self._draw_list(prog, self.cull(name, VP, cull))
    def _dyn(self, name, prog, M):
        xb, va = self.dyn[name]; xb.write(np.concatenate([np.asarray(M, 'f4').T.ravel(), [0.]]).astype('f4').tobytes()); va[prog].render(instances=1)

    # ------------------------------------------------------------ per frame state
    def _load_water(self, shot):
        if self.shot_water == shot: return
        self.simd, self.simm = self.water.load(shot); self.shot_water = shot
    def _water_tex(self, t):
        shot = C.shot_of(t); self._load_water(shot); f = (t - C.SHOTS[shot][0]) * 60; k = int(np.clip(np.floor(f), 0, len(self.simd) - 2)); a = np.clip(f - k, 0, 1)
        h = np.asarray(self.simd[k], 'f4') * (1 - a) + np.asarray(self.simd[k + 1], 'f4') * a; self._grad('sim', h, float(self.simm['cell']), False); am, sz = self.water.ambient_tile(t); self._grad('amb', np.asarray(am, 'f4'), sz / am.shape[0], True); self.ambS = sz
    def _grad(self, n, h, cell, wrap):
        g = np.zeros(h.shape + (4,), 'f4')
        if wrap: g[..., 0] = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * cell); g[..., 1] = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * cell)
        else: g[:, 1:-1, 0] = (h[:, 2:] - h[:, :-2]) / (2 * cell); g[1:-1, :, 1] = (h[2:] - h[:-2]) / (2 * cell)
        g[..., 2] = h; d = g.astype('f2').tobytes(); t = self.t[n]
        if t is None or t.size != (h.shape[1], h.shape[0]): self.t[n] = t = self.ctx.texture((h.shape[1], h.shape[0]), 4, d, dtype='f2'); t.repeat_x = t.repeat_y = wrap
        else: t.write(d)
        t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)

    def _puffs(self, t):
        out = []
        for i, e in enumerate(self.breaths):
            if not -.05 < t - e['t'] < 2.2 or C.shot_of(e['t']) != C.shot_of(t): continue          # a breath ends at the cut
            r = np.random.RandomState(900 + i); 
            for k in range(8):
                tb = e['t'] + k * .07; age = t - tb; life = r.uniform(.75, 1.25); jit = r.normal(size=3) * .02; v = r.uniform(.30, .5)
                if not 0 < age < life: continue
                m = self.anim.mouth(tb)
                if m is None: continue
                now = self.anim.mouth(t); p, f = np.asarray(m[0], 'f8'), np.asarray(m[1], 'f8'); p = p + (np.asarray(now[0]) - p) * [.8, .3, .8] * float(C.shot_of(t) in (2, 4)); d = v * (1 - np.exp(-age * 2.2)) / 2.2; p = p + f * (.03 + d) + np.array([0, .05 * age + .03 * age ** 2, 0]) + jit * (1 + 3 * age)
                out.append([*p, .035 + .16 * age ** .75, .20 * e.get('strength', 1.) * (.45 if e['t'] > 26 else 1.) * min(age / .08, 1) * (1 - age / life) ** 1.4, i * 3.7 + k, 0, 0])
        return np.array(out, 'f4').reshape(-1, 8)

    def _proj(self, cm, jx, jy, lx, ly, scale=1.):
        fx = 1 / cm['tanx']; fy = fx * self.W / self.H; n, f = .04, 220.; P = np.zeros((4, 4)); P[0, 0], P[1, 1] = fx, fy
        P[0, 2] = -(fx * lx / cm['focus'] + jx); P[1, 2] = -(fy * ly / cm['focus'] + jy); P[2, 2] = -(f + n) / (f - n); P[2, 3] = -2 * f * n / (f - n); P[3, 2] = -1; P[:2] *= scale; return P

    # ------------------------------------------------------------ one sub-sample
    def _common(self, p, eye, R, P, mirror, st):
        u = self._u; u(p, 'eye', eye); u(p, 'camR', R); u(p, 'projK', (P[0, 0], P[1, 1], P[0, 2], P[1, 2])); u(p, 'depthK', (P[2, 2], P[2, 3])); u(p, 'moonVP', self.moonVP); u(p, 'moonDir', C.MOON_DIR); rg = L.RIG[st['shot']]; u(p, 'moonE', L.MOON_E * rg[0]); u(p, 'skyL', L.SKY_L * rg[3]); u(p, 'moonDynVP', st['dynVP'])
        u(p, 'lampPos', st['lamp']); u(p, 'lampI', st['lampI']); u(p, 'lampZ', L.LAMP_Z); u(p, 'lampSoft', 1.2 / self.lampS); u(p, 'shLo', self.gi['lo']); u(p, 'shHi', self.gi['hi']); u(p, 'giGain', L.GI_GAIN * rg[1]); u(p, 'time', st['t']); u(p, 'seed', float(st['seed'])); u(p, 'fogK', st['fog']); u(p, 'bounceK', L.BOUNCE)
        if 'mirror' in p: p['mirror'].value = int(mirror)
    def _ctex(self): t = self.t; return dict(moonDepth=t['moon'], moonGobo=t['gobo'], moonDyn=t['moond'], lampDepth=t['lamp'], shR=t['shR'], shG=t['shG'], shB=t['shB'], noise3=t['noise3'])

    def _gbuffer(self, fb, VP, lst, st, clip, lod, flip):
        fb.use(); fb.clear(0, 0, 0, 0, depth=1.0)
        for n in ('gs', 'gk'): self._u(self.p[n], 'VP', VP); self._u(self.p[n], 'clipY', clip); self._u(self.p[n], 'flipFace', flip)
        self._draw_list('gs', lst); w = self.p['win']; self._u(w, 'VP', VP); self._u(w, 'clipY', clip); self.win.render()
        if st['bones'] is not None: self.bones.bind_to_storage_buffer(3); self.prot[lod]['gk'].render()
        if st['lan'] is not None: self._dyn('lantern', 'gs', st['lan']['M'])
        if st['ent'] is not None: self._dyn(('ent_' if lod == 'hi' else 'entlo_') + st['ent']['pose'], 'gs', st['ent']['M'])
        if st['nd']: self.drop.render(instances=st['nd'])

    def _sample(self, t, k, S_, cm, lists):
        ctx, p, tx, fb = self.ctx, self.p, self.t, self.fbs; r = np.random.RandomState(int(t * 1e4) % 2 ** 31 + k * 7919); an = self.anim
        jx, jy = ((k * .7548776662 + .5) % 1 - .5) * 2 / self.W, ((k * .5698402910 + .5) % 1 - .5) * 2 / self.H; a = k * 2.39996323; q = np.sqrt((k + .5) / S_) * cm['aperture']; lx, ly = q * np.cos(a), q * np.sin(a)
        R = cm['R']; eye = cm['eye'] + R[:, 0] * lx + R[:, 1] * ly; V = np.eye(4); V[:3, :3] = R.T; V[:3, 3] = -R.T @ eye; P = self._proj(cm, jx, jy, lx, ly); VP = P @ V
        MR = np.diag([1., -1, 1, 1]); mP = self._proj(cm, jx, jy, lx, ly, .86); mVP = mP @ V @ MR; meye = eye * [1, -1, 1]; mR = np.diag([1., -1, 1]) @ R
        shot = cm['shot']; st = dict(t=t, seed=(k * 5 + int(t * 60) * 3) % 509, fog=L.FOG[shot], shot=shot); B = an.protagonist(t); st['bones'] = B
        if B is not None: self.bones.write(np.asarray(B, 'f4').transpose(0, 2, 1).tobytes())
        la = an.lantern(t); la = la if la is not None and la.get('visible', True) else None; st['lan'] = la; st['ent'] = en = an.entity(t); st['lamp'] = np.zeros(3) - 100.; st['lampI'] = np.zeros(3); fl = 0.
        if la is not None:
            fl = float(la['intensity']); up = np.asarray(la['M'])[:3, 1]; ph = (k // 2 + .5) / max((S_ + 1) // 2, 1); st['lamp'] = np.asarray(la['flame']) + up * (ph - .35) * .035 + R[:, 0] * (((k // 2) * .618034 + .19) % 1 - .5) * .012; st['lampI'] = L.LAMP_I * fl * L.RIG[shot][2]
        sp = self.water.splash_particles(t); st['nd'] = 0; cr = self.splash.crown(t); st['crown'] = cr is not None
        if t >= C.T_IMPACT - .02: sp = self.splash.droplets(t)
        if cr is not None: n_v = len(cr[0]); self.crown_vb.write(np.concatenate([cr[0], cr[1], self.splash.UV, np.full((n_v, 1), C.MAT['SPLASH']), np.ones((n_v, 1))], 1).astype('f4').tobytes())
        if sp is not None and len(sp):
            sp = np.asarray(sp, 'f4')[:1500]; v = sp[:, 4:7]; s = np.linalg.norm(v, axis=1, keepdims=True); y = np.where(s > .05, v / (s + 1e-6), [[0, 1, 0]]); x = np.cross(y, [[.3, .1, .95]]); x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6; z = np.cross(x, y); st1 = 1 + np.minimum(s * .5, 1.2)
            I = np.zeros((len(sp), 17), 'f4'); rr = sp[:, 3:4]; I[:, 0:3] = x * rr; I[:, 4:7] = y * rr * st1; I[:, 8:11] = z * rr; I[:, 12:15] = sp[:, :3]; I[:, 15] = 1; self.drop_xb.write(I.tobytes()); st['nd'] = len(sp)
        # --- shadow maps (refreshed for every second sub-sample)
        fresh = k % 2 == 0
        if fresh: self.pair = {}
        else: st['lamp'], st['dynVP'] = self.pair['lamp'], self.pair['dynVP']
        if fresh:
            c = np.array([0., .8, eye[2]]); 
            if B is not None: c = np.asarray(an.lantern(t)['flame'] if la is not None else B[0][:3, 3])
            if en is not None and shot >= 4: c = (c + np.asarray(en['M'])[:3, 3]) / 2
            c = c * [1, 0, 1] + [0, 1., 0]; st['dynVP'] = L.fit_ortho(self.moonR, c - [3.6, 1.6, 3.6], c + [3.6, 1.8, 3.6], .1)
            fb['moond'].use(); fb['moond'].clear(); self._dyn_depth(st['dynVP'], st)
            if fl > 0:
                f = fb['lamp']; f.use(); f.clear(); n_, f_ = L.LAMP_Z; N = self.lampS; F = [((0, 0, -1), (0, -1, 0), (1, 0, 0)), ((0, 0, 1), (0, -1, 0), (-1, 0, 0)), ((1, 0, 0), (0, 0, 1), (0, 1, 0)), ((1, 0, 0), (0, 0, -1), (0, -1, 0)), ((1, 0, 0), (0, -1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, -1))]
                for i, (U, W_, A) in enumerate(F):
                    M = np.zeros((4, 4)); U, W_, A = map(np.array, (U, W_, A)); lp = st['lamp']; M[0, :3], M[0, 3] = U, -U @ lp; M[1, :3], M[1, 3] = W_, -W_ @ lp; M[3, :3], M[3, 3] = A, -A @ lp; M[2] = M[3] * (f_ + n_) / (f_ - n_); M[2, 3] -= 2 * f_ * n_ / (f_ - n_)
                    f.viewport = ((i % 3) * N, (i // 3) * N, N, N); self._u(p['ds'], 'VP', M); self._u(p['ds'], 'clipY', -99.)
                    if ('lamp%d' % i) not in lists: lists['lamp%d' % i] = self.cull('lamp%d' % i, M, True, (lp, 12.), .02, lp, (1.2, 5.))
                    self._draw_list('ds', lists['lamp%d' % i]); self._dyn_depth(M, st, True)
                f.viewport = (0, 0, N * 3, N * 2)
            self.pair.update(lamp=st['lamp'], dynVP=st['dynVP'], mVP=mVP)
        mVP_ = self.pair['mVP']
        # --- main + mirrored geometry
        if 'main' not in lists: lists['main'] = self.cull('main', VP, True, None, .0015, eye, (8., 32.)); lists['mirror'] = self.cull('mirror', mVP, True, None, .004, eye, (3., 12.))
        self._gbuffer(fb['mg'], VP, lists['main'], st, -9., 'hi', 1.)
        if fresh: self._gbuffer(fb['rg'], mVP, lists['mirror'], st, -.03, 'lo', -1.)
        ctx.disable(moderngl.DEPTH_TEST); ct = self._ctex(); sh = p['shade']; cut, kd, kc = L.entity_key(t)
        for n, e, RR, PP, vp, mir, fsz in (('r', meye, mR, mP, mVP, 1, self.mfogs), ('m', eye, R, P, VP, 0, self.fogs))[0 if fresh else 1:]:
            fb[n + 'c'].use(); self._common(sh, e, RR, PP, mir, st); self._bind(sh, G0=tx[n + 'g0'], G1=tx[n + 'g1'], G2=tx[n + 'g2'], GD=tx[n + 'd'], texA2=tx['texA2'], texN2=tx['texN2'], texA1=tx['texA1'], texN1=tx['texN1'], glassTex=tx['glass'], **ct)
            self._u(sh, 'VPm', vp); self._u(sh, 'entCut', cut); self._u(sh, 'entLamp', L.ent_lamp(t)); self._u(sh, 'kickE', L.KICK_COL * L.KICK[shot]); self._u(sh, 'entKeyDir', kd); self._u(sh, 'entKeyCol', kc); self._u(sh, 'glassGain', L.GLASS_GAIN); self.empty['shade'].render(moderngl.TRIANGLES, 3)
            fo = p['fog']; k_ = 'mfog' if mir else 'fog'; fb[k_].use(); self._common(fo, e, RR, PP, mir, st); self._bind(fo, GD=tx[n + 'd'], **ct); self._u(fo, 'lampFog', L.LAMP_FOG[shot]); fo['steps'].value = 14 if mir else 26; self._u(fo, 'maxDist', 95.); self.empty['fog'].render(moderngl.TRIANGLES, 3)
            bl = p['fblur']
            for sp_, src, dst in ((1., k_, k_ + '2'), (2., k_ + '2', k_)): fb[dst].use(); self._common(bl, e, RR, PP, mir, st); self._bind(bl, FOG=tx[src], GD=tx[n + 'd']); self._u(bl, 'fres', fsz); self._u(bl, 'spacing', sp_); self.empty['fblur'].render(moderngl.TRIANGLES, 3)
            co = p['comb']; fb[n + 'f'].use(); self._common(co, e, RR, PP, mir, st); self._bind(co, C0=tx[n + 'c'], FOG=tx[k_], GD=tx[n + 'd']); self._u(co, 'fres', fsz); self.empty['comb'].render(moderngl.TRIANGLES, 3)
            if mir: ctx.enable(moderngl.DEPTH_TEST); self._transparent(fb['rx'], mVP, meye, mR, mP, st, t, fl, True); ctx.disable(moderngl.DEPTH_TEST)
        # --- water
        w = p['water']; fb['w'].use(); fb['w'].depth_mask = False; self._common(w, eye, R, P, 0, st)
        self._bind(w, C0=tx['mc'], CF=tx['mf'], FOG=tx['fog'], GD=tx['md'], MC=tx['rf'], MD=tx['rd'], simT=tx['sim'], ambT=tx['amb'], texN1=tx['texN1'], **ct)
        m = self.simm; hs = self.simd.shape; self._u(w, 'simK', (float(m['x0']), float(m['z0']), 1 / (hs[2] * float(m['cell'])), 1 / (hs[1] * float(m['cell'])))); self._u(w, 'ambS', self.ambS); self._u(w, 'ambGain', L.AMBIENT_WAVES[cm['shot']]); self._u(w, 'mVP', mVP_); self._u(w, 'murk', (5.5, 4.2, 4.0)); self._u(w, 'refGain', 1.0); self._u(w, 'pxAng', 2 * cm['tanx'] / self.W); self.empty['water'].render(moderngl.TRIANGLES, 3)
        ctx.enable(moderngl.DEPTH_TEST); self._transparent(fb['w'], VP, eye, R, P, st, t, fl, False); ctx.disable(moderngl.DEPTH_TEST)
        # --- residual lens blur, accumulate
        d = p['dof']; fb['acc'].use(); ctx.enable(moderngl.BLEND); ctx.blend_func = moderngl.ONE, moderngl.ONE; self._common(d, eye, R, P, 0, st); self._bind(d, C=tx['w']); self._u(d, 'res', (self.W, self.H)); self._u(d, 'dofK', (cm['aperture'] / np.sqrt(S_) * 1.1, cm['focus'], self.W * .012)); self.empty['dof'].render(moderngl.TRIANGLES, 3); ctx.disable(moderngl.BLEND); ctx.enable(moderngl.DEPTH_TEST)

    def _dyn_depth(self, M, st, lamp=False):
        for n in ('ds', 'dk'): self._u(self.p[n], 'VP', M); self._u(self.p[n], 'clipY', -99.)
        if st['bones'] is not None: self.bones.bind_to_storage_buffer(3); self.prot['lo']['dk'].render()
        if st['ent'] is not None: self._dyn('entlo_' + st['ent']['pose'], 'ds', st['ent']['M'])
        if st['lan'] is not None: self._dyn('lantern', 'ds', st['lan']['M'])

    def _transparent(self, fb, VP, eye, R, P, st, t, fl, mir):
        ctx, p = self.ctx, self.p; fb.use(); fb.depth_mask = False; ctx.enable(moderngl.BLEND)
        if st['lan'] is not None and fl > .001:
            ctx.blend_func = moderngl.ONE, moderngl.ONE; f = p['flame']; M = np.asarray(st['lan']['M']); up = M[:3, 1] * .55 + np.array([0, .45, 0]); up /= np.linalg.norm(up); self._u(f, 'VP', VP); self._u(f, 'fpos', st['lan']['flame']); self._u(f, 'fup', up); self._u(f, 'eye', eye); self._u(f, 'fsize', (.017, .034 * (.6 + .4 * min(fl, 1.4)))); self._u(f, 'time', t); self._u(f, 'power', (55. if not mir else 30.) * fl); self._u(f, 'clampv', 80. if not mir else 25.); self.empty['flame'].render(moderngl.TRIANGLE_STRIP, 4)
            g = p['lglass']; self._u(g, 'VP', VP); self._u(g, 'clipY', -.03 if mir else -9.); self._u(g, 'eye2', eye); self._u(g, 'fposW', st['lan']['flame']); self._u(g, 'power2', 2.2 * fl); ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA; self._dyn('lglass', 'lglass', M)
        if not mir and st['crown']:
            g = p['crown']; self._common(g, eye, R, P, 0, st); self._u(g, 'VP', VP); self._u(g, 'clipY', -.004); self._u(g, 'tear', min(self.splash.tau(t) / .22, 1.3)); self._bind(g, **self._ctex()); ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA; self.crown.render()
        if not mir:
            q = self._puffs(t)
            if len(q): z = (q[:, :3] - eye) @ -R[:, 2]; q = q[np.argsort(-z)][:256]; self.puff_vb.write(q.tobytes()); pf = p['puff']; self._common(pf, eye, R, P, 0, st); self._u(pf, 'VP', VP); self._u(pf, 'camR2', R); self._bind(pf, GD=self._depth_copy(), **self._ctex()); ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA; self.puff.render(moderngl.TRIANGLE_STRIP, 4, instances=len(q))
        ctx.disable(moderngl.BLEND); ctx.blend_func = moderngl.ONE, moderngl.ONE
    def _depth_copy(self): return self.t['md']

    # ------------------------------------------------------------ public
    def frame(self, i, samples, shutter=.5):
        """Linear HDR image (H,W,3) float32 of film frame i (0..1799)."""
        t0 = i / C.FPS
        if t0 >= C.T_BLACK: return np.zeros((self.H, self.W, 3), 'f4')
        self.fbs['acc'].use(); self.fbs['acc'].clear(0, 0, 0, 0); lists = {}; self.t0 = t0; sh = C.shot_of(t0); end = C.SHOTS[sh][1] - 1e-4; self._water_tex(t0)
        self._dbg = lists
        for k in range(samples):
            t = min(t0 + (((k * .618034 + .31) % 1)) * shutter / C.FPS, end); self._sample(t, k, samples, cam.camera(t), lists)
        a = np.frombuffer(self.acc.read(), 'f4').reshape(self.H, self.W, 4)[::-1]; return a[..., :3] / np.maximum(a[..., 3:], 1e-6)
