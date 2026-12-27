"""Fast neutral preview renderer for inspecting geometry (software OpenGL). NOT used for the film."""
import numpy as np, moderngl
from PIL import Image
_ctx = None
VS = '''#version 450
layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in float m; layout(location=3) in float ao; layout(location=4) in mat4 M;
uniform mat4 VP; out vec3 wp; out vec3 wn; out float fm; out float fa;
void main(){ vec4 w=M*vec4(p,1); wp=w.xyz; wn=mat3(M)*n; fm=m; fa=ao; gl_Position=VP*w; }'''
FS = '''#version 450
in vec3 wp; in vec3 wn; in float fm; in float fa; out vec4 o; uniform vec3 eye, key; uniform int mode;
vec3 pal(float i){ return 0.35+0.35*cos(6.283*(i*0.137+vec3(0.0,0.33,0.67))); }
void main(){ vec3 N=normalize(wn); vec3 V=normalize(eye-wp); bool back=!gl_FrontFacing; if(back) N=-N;
 vec3 L=normalize(key); float d=max(dot(N,L),0.0); vec3 H=normalize(L+V);
 vec3 a= mode==1? pal(floor(fm+.5)) : vec3(.55);
 vec3 c=a*(d*1.2+0.22*(N.y*.5+.5)+0.12*max(dot(N,V),0.))*fa+0.15*pow(max(dot(N,H),0.),40.);
 if(back && mode==1) c=mix(c,vec3(1,0,1),.5);
 o=vec4(pow(c,vec3(1/2.2)),1); }'''
def _persp(f, a, n=0.02, r=400.0):
    s = 1 / np.tan(f / 2); return np.array([[s / a, 0, 0, 0], [0, s, 0, 0], [0, 0, -(r + n) / (r - n), -2 * r * n / (r - n)], [0, 0, -1, 0]])
def _look(e, t, up=(0, 1, 0)):
    e = np.asarray(e, 'f8'); f = np.asarray(t, 'f8') - e; f /= np.linalg.norm(f); s = np.cross(f, up); s /= np.linalg.norm(s); u = np.cross(s, f)
    M = np.eye(4); M[0, :3], M[1, :3], M[2, :3] = s, u, -f; M[:3, 3] = -M[:3, :3] @ e; return M
def render(items, eye, target, path, vfov=35.0, size=(1280, 720), key=(0.5, 0.9, 0.4), color_by_mat=True, bg=0.08):
    """items: list of Mesh | (Mesh, M44) | (Mesh, (K,4,4)). Saves a PNG. Magenta tint = back faces (inverted winding / holes)."""
    global _ctx
    if _ctx is None: _ctx = moderngl.create_standalone_context(backend='egl', require=450)
    ctx = _ctx; W, H = size
    pr = ctx.program(vertex_shader=VS, fragment_shader=FS)
    fb = ctx.framebuffer([ctx.renderbuffer((W, H), samples=4)], ctx.depth_renderbuffer((W, H), samples=4)); fb.use(); fb.clear(bg, bg, bg * 1.2, 1); ctx.enable(moderngl.DEPTH_TEST)
    pr['VP'].write((_persp(np.radians(vfov), W / H) @ _look(eye, target)).T.astype('f4').tobytes())
    pr['eye'].value = tuple(map(float, eye)); pr['key'].value = tuple(key); pr['mode'].value = int(color_by_mat)
    for it in items:
        m, Ms = it if isinstance(it, tuple) else (it, np.eye(4)); Ms = np.asarray(Ms, 'f4').reshape(-1, 4, 4)
        vb = ctx.buffer(np.concatenate([m.pos, m.nrm, m.mat[:, None], m.ao[:, None]], 1).astype('f4').tobytes())
        ib = ctx.buffer(np.ascontiguousarray(m.idx, 'i4').tobytes()); xb = ctx.buffer(np.ascontiguousarray(Ms.transpose(0, 2, 1), 'f4').tobytes())
        vao = ctx.vertex_array(pr, [(vb, '3f 3f 1f 1f', 0, 1, 2, 3), (xb, '16f/i', 4)], ib) if False else _vao(ctx, pr, vb, xb, ib)
        vao.render(instances=len(Ms)); [b.release() for b in (vao, vb, ib, xb)]
    out = ctx.framebuffer([ctx.renderbuffer((W, H))]); ctx.copy_framebuffer(out, fb)
    Image.fromarray(np.frombuffer(out.read(components=3), 'u1').reshape(H, W, 3)[::-1]).save(path); fb.release(); out.release(); pr.release(); return path
def _vao(ctx, pr, vb, xb, ib):
    return ctx.vertex_array(pr, [(vb, '3f 3f 1f 1f', 'p', 'n', 'm', 'ao'), (xb, '16f/i', 'M')], ib)
if __name__ == '__main__':
    from meshlib import *
    b = bevel_box(1, 1, 1, .05, 3)
    s = from_sdf(lambda P: np.linalg.norm(P, axis=-1) - 0.6, (-1, -1, -1), (1, 1, 1), 0.04, 5); bake_self_ao(s)
    render([(b, np.stack([T(-1.2, 0, 0), T(1.2, 0, 0) @ R('y', 30)])), s], (2, 2, 4), (0, 0, 0), '/tmp/claude-0/s/460754569022/scratchpad/prev.png')
    print(b.tris, s.tris, s.ao.min())
