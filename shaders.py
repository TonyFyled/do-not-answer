"""All GLSL used by the film renderer (compiled at run time through moderngl)."""

HEAD = "#version 450\n"

# ------------------------------------------------------------------ geometry -> thin G-buffer
GBUF_VS = HEAD + '''
#ifdef SKINNED
layout(location=0) in vec3 in_pos; layout(location=1) in vec3 in_nrm; layout(location=2) in vec2 in_uv;
layout(location=3) in float in_mat; layout(location=4) in float in_ao; layout(location=5) in ivec4 in_bones; layout(location=6) in vec4 in_w;
layout(std430, binding=3) buffer Bones { mat4 B[]; };
#else
layout(location=0) in vec3 in_pos; layout(location=1) in vec3 in_nrm; layout(location=2) in vec2 in_uv;
layout(location=3) in float in_mat; layout(location=4) in float in_ao; layout(location=5) in mat4 in_M; layout(location=9) in float in_rnd;
#endif
uniform mat4 VP; uniform float clipY;
out vec3 vW; out vec3 vN; out vec3 vTP; out vec3 vTN; out vec2 vUV; flat out float vMat; out float vAO;
out float gl_ClipDistance[1];
void main(){
#ifdef SKINNED
  mat4 M = B[in_bones.x]*in_w.x + B[in_bones.y]*in_w.y + B[in_bones.z]*in_w.z + B[in_bones.w]*in_w.w;
  float rnd = 0.0;
#else
  mat4 M = in_M; float rnd = in_rnd;
#endif
  vec4 w = M*vec4(in_pos,1.0); vW=w.xyz; vN=mat3(M)*in_nrm; vUV=in_uv+rnd*vec2(3.7,9.1); vMat=in_mat; vAO=in_ao;
  if(in_mat<1.5 || in_mat==7.0){ vTP=w.xyz; vTN=vN; } else { vTP=in_pos+rnd*vec3(7.3,3.1,5.7); vTN=in_nrm; }
  if(in_uv==vec2(0.0)) vUV=vec2(0.0);
  gl_Position=VP*w; gl_ClipDistance[0]=w.y-clipY;
}'''
OCT = '''
vec2 octE(vec3 n){ n/=abs(n.x)+abs(n.y)+abs(n.z); vec2 e=n.xy; if(n.z<0.0) e=(1.0-abs(n.yx))*vec2(n.x>=0.?1.:-1.,n.y>=0.?1.:-1.); return e; }
vec3 octD(vec2 e){ vec3 n=vec3(e,1.0-abs(e.x)-abs(e.y)); if(n.z<0.0) n.xy=(1.0-abs(n.yx))*vec2(n.x>=0.?1.:-1.,n.y>=0.?1.:-1.); return normalize(n); }
'''
GBUF_FS = HEAD + OCT + '''
in vec3 vW; in vec3 vN; in vec3 vTP; in vec3 vTN; in vec2 vUV; flat in float vMat; in float vAO;
layout(location=0) out vec4 g0; layout(location=1) out vec4 g1; layout(location=2) out vec4 g2;
uniform float flipFace;
void main(){
  vec3 N=normalize(vN), TN=normalize(vTN);
  if((gl_FrontFacing?1.0:-1.0)*flipFace<0.0){ N=-N; TN=-TN; }
  vec3 dx=dFdx(vW), dy=dFdy(vW);
  float fp=max(min(length(dx),length(dy)), 0.35*max(length(dx),length(dy)));
  g0=vec4(vTP, floor(vMat+0.5)+clamp(vAO,0.0,1.0)*0.98);
  g1=vec4(N, log2(max(fp,1e-5)));
  g2=vec4(vUV, octE(TN));
}'''
DEPTH_FS = HEAD + 'void main(){}'

GLASS_VS = HEAD + '''
in vec3 in_pos; in vec2 in_uv; in float in_layer; uniform mat4 VP; uniform float clipY; out vec2 uv; flat out float layer; out vec3 W; out float gl_ClipDistance[1];
void main(){ uv=in_uv; layer=in_layer; W=in_pos; gl_Position=VP*vec4(in_pos,1); gl_ClipDistance[0]=in_pos.y-clipY; }'''
GLASS_GBUF_FS = HEAD + '''
in vec2 uv; flat in float layer; in vec3 W; layout(location=0) out vec4 g0; layout(location=1) out vec4 g1; layout(location=2) out vec4 g2;
void main(){ vec3 dx=dFdx(W), dy=dFdy(W); float fp=max(length(dx),length(dy));
 g0=vec4(uv,layer,20.98); g1=vec4(normalize(cross(dx,dy)),log2(max(fp,1e-5))); g2=vec4(length(vec2(dFdx(uv).x,dFdy(uv).x)),length(vec2(dFdx(uv).y,dFdy(uv).y)),0,0); }'''
GLASS_GOBO_FS = HEAD + '''
in vec2 uv; flat in float layer; in vec3 W; uniform sampler2DArray glassTex; out vec4 o;
void main(){ vec4 g=texture(glassTex,vec3(uv,layer)); o=vec4(g.rgb*g.a,1.0); }'''

QUAD_VS = HEAD + 'out vec2 uv; void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); uv=p; gl_Position=vec4(p*2.0-1.0,0.0,1.0); }'

# ------------------------------------------------------------------ shared lighting library
COMMON = '''
uniform vec3 eye; uniform mat3 camR; uniform vec4 projK;   // projK: P00,P11,P02,P12
uniform vec2 depthK;                                        // P22, P23
uniform mat4 moonVP; uniform vec3 moonDir; uniform vec3 moonE; uniform vec3 skyL;
uniform sampler2DShadow moonDepth; uniform sampler2D moonGobo; uniform sampler2DShadow moonDyn; uniform mat4 moonDynVP;
uniform sampler2DShadow lampDepth; uniform vec3 lampPos; uniform vec3 lampI; uniform vec2 lampZ; uniform float lampSoft;
uniform sampler3D shR, shG, shB; uniform vec3 shLo, shHi; uniform float giGain;
uniform sampler3D noise3; uniform float time; uniform float seed;
uniform vec4 fogK;      // extinction base, mist strength, mist height, noise amount
uniform vec3 bounceK;   // lamp bounce strength (rgb)
const float PI=3.14159265;
float hash12(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float ign(vec2 p){ return fract(52.9829189*fract(dot(p,vec2(0.06711056,0.00583715)))); }
float R1(float n){ return fract(n*0.61803398875); }
float viewDepth(float d){ return depthK.y/((d*2.0-1.0)+depthK.x); }              // positive distance along the view axis
vec3 pixRay(vec2 ndc){ return camR*vec3((ndc.x+projK.z)/projK.x,(ndc.y+projK.w)/projK.y,-1.0); } // unit view depth
vec3 worldAt(vec2 uv,float d){ return eye+pixRay(uv*2.0-1.0)*viewDepth(d); }

// moonlight that came through the stained glass: colour of the gobo * interior shadowing
vec3 moonAt(vec3 p,float lod,vec2 jit){
  vec4 c=moonVP*vec4(p,1.0); vec3 s=c.xyz*0.5+0.5; if(any(lessThan(s,vec3(0)))||any(greaterThan(s,vec3(1)))) return vec3(0);
  vec3 g=textureLod(moonGobo,s.xy+jit*0.6,lod).rgb;
  if(max(g.r,max(g.g,g.b))<0.002) return vec3(0);
  float v=textureLod(moonDepth,vec3(s.xy+jit,s.z-0.0004),0.0);
  vec4 d=moonDynVP*vec4(p,1.0); vec3 e=d.xyz*0.5+0.5;
  if(all(greaterThan(e,vec3(0.002)))&&all(lessThan(e,vec3(0.998)))) v*=textureLod(moonDyn,vec3(e.xy,e.z-0.0015),0.0);
  return g*v;
}
// lantern cube shadow stored as a 3x2 atlas
float lampVis(vec3 p,vec2 j){
  vec3 d=p-lampPos, a=abs(d); float m; vec2 uv; vec2 cell;
  if(a.x>=a.y&&a.x>=a.z){ m=a.x; if(d.x>0.){uv=vec2(-d.z,-d.y);cell=vec2(0,0);} else {uv=vec2(d.z,-d.y);cell=vec2(1,0);} }
  else if(a.y>=a.z){ m=a.y; if(d.y>0.){uv=vec2(d.x,d.z);cell=vec2(2,0);} else {uv=vec2(d.x,-d.z);cell=vec2(0,1);} }
  else { m=a.z; if(d.z>0.){uv=vec2(d.x,-d.y);cell=vec2(1,1);} else {uv=vec2(-d.x,-d.y);cell=vec2(2,1);} }
  if(m<lampZ.x*1.05) return 1.0; if(m>lampZ.y) return 0.0;
  float n=lampZ.x,f=lampZ.y; float bm=m*0.994-0.006; float z=((f+n)/(f-n)-2.0*f*n/((f-n)*bm))*0.5+0.5;
  uv=uv/m+j*lampSoft; uv=clamp(uv,-0.996,0.996);
  return textureLod(lampDepth,vec3((cell+uv*0.5+0.5)/vec2(3,2),z),0.0);
}
// The flame is a few times wider than the cage wires around it: soften everything within 11 cm of it by its real
// width (n taps) and keep crisp shadows for whatever lies further out.
float lampVisW(vec3 p,vec2 j,float h,int n){
  vec3 d=p-lampPos; float m=max(abs(d.x),max(abs(d.y),abs(d.z))); if(m<0.115) return lampVis(p,j);
  vec3 pc=lampPos+d*(0.11/m); float cg=0.0,fl=0.0; bool open=lampVis(pc,vec2(0))>0.5;
  for(int i=0;i<n;i++){ float r=sqrt((float(i)+fract(h*7.31))/float(n))*0.16/lampSoft, a=float(i)*2.39996+h*6.2831853; vec2 w=vec2(cos(a),sin(a))*r; float c=lampVis(pc,w); cg+=c; if(!open&&c>0.0) fl+=min(lampVis(p,w),c); }
  return open? cg/float(n)*lampVis(p,j) : fl/float(n);
}
vec4 shBasis(vec3 n){ return vec4(0.282095,0.488603*n); }
vec3 giIrr(vec3 p,vec3 n){ vec3 t=(p-shLo)/(shHi-shLo); vec4 b=shBasis(n)*vec4(3.141593,2.094395,2.094395,2.094395);
  return max(vec3(dot(textureLod(shR,t,0.0),b),dot(textureLod(shG,t,0.0),b),dot(textureLod(shB,t,0.0),b)),vec3(0))*giGain; }
vec3 giRad(vec3 p,vec3 n){ vec3 t=(p-shLo)/(shHi-shLo); vec4 b=shBasis(n);
  return max(vec3(dot(textureLod(shR,t,0.0),b),dot(textureLod(shG,t,0.0),b),dot(textureLod(shB,t,0.0),b)),vec3(0))*giGain; }
float fogDen(vec3 p){
  float n=textureLod(noise3,p*vec3(0.055,0.09,0.055)+vec3(time*0.006,time*0.002,time*0.004),0.0).r;
  float n2=textureLod(noise3,p*vec3(0.21,0.35,0.21)+vec3(-time*0.012,time*0.006,time*0.01),0.0).g;
  float m=exp(-max(p.y,0.0)/fogK.z);
  float d=mix(1.0,0.25+1.5*n,fogK.w)+fogK.y*m*smoothstep(0.35,0.75,n2*0.6+n*0.5);
  return fogK.x*d;
}
float hg(float c,float g){ float g2=g*g; return (1.0-g2)/(4.0*PI*pow(1.0+g2-2.0*g*c,1.5)); }
'''

# ------------------------------------------------------------------ material evaluation + surface lighting (full screen)
SHADE_FS = HEAD + OCT + COMMON + '''
in vec2 uv; layout(location=0) out vec4 oC;
uniform sampler2D G0,G1,G2,GD; uniform vec2 res; uniform int mirror;
uniform sampler2DArray texA2,texN2,texA1,texN1,glassTex; uniform float entGlow; uniform vec3 entKeyDir, entKeyCol; uniform float entCut; uniform float entLamp; uniform vec3 kickE; uniform vec3 glassGain; uniform mat4 VPm;
struct Mat{ vec3 alb; vec3 n; float rough; float metal; float cav; float wet; float sss; float f0; };
vec3 srgb(vec3 c){ return c*c*(0.3*c+0.7); }
// triplanar fetch: returns object space perturbed normal, colour, roughness, cavity
void tri(sampler2DArray A,sampler2DArray Nn,float layer,float size,float texN,vec3 p,vec3 n,float fp,float bump,out vec3 alb,out vec3 no,out vec2 rh){
  vec3 w=pow(abs(n),vec3(5.0)); w/=w.x+w.y+w.z; float lod=max(fp+log2(texN/size),0.0);
  vec3 q=p/size; alb=vec3(0); vec3 d=vec3(0); rh=vec2(0);
  if(w.x>0.03){ vec2 t=vec2(q.z,q.y); vec4 a=textureLod(Nn,vec3(t,layer),lod); alb+=w.x*srgb(textureLod(A,vec3(t,layer),lod).rgb); vec2 b=a.xy*2.0-1.0; d+=w.x*vec3(0,b.y,b.x); rh+=w.x*a.zw; }
  if(w.y>0.03){ vec2 t=vec2(q.x,q.z)+0.37; vec4 a=textureLod(Nn,vec3(t,layer),lod); alb+=w.y*srgb(textureLod(A,vec3(t,layer),lod).rgb); vec2 b=a.xy*2.0-1.0; d+=w.y*vec3(b.x,0,b.y); rh+=w.y*a.zw; }
  if(w.z>0.03){ vec2 t=vec2(q.x,q.y)+0.71; vec4 a=textureLod(Nn,vec3(t,layer),lod); alb+=w.z*srgb(textureLod(A,vec3(t,layer),lod).rgb); vec2 b=a.xy*2.0-1.0; d+=w.z*vec3(b.x,b.y,0); rh+=w.z*a.zw; }
  float s=dot(w,vec3(greaterThan(w,vec3(0.03)))); alb/=s; d/=s; rh/=s; no=normalize(n+d*bump);
}
vec4 grime(vec3 p,vec3 n,float fp){ vec2 t=abs(n.x)>abs(n.z)?vec2(p.z,p.y):vec2(p.x,p.y); if(abs(n.y)>0.75) t=p.xz; return textureLod(texN1,vec3(t/3.1,4.0),max(fp+log2(1024.0/3.1),0.0)); }
vec3 rotTo(vec3 v,vec3 a,vec3 b){ vec3 c=cross(a,b); float d=dot(a,b); if(d>0.9999) return v; if(d<-0.999) return -v; return v*d+cross(c,v)+c*dot(c,v)/(1.0+d); }
float ggx(float nh,float a){ float a2=a*a; float d=nh*nh*(a2-1.0)+1.0; return a2/(PI*d*d); }
float vis(float nv,float nl,float a){ float k=a*0.5+0.0001; return 0.25/((nv*(1.0-k)+k)*(nl*(1.0-k)+k)); }
vec3 surf(Mat m,vec3 V,vec3 L,vec3 E){           // E = irradiance at normal incidence
  float nl0=dot(m.n,L); float nl=max(nl0,0.0), nv=max(dot(m.n,V),0.02);
  vec3 dif=m.alb*(1.0-m.metal)/PI*nl;
  if(m.sss>0.0){ vec3 wr=vec3(0.42,0.20,0.14)*m.sss; vec3 w=max((vec3(nl0)+wr)/(1.0+wr),0.0); dif=m.alb/PI*w*w; }
  vec3 H=normalize(L+V); float nh=max(dot(m.n,H),0.0), vh=max(dot(V,H),0.0); float a=m.rough*m.rough;
  vec3 F0=mix(vec3(m.f0),m.alb*1.6,m.metal); vec3 F=F0+(1.0-F0)*pow(1.0-vh,5.0);
  vec3 sp=F*ggx(nh,a)*vis(nv,nl,a)*nl;
  float aw=0.022; float Fw=(0.02+0.98*pow(1.0-vh,5.0))*m.wet; sp+=Fw*ggx(nh,aw)*vis(nv,nl,aw)*nl*0.55; sp=min(sp,vec3(60.0));
  return (dif+sp)*E;
}
void main(){
  ivec2 ip=ivec2(gl_FragCoord.xy); float d=texelFetch(GD,ip,0).r; vec3 ray=pixRay(uv*2.0-1.0);
  if(d>=1.0){ oC=vec4(0,0,0,1e4); return; }
  float z=viewDepth(d); vec3 P=eye+ray*z; vec4 a0=texelFetch(G0,ip,0), a1=texelFetch(G1,ip,0), a2=texelFetch(G2,ip,0);
  float id=floor(a0.w), ao=(a0.w-id)/0.98; vec3 N=normalize(a1.xyz); float fp=a1.w; vec3 V=normalize(eye-P);
  float dist=length(eye-P);
  if(mirror==0&&P.y<-0.02&&(-P.y)/max(eye.y-P.y,1e-3)*dist>1.15){ oC=vec4(0,0,0,dist); return; }   // more than a metre of black water in front: invisible
  if(id==20.0){ // stained glass seen from inside: transmits the moonlit night
    float lod=log2(max(a2.x*1024.0,a2.y*2048.0)+1e-6); vec4 g=textureLod(glassTex,a0.xyz,max(lod,0.0));
    float c=max(dot(-V,moonDir),0.0); vec3 sky=skyL*(0.55+1.4*pow(c,3.0)+9.0*pow(c,24.0)+0.25*clamp(-V.y,0.,1.));
    oC=vec4(srgb(g.rgb)*g.a*sky*glassGain,dist); return; }
  vec3 TN=octD(a2.zw), TP=a0.xyz; Mat m; m.metal=0.0; m.wet=0.0; m.sss=0.0; m.f0=0.04; vec2 rh; vec3 no; float bump=1.0;
  vec4 gr=grime(P,N,fp);
  float wl=0.32+0.5*(gr.r-0.5)+0.10*(gr.g-0.5);                                  // how far damp climbs above the water
  float damp=1.0-smoothstep(wl*0.35,wl+0.25,P.y);
  if(id<1.5||id==7.0){                                                         // stone
    float ly=id==0.0?0.0:1.0, sz=id==0.0?2.4:1.2; if(id==7.0){ly=0.0;}
    tri(texA2,texN2,ly,sz,2048.0,TP,TN,fp,1.15,m.alb,no,rh);
    float big=textureLod(noise3,P*0.031+0.2,0.0).b;
    m.alb*=mix(0.55,1.12,smoothstep(0.25,0.75,big*0.6+gr.r*0.4));
    float streak=smoothstep(0.45,0.85,gr.g)*(1.0-abs(N.y)); m.alb*=mix(vec3(1),vec3(0.42,0.44,0.43),streak*0.75);        // water staining
    m.alb=mix(m.alb,vec3(0.42,0.42,0.38),smoothstep(0.66,0.9,gr.a*gr.r*1.7)*0.25*(1.0-streak));                           // mineral bloom
    float moss=smoothstep(0.50,0.72,gr.b+0.22*(1.0-rh.y)+0.25*max(N.y,0.0))*smoothstep(2.6,0.15,P.y+0.8*big); m.alb=mix(m.alb,vec3(0.020,0.030,0.012)*(0.6+gr.a),moss*0.85);
    m.rough=clamp(rh.x+moss*0.2,0.3,1.0); m.wet=max(streak*0.55*smoothstep(0.3,0.7,gr.r),damp)*(1.0-moss*0.6); 
  } else if(id==2.0||id==8.0){                                                 // old wood / debris
    vec2 w=a2.xy; float lod=max(fp+log2(1024.0),0.0); if(dot(w,w)==0.0) w=TP.xy+TP.z*vec2(0.3,1.0);
    vec4 nr=textureLod(texN1,vec3(w,0),lod); m.alb=srgb(textureLod(texA1,vec3(w,0),lod).rgb)*(0.7+0.6*gr.r); rh=nr.zw; vec2 b=nr.xy*2.0-1.0;
    vec3 T=normalize(abs(TN.y)<0.9?cross(vec3(0,1,0),TN):vec3(1,0,0)); vec3 Bt=cross(TN,T); no=normalize(TN+0.9*(T*b.x+Bt*b.y));
    m.rough=clamp(rh.x,0.35,1.0); m.wet=max(damp,0.35*smoothstep(0.4,0.8,gr.r)); m.alb*=mix(1.0,0.75,smoothstep(0.5,0.9,gr.g));
  } else if(id==3.0||id==4.0||id==15.0){                                       // metals
    tri(texA1,texN1,1.0,0.3,1024.0,TP,TN,fp,0.8,m.alb,no,rh); m.metal=0.75; m.rough=clamp(rh.x,0.28,0.95);
    if(id==4.0){ m.alb=mix(m.alb,vec3(0.30,0.20,0.075),0.55); m.metal=0.9; m.rough*=0.8; }
    if(id==15.0){ m.alb=m.alb*1.5+vec3(0.02,0.015,0.01); m.rough*=0.75; m.wet=0.5; }
  } else if(id==5.0){ m.alb=vec3(0.42,0.38,0.30)*(0.6+0.5*gr.r); no=TN; m.rough=0.45; m.sss=0.5; rh=vec2(1);
  } else if(id==6.0||id==10.0||id==11.0){                                      // cloth
    tri(texA1,texN1,2.0,id==10.0?0.17:0.15,1024.0,TP,TN,fp,0.85,m.alb,no,rh);
    if(id==6.0) m.alb=m.alb*3.0*vec3(1.0,0.8,0.7); if(id==11.0) m.alb*=0.7;
    float soak=id==6.0?0.4:clamp(1.15-(P.y+0.05)/1.0,0.25,1.0); m.rough=mix(rh.x,0.55,soak*0.5); m.alb*=mix(0.85,0.5,soak); m.wet=soak*soak*(0.03+0.20*smoothstep(0.35,0.80,gr.r)*smoothstep(0.35,0.8,rh.y)); m.rough=max(m.rough,0.62); m.f0=0.022;
  } else if(id==12.0){ tri(texA1,texN1,2.0,0.4,1024.0,TP,TN,fp,0.5,m.alb,no,rh); m.alb=vec3(0.018,0.013,0.010); m.rough=0.4; m.wet=0.8;
  } else if(id==13.0||id==14.0){                                               // skin
    tri(texA1,texN1,3.0,0.25,1024.0,TP,TN,fp,id==14.0?1.5:0.4,m.alb,no,rh);
    if(id==13.0){ m.alb*=vec3(0.85,0.60,0.48); m.sss=0.9; } else { vec3 q=TP*9.0; float mo=textureLod(noise3,TP*vec3(0.9,0.5,0.9),0.0).r; float v1=textureLod(noise3,TP*vec3(5.0,2.6,5.0)+0.3,0.0).g, v2=textureLod(noise3,TP*vec3(17.0,11.0,17.0),0.0).b; float vein=1.0-smoothstep(0.0,0.045,abs(v1-0.5)); m.alb*=mix(vec3(0.62,0.66,0.72),vec3(1.0,0.99,0.96),smoothstep(0.3,0.7,mo))*mix(vec3(0.50,0.52,0.60),vec3(1.05),smoothstep(0.32,0.62,v1*0.55+v2*0.45))*mix(vec3(1.0),vec3(0.60,0.68,0.86),vein*0.55)*vec3(0.92,0.98,1.06)*mix(vec3(0.35,0.30,0.36),vec3(1.0),smoothstep(0.10,0.75,ao)); m.sss=0.45; }
    m.rough=clamp(rh.x,0.3,0.7); m.wet=id==14.0?0.55:0.3;
  } else if(id==18.0){ m.alb=vec3(0.003); no=TN; m.rough=1.0; m.f0=0.0; rh=vec2(1);
  } else if(id==19.0){ m.alb=vec3(0.0); no=TN; m.rough=0.12; m.f0=0.03; m.wet=1.0; rh=vec2(1);
  } else { m.alb=vec3(0.05); no=TN; m.rough=0.6; rh=vec2(1); }
  m.cav=mix(0.55,1.0,smoothstep(0.15,0.6,rh.y)); m.n=normalize(rotTo(no,TN,N));
  if(dot(m.n,V)<0.0) m.n=normalize(m.n-1.02*dot(m.n,V)*V);
  float under=max(-P.y,0.0); m.wet*=step(under,0.0);
  m.alb*=mix(1.0,0.5,max(m.wet,damp)*float(id!=14.0)*float(id!=10.0)); m.rough=mix(m.rough,min(m.rough,0.45),m.wet*0.7);
  // screen space ambient occlusion
  float h=ign(gl_FragCoord.xy+seed*7.13); float h2=hash12(gl_FragCoord.xy+seed*19.7); float occ=0.0; float R=mirror==1?0.6:0.45;
  int NS=mirror==1?3:6; for(int i=0;i<NS;i++){ float fi=(float(i)+h)/float(NS); float ph=6.2831853*(fract(h2+float(i)*0.61803)); float rr=sqrt(fi);
    vec3 s=vec3(cos(ph)*rr,sin(ph)*rr,sqrt(1.0-fi)); vec3 up=abs(N.y)<0.9?vec3(0,1,0):vec3(1,0,0); vec3 tx=normalize(cross(up,N)); s=tx*s.x+cross(N,tx)*s.y+N*s.z;
    vec3 q=P+N*0.01+s*R*(0.15+0.85*R1(float(i)+h2*13.0)); vec4 c=VPm*vec4(q,1.0); vec2 su=c.xy/c.w*0.5+0.5; float sd=viewDepth(textureLod(GD,su,0.0).r); float dz=c.w-sd; occ+=step(0.012+0.002*z,dz)*smoothstep(R*2.0,R*0.7,dz); }
  occ=1.0-occ/float(NS); float AO=ao*mix(1.0,occ,0.85)*m.cav;
  // ---- light
  vec3 C=vec3(0); float glod=clamp(log2(1.0+dist*0.04),0.0,3.0);
  vec2 dj=vec2(h-0.5,h2-0.5);
  float nlm=dot(N,moonDir);
  if(nlm>-0.4){ vec3 mo=moonAt(P+N*0.03,1.2,dj*0.0022); if(mo.r+mo.g+mo.b>0.0){ if(id==14.0) mo*=entCut; C+=surf(m,V,moonDir,mo*moonE*exp(-under*4.0)); } }
  vec3 Lv=lampPos-P; float l2=dot(Lv,Lv); float ld=sqrt(l2); vec3 L=Lv/ld;
  if(ld<lampZ.y&&lampI.r>0.0&&dot(N,L)>-0.35){ float w=1.0-smoothstep(lampZ.y*0.7,lampZ.y,ld); float a=6.2831853*h; float v=lampVisW(P+N*(0.004+0.004*ld),vec2(cos(a),sin(a))*sqrt(h2),h,5);
    if(id==15.0) v=max(v,0.25); if(id==13.0) v*=mix(0.25,1.0,smoothstep(0.1,0.8,ao)); if(id==14.0||id==18.0) v*=smoothstep(0.03,0.45,ao)*entLamp;
    if(v>0.0) C+=surf(m,V,L,lampI/(l2+0.004)*v*w*exp(-under*5.0*vec3(1.0,0.8,0.8))); }
  if(kickE.b>0.0&&(id==10.0||id==11.0||id==12.0||id==15.0)&&under<=0.0){          // cold kicker: moonlit haze behind the walker catching wet cloth edges
    vec4 q4=moonDynVP*vec4(P+N*0.02,1.0); vec3 e=q4.xyz*0.5+0.5; float kv=textureLod(moonDyn,vec3(e.xy+dj*0.02,e.z-0.003),0.0)*ao; float nv=max(dot(m.n,V),0.0);
    C+=surf(m,V,moonDir,kickE*kv)+kickE*kv*0.055*pow(1.0-nv,2.5)*clamp(dot(m.n,moonDir)+0.35,0.0,1.0); }
  vec3 irr=giIrr(P+N*0.25,m.n);
  vec3 bn=bounceK*lampI.r*(0.5+0.5*dot(m.n,normalize(Lv+vec3(0,-1.2,0))))/(l2*1.0+3.0);                              // light returned by nearby pews, water and stone
  C+=(irr+bn)*m.alb*(1.0-m.metal*0.7)/PI*AO*exp(-under*3.0);
  // environment sheen on wet / glossy surfaces
  vec3 Rr=reflect(-V,m.n); float fr=pow(1.0-max(dot(m.n,V),0.0),5.0); vec3 er=giRad(P+N*0.25,Rr);
  vec3 F0=mix(vec3(m.f0),m.alb*1.6,m.metal); C+=er*((F0+(1.0-F0)*fr*0.6*(1.0-m.rough))+m.wet*(0.02+0.65*fr))*AO*step(under,0.0);
  if(id==14.0){ float k=max(dot(m.n,entKeyDir),0.0); C+=m.alb/PI*entKeyCol*(k*0.85+0.15*max(dot(m.n,-V)*-1.0,0.0))*ao*m.cav; float rf=pow(1.0-max(dot(m.n,V),0.0),3.0); C+=entKeyCol*0.05*rf*k; }
  if(id==19.0){ // clear water droplet: dark body, bright refracted caustic opposite the light, thin fresnel rim
    float nv=max(dot(m.n,V),0.0); float ca=pow(max(dot(-L,m.n)*0.5+0.5,0.0),10.0); vec3 Rf=refract(-V,m.n,0.75); vec3 bg=giRad(P,Rf); 
    C=lampI/(l2+0.03)*(0.05*ca+0.9*pow(max(dot(reflect(-V,m.n),L),0.0),90.0)*(0.05+0.5*pow(1.0-nv,4.0))+0.012*pow(1.0-nv,2.0))+bg*0.7+er*0.6*pow(1.0-nv,4.0); }
  if(id==5.0||id==6.0){ C+=m.alb*moonE*0.0; }
  if(!(C.r<1e5)||!(C.g<1e5)||!(C.b<1e5)||!(C.r>=0.0)||!(C.g>=0.0)||!(C.b>=0.0)) C=vec3(0); oC=vec4(min(C,vec3(400.0)),dist);
}'''

# ------------------------------------------------------------------ participating media (half resolution)
FOG_FS = HEAD + COMMON + '''
in vec2 uv; layout(location=0) out vec4 oC; uniform sampler2D GD; uniform int mirror; uniform int steps; uniform float maxDist; uniform float lampFog; uniform vec2 res;
vec3 fold(vec3 p){ return mirror==1? vec3(p.x,abs(p.y),p.z):p; }
void main(){
  vec3 ray=pixRay(uv*2.0-1.0); float rl=length(ray); vec3 D=ray/rl; float d=textureLod(GD,uv,0.0).r; float tm=d>=1.0?maxDist:min(viewDepth(d)*rl,maxDist);
  if(mirror==0 && D.y<-1e-4){ tm=min(tm,(0.0-eye.y)/D.y); }
  float h=fract(ign(gl_FragCoord.xy)+seed*0.61803398875); float h2=fract(hash12(gl_FragCoord.xy+3.3)+seed*0.7548776);
  vec3 S=vec3(0); float T=1.0; float t0=0.0; float n=float(steps);
  float cm=dot(D,moonDir); float ph=0.72*hg(cm,0.62)+0.28*hg(cm,0.0);
  float k=4.0; float kk=exp2(k)-1.0; vec3 amb=vec3(0);
  for(int i=0;i<steps;i++){ float t1=tm*(exp2(k*(float(i)+1.0)/n)-1.0)/kk; float t=mix(t0,t1,h); float dt=t1-t0; vec3 p=fold(eye+D*t); float s=fogDen(p);
    if((i&1)==0) amb=giRad(p,-D)*0.9; vec3 J=moonAt(p,2.0,vec2(h2-0.5,h-0.5)*0.003)*moonE*ph + amb;
    float tr=exp(-s*dt); S+=J*(1.0-tr)*T; T*=tr; t0=t1; }
  // lantern in-scattering: equi-angular sampling around the flame
  if(lampI.r>0.0){ vec3 LO=lampPos; if(mirror==1) LO=lampPos; 
    for(int side=0;side<(mirror==1?2:1);side++){ vec3 lp=LO; float a0=0.0,a1=tm; 
      if(mirror==1){ float tw=D.y>1e-4? clamp(-eye.y/D.y,0.0,tm):tm; if(side==0){ a1=tw; lp.y=-lp.y; } else a0=tw; }
      if(a1<=a0+1e-3) continue; float delta=dot(lp-eye,D); float DD=length(eye+delta*D-lp)+0.03; float thA=atan(a0-delta,DD), thB=atan(a1-delta,DD); int NL=5;
      for(int i=0;i<NL;i++){ float xi=(float(i)+h2)/float(NL); float tt=DD*tan(mix(thA,thB,xi)); float pdf=DD/((thB-thA)*(DD*DD+tt*tt)); float t=delta+tt; vec3 p=eye+D*t; vec3 pr=fold(p); vec3 Lv=lampPos-pr; float l2=dot(Lv,Lv);
        float s=fogDen(pr); float v=lampVisW(pr,vec2(h-0.5,h2-0.5),fract(h+float(i)*0.618034),4); float c=dot(D,normalize(p-lp)*-1.0); vec3 e=lampI/(l2+0.02)*v*(0.7*hg(c,0.55)+0.3*hg(c,0.0));
        S+=e*s*lampFog*exp(-fogK.x*1.2*t)/pdf/float(NL)*(1.0-smoothstep(lampZ.y*0.6,lampZ.y,sqrt(l2))); } } }
  if(!(S.r<1e4)||!(S.g<1e4)||!(S.b<1e4)) S=vec3(0); oC=vec4(min(S,vec3(40.0)),T);
}'''

# edge-aware a-trous smoothing of the low resolution fog buffer
FBLUR_FS = HEAD + COMMON + '''
in vec2 uv; layout(location=0) out vec4 oC; uniform sampler2D FOG,GD; uniform vec2 fres; uniform float spacing;
void main(){ float z=viewDepth(textureLod(GD,uv,0.0).r); vec4 s=vec4(0); float w=0.0; const float K[3]=float[3](0.375,0.25,0.0625);
 for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){ vec2 q=uv+vec2(i,j)*spacing/fres; float zz=viewDepth(textureLod(GD,q,0.0).r); float k=K[abs(i)]*K[abs(j)]/(0.02+abs(zz-z)/z); s+=k*textureLod(FOG,q,0.0); w+=k; } oC=s/w; }'''

# combine surface + fog with depth-aware upsampling
COMBINE_FS = HEAD + COMMON + '''
in vec2 uv; layout(location=0) out vec4 oC; uniform sampler2D C0,FOG,GD; uniform vec2 fres;
void main(){ vec4 c=textureLod(C0,uv,0.0); float z=viewDepth(textureLod(GD,uv,0.0).r); vec2 p=uv*fres; ivec2 b=ivec2(floor(p)); vec4 s=vec4(0); float w=0.0;
 for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){ ivec2 q=clamp(b+ivec2(i,j),ivec2(0),ivec2(fres)-1); vec2 cq=vec2(q)+0.5; float zz=viewDepth(textureLod(GD,cq/fres,0.0).r); vec2 d=p-cq; float k=exp(-dot(d,d)*1.3)/(2e-3+abs(zz-z)/z); s+=k*texelFetch(FOG,q,0); w+=k; }
 s/=w; oC=vec4(c.rgb*s.a+s.rgb, c.a); }'''

# ------------------------------------------------------------------ water surface
WATER_FS = HEAD + COMMON + '''
in vec2 uv; layout(location=0) out vec4 oC;
uniform sampler2D C0;      // lit opaque colour without fog (a = distance)
uniform sampler2D CF;      // lit opaque colour with fog
uniform sampler2D FOG;     // main view fog (rgb inscatter, a transmittance) up to the water plane
uniform sampler2D GD; uniform sampler2D MC; uniform sampler2D MD; uniform mat4 mVP; uniform mat4 VPm;
uniform sampler2D simT; uniform vec4 simK;  // x0,z0,1/extentx,1/extentz
uniform sampler2D ambT; uniform float ambS; uniform float ambGain; uniform sampler2D ambT2; uniform vec3 murk; uniform float refGain; uniform float pxAng;
uniform sampler2DArray texN1;
vec3 waveS(vec2 p,float fp){    // slope x, slope z, height
  vec2 s=(p-simK.xy)*simK.zw; float e=0.0; vec3 r=vec3(0);
  if(all(greaterThan(s,vec2(0.0)))&&all(lessThan(s,vec2(1.0)))){ vec2 q=min(s,1.0-s); e=smoothstep(0.0,0.06,min(q.x,q.y)); float l=max(log2(fp*simK.z*float(textureSize(simT,0).x)),0.0); r+=e*textureLod(simT,s,l).xyz; }
  float l=max(log2(fp/ambS*512.0),0.0); vec3 a=textureLod(ambT,p/ambS,l).xyz; vec2 p2=vec2(0.819*p.x-0.574*p.y,0.574*p.x+0.819*p.y)*0.61+1.7; vec3 b=textureLod(ambT,p2/ambS,max(l-0.7,0.0)).xyz;
  b.xy=vec2(0.819*b.x+0.574*b.y,-0.574*b.x+0.819*b.y); r+=(a+vec3(b.xy*0.61,b.z)*0.9)*ambGain; return r; }
void main(){
  ivec2 ip=ivec2(gl_FragCoord.xy); vec3 ray=pixRay(uv*2.0-1.0); vec4 cf=texelFetch(CF,ip,0); oC=cf; float d=texelFetch(GD,ip,0).r; float zo=viewDepth(d); if(d>=1.0) zo=1e5;
  if(ray.y>-1e-5) return; float zw=-eye.y/ray.y; if(zw>400.0) return;
  float fp0=zw*pxAng; for(int i=0;i<3;i++){ vec2 q=(eye+ray*zw).xz; float hh=waveS(q,max(fp0,0.004)).z; zw=mix(zw,(hh-eye.y)/ray.y,0.8); }
  if(zw>=zo||zw<=0.0) return;
  vec3 P=eye+ray*zw; float dist=length(P-eye); vec3 V=-normalize(ray); float gz=max(V.y,0.02); float fp=zw*pxAng*sqrt(1.0/gz)*0.75; vec3 w=waveS(P.xz,fp); 
  vec3 N=normalize(vec3(-w.x,1.0,-w.y)); if(dot(N,V)<0.02) N=normalize(N+V*(0.02-dot(N,V)));
  float nv=max(dot(N,V),0.0); float F=0.02+0.98*pow(1.0-nv,5.0); 
  // --- reflection: march the mirrored view
  vec3 R=reflect(-V,N); if(R.y<0.015){ R.y=0.015; R=normalize(R);} vec3 o=vec3(P.x,max(P.y,0.0),P.z); float s=0.06, sp=0.0; vec2 hu=vec2(-1); bool hit=false; float jj=0.8+0.4*fract(ign(gl_FragCoord.xy)+seed*0.618);
  s*=jj; for(int i=0;i<15;i++){ vec4 c=mVP*vec4(o+R*s,1.0); if(c.w<=0.0) break; vec2 q=c.xy/c.w*0.5+0.5; if(any(lessThan(q,vec2(0.001)))||any(greaterThan(q,vec2(0.999)))) { hu=clamp(q,0.002,0.998); break; }
    float md=viewDepth(textureLod(MD,q,0.0).r); if(c.w>md){ float lo=sp,hi=s; for(int k=0;k<4;k++){ float m=0.5*(lo+hi); vec4 e=mVP*vec4(o+R*m,1.0); vec2 eq=e.xy/e.w*0.5+0.5; if(e.w>viewDepth(textureLod(MD,eq,0.0).r)) hi=m; else lo=m; hu=eq; } hit=true; break; }
    hu=q; sp=s; s*=1.62; }
  vec3 rc=textureLod(MC,hu,0.0).rgb;
  // --- body: what is under the surface, seen through dark water
  vec2 off=N.xz*0.10/max(zw,0.6); vec2 ru=uv+vec2(dot(camR[0],vec3(off.x,0,off.y)),dot(camR[1],vec3(off.x,0,off.y)))*2.0; ru=clamp(ru,0.001,0.999);
  float zr=viewDepth(textureLod(GD,ru,0.0).r); if(zr<zw) { ru=uv; zr=zo; } float path=(min(zr,1e3)-zw)*length(ray); vec3 body=textureLod(C0,ru,0.0).rgb*exp(-murk*path*1.0);
  float lit=0.0; vec3 Lv=lampPos-P; float l2=dot(Lv,Lv); float ld=sqrt(l2); vec3 L=Lv/ld; float a=6.2831853*hash12(gl_FragCoord.xy+seed); float lv=0.0; if(ld<lampZ.y&&lampI.r>0.0) lv=lampVisW(P+vec3(0,0.01,0),vec2(cos(a),sin(a))*0.7,a/6.2831853,4)*(1.0-smoothstep(lampZ.y*0.7,lampZ.y,ld));
  vec3 El=lampI/(l2+0.01)*lv; vec3 mo=moonAt(P,1.5,vec2(0))*moonE*moonDir.y; vec3 gi=giIrr(P+vec3(0,0.3,0),vec3(0,1,0));
  body+=(El*max(L.y,0.0)+mo+gi)*vec3(0.0032,0.0048,0.0046)*(1.0-exp(-murk*path));                                                 // silt scattering
  // --- lantern glitter
  float var=0.00055+0.35*fp*fp*0.0+0.00025*log2(1.0+fp*60.0); vec3 H=normalize(L+V); float nh=max(dot(N,H),0.0); float al=sqrt(var); float a2=al*al; float dd=nh*nh*(a2-1.0)+1.0; float D=a2/(PI*dd*dd); float nl=max(dot(N,L),0.0); float vh=max(dot(V,H),0.0);
  vec3 spec=lampI/(l2+0.01)*(0.02+0.98*pow(1.0-vh,5.0))*D*0.25/max(max(nv,0.1)*1.0,0.1)*min(nl*4.0,1.0)*0.35;
  float sv=0.0; if(spec.r>0.002&&ld<lampZ.y&&lampI.r>0.0) sv=lampVisW(P+vec3(0,0.01,0),vec2(cos(a),sin(a))*0.7,a/6.2831853,8)*(1.0-smoothstep(lampZ.y*0.7,lampZ.y,ld));
  spec=min(spec*sv,vec3(60.0,34.0,16.0));
  // --- dust film and specks floating on the surface
  float l=max(log2(fp*1024.0/2.3),0.0); vec4 g=textureLod(texN1,vec3(P.xz/2.3,4.0),l); vec4 g2=textureLod(texN1,vec3(P.xz/9.7+0.31,4.0),max(log2(fp*1024.0/9.7),0.0)); float dust=smoothstep(0.60,0.82,g.a*0.55+g2.r*0.55)*0.55+smoothstep(0.42,0.75,g2.b)*0.05; dust*=smoothstep(0.02,0.0,length(w.xy)*0.05);
  vec3 duC=(El*max(L.y,0.05)+mo+gi)*vec3(0.050,0.052,0.045)/PI;
  vec4 fo=textureLod(FOG,uv,0.0);
  vec3 near=(body*(1.0-F)+spec)*fo.a+fo.rgb*(1.0-F); vec3 c=near+rc*F*refGain; c=mix(c,duC*fo.a+fo.rgb,dust*(1.0-F*0.7));
  // meniscus: thin bright/dark contact line where solids pierce the surface
  if(!(c.r<1e4)||!(c.g<1e4)||!(c.b<1e4)) c=vec3(0); oC=vec4(max(c,vec3(0)),dist);
}'''

# ------------------------------------------------------------------ transparent extras: flame, lantern glass, breath
FLAME_VS = HEAD + '''
uniform mat4 VP; uniform vec3 fpos; uniform vec3 fup; uniform vec3 eye; uniform vec2 fsize; out vec2 q;
void main(){ vec2 c=vec2(gl_VertexID&1,gl_VertexID>>1)*2.0-1.0; q=c; vec3 V=normalize(eye-fpos); vec3 X=normalize(cross(fup,V)); vec3 p=fpos+X*c.x*fsize.x+fup*(c.y+0.35)*fsize.y; gl_Position=VP*vec4(p,1.0); }'''
FLAME_FS = HEAD + '''
in vec2 q; out vec4 o; uniform float time; uniform float power; uniform float clampv;
void main(){ float y=q.y*0.5+0.5; float sw=sin(time*21.0+y*4.0)*0.10*y+sin(time*13.7+y*7.0)*0.08*y; float x=q.x-sw; float w=0.42*pow(max(y,0.0),0.38)*pow(max(1.0-y,0.0),0.72)*1.9+0.004; 
 float e=smoothstep(w,w*0.25,abs(x)); float core=smoothstep(w*0.75,0.0,abs(x))*smoothstep(1.0,0.25,y)*smoothstep(0.0,0.16,y); vec3 c=mix(vec3(1.0,0.30,0.045),vec3(1.0,0.72,0.34),core)*e*(0.25+1.6*core); c+=vec3(0.05,0.10,0.35)*e*smoothstep(0.22,0.0,y)*0.5;
 float hl=exp(-dot(q,q)*2.2)*0.05; if(!(c.r<1e4)||!(c.g<1e4)||!(c.b<1e4)) c=vec3(0); o=vec4(min((c+vec3(1.0,0.42,0.12)*hl)*power,vec3(clampv)),0.0); }'''
LGLASS_FS = HEAD + '''
in vec3 vW; in vec3 vN; in vec3 vTP; in vec3 vTN; in vec2 vUV; flat in float vMat; in float vAO; out vec4 o; uniform vec3 eye2; uniform vec3 fposW; uniform float power2;
void main(){ vec3 N=normalize(vN), V=normalize(eye2-vW); float f=pow(1.0-abs(dot(N,V)),3.0); vec3 L=normalize(fposW-vW); vec3 H=normalize(L+V); float s=pow(max(dot(N,H),0.0),60.0); float soot=smoothstep(0.02,0.09,vTP.y-0.0);
 vec3 c=vec3(1.0,0.50,0.17)*(0.012+0.10*f+0.25*s)*power2; if(!(c.r<1e4)) o=vec4(0); else o=vec4(c, 0.10+0.35*f); }'''
CROWN_FS = HEAD + COMMON + '''
in vec3 vW; in vec3 vN; in vec3 vTP; in vec3 vTN; in vec2 vUV; flat in float vMat; in float vAO; out vec4 o; uniform float tear;
void main(){ vec3 N=normalize(vN), V=normalize(eye-vW); if(dot(N,V)<0.0) N=-N; float v=vUV.y, th=vUV.x; vec2 cs=vec2(cos(th),sin(th));
 vec3 q=vec3(cs*0.55,v*0.55+0.13); float n1=textureLod(noise3,q,0.0).g, n2=textureLod(noise3,q*2.3+0.4,0.0).r, n3=textureLod(noise3,q*4.6+0.7,0.0).b;
 float hole=smoothstep(0.0,0.07,(n1*0.6+n2*0.4)-(0.16+tear*0.24*v*v)); if(hole<=0.01) discard; float edge=hole*(1.0-hole)*4.0;       // the sheet thins and opens near the rim only
 vec3 bump=vec3(n2-0.5,n3-0.5,n1-0.5); N=normalize(N+bump*1.1); if(dot(N,V)<0.0) N=normalize(N-2.0*dot(N,V)*V); float nv=max(dot(N,V),0.0); float F=0.03+0.97*pow(1.0-nv,5.0);
 vec3 Lv=lampPos-vW; float l2=dot(Lv,Lv); vec3 L=Lv/sqrt(l2); vec3 E=lampI/(l2+0.02); float refr=pow(max(dot(-V,normalize(L+N*0.35)),0.0),18.0); float sp=pow(max(dot(reflect(-V,N),L),0.0),110.0);
 float th2=smoothstep(0.50,0.85,v)*0.5+0.5*smoothstep(0.45,0.70,n2);                                                               // thicker lenses of water focus the flame
 vec3 c=E*(refr*(0.05+0.40*th2)+sp*0.9+0.004*th2+0.005*edge)+giRad(vW,reflect(-V,N))*(F*2.2+0.05)+giRad(vW,refract(-V,N,0.75))*0.06;
 float a=hole*(0.02+0.55*F+0.05*th2+0.08*edge)*smoothstep(0.0,0.08,v+0.05); if(!(c.r<1e4)||!(a>=0.0)) discard; o=vec4(min(c,vec3(14.0,7.5,3.5))*hole,min(a,0.9)); }'''
PUFF_VS = HEAD + '''
in vec4 in_c; in vec4 in_k; uniform mat4 VP; uniform mat3 camR2; out vec2 q; out float al; out vec3 W; out float sd; out float R;
void main(){ vec2 c=vec2(gl_VertexID&1,gl_VertexID>>1)*2.0-1.0; q=c; al=in_k.x; sd=in_k.y; R=in_c.w; W=in_c.xyz+(camR2[0]*c.x+camR2[1]*c.y)*in_c.w; gl_Position=VP*vec4(W,1.0); }'''
PUFF_FS = HEAD + COMMON + '''
in vec2 q; in float al; in vec3 W; in float sd; in float R; out vec4 o; uniform sampler2D GD; uniform vec2 res;
void main(){ float r=length(q); if(r>1.0) discard; float n=textureLod(noise3,W*2.6+vec3(sd*3.1,-time*0.25+sd,sd*1.7),0.0).r*0.6+textureLod(noise3,W*6.0+sd,0.0).g*0.4; float a=al*pow(1.0-r*r,1.5)*smoothstep(0.30,0.72,n+0.22*(1.0-r));
 float z=viewDepth(texelFetch(GD,ivec2(gl_FragCoord.xy),0).r); float me=dot(W-eye,-camR[2]); a*=smoothstep(0.0,R*0.8,z-me); vec3 V=normalize(W-eye); vec3 Lv=lampPos-W; float l2=dot(Lv,Lv); float c=dot(V,normalize(Lv)); 
 vec3 e=lampI/(l2+0.05)*(0.6*hg(c,0.6)+0.4*hg(c,0.0))*1.2+moonAt(W,2.0,vec2(0))*moonE*hg(dot(V,moonDir),0.5)+giRad(W,-V); if(!(a>=0.0&&a<=1.0)) a=0.0; e*=a; if(!(e.r<1e4)||!(e.g<1e4)||!(e.b<1e4)) e=vec3(0); o=vec4(e,a); }'''

# ------------------------------------------------------------------ residual depth of field blur of one lens sample + accumulation
DOF_FS = HEAD + COMMON + '''
in vec2 uv; out vec4 o; uniform sampler2D C; uniform vec2 res; uniform vec3 dofK; // aperture radius (m) * residual, focus dist, max px
float coc(float dist){ return clamp(dofK.x*abs(dist-dofK.y)/max(dist*dofK.y,1e-3)*projK.x*0.5*res.x,0.0,dofK.z); }
void main(){ vec4 c=textureLod(C,uv,0.0); float r0=coc(c.a); vec3 s=c.rgb; float w=1.0; float a=6.2831853*fract(ign(gl_FragCoord.xy)+seed*0.618);
 float rm=dofK.z; for(int i=0;i<8;i++){ float f=sqrt((float(i)+0.6)/8.0); float t=a+float(i)*2.39996; float rr=max(r0,1.0)*f; if((i&1)==1) rr=min(rm,max(r0,rm*0.6))*f; vec2 u=uv+vec2(cos(t),sin(t))*rr/res; vec4 q=textureLod(C,u,0.0); float rq=coc(q.a); float rs= q.a>c.a? min(rq,r0*1.2): rq; float k=smoothstep(rr-0.6,rr+0.6,rs+0.5); s+=min(q.rgb,vec3(25.0))*k; w+=k; }
 o=vec4(s/w,1.0); }'''
'''end'''
