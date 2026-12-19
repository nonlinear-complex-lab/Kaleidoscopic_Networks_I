"""Movie 2. Run python code/film3d.py in a writable directory with ffmpeg on PATH.
Coordinates are evaluated on the exact fixed-graph trajectories at model time t.
The orthographic camera and scalar-to-pixel scale are shared across both panels.
No time integration or edge eligibility decision is made by the renderer.
"""
import os,sys,subprocess
os.environ["OPENBLAS_NUM_THREADS"]="1"
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import findfont,FontProperties
from space3d import lifted,prepare,propagate,direction,net

W,H,FPS=1440,810,24
ink='#143148';teal='#007e72';old='#c54e29';gold='#e89f29';muted='#4b677a';blue='#355989'
bg='#f8faf9';white='#ffffff';pale='#d5e2e7';slate='#58788e';grid='#e0e9ec'
LATO=Path('/usr/share/fonts/truetype/artifacts/lato')
@lru_cache(None)
def font(n,b):
    p=LATO/('Lato_700Bold.ttf' if b else 'Lato_400Regular.ttf')
    if not p.exists():
        p=findfont(FontProperties(family='DejaVu Sans',weight=700 if b else 400))
    return ImageFont.truetype(str(p),2*n)
def pt(xy):return tuple(int(round(2*v)) for v in xy)
def txt(x,y,s,n=21,col=ink,b=True,anchor='lm'):
    d.text(pt((x,y)),s,font=font(n,b),anchor=anchor,fill=col)
def line(xy,c,w=2):
    d.line([pt(k) for k in xy],fill=c,width=int(round(w*2)),joint='curve')
def dot(x,y,r,c,edge=None,w=1):
    d.ellipse(pt((x-r,y-r,x+r,y+r)),fill=c,outline=edge,width=max(1,int(2*w)))
def box(x1,y1,x2,y2,c):
    d.rectangle(pt((x1,y1,x2,y2)),fill=c)
def dash(a,b,col,w=2,step=11,fill=.56):
    a=np.array(a);v=np.asarray(b)-a;length=np.linalg.norm(v)
    if length<1.e-6:return
    for z in np.arange(0,length,step):
        line([a+z*v/length,a+min(1,(z+step*fill)/length)*v],col,w)
def arrow(a,b,c,w=3.5,head=10):
    a=np.array(a);b=np.array(b)
    v=(b-a)/np.linalg.norm(b-a)
    u=np.array([-v[1],v[0]])
    line((a,b-v*(head*.5)),c,w)
    d.polygon([pt(b),pt(b-head*v+head*.52*u),pt(b-head*v-head*.52*u)],fill=c)
@lru_cache(None)
def sphere(color,rr):
    # Orthographic Lambertian spheres with a small Fresnel-like rim.
    r=int(2*rr)
    y,x=np.mgrid[-r-2:r+3,-r-2:r+3]/r
    z=np.sqrt(np.clip(1-x*x-y*y,0,1))
    normal=np.clip(-.45*x-.5*y+.74*z,0,1)
    shine=normal**14
    rgb=np.array(list(bytes.fromhex(color[1:])))
    shade=rgb*(.64+.47*normal[...,None])+(255-rgb)*(.09*normal[...,None]+.65*shine[...,None])
    alpha=np.where(x*x+y*y<=((r+1.6)/r)**2,255,0)
    rg=np.where((x*x+y*y>1)[...,None],255,shade)
    return Image.fromarray(np.dstack([rg,alpha]).clip(0,255).astype(np.uint8))
def ball(x,y,color,rr):
    sp=sphere(color,rr)
    a,b=pt((x,y));r=sp.width//2
    im.paste(sp,(a-r,b-r),sp)
def ease(s,start,end):
    f=np.clip((s-start)/(end-start),0,1)
    return .5-.5*np.cos(np.pi*f)
def camera(s):
    yaw=np.deg2rad(-13+18*ease(s,0,2.5)-14*ease(s,8.8,10.3)+14*ease(s,10.3,11.8)-13*ease(s,24,28))
    pitch=np.deg2rad(15+29*ease(s,0,2.5)-25*ease(s,8.8,10.3)+25*ease(s,10.3,11.8)+(-1)*ease(s,24,28))
    a,b=np.cos(yaw),np.sin(yaw)
    c,e=np.cos(pitch),np.sin(pitch)
    return np.array([[a,b,0.],[b*e,-a*e,-c],[b*c,-a*c,e]])
p=lifted();r=prepare(p)
source=int(p.ind);monitor=13
idx=np.where((p.i==monitor)&(p.j==source))[0].item()
limit=p.off[idx]
runs=[]
for angle in [45,-45]:
    force=direction(0,angle)
    detail,events,parts=propagate(p,r,force,.0125)
    assert [p.label(i) for _,i in events[:2]]==['12-18','13-18']
    assert detail['D']==(2 if angle==45 else 11)
    runs.append((angle,force,events,parts))
assert runs[1][2][2][1]==idx
def sample(parts,t):
    q=next(q for q in reversed(parts) if q.t<=t)
    return q.at(t),q.g
def length(x):return np.linalg.norm(x[source]-x[monitor])
def draw_scene(cx,t,s,force,events,x,g):
    R=camera(s)
    center=np.array([cx,358])
    def proj(a):
        return center+94*((np.asarray(a)-np.array([.10,.09,0.]))@R[:2].T)
    zplane=-.48
    for y in [-1.8,-.9,0,.9,1.8]:
        line(proj([[-2.86,y,zplane],[2.86,y,zplane]]),grid,1.)
    for a in np.linspace(-2.86,2.86,7):
        line(proj([[a,-1.8,zplane],[a,1.8,zplane]]),grid,1.)
    for i,xyz in enumerate(x):
        toe=proj([xyz[0],xyz[1],zplane])
        line([toe,proj(xyz)],'#e3e9e8',1)
        dot(*toe,2.5,'#d2dfe3')
    P=proj(x);depth=x@R[2]
    for e in np.flatnonzero(r.g&~g):
        dash(P[p.i[e]],P[p.j[e]],'#d4876a',2.25)
    for e in np.flatnonzero(g):
        if r.g[e]:
            col='#396394' if e==idx else slate
            line([P[p.i[e]],P[p.j[e]]],col,4.5 if e==idx else 3.35)
    for e in np.flatnonzero(g&~r.g):
        line([P[p.i[e]],P[p.j[e]]],teal,5.)
    for tau,e in events:
        if 0<=t-tau<.18:
            f=(t-tau)/.18
            col=old if r.g[e] else teal
            uv=(P[p.i[e]]+P[p.j[e]])/2
            dot(*uv,7+15*f,None,col,max(.8,3*(1-f)))
    for i in np.argsort(depth):
        if i in (monitor,source):continue
        ball(*P[i],ink,8)
    for i,col,n in [(monitor,blue,'14'),(source,gold,'18')]:
        u,v=P[i]
        dot(u,v,13.5,col,white,1.75)
        txt(u,v-.3,n,14,ink if i==source else white,True,'mm')
    if t<4:
        start=P[source];end=start+80*(R[:2]@force)
        tip=start+(end-start)*15./np.linalg.norm(end-start)
        arrow(tip,end,white,8,21)
        arrow(tip,end,'#cf8109',4.4,16)
def plot(cx,t,events,parts,x,g):
    x0=cx-297;x1=cx+300;left=x0+14
    X=lambda j:left+(x1-left)*j/8.
    Y=lambda h:679-85*(h-.35)/1.55
    txt(x0,556,'Distance 14–18',19,ink)
    txt(x0+157,556,'%.3f'%length(x),19,teal if g[idx] else old)
    txt(x1,556,'Bond intact' if g[idx] else 'Bond broken',19,blue if g[idx] else old,True,'rm')
    box(left,591,X(4),679,'#fff1d3')
    line([(left,679),(x1,679)],pale,1.5)
    line([(X(4),591),(X(4),679)],'#d19830',1.5)
    dash((left,Y(limit)),(x1,Y(limit)),old,1.3,7)
    txt(x1, Y(limit)-11, 'Rupture  0.770',16,old,True,'rm')
    for tick in [0,2,4,6,8]:
        txt(X(tick),700,'4  release' if tick==4 else str(tick),16,muted,False,'mm')
    for q in parts:
        if q.t>=t:break
        ts=np.linspace(q.t,min(t,q.end),max(3,int(54*(min(t,q.end)-q.t))))
        path=q.at(ts)
        ys=np.linalg.norm(path[:,source]-path[:,monitor],axis=1)
        line([(X(j),Y(y)) for j,y in zip(ts,ys)],blue if q.g[idx] else teal,3.1)
    for tau,e in events:
        if tau<=t:
            bi=5 if e==idx else 3.6
            dot(X(tau),Y(length(sample(parts,tau)[0])),bi,old if r.g[e] else teal,white,1.)
    dot(X(t),Y(length(x)),4.6,ink,white,1)
def frame(s):
    global d,im
    t=np.interp(s,[0,2.5,8.8,11.8,15.8,20.6,23.6,26.2,28],[0,0,1.65,1.65,2.7,4,4.65,8,8])
    im=Image.new('RGB',(W*2,H*2),bg)
    d=ImageDraw.Draw(im)
    txt(54,41,'KALEIDOSCOPIC NETWORKS   /   I',19,teal)
    txt(1386,41,'MOVIE  02     /     THREE DIMENSIONS',18,muted,True,'rm')
    txt(53,95,'The same two breaks, different cascades',38)
    phase='Force on' if t<4 else 'Released'
    txt(1159,95,phase,21,'#ad6900' if t<4 else muted,True,'rm')
    txt(1386,95,'Time    %5.2f'%t,27,teal,True,'rm')
    line([(54,131),(1386,131)],pale,1.3)
    line([(720,153),(720,706)],pale,1.4)
    for k,(angle,force,events,parts) in enumerate(runs):
        cx=377+686*k
        x,g=sample(parts,t)
        draw_scene(cx,t,s,force,events,x,g)
        txt(cx-317,168,(' +45°' if k==0 else '−45°')+'   elevation',24,blue if k==0 else teal)
        txt(cx-61,168,'%d bonds'%g.sum(),21)
        txt(cx+307,168,'%d lost    ·    %d formed'%((r.g&~g).sum(),(g&~r.g).sum()),20,muted,True,'rm')
        plot(cx,t,events,parts,x,g)
    if s<2.5:msg='Same horizontal force on site 18. The vertical component points up on the left and down on the right.'
    elif t<1.262:msg='Both pulses have magnitude 0.90. The first rupture occurs earlier on the left.'
    elif t<2.09726:msg='Both trials have lost 12–18 and 13–18. The bond between 14 and 18 is still intact.'
    elif t<3.25:msg='Only the downward pulse breaks 14–18. More bonds break and new ones form.'
    elif t<4:msg='Dashed lines show lost bonds. Green lines show new ones.'
    elif t<4.45:msg='The force has stopped. Sites continue to move and new bonds can still form.'
    elif t<5.4:msg='Two new bonds formed after release on the right, at times 4.126 and 4.449.'
    else:msg='The upward pulse leaves 2 lasting changes. The downward pulse leaves 11.'
    box(0,727,W,H,ink)
    txt(W//2,767,msg,24,white,True,'mm')
    return im.resize((W,H),Image.Resampling.LANCZOS)
if __name__=='__main__':
    if '--preview' in sys.argv:
        for i,s in enumerate([0,4,8.8,10.3,17.5,21.8,27.5]):
            frame(s).resize((960,540),Image.Resampling.LANCZOS).save('m3_%d.png'%i)
    else:
        enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-vcodec','libx264','-threads','3','-preset','fast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','KN_I_3D.mp4'],stdin=subprocess.PIPE)
        for k in range(FPS*28):enc.stdin.write(frame(k/FPS).tobytes())
        enc.stdin.close()
        assert enc.wait()==0
