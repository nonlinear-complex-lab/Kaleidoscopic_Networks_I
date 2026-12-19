"""Silent time-resolved supplement. Run in a writable folder, with ffmpeg on PATH.
Pillow draws the graph directly from the analytic branch solutions at each frame.
"""
import os,sys,subprocess
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
from matplotlib.font_manager import findfont, FontProperties
from flow import Pulse,start,net
import paired_front as fr
W,H,FPS=1440,810,24
ink='#143148';teal='#007e72';old='#c54e29';gold='#e89f29';muted='#4b677a';slate='#58788e'
bg='#f8faf9';paper='#ffffff';pale='#d5e2e7';blue='#355989'
LATO=Path('/usr/share/fonts/truetype/artifacts/lato')
@lru_cache(None)
def font(n,b):
    path=LATO/('Lato_700Bold.ttf' if b else 'Lato_400Regular.ttf')
    if not path.exists():path=findfont(FontProperties(family='DejaVu Sans',weight=700 if b else 400))
    return ImageFont.truetype(str(path),int(2*n))
def pt(a):return tuple(int(round(2*v)) for v in a)
def txt(x,y,s,n=22,b=False,c=ink,anchor='lm'):
    d.text(pt((x,y)),s,font=font(n,b),anchor=anchor,fill=c)
def line(a,col,w=2):
    d.line([pt(k) for k in a],fill=col,width=int(2*w),joint='curve')
def dot(x,y,rad,col,border=None,sw=1):
    d.ellipse(pt((x-rad,y-rad,x+rad,y+rad)),fill=col,outline=border,width=int(2*sw))
def box(x,y,w,h,c):d.rectangle(pt((x,y,x+w,y+h)),fill=c)
def dash(u,v,col,w=2):
    a=np.asarray(u);l=np.linalg.norm(v-a)
    for j in np.arange(0,l,11):
        line([a+(v-a)*j/l,a+(v-a)*min(1,(j+6)/l)],col,w)
def head(k,title,t):
    txt(54,42,'KALEIDOSCOPIC NETWORKS   /   I',19,True,teal)
    txt(1386,42,f'EXPERIMENT    0{k}     /     02',18,True,muted,'rm')
    txt(53,96,title,40,True)
    txt(1386,96,'Time    %5.2f'%t,27,True,teal,'rm')
    line([(54,135),(1386,135)],pale,1.25)
def note(msg):
    box(0,728,W,82,ink)
    txt(720,768,msg,25,True,'#ffffff','mm')
p,r=start()
sim=[Pulse(p,r,a,T=4,h=.0125) for a in [345,346]]
def mixed(t):
    head(1,'One degree changes the outcome',t)
    for k,s in enumerate(sim):
        x0=52+680*k;cx=x0+325
        X,g,v=s.at(t)
        P=np.c_[cx+99*(X[:,0]-.1),386-99*(X[:,1]-.12)]
        lost=int((r.g&~g).sum());formed=int((~r.g&g).sum())
        txt(x0+8,171,'%d°'%s.angle,32,True,blue if k==0 else teal)
        txt(x0+118,172,'%d bonds'%g.sum(),21,True)
        txt(x0+629,172,f'{lost} lost    ·    {formed} formed',21,True,muted,'rm')
        line([(x0,198),(x0+630,198)],pale,1)
        for e in np.flatnonzero(r.g&~g):
            dash(P[p.i[e]],P[p.j[e]],'#e49177',2)
        for e in np.flatnonzero(g):
            line([P[p.i[e]],P[p.j[e]]],slate if r.g[e] else teal,3.5 if r.g[e] else 6.)
        for u in s.events:
            age=t-u.end
            if 0<=age<.28:
                col=old if u.g[u.edge] else teal
                q=(P[p.i[u.edge]]+P[p.j[u.edge]])*.5
                dot(*q,8+50*age,None,col,max(1.,3-8*age))
        for j,(x,y) in enumerate(P):
            dot(x,y,7.1,ink,paper,1.25)
        if t<4:
            u=P[p.ind]
            v=np.array([s.f[0],-s.f[1]])/.9
            w=np.array([v[1],-v[0]])
            e=u+68*v
            line([u,e],gold,4.5)
            d.polygon([pt(e+5*v),pt(e-12*v+9*w),pt(e-12*v-9*w)],fill=gold)
        dot(*P[p.ind],10.3,gold,ink,1.8)
        txt(x0+8,602,'Network speed',18,True,muted)
        txt(x0+630,602,'Largest group     %d'%max(net.components(p,g)),18,True,ink,'rm')
        xx=lambda t:x0+8+620*t/7.6
        box(x0+8,624,xx(4)-x0-8,67,'#fff0d4')
        line([(x0+8,691),(x0+628,691)],pale,1.3)
        line([(xx(4),620),(xx(4),693)],gold,1.6)
        path=[]
        for q in s.parts:
            if q.t>t:break
            tt=np.linspace(q.t,min(t,q.end),max(2,int(58*(min(t,q.end)-q.t))))
            vv=np.linalg.norm(q.v(tt),axis=(1,2))
            path.extend([(xx(j),691-z*40) for j,z in zip(tt,vv)])
        if path:
            line(path,blue if k==0 else teal,2.5)
            dot(*path[-1],4.2,ink)
    line([(719,155),(719,701)],pale,1)
    if t<1.77:s='The same site receives the same force for four time units. Only the angle differs.'
    elif t<3.2:s='Two bonds break in quick succession on the right. Each break changes the local velocity.'
    elif t<4:s='Dashed lines mark lost bonds. Green lines mark new bonds.'
    elif t<5.3:s='The force is off. Two more bonds form as the network relaxes.'
    else:s='Both end with 37 bonds. On the right, a group of 22 has split into two groups of 11.'
    note(s)
events,branches=fr.run()
ev0,short=fr.run(.95)
def front(t):
    head(2,'A single break starts a traveling front',t)
    loc=np.linspace(85,1355,59)
    for k,(arr,hold,base) in enumerate(((short,.95,295),(branches,1.05,553))):
        y,g,load=fr.sample(arr,t)
        x,u,v=y.reshape(3,fr.N)
        a,b=g[:59],g[59:]
        free=59-a.sum()-b.sum()
        txt(55,base-128,'Hold %.2f'%hold,25,True)
        txt(285,base-128,'Force on' if load else 'Released',21,True,'#ab6300' if load else muted)
        txt(872,base-128,'%2d  old'%a.sum(),22,True,old)
        txt(1075,base-128,'%2d  unbound'%free,22,True,muted)
        txt(1381,base-128,'%2d  new'%b.sum(),22,True,teal,'rm')
        Y=base-89*x;U=base-89*u;V=base-89*v
        for j,X in enumerate(loc):
            line([(X,U[j]),(X,V[j])],pale,1.6)
            if a[j]:line([(X,Y[j]),(X,U[j])],old,4.3)
            if b[j]:line([(X,Y[j]),(X,V[j])],teal,4.3)
        line(list(zip(loc,Y)),ink,3.)
        for j,X in enumerate(loc):
            dot(X,U[j],4.7,old if a[j] else grey)
            dot(X,V[j],4.7,teal if b[j] else grey)
            dot(X,Y[j],5.2,ink)
        dot(loc[29],Y[29],7.8,gold,ink,1.5)
        if load:
            X=loc[29];end=Y[29]+38
            line([(X,Y[29]+8),(X,end-2)],gold,4)
            d.polygon([pt((X,end+4)),pt((X-7,end-8)),pt((X+7,end-8))],fill=gold)
    line([(54,401),(1386,401)],pale,1)
    txt(53,691,'Site 1',17,True,muted)
    txt(720,691,'Site 30     /     pulse magnitude 0.003',18,True,muted,'mm')
    txt(1387,691,'Site 59',17,True,muted,'rm')
    if t<1.004:s='Each dark node can bind an upper or lower partner. The two pulses differ only in duration.'
    elif t<1.105:s='At release, one bond has broken in the longer trial. No further force will be applied.'
    elif t<2.74:s='The upper network returns to rest. Below, the ruptures spread in both directions.'
    elif t<4.02:s='New bonds form behind the rupture fronts. A band of unbound sites separates the waves.'
    elif t<5.63:s='Every old bond is gone. New partnerships are still forming near the ends.'
    else:s='One switch before release, 117 after. All 59 sites have changed partners.'
    note(s)
grey='#acd0d3'
def frame(k,t):
    global d
    im=Image.new('RGB',(2*W,2*H),bg)
    d=ImageDraw.Draw(im)
    (mixed if k==1 else front)(t)
    return im.resize((W,H),Image.Resampling.LANCZOS)
def clocks(k):
    # Piecewise linear playback with a pause immediately after release in trial 2.
    xx,yy=zip(*([(0,0),(1,0),(15,5.1),(17,7.6),(20,7.6)] if k==1 else [(0,0),(1,0),(4.5,1.05),(6.7,1.05),(17.5,5.7),(20,8),(22,8)]))
    return np.interp(np.arange(int(xx[-1]*FPS))/FPS,xx,yy)
if __name__=='__main__':
    if '--preview' in sys.argv:
        for i,(k,t) in enumerate([(1,3.3),(1,7.6),(2,1.05),(2,3.6)]):
            frame(k,t).resize((960,540),Image.Resampling.LANCZOS).save('shot%d.png'%i)
    else:
        enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-vcodec','libx264','-threads','3','-preset','fast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','KN_I_Movie.mp4'],stdin=subprocess.PIPE)
        for k in (1,2):
            last=-1.
            for t in clocks(k):
                if last!=t:buf=frame(k,t).tobytes()
                enc.stdin.write(buf)
                last=t
        enc.stdin.close()
        assert enc.wait()==0
