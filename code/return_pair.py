"""Draw the full 8-state graph at p=.6 and two continuously monitored returns."""
from pathlib import Path
import csv
from flow import start,net,Pulse
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,Circle
base=Path(__file__).resolve().parents[1]
def rows(t):
    return [q for q in csv.DictReader(open(base/'data'/('repeat_'+t+'.csv'))) if q['amp']=='0.6' and q['menu']=='24']
ink,grey,light,green,fire,blue='#173449','#536d80','#dfebee','#008675','#ca542c','#3763a2'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9.6,'axes.titlesize':10.8,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':grey,'axes.spines.top':False,'axes.spines.right':False,'xtick.color':grey,'ytick.color':grey,'xtick.labelsize':9,'ytick.labelsize':9})
f,(a,b)=plt.subplots(1,2,figsize=(8.7,2.3),gridspec_kw={'width_ratios':[1.19,1],'wspace':.21})
a.axis('off')
a.set_title('a   Where each direction leads',loc='left',color=ink,weight='bold',pad=19)
b.set_title('b   Switching the bond 13–18',loc='left',color=ink,weight='bold',pad=8)
xy=np.array([(1.25,1),(2.6,1.82),(2.6,.18),(0,1),(4.1,1.82),(4.1,.18),(5.6,1.82),(5.6,.18)])
a.set_aspect('equal');a.set_xlim(-.37,6.05);a.set_ylim(-.45,2.42)
for i,(x,y) in enumerate(xy):
    col=ink if i==0 else fire if i==3 else green if i>=6 else grey
    a.add_patch(Circle((x,y),.215,facecolor=col,zorder=4))
    a.text(x,y,str(i),ha='center',va='center',color='white',weight='bold',fontsize=10,zorder=5)
a.text(1.25,1.43,'start',ha='center',weight='bold')
a.text(0,.51,'frozen',ha='center',color=fire,weight='bold')
a.text(5.6,-.34,'active pair',ha='center',color=green,weight='bold')
for row in rows('edges'):
    i,j=map(int,(row['source'],row['target']))
    if i==j:continue
    r,t=xy[i],xy[j];vertical=(r[0]==t[0])
    vec=(t-r)/np.linalg.norm(t-r);w=np.array([vec[1],-vec[0]])
    color=fire if j==3 else green if i>=6 else ink
    a.add_patch(FancyArrowPatch(r+.21*vec,t-.21*vec,connectionstyle='arc3,rad='+str(.37 if vertical else 0),arrowstyle='-|>',mutation_scale=11,lw=1.4,color=color))
    x,y=(r+t)/2+(.405*w if vertical else np.array([0,.19 if (r+t)[1]>=2 else -.21]))
    if i==0 and j in (1,2):x-=.08
    a.text(x,y,row['count'],color=color,ha='center',va='center',fontsize=9.5,weight='bold')
p,_=start()
def mask(i):return np.unpackbits(np.frombuffer(bytes.fromhex(rows('states')[i]['mask']),np.uint8)).astype(bool)[:len(p.i)]
[j]=np.flatnonzero(mask(6)^mask(7))
assert p.label(j)=='13-18'
b.axhspan(p.on[j],p.off[j],color=light,alpha=.85)
b.axvline(4,ls=':',lw=1.1,c=grey)
b.text(4.20,1.395,'release',va='top',ha='left',color=grey,fontsize=8.7)
b.set_xlim(0,11);b.set_ylim(.34,1.41);b.set_xlabel('Time since pulse onset')
b.set_yticks([.4,.6,.8,1.,1.2,1.4])
b.set_xticks([0,2,4,6,8,10])
data=[]
for i,angle,col,label in [(6,210,green,'6 to 7   (210°)'),(7,0,fire,'7 to 6   (0°)')]:
    g=mask(i)
    u=Pulse(p,net.equilibrium(p,g),angle,amp=.6,T=4.,h=.0125)
    assert np.array_equal(u.g,mask(13-i)) and len(u.events)==1
    t0=u.events[0].end
    t=np.sort(np.r_[np.linspace(0,11,441),t0])
    gap=np.array([np.linalg.norm(p.inc[j]@u.at(tk)[0]) for tk in t])
    b.plot(t,gap,lw=2,c=col)
    b.scatter([t0],[gap[np.argmin(abs(t-t0))]],s=35,color=col,ec='white',lw=.7,zorder=4)
    b.text(10.9,gap[-1]+(.092 if i==7 else -.11),label,ha='right',va='center',color=col,weight='bold',fontsize=9)
    print(i,angle,t0,min(gap),max(gap))
    for tt,dd in zip(t,gap):data.append(dict(source=i,target=13-i,angle=angle,t=tt,gap=dd,t_event=t0,on=p.on[j],off=p.off[j]))
f.savefig(base/'figures'/'pair.pdf',bbox_inches='tight',pad_inches=.04)
with open(base/'data'/'repeat_pair.csv','w',newline='') as fh:
    out=csv.DictWriter(fh,fieldnames=data[0].keys());out.writeheader();out.writerows(data)
