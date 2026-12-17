# uv run --with scipy --with pillow target/river-growth.py 42
import sys
from pathlib import Path
from heapq import heappop, heappush
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.ndimage import gaussian_filter, zoom
from PIL import Image, ImageDraw, ImageFont

seed = int(sys.argv[1])
rng = np.random.default_rng(seed)
out = Path(__file__).parent / f'growth-{seed}'
N = 800  # 100 km wide, 125 m pixels; vector coordinates in km
phases = rng.uniform(0, 2*np.pi, 7)
def radius(a):
    return 37 + sum(w*np.sin(k*a+p) for k,w,p in zip([2,3,5,8,13,21,34], [4,4,3,2,1.3,.8,.45], phases))
def inland(x,y):
    return radius(np.arctan2(y,x))-np.hypot(x,y)
def uplift(x,y):
    return .22 + 1.3*np.exp(-((x-6*np.sin(y/10)+4)/11)**2-(y/31)**2)

# Only coast and uplift exist. Compete inland on a planar graph, not a heightmap.
M = 14
a = (np.arange(M)+rng.uniform(-.36,.36,M))*2*np.pi/M
mouths = radius(a)[:,None]*np.stack([np.cos(a),np.sin(a)],1)
# Concentrate headwater candidates in uplift belts, with regional variation.
p = rng.uniform(-48,48,(11500,2))
x,y=p.T
density=.21+.44*uplift(x,y)+.12*np.sin(x/7+phases[0])*np.cos(y/9+phases[1])
p = np.vstack([mouths,p[(inland(x,y)>1)&(rng.random(len(p))<density)]])
tri = Delaunay(p)
start,adj = tri.vertex_neighbor_vertices
cost = np.full(len(p),np.inf)
parent = np.full(len(p),-1)
# Give some coastal trunks an advantage extending into the interior.
speed = np.ones(len(p))
speed[:M] = rng.uniform(.76,1.35,M)
queue = []
for i in range(M):
    cost[i]=0
    heappush(queue,(0,i))
order=[]
t=np.linspace(0,1,100)[:,None]
while queue:
    d,i=heappop(queue)
    if d!=cost[i]: continue
    order.append(i)
    for j in adj[start[i]:start[i+1]]:
        if cost[j]<=d: continue
        v=p[j]-p[i]
        length=np.hypot(*v)
        if length>6 or np.min(inland(*(p[i]+t[1:-1]*v).T))<0: continue
        x,y=p[i]+v/2
        turn=0
        if i>=M:
            prev=p[i]-p[parent[i]]
            turn=1-np.dot(prev,v)/(np.hypot(*prev)*length)
        c=d+length*rng.uniform(.78,1.22)*(1+uplift(x,y)*.55+2*np.exp(-inland(x,y)/2)+1.6*turn)/speed[i]
        if c<cost[j]:
            speed[j]=speed[i]
            parent[j]=i
            cost[j]=c
            heappush(queue,(c,j))
assert len(order)==len(p)
ids=np.arange(M,len(p))
down=parent[ids]
assert np.all(cost[ids]>cost[down])
length=np.linalg.norm(p[ids]-p[down],axis=1)

def grid(n):
    y,x=np.mgrid[:n,:n]*100./n-50
    return x,y,inland(x,y)>0
x,y,land=grid(N)
owner=cKDTree(p).query(np.c_[x[land],y[land]])[1]
# Nearest-node area proxy, not watersheds derived from the finished terrain.
def runoff(rain):
    q=np.bincount(owner,weights=rain[land]*(100/N)**2,minlength=len(p))
    for i in reversed(order[M:]): q[parent[i]]+=q[i]
    assert np.isclose(q[:M].sum(),rain[land].sum()*(100/N)**2)
    return q
wet=runoff(np.ones_like(x))
dry=runoff(.025+.975/(1+np.exp((x+4-4*np.sin(y/10))/4)))
# Fix elevations upstream before synthesizing any surrounding ground.
z=np.zeros(len(p))
for i in order[M:]:
    z[i]=z[parent[i]]+length[i-M]*(2+48*uplift(*p[i])/max(wet[i],.25)**.43)
assert np.all(z[ids]>z[down]) and np.all(z[:M]==0)
# Grow hills between pinned river beds via coarse-to-fine Poisson relaxation.
samples=p[ids]+t[:,:,None]*(p[down]-p[ids])
beds=z[ids]+t*(z[down]-z[ids])
assert inland(*samples[1:-1].T).min()>=-1e-6
h=0
for n in (50,100,200,400,N):
    X,Y,L=grid(n)
    if n!=50: h=zoom(h,2,order=1)
    ix,iy=np.rint((samples+50)*n/100).astype(int).T
    pins=np.full((n,n),np.inf)
    np.minimum.at(pins,(iy,ix),beds.T)
    pins[~L]=0
    fixed=np.isfinite(pins)
    rise=75*uplift(X,Y)*(100/n)**1.45
    for _ in range(40):
        h=gaussian_filter(h,.85)+rise
        h[fixed]=pins[fixed]
# A separate bare map makes it possible to inspect valleys without lines.
gy,gx=np.gradient(h,100000/N)
shade=(.7+.55*gx+.5*gy)/np.sqrt(1+gx*gx+gy*gy)
ramp=np.array([[159,186,132],[110,156,109],[174,178,127],[179,154,121],[159,148,137],[246,244,234]])
rgb=np.stack([np.interp(h,[0,80,240,450,700,1100],c) for c in ramp.T],2)
rgb*=np.clip(.35+shade[:,:,None],.4,1.4)
rgb[~land]=[31,67,83]
base=Image.fromarray(np.clip(rgb,0,255).astype('uint8'))
base.save(f'{out}-relief.png')
font=ImageFont.truetype('/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf',24)
small=font.font_variant(size=18)
canvas=Image.new('RGB',(2*N+8,N+102),'#102932')
labels=ImageDraw.Draw(canvas)
for k,(q,title) in enumerate([(wet,'Uniform rainfall'),(dry,'Wet west, dry east')]):
    offset=k*(N+8)
    im=base.resize((N*3,N*3))
    draw=ImageDraw.Draw(im)
    active=q[ids]>=4
    for i in ids[np.argsort(q[ids])]:
        if q[i]<4: continue
        line=((p[[i,parent[i]]]+50)*N*3/100).flatten().tolist()
        draw.line(line,fill='#083e60',width=round(2.7*q[i]**.29)+3)
        draw.line(line,fill='#64deff',width=round(2.7*q[i]**.29))
    for i in range(M):
        u,v=(p[i]+50)*N*3/100
        draw.ellipse((u-10,v-10,u+10,v+10),fill='#ffe3a0')
    km=length[active].sum()
    print(seed,title,'active km',round(km),'outlet runoff',round(q[:M].sum(),2),'east km',round(length[active & (p[ids,0]>0)].sum()))
    canvas.paste(im.resize((N,N),Image.Resampling.LANCZOS),(offset,67))
    labels.text((offset+18,15),f'{title}   /   {km:,.0f} km flowing',font=font,fill='white')
    labels.text((offset+18,N+70),f'Seed {seed}    ·    100 km across    ·    gold = coastal outlets',font=small,fill='white')
canvas.save(f'{out}.png')
print('nodes',len(p),'total km',round(length.sum()),'area km²',round(wet[:M].sum()),'peak m',round(h.max()))
# Independent gradient diagnostic: do immediate off-channel banks actually rise?
v=(p[ids]-p[down])/length[:,None]
normal=np.stack([-v[:,1],v[:,0]],1)
mid=(p[ids]+p[down])/2
def ground(pts):
    u,w=np.rint((pts+50)*N/100).astype(int).T
    return h[w,u]
sel=(wet[ids]>=4)&(inland(*mid.T)>1)&(length>1)
print('both banks higher at 375 m:',np.mean((np.minimum(ground(mid+.375*normal),ground(mid-.375*normal))>ground(mid))[sel]),'sampled',sel.sum())
