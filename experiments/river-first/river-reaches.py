# uv run --with scipy --with pillow --with shapely target/river-reaches.py 42
from scipy.interpolate import CubicSpline
import shapely as shp
import sys
from pathlib import Path
from heapq import heappop, heappush
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.ndimage import gaussian_filter, zoom
from PIL import Image, ImageDraw, ImageFont

seed = int(sys.argv[1])
rng = np.random.default_rng(seed)
out = Path(__file__).parent / f'reaches-{seed}'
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
straight=p[ids]+t[:,:,None]*(p[down]-p[ids])
straight[-1]=p[down]
incoming=np.bincount(down,minlength=len(p))
group=np.full(len(ids),-1)
delta=np.zeros_like(straight)
starts=ids[incoming[ids]!=1]
for r,i in enumerate(starts):
    chain=[i]
    while True:
        j=parent[chain[-1]]
        chain.append(j)
        if j<M or incoming[j]!=1: break
    e=np.array(chain[:-1])-M
    group[e]=r
    s=np.r_[0,length[e].cumsum()]
    L=s[-1]
    u=s[:-1]+t*length[e]
    # Smooth intermediate routing points, preserving both ends.
    guide=p[chain].copy()
    guide[1:-1]=.25*guide[:-2]+.5*guide[1:-1]+.25*guide[2:]
    path=CubicSpline(s,guide,bc_type='natural')
    xy=path(u)
    tangent=path(u,1)
    normal=np.stack([-tangent[:,:,1],tangent[:,:,0]],2)/np.linalg.norm(tangent,axis=2)[:,:,None]
    q=wet[chain[-2]]
    slope=(z[i]-z[j])/L
    # Uplift on both flanks approximates confinement before relief exists.
    left=uplift(*(xy+normal).T)
    right=uplift(*(xy-normal).T)
    freedom=1/(1+slope/16+np.minimum(left,right).T)
    wavelength=(3.6+1.3*np.log1p(q))*(.6+freedom.mean())
    phase=rng.uniform(0,2*np.pi)
    wave=np.sin(phase+2*np.pi*u/wavelength+.35*np.sin(4*u/L))
    shift=np.sin(np.pi*u/L)**2*min(.14*L,.12*wavelength)*(
        freedom*wave-.28*np.tanh(4*(left-right).T))
    delta[:,e]=xy+shift[:,:,None]*normal-straight[:,e]
    delta[0,e[0]]=delta[-1,e[-1]]=0
    delta[0,e[1:]]=delta[-1,e[:-1]]
assert (group>=0).all()
print('reaches',len(starts),'multi-edge',sum(np.bincount(group)>1))
samples=straight+delta
# Keep each bend clear of the shoreline and every other vector path.
strength=np.ones(len(starts))
while True:
    lines=shp.linestrings(samples.transpose(1,0,2))
    a,b=shp.STRtree(lines).query(lines,predicate='intersects')
    clash=(a!=b)&~shp.touches(lines[a],lines[b])
    bad=inland(*samples[1:-1].T).min(axis=1)<0
    bad[a[clash]]=True
    bad |= ~shp.is_simple(lines)
    if not bad.any(): break
    affected=np.unique(group[bad])
    assert strength[affected].max()>0
    strength[affected]*=.5
    strength[strength<.1]=0
    samples=straight+delta*strength[group][None,:,None]
print('unbent',sum(strength==0))
assert np.array_equal(samples[0,starts-M],p[starts])
assert np.array_equal(samples[-1,down<M],p[down[down<M]])
assert np.array_equal(samples[-1,down>=M],samples[0,down[down>=M]-M])
assert shp.is_simple(lines).all()
arc=np.vstack([np.zeros(len(ids)),np.cumsum(np.linalg.norm(np.diff(samples,axis=0),axis=2),axis=0)])
length=arc[-1]
beds=z[ids]+arc/length*(z[down]-z[ids])
assert (np.diff(beds,axis=0)<0).all()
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
        line=((samples[:,i-M]+50)*N*3/100).flatten().tolist()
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
v=samples[51]-samples[49]
normal=np.stack([-v[:,1],v[:,0]],1)/np.linalg.norm(v,axis=1)[:,None]
mid=samples[50]
def ground(pts):
    u,w=np.rint((pts+50)*N/100).astype(int).T
    return h[w,u]
sel=(wet[ids]>=4)&(inland(*mid.T)>1)&(length>1)
print('both banks higher at 375 m:',np.mean((np.minimum(ground(mid+.375*normal),ground(mid-.375*normal))>ground(mid))[sel]),'sampled',sel.sum())
