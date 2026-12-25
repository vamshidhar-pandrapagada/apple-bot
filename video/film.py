"""Replays recorded runs with the same seeds and films them. Free: Claude's recorded choices are used, Claude is not called."""
import sys, json, math, time; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from pool import Pool
from pathlib import Path
import numpy as np, mujoco
from PIL import Image
import arm, evaluate, door
from kitchen import Kitchen, CABINETS
OUT=Path(__file__).parent/"shots"; OUT.mkdir(exist_ok=True); import os; SLOW=os.environ.get('SLOW',''); FPS=60 if SLOW else 15; SIZE=(1280,900)
class Cine:
    """Like the app's camera, but sharper, and it drifts after the hand."""
    def __init__(s,cabinet): s.upper=CABINETS[cabinet][0]=="upper"; s.r=None; s.frames=[]; s.look=None; s.n=0; s.shot=s.was='wide'; s.cuts=[]
    def __call__(s,m,d):
        if d.time*FPS<s.n: return
        if s.r is None:
            m.vis.quality.shadowsize=4096; s.r=mujoco.Renderer(m,SIZE[1],SIZE[0]); s.v=mujoco.MjvCamera()
            s.v.azimuth,s.v.elevation=48,-14; s.dist=2.15
        h=1.6 if s.upper else .6; tip=door.tip_of(m,d); hinge=math.degrees(d.qpos[m.joint("hinge").qposadr[0]])
        k=1/FPS/.9
        if hinge>60 and tip[0]>-.42 and tip[1]<-.06: s.shot="grab"            # hand going into the cabinet: cut close, then stay with it
        elif s.shot!="grab" and hinge<20 and tip[0]>-.13: s.shot="handle"
        elif s.shot=="handle" and hinge>30: s.shot="wide"
        if s.shot=="grab": want,wd,az,el=.5*tip+.5*np.array([.08,-.2,h-.2]) if tip[0]>-.3 else tip+[0,0,-.03],.95,60,-16
        elif s.shot=="handle": want,wd,az,el=np.array([-.12,-.36,h]),.62,66,-10
        else: want,wd,az,el=.6*np.array([-.28,-.12,h-.12])+.4*tip,2.0,48,-14
        if s.look is None or s.shot!=s.was: s.look,s.dist=want,wd            # a clean cut
        s.look=s.look+(want-s.look)*k; s.dist+=(wd-s.dist)*k; s.was=s.shot; s.cuts.append(s.shot)
        s.v.azimuth,s.v.elevation=az,el; s.v.lookat[:]=s.look; s.v.distance=s.dist
        lamp=m.vis.headlight.ambient.copy(); m.vis.headlight.ambient[:]=np.maximum(lamp,.2)
        s.r.update_scene(d,s.v); m.vis.headlight.ambient[:]=lamp
        im=Image.fromarray(s.r.render()); p=s.folder/f"{s.n:04d}.jpg"; im.save(p,quality=93); s.frames.append(p.name); s.n+=1
    def close(s):
        if s.r: s.r.close()
def pick(things,photos,A,cab,wrong=()):
    """The recorded runs all took the apple whenever there was one, so choose it by its true place."""
    at=[A.apple_at.get(cab),A.tomato_at.get(cab)]; names=[]
    for t in things: names.append("apple" if at[1] is None or A.trouble.get(cab)!="tomato" or math.dist(t.middle,at[0])<math.dist(t.middle,at[1]) else "tomato")
    return (names.index("apple") if "apple" in names else None),names,False
SCENES={ # name: apple's cabinet, troubles, seed, steps: number = open that cabinet, text = the person helps; then the results the log shows
 "easy":(6,{},1,[9,6],["left/opened","fetched"]),
 "oily":(1,{1:"oily"},1,[1,"wipe",1],["slipped","fetched"]),
 "jammed":(9,{9:"jammed"},1,[9,"crack",9],["stuck","fetched"]),
 "dark":(1,{1:"dark"},1,[1,"light",1],["unseen","fetched"]),
 "wet":(1,{1:"wet"},1,[1,"dry front",1],["dropped","fetched"]),
 "tomato":(8,{8:"tomato"},3,[8],["fetched"]),
}
def shoot(name):
    t=time.time(); takes=[]; pics=[]
    if name=="unsure":
        folder=OUT/"unsure_0"; folder.mkdir(exist_ok=True); views=[]; rec=[None]; real=evaluate.attempt
        said={1:(None,["tomato","something unclear"],True),2:(1,["tomato","apple"],False)}     # shelf 37 in the paid test
        def attempt(*a,**k):
            cab=[c for c,(l,_) in CABINETS.items() if evaluate.LEVEL[l]==a[0].height][0]; c=Cine(cab); c.folder=folder; rec[0]=c
            def show(w,p): p.save(folder/f"view{len(views)}.png"); views.append({"at":c.n,"say":w})
            r=real(*a,**k,frame=c,show=show); c.close(); return r
        evaluate.attempt=attempt; res=evaluate.one_look(5037,lambda th,ph:said[len(ph)]); evaluate.attempt=real
        takes.append({"folder":folder.name,"n":rec[0].n,"views":views,"result":str(res[1]),"how":res[3]})
        return name,takes,["took "+str(res[1])],round(time.time()-t)
    apple,trouble,seed,steps,_=SCENES[name]; A=arm.Arm(dict(trouble),film=True,seed=seed); K=Kitchen(apple,seed=1,arm=A)
    if name=="tomato":      # placed as in the live run that was recorded
        ra=A.arrange
        def arrange(c): ra(c); A.apple_at[8]=(.0837,-.1709,-.2490); A.lean[8]=(68.4,305.8); A.tomato_at[8]=(.0752,-.2583,-.2470)
        A.arrange=arrange
    for s in steps:
        if isinstance(s,str):
            for h in s.split(): A.help(apple,h)
            continue
        folder=OUT/f"{name}_{len(takes)}{SLOW}"; folder.mkdir(exist_ok=True); pics=[]
        def make(c,f=folder): x=Cine(c); x.folder=f; return x
        def jp(p,f=folder,l=pics): p.save(f/f"view{len(l)}.png"); l.append(1); return ""
        arm.Camera,arm.jpeg=make,jp
        o=K.open(s,"apple",lambda th,ph,c=s:pick(th,ph,A,c))
        takes.append({"folder":folder.name,"n":len(o.film),"views":[{"at":v["at"],"say":v["say"]} for v in o.views],"result":o.item if o.inside and o.item!="left" else o.outcome,"cabinet":s,"inside":o.inside,"pull":o.pull})
    return name,takes,[k["result"] for k in takes],round(time.time()-t)
if __name__=="__main__":
    names=sys.argv[1:] or [*SCENES,"unsure"]; meta=OUT/"meta.json"; M=json.loads(meta.read_text()) if meta.exists() else {}
    with Pool(4) as p:
        for n,k,r,s in p.map(shoot,names): M[n]=k; print(n,r,"expected",SCENES[n][4] if n in SCENES else "took apple",[(x["n"],[(v["at"],v["say"]) for v in x["views"]]) for x in k],f"{s}s")
    if not SLOW: meta.write_text(json.dumps(M))
