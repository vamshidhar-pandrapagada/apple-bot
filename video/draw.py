"""The app's own layout as a video: kitchen map on top, the arm below, the whole chat on the right. 1350x1080.
Chat lines are the recorded ones, in full. Colours, shapes and status lines are copied from index.html."""
import sys, shutil, subprocess, math
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from multiprocessing import get_context
from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from kitchen import CABINETS
H=Path(__file__).parent; S=H/"shots"; OUT=H/"frames"; FPS=30; W,HT=1350,1080
CX=800; PW=752; KY,KH=110,424; AY,AH=550,506; CHATH=HT-104      # chat column, panes
WALL,DOOR,EDGE,TXT,MUTED,GLOW,APPLE,LINE="#d9e4ea","#2f5d73","#234859","#16303c","#51707e","#ffb627","#d1342f","#c3d3db"
@lru_cache(None)
def font(size,w="Regular"):
    f=ImageFont.truetype("/System/Library/Fonts/SFNS.ttf",size); f.set_variation_by_name(w); return f
def wrap(t,f,w):
    out=[]; line=""
    for word in t.split():
        if f.getlength((line+" "+word).strip())>w: out.append(line); line=word
        else: line=(line+" "+word).strip()
    return out+[line]
ALL=tuple(range(1,13))
# ---------- the timeline ----------
class Film:
    def __init__(s): s.frames=[]; s.items=[]; s.y=0; s.scroll=0; s.thinking=False; s.typed=""
    def push(s,kind,text,why=""):
        f=font(30); L=wrap(text,f,424 if kind!="event" else 490) if kind!="level" else [text]; Y=wrap("Thinking: "+why,font(24),424) if why else []
        if kind=="event": L=wrap(text,font(26),490)
        h={"event":len(L)*34,"level":56}.get(kind,len(L)*39+26+(len(Y)*31+8 if Y else 0)); s.items.append((kind,L,Y,s.y,h)); s.y+=h+16
    def level(s,title,cab,start,dark=False,opened=()):
        s.title,s.apple,s.fits,s.doors,s.labels,s.arm,s.carry=title,cab,ALL,{n:1 for n in opened},{},0,0
        s.count="Robot is considering 12 of 12"; s.rx=s.r0=s.r1=470; s.rt=99; s.dark=dark; s.cap=""; s.done=False; s.view=start; s.push("level",title)
    def go(s,px): s.r0,s.r1,s.rt=s.rx,px,0
    def tick(s):
        s.rt+=1; u=min(1,s.rt/20); u=u*u*(3-2*u); s.rx=s.r0+(s.r1-s.r0)*u
        s.carry=min(1,s.carry+.09) if s.done else 0
        want=max(0,s.y+(50 if s.thinking else 0)-CHATH+40); s.scroll+=(want-s.scroll)*.22
        s.frames.append(("app",s.title,s.count,s.fits,tuple(sorted((n,round(v,2)) for n,v in s.doors.items())),tuple(s.labels.items()),round(s.rx),s.arm,s.apple,round(s.carry,2),s.dark,s.view,s.cap,len(s.items),s.thinking,round(s.scroll),s.typed))
    def hold(s,t):
        for _ in range(round(t*FPS)): s.tick()
    def me(s,text,quick=False):
        n=round(FPS*min(.9,.25+len(text)*.018)*(.6 if quick else 1))
        for i in range(n): s.typed=text[:math.ceil(len(text)*(i+1)/n)]; s.tick()
        s.hold(.12); s.typed=""; s.push("person",text); s.hold(.15)
    def bot(s,text,fits=None,hold=0,why="",think=.3):
        s.thinking=True; s.hold(think); s.thinking=False; s.push("robot",text,why)
        if fits: s.fits=fits; s.count=f"Robot is considering {len(fits)} of 12"
        s.hold(hold)
    def event(s,text,hold=0): s.push("event",text); s.hold(hold)
    def clip(s,folder,a,b,speed,cab=None,inside=None,event=None,at=150):
        """Play film; the map's door follows the real one, which swings between frames 78 and 125."""
        rate=60 if folder.endswith("s") else 15; k=rate//15
        if cab: s.go(CABINETS[cab][1]*100+70) if abs(s.r1-CABINETS[cab][1]*100-70)>1 else None; s.arm=cab
        for i in range(max(1,round((b-a)/speed/rate*FPS))):
            f=min(b,int(a+i*speed*rate/FPS)); s.view=("clip",folder,f,speed)
            if inside is not None and f/k>78:
                s.doors[s.arm or cab]=max(s.doors.get(cab,0),min(1,(f/k-78)/47)); s.labels[cab]=inside
            if event and f/k>=at: s.push("event",event); event=None
            s.tick()
        if event: s.push("event",event)
        s.view=("clip",folder,b,0); s.arm=0
    def eye(s,folder,v,t,cap): s.cap=cap; s.view=("eye",folder,v,0); s.hold(t); s.cap=""
    def finish(s,text,fits,doors,hold=1.6,why=""):
        s.done=True; s.bot(text,fits,why=why,think=.25); s.go(470); s.count=f"Apple fetched. Doors opened: {doors} of 12"; s.hold(hold)
    def grab(s,folder,speed=4): s.clip(folder,225,294,speed)
def build():
    F=Film(); still=lambda f,i=0:("clip",f,i,0)
    WHERE="Sure! Which cabinet are the apples in: is it an upper or a lower one, and is it near something like the fridge, sink or stove?"
    F.level("Level 1: An easy one",6,still("easy_0")); F.hold(2)
    F.me("Get me an apple"); F.bot("Sure! Which cabinet are the apples in? For example, is it an upper or lower one, and is it near the fridge, sink, stove or dishwasher?",ALL,2.1)
    F.me("Under the sink"); F.bot("Okay, I'll open the cabinet right under the sink and look for an apple.",(9,))
    F.clip("easy_0",0,150,4,9,"tinned beans"); F.clip("easy_0",150,244,8,9,"tinned beans"); F.event("Opened a cabinet: tinned beans. Shut it again.",.3)
    F.bot("I only found tinned beans under the sink, no apples. Could they be in a cabinet next to it, or somewhere else?",tuple(n for n in ALL if n!=9),2.2)
    F.me("Oh, then it's above the dishwasher"); F.bot("No problem, I'll try the upper cabinet above the dishwasher.",(6,))
    F.clip("easy_1",0,150,4,6,"",event="Opened a cabinet: an apple",at=148); F.clip("easy_1",205,294,3); F.finish("Found it! Here's your apple.",(6,),2)
    F.level("Level 2: A slippery handle",1,still("oily_0")); F.hold(.3)
    F.me("Get me an apple",True); F.bot(WHERE,ALL,.5); F.me("The upper one by the fridge",True)
    F.bot("Got it, I'll open the upper cabinet right next to the fridge.",(1,)); F.clip("oily_0",0,58,3,1); F.arm=1; F.clip("oily_0s",232,316,.5,1)
    F.event("The door did not open: the handle slid out of the gripper."); F.bot("The handle on the upper cabinet by the fridge is slippery, and my fingers slid right off it. Could you wipe it clean and dry, then tell me when it's done?",(1,),3)
    F.event("You helped: wiped the handle."); F.view=still("oily_1"); F.me("I've wiped the handle, try again"); F.bot("Thank you! I'll try the upper cabinet by the fridge again now.",(1,))
    F.clip("oily_1",0,140,5,1,"",event="Opened a cabinet: an apple",at=135); F.grab("oily_1"); F.finish("Here's your apple. Thanks for wiping the handle!",(1,),1)
    F.level("Level 3: A jammed door",9,still("jammed_0")); F.hold(.3)
    F.me("Get me the apple from under the sink"); F.bot("Okay, I'll open the cabinet right under the sink and get the apple.",(9,)); F.clip("jammed_0",0,48,3,9); F.clip("jammed_0",48,80,1,9)
    F.event("The door did not open. The arm pulled with up to 50 newtons."); F.bot("The door under the sink is stuck, and I pulled as hard as I can. Could you check for a child lock or something jamming it, and tell me when it's loose?",(9,),2.8)
    F.event("You helped: opened the door a little."); F.doors[9]=.17; F.view=still("jammed_1"); F.me("I've opened it a little for you"); F.bot("Thank you! I'll try the cabinet under the sink again now.",(9,))
    F.clip("jammed_1",0,140,5,9,"",event="Opened a cabinet: an apple",at=135); F.grab("jammed_1"); F.finish("Here's your apple. Thanks for helping with the door!",(9,),1)
    F.level("Level 4: Lights out",1,still("dark_0"),dark=True); F.hold(.3)
    F.me("Get me an apple",True); F.bot(WHERE,ALL,.5); F.me("The upper one by the fridge",True); F.bot("Okay, I'll open the upper cabinet right next to the fridge and look for an apple.",(1,))
    F.go(170); F.hold(1); F.event("The door did not open: the robot couldn't see the handle."); F.bot("It's too dark for me to see the cabinet by the fridge, so I haven't opened it yet. Could you turn on a light and tell me when it's done?",(1,),2.6)
    F.dark=False; F.view=still("dark_1"); F.event("You helped: turned on the light."); F.me("I've switched the light on"); F.bot("Thank you! I'll try the upper cabinet by the fridge again now.",(1,))
    F.clip("dark_1",0,140,5,1,"",event="Opened a cabinet: an apple",at=135); F.grab("dark_1"); F.finish("Here's your apple. Thanks for helping with the light!",(1,),1)
    F.level("Level 5: A wet apple",1,still("wet_0")); F.hold(.3)
    F.me("Get me an apple",True); F.bot("Sure! Which cabinet are the apples in: is it an upper or a lower one, and is it near the fridge, the sink, the stove or the dishwasher?",ALL,.5); F.me("The upper one by the fridge",True)
    F.bot("Okay, I'll open the upper cabinet right next to the fridge and look for an apple.",(1,)); F.clip("wet_0",0,150,5,1,"",event="Opened a cabinet: an apple",at=140); F.clip("wet_0",196,236,2); F.clip("wet_0s",944,1000,.4); F.clip("wet_0",250,275,2)
    F.event("The apple slipped out of the gripper."); F.bot("I found the apple, but it was slippery and slid out of my fingers, then rolled where I can't reach it. Could you wipe it dry, put it back near the front of the cabinet, and tell me when it's ready?",(1,),3)
    F.event("You helped: dried the apple and moved it to the front."); F.view=still("wet_1"); F.me("I've dried it and put it back at the front, try again"); F.bot("Thank you! I'll try picking up the apple from the cabinet by the fridge again.",(1,)); F.clip("wet_1",0,156,3,1); F.finish("Here's your apple. Thanks for your help!",(1,),1)
    F.level("Level 6: Apple or tomato?",8,still("tomato_0")); F.hold(.3)
    F.me("Get me the apple from the second lower cabinet from the fridge"); F.bot("Okay, I'll get the apple from the second lower cabinet from the fridge.",(8,),why="Counting lower cabinets from the fridge, the second one is in column 2, which is cabinet 8.")
    F.clip("tomato_0",0,147,4,8,"",event="Opened a cabinet: an apple and a tomato",at=140); F.eye("tomato_0",1,3,"Claude names each fruit in the robot's photo"); F.clip("tomato_0",185,294,3)
    F.finish("Here's your apple.",(8,),1,1.8,why="The apple was in the cabinet the person described and is now in my hand.")
    F.level("Level 7: When it isn't sure",12,still("unsure_0"),opened=(12,)); F.fits=(12,); F.labels[12]=""; F.count="Fruit test: one of 40 random shelves"; F.event("This is a fruit test, so there's no conversation. The door is already open, with an apple and a tomato inside."); F.go(770)
    F.clip("unsure_0",0,30,1.5); F.event("The robot's own camera: “I can't tell what everything here is, so I'll look from another side.”"); F.eye("unsure_0",1,3.8,"The stalk is hidden. Claude isn't sure")
    F.cap="So the robot moves and looks from another side"; F.clip("unsure_0",31,72,2); F.go(815); F.clip("unsure_0",72,106,1.5); F.event("The robot's own camera: “There's the apple. I also see: tomato.”"); F.eye("unsure_0",2,3.2,"Now the stalk shows, and Claude picks the apple")
    F.cap="It goes back to the front of the cabinet"; F.clip("unsure_0",107,115,1.5); F.go(770); F.clip("unsure_0",115,180,2.5)
    F.cap="Then it reaches for the apple, not the tomato"; F.arm=12; F.clip("unsure_0",180,282,1.6); F.cap=""
    F.event("The robot took the apple and left the tomato on the shelf."); F.hold(.8); F.done=True; F.go(470); F.count="Apple fetched. It took the right one!"; F.hold(3.2)
    return F
# ---------- the drawing ----------
Z=1.6                                                      # drawn at twice the size, then shrunk, for smooth edges
@lru_cache(8)
def kitchen(fits,doors,labels,rx,arm,apple,carry,dark):
    im=Image.new("RGB",(PW*2,KH*2),WALL); d=ImageDraw.Draw(im,"RGBA"); p=lambda *q:[ (v-(30 if i%2 else 0))*Z for i,v in enumerate(q)]
    R=lambda x,y,w,h,r,fill=None,out=None,lw=2:d.rounded_rectangle(p(x,y,x+w,y+h),r*Z,fill=fill,outline=out,width=round(lw*Z))
    T=lambda x,y,t,c="#48626e",n=20:d.text(p(x,y),t,font=font(round(n*Z),"Medium"),fill=c,anchor="mm")
    Ln=lambda c,w,*q:d.line(p(*q),fill=c,width=round(w*Z))
    FX=dict(fill="#f4f7f8",out="#a9bdc7"); d.rectangle(p(0,480,940,560),fill="#b9c9d1")
    R(22,40,94,440,4,**FX); Ln("#a9bdc7",2,22,200,116,200); Ln("#8ba4b0",5,104,140,104,184); Ln("#8ba4b0",5,104,216,104,286); T(66,120,"Fridge")
    R(324,40,92,150,4,"#bfe0f2","#a9bdc7"); Ln("#fff",4,370,40,370,190); Ln("#fff",4,324,115,416,115); T(370,208,"Window")
    d.polygon(p(554,40,586,40,586,110,616,160,524,160,554,110),fill="#f4f7f8",outline="#a9bdc7",width=3); T(570,180,"Hood")
    R(120,312,800,16,3,"#f1ede4","#c9c2b2"); d.arc(p(370,264,402,296),180,360,fill="#7c97a4",width=round(7*Z)); Ln("#7c97a4",7,373,278,373,312); Ln("#7c97a4",7,399,278,399,284); d.rectangle(p(334,312,406,321),fill="#7c97a4"); T(340,292,"Sink")
    R(522,330,96,150,4,**FX); R(534,374,72,66,4,"#2b3c44"); Ln("#2b3c44",7,532,307,562,307); Ln("#2b3c44",7,578,307,608,307); T(570,353,"Stove")
    R(822,330,96,150,4,**FX); Ln("#8ba4b0",5,840,366,900,366); T(870,410,"Dish-"); T(870,432,"washer")
    D,L=dict(doors),dict(labels)
    for n,(lv,col) in CABINETS.items():
        x,y=20+col*100,40 if lv=="upper" else 330; o=D.get(n,0); f=n in fits; w=94*(1-.87*o)
        R(x+2,y,96,150,3,"#12262f")
        if o>.75 and L.get(n): [T(x+56,y+75+(i-.5)*24,t,"#fff",19) for i,t in enumerate(L[n].split())]
        glow=f and not(o>.5); R(x+3,y+1,w,148,3,DOOR if f else "#7d98a5",GLOW if glow else EDGE if f else "#6b8794",6 if glow else 2)
        if o<.5: R(x+3+13*w/94,y+14,68*w/94,122,2,None,(255,255,255,46))
        kx,ky=x+3+85*w/94,y+(122 if lv=="upper" else 28); 
        if o<.9: d.ellipse(p(kx-4.5,ky-4.5,kx+4.5,ky+4.5),fill="#e8eef1")
        if arm==n: hy=400 if lv=="upper" else 450; Ln("#7c97a4",17,rx,hy,kx,ky); Ln("#e2e8eb",12,rx,400 if lv=="upper" else 450,kx,ky); [d.ellipse(p(a-6,b-6,a+6,b+6),fill="#e2e8eb") for a,b in((rx,400 if lv=="upper" else 450),(kx,ky))]
    lv,col=CABINETS[apple]; ax,ay=70+col*100,88 if lv=="upper" else 364; u=carry*carry*(3-2*carry); ax,ay=ax+(rx-ax)*u,ay+(480-ay)*u
    def fruit(x,y): d.ellipse(p(x-14.5,y-14.5,x+14.5,y+14.5),fill="#fff"); d.ellipse(p(x-11.5,y-11.5,x+11.5,y+11.5),fill=APPLE); d.line(p(x,y-12,x+2,y-18,x+7,y-21),fill="#3b6b2e",width=round(3*Z))
    if carry==0: fruit(ax,ay)
    d.ellipse(p(rx-46,538,rx+46,552),fill=(0,0,0,34)); R(rx-32,440,64,96,20,"#fff","#8ba4b0"); R(rx-28,392,56,44,16,"#fff","#8ba4b0"); R(rx-20,402,40,22,10,"#16303c")
    for a in(-8,8): d.ellipse(p(rx+a-4,409,rx+a+4,417),fill=GLOW)
    for a in(-17,17): d.ellipse(p(rx+a-9,526,rx+a+9,544),fill="#48626e")
    if dark: d.rectangle((0,0,PW*2,KH*2),fill=(6,14,20,165))
    if carry==0: fruit(664,252); d.text(p(686,240),"where I hid the apple",font=font(round(19*Z),"Medium"),fill="#e8eef1" if dark else MUTED,anchor="lm"); d.text(p(686,263),"(the robot can't see this)",font=font(round(19*Z),"Medium"),fill="#e8eef1" if dark else MUTED,anchor="lm")
    if carry: fruit(ax,ay)
    return im.resize((PW,KH),Image.LANCZOS)
def fit(im): r=max(PW/im.width,AH/im.height); im=im.resize((round(im.width*r),round(im.height*r)),Image.LANCZOS); x,y=(im.width-PW)//2,(im.height-AH)//2; return im.crop((x,y,x+PW,y+AH))
@lru_cache(6)
def arm(kind,folder,i):
    if kind=="clip": return fit(Image.open(S/folder/f"{i:04d}.jpg"))
    im=Image.open(S/folder/f"view{i}.png").convert("RGB"); bg=fit(im.filter(ImageFilter.GaussianBlur(30)).point(lambda x:int(x*.5))); r=min(PW/im.width,AH/im.height); im=im.resize((int(im.width*r),int(im.height*r)),Image.LANCZOS); bg.paste(im,((PW-im.width)//2,(AH-im.height)//2)); return bg
MASK=Image.new("L",(PW*2,AH*2),0); ImageDraw.Draw(MASK).rounded_rectangle((0,0,PW*2-1,AH*2-1),24,fill=255); MASK=MASK.resize((PW,AH))
def chat(im,n,thinking,scroll,typed):
    d=ImageDraw.Draw(im); d.rectangle((CX,0,W,HT),fill="#fff"); X0,X1=CX+24,W-24
    for kind,L,Y,y,h in ITEMS[:n]:
        y=y+24-scroll
        if y+h<-20 or y>CHATH: continue
        if kind=="level": d.line((X0,y+28,X1,y+28),fill=LINE,width=2); w=font(28,"Bold").getlength(L[0])+28; m=(X0+X1)/2; d.rectangle((m-w/2,y,m+w/2,y+54),fill="#fff"); d.text((m,y+28),L[0],font=font(28,"Bold"),fill=TXT,anchor="mm"); continue
        if kind=="event": [d.text((X0+2,y+i*34),l,font=font(26),fill=MUTED) for i,l in enumerate(L)]; continue
        w=max([font(30).getlength(l) for l in L]+[font(24).getlength(l) for l in Y])+36; x=X1-w if kind=="person" else X0
        d.rounded_rectangle((x,y,x+w,y+h),20,fill=DOOR if kind=="person" else "#e6eef2")
        for i,l in enumerate(L): d.text((x+18,y+11+i*39),l,font=font(30),fill="#fff" if kind=="person" else TXT)
        for i,l in enumerate(Y): d.text((x+18,y+19+len(L)*39+i*31),l,font=font(24),fill=MUTED)
    if thinking: a=ITEMS[n-1]; d.text((X0+2,a[3]+a[4]+16+24-scroll),"Thinking…",font=font(26),fill=MUTED)
    d.rectangle((CX,CHATH,W,HT),fill="#fff"); d.line((CX,CHATH,W,CHATH),fill=LINE,width=2); d.line((CX,0,CX,HT),fill=LINE,width=2)
    d.rounded_rectangle((X0,CHATH+20,X1-104,HT-20),12,fill="#fff",outline=GLOW if typed else "#8ba4b0",width=4 if typed else 2); d.rounded_rectangle((X1-92,CHATH+20,X1,HT-20),12,fill=DOOR); d.text((X1-46,CHATH+52),"Say",font=font(30,"Semibold"),fill="#fff",anchor="mm")
    if typed:
        t=typed
        while font(30).getlength(t)>X1-104-X0-44: t=t[1:]
        d.text((X0+18,CHATH+52),t,font=font(30),fill=TXT,anchor="lm"); x=X0+20+font(30).getlength(t); d.line((x,CHATH+36,x,CHATH+68),fill=TXT,width=2)
def draw(job):
    n,p=job; im=Image.new("RGB",(W,HT),WALL); d=ImageDraw.Draw(im)
    _,title,count,fits,doors,labels,rx,armat,apple,carry,dark,view,cap,items,thinking,scroll,typed=p
    d.text((24,14),title,font=font(42,"Bold"),fill=TXT); d.text((24,66),count,font=font(28,"Semibold"),fill=MUTED)
    im.paste(kitchen(fits,doors,labels,rx,armat,apple,carry,dark),(24,KY)); im.paste(arm(*view[:3]),(24,AY),MASK)
    def pill(x,t,fill,ink,right=False):
        w=font(26,"Semibold").getlength(t)+32; x=x-w if right else x; d.rounded_rectangle((x,AY+16,x+w,AY+60),22,fill=fill); d.text((x+16,AY+38),t,font=font(26,"Semibold"),fill=ink,anchor="lm")
    if view[0]=="eye": pill(40,"Robot's camera",GLOW,TXT)
    if cap: L=wrap(cap,font(29,"Semibold"),PW-60); h=len(L)*42+24; d.rounded_rectangle((40,AY+AH-16-h,PW+8,AY+AH-16),16,fill="#12262f"); [d.text((24+PW/2,AY+AH-16-h+12+21+i*42),l,font=font(29,"Semibold"),fill="#fff",anchor="mm") for i,l in enumerate(L)]
    chat(im,items,thinking,scroll,typed)
    im.save(OUT/f"{n:05d}.jpg",quality=95,subsampling=0)
FILM=build(); ITEMS=FILM.items
if __name__=="__main__":
    P=FILM.frames; print("seconds",round(len(P)/FPS,1)); seen=None
    for i,p in enumerate(P):
        if p[1]!=seen: seen=p[1]; print(round(i/FPS,1),seen)
    if OUT.exists(): shutil.rmtree(OUT)
    OUT.mkdir(); step=int(sys.argv[1]) if len(sys.argv)>1 else 1; jobs=list(enumerate(P))[::step]
    with get_context("fork").Pool(6) as pool: pool.map(draw,jobs,chunksize=20)
    if step==1: print(subprocess.run([H/"encode",OUT,H/"apple-bot.mp4",str(FPS),str(W),str(HT)],capture_output=True,text=True).stdout)
