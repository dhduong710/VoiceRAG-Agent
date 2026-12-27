"""Original vector figures. Regeneration requires Python, librsvg, Cairo and DejaVu Sans."""
from ctypes import CDLL, c_void_p as ptr, c_char_p as string, c_double as real, c_size_t, c_int
from pathlib import Path
from html import escape
from math import sin, cos, exp
import csv
base=Path(__file__).resolve().parent
dir=base/'figures'
dir.mkdir(exist_ok=True)
r=CDLL('librsvg-2.so.2')
c=CDLL('libcairo.so.2')
def func(lib,name,out,*args):
    f=getattr(lib,name); f.argtypes=args; f.restype=out; return f
svg=func(r,'rsvg_handle_new_from_data',ptr,string,c_size_t,ptr)
pdf=func(c,'cairo_pdf_surface_create',ptr,string,real,real)
canvas=func(c,'cairo_create',ptr,ptr)
paint=func(r,'rsvg_handle_render_cairo',c_int,ptr,ptr)
finish=func(c,'cairo_surface_finish',None,ptr)
ink='#000000';muted='#303030';red='#111111';teal='#585858';slate='#888888';gold='#333333'
col=[ink,teal,red,slate,gold]
pale=['#eeeeee','#f4f4f4','#dadada','#eeeeee','#fafafa']

def start(h):
    global shapes,height
    height=h;shapes=[]
def save(name):
    raw=('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="%d">'%height+''.join(shapes)+'</svg>').encode()
    handle=svg(raw,len(raw),None); assert handle
    s=pdf(str(dir/(name+'.pdf')).encode(),1000,height)
    assert paint(handle,canvas(s));finish(s)
def text(x,y,words,size=20,color=ink,bold=False,pos='middle'):
    shapes.append(f'<text x="{x}" y="{y}" text-anchor="{pos}" font-family="DejaVu Sans" font-size="{size}" fill="#000000" font-weight="{700 if bold else 400}">{escape(str(words))}</text>')
def rect(x,y,w,h,color,rad=0):
    shapes.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{color}"/>')
def line(points,color=muted,width=2,dash=False):
    xy=' '.join(f'{x},{y}' for x,y in points)
    shapes.append(f'<polyline points="{xy}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{"7 6" if dash else "none"}"/>')
def arrow(*points,color=muted,dash=False):
    x,y=points[-1];a,b=points[-2]
    dx=(x>a)-(x<a);dy=(y>b)-(y<b)
    line(points,color,2.6,dash)
    line([(x-10*dx+6*dy,y-10*dy-6*dx),(x,y),(x-10*dx-6*dy,y-10*dy+6*dx)],color,2.8)
def box(x,y,w,h,a,b='',k=0):
    rect(x,y,w,h,'#393939',2);rect(x+1.5,y+1.5,w-3,h-3,pale[k],2)
    text(x+w/2,y+h/2+(-5 if b else 7),a,20,col[k],True)
    if b:text(x+w/2,y+h/2+21,b,18,ink)
def group(y,label,k=1):
    rect(0,y+1,7,21,col[k],2);text(20,y+19,label,19,col[k],True,'start')
def row(y,lst,height=80):
    n=len(lst); gap=34;w=(998-(n-1)*gap)/n
    for i,info in enumerate(lst):
        x=i*(w+gap)
        box(x,y,w,height,*info)
        if i:arrow((x-gap+3,y+height/2),(x-5,y+height/2))

start(490)
group(5,'01    Input and conversation context')
box(0,45,190,76,'Microphone','16 kHz mono',1);box(230,45,235,76,'Silero VAD','Speech segment',1)
box(505,45,245,76,'Whisper Turbo','Transcript',1);box(790,45,208,76,'Keyboard','Typed question',0)
arrow((191,83),(225,83));arrow((466,83),(500,83))
box(505,164,245,82,'Router','Intent and history',2)
arrow((627,122),(627,159));arrow((894,122),(894,205),(756,205))
box(0,166,295,78,'Conversation history','SQLite · completed turns')
arrow((298,205),(499,205),dash=True);text(393,191,'Context',18,muted)
group(285,'02    Document path',3)
box(0,326,209,78,'Lecture index','660 passages',3)
box(249,326,216,78,'E5 + FAISS','Top 5 passages',3)
arrow((212,365),(244,365));arrow((556,247),(556,278),(357,278),(357,321),color=slate)
box(505,326,245,78,'Qwen3','Answer or abstain',1)
arrow((467,365),(500,365));arrow((654,247),(654,321))
text(669,288,'General',17,ink,False,'start')
box(790,326,208,78,'Response','Text + citations¹',0)
arrow((753,365),(785,365))
arrow((749,232),(895,232),(895,321),color=red)
text(904,285,'Clarify',18,red,False,'start')
arrow((896,407),(896,425),(738,425),(738,442))
rect(505,447,493,42,pale[1],7);text(751,475,'Voice only    /    Piper → playback → ACK',19,teal,True)
text(1,474,'¹ Citations accompany supported document replies.',17,muted,False,'start')
save('pipeline')
start(365)
group(0,'A    Silero VAD   /   recurrent state across 32 ms windows')
row(39,[('512 samples','PCM → float',0),('STFT','Spectrum',1),('4 Conv1D','ReLU',1),('LSTM cell','State update',1),('Sigmoid','Speech score',2)])
arrow((902,121),(902,155),(361,155),(361,207),(110,207),(110,211))
rect(392,131,490,45,'white');text(635,161,'Endpoint detector buffers a complete utterance',19,ink)
row(215,[('Log-Mel','128 bands',0),('2 Conv1D','Subsampling',3),('Encoder ×32','Self-attention',3),('Decoder ×4','Cross-attention',3),('Transcript','Beam size 5',2)])
arrow((704,356),(704,301),color=red)
text(686,342,'Vietnamese language token and course hotwords',19,red,False,'end')
text(1,193,'B    Whisper large-v3-turbo',19,slate,True,'start')
save('speech')
start(305)
group(0,'A    Offline indexing',3)
row(35,[('Lecture pages','Single-page chunks',0),('Passage prefix','Tokenize',3),('E5 ×12','Masked mean',1),('Unit vectors','660 × 384',3)])
group(150,'B    Online search',1)
row(188,[('Query prefix','Transcript or text',0),('E5 ×12','Masked mean',1),('Unit vector','1 × 384',1),('Inner product','Top 5 + metadata',2)])
arrow((885,119),(885,182),color=slate)
text(499,299,'Both branches share encoder weights and use L2 normalization.',19,muted)
save('retrieval')

start(246)
group(0,'Trainable query adapter    /    passage vectors stay fixed',2)
box(0,97,164,79,'Frozen E5','384 features',0)
box(201,97,160,79,'Linear','384 → 32',2);box(396,97,123,79,'GELU','32',2)
box(554,97,160,79,'Linear','32 → 384',2);box(747,97,79,79,'+','',0);box(859,97,139,79,'L2 norm','384',1)
for i,j in [(164,196),(362,392),(520,549),(714,742),(826,854)]:arrow((i,137),(j,137))
arrow((82,94),(82,55),(786,55),(786,92));rect(283,32,270,45,'white');text(418,61,'Identity connection',19,ink)
text(636,201,'Scale by 0.2',18,red);text(500,238,'Only the two linear layers and biases receive gradients (24,992 parameters).',19,muted)
save('adapter')
def dot(x,y,color,r=6):
    shapes.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')
start(379)
for i,name in enumerate(['Small','Turbo','Turbo + hotwords']):
    x=[260,445,636][i]
    line([(x,15),(x+35,15)],col[[3,1,2][i]],4,i==1)
    dot(x+17,15,col[[3,1,2][i]])
    text(x+48,22,name,19,ink,False,'start')
for o,title,lo,high,values in [(0,'Word error rate (%)',10,50,[[34.41,37.33,45.70],[15.82,17.36,26.11],[15.05,15.90,24.96]]),(510,'Retrieval Hit@5 (%)',20,80,[[37.50,31.25,29.17],[68.75,68.75,54.17],[68.75,70.83,62.5]])]:
    text(o+250,70,title,22,ink,True)
    yf=lambda v: 316-215*(v-lo)/(high-lo)
    for v in range(lo,high+1,10 if lo==10 else 15):
        y=yf(v)
        text(o+47,y+6,v,18,muted,False,'end')
        line([(o+61,y),(o+464,y)],'#cdcdcd',1.6)
    xs=[o+104,o+258,o+418]
    for x,label in zip(xs,['Clean','20 dB','10 dB']):text(x,352,label,19)
    for i,vals in enumerate(values):
        pts=list(zip(xs,map(yf,vals)))
        color=col[[3,1,2][i]]
        line(pts,color,4,i==1)
        for x,y in pts:dot(x,y,color,8 if i==1 else 5)
save('noise')
start(316)
group(0,'Paired change in Hit@5   /   percentage points')
xf=lambda x: 405+8*x
for val in [-10,0,10,20,30,40,50]:
    line([(xf(val),46),(xf(val),264)],'#868686' if val==0 else '#d8d8d8',2.7 if val==0 else 1.5)
    text(xf(val),296,val,18,muted)
for i,(label,m,a,b) in enumerate([('Small → Turbo',31.25,17.36,45.83),('Turbo → Turbo + terms',3.47,-5.56,13.19),('Small → Turbo + terms',34.72,16.67,52.08),('Turbo + terms → text',15.97,1.37,31.94)]):
    y=72+56*i;cc=red if i==1 else teal
    text(1,y+7,label,20,ink,False,'start')
    line([(xf(a),y),(xf(b),y)],cc,4)
    for t in [a,b]:line([(xf(t),y-8),(xf(t),y+8)],cc,3)
    dot(xf(m),y,cc,8); text(993,y+7,f'+{m:.2f}',20,cc,True,'end')
save('intervals')
start(298)
group(0,'Where the annotated passage goes    /    144 answerable speech inputs')
for i,(s,n,k) in enumerate([('All answerable inputs',144,0),('Hit under forced retrieval',97,3),('Hit after routing',32,1),('Cited in the response',30,1)]):
    y=57+61*i
    text(0,y+24,s,20,ink,False,'start')
    rect(300,y,637,34,'#efefef',4)
    rect(300,y,637*n/144,34,col[k],4)
    text(995,y+24,n,22,col[k],True,'end')
rect(300+637*32/144,179,637*65/144,34,pale[2],2)
text(300+637*64.5/144,202,'65 bypassed search',19,red,True)
save('flow')
start(303)
group(0,'Mean training loss    /    three seeds')
with (base/'training_curves.csv').open() as f:rows=list(csv.DictReader(f))
yf=lambda v:245-(v-4)*145
for t in [4,4.4,4.8,5.2]:
    y=yf(t);line([(80,y),(727,y)],'#d5d5d5',1.7);text(60,y+6,f'{t:.1f}',18,muted,False,'end')
for i in range(12):text(88+i*57,284,i+1,17)
for name,label,k in [('clean','Clean',1),('noisy','Augmented',2)]:
    pts=[]
    for i in range(12):
        v=float(rows[i][name])
        pts.append((88+i*57,yf(v)))
    line(pts,col[k],4,k==2)
    for x,y in pts:dot(x,y,col[k],5)
    text(758,pts[-1][1]+(8 if k==1 else -1),label,19,col[k],True,'start')
text(758,284,'Epoch',18,muted,False,'start')
save('loss')
