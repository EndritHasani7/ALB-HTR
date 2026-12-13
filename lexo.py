import hashlib
# ALB-HTR v9. Standalone inference on a single line, adapted from McCATMuS.
from pathlib import Path
import json,gzip,sys
from PIL import Image,ImageOps
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
import math
from functools import lru_cache
from collections import Counter,defaultdict
import unicodedata as ud
from heapq import nlargest
import numpy as np
inf=float('-inf')
def add(a,b):
    if a<b:a,b=b,a
    return a if b==inf or a-b>16 else a+math.log1p(math.exp(b-a))
class LM:
    def __init__(self,abc,dictionary,refs):
        self.abc=abc
        self.ng=defaultdict(Counter)
        self.words=Counter()
        for ln in dictionary.read_text('utf8').splitlines():
            w,k=ln.rsplit(maxsplit=1)
            self.learn(w,math.sqrt(int(k))*.17,4)
        for t in refs:self.learn(t,28,6)
        self.sums={k:sum(v.values()) for k,v in self.ng.items()}
    def learn(self,t,weight,order):
        t=ud.normalize('NFD',t.lower())
        for w in t.split():self.words[w.strip('.,!?;:()')]+=weight
        h=' '
        for c in t+' ':
            for a in range(min(order,len(h))+1):
                self.ng[h[-a:] if a else ''][c]+=weight
            h=(h+c)[-order:]
    @lru_cache(maxsize=200000)
    def score(self,h,c):
        p=.01
        for i in range(min(6,len(h))+1):
            k=h[-i:] if i else ''
            stat=self.ng.get(k)
            if not stat:break
            p=(stat.get(c,0)+24*p)/(self.sums[k]+24)
        return max(-10,math.log(p))
    @lru_cache(maxsize=50000)
    def word(self,h):
        w=h.rsplit(' ',1)[-1].strip('.,!?;:()')
        n=self.words.get(w,0)
        if not n or len(w)<2:return 0.
        return min(3.,math.log1p(n)*.45)*min(1,len(w)/4)
    def read(self,lp,strength,bonus,width=12,top_n=1):
        candidates=np.argpartition(-lp,6,axis=1)[:,:6]
        beam={'':(0.,inf,0,' ')}
        for frame,top in zip(lp.tolist(),candidates.tolist()):
            mx=max(frame)
            if frame[0]==mx and all(frame[i]<mx-10 for i in top if i):
                beam={s:(add(a,b),inf,l,h) for s,(a,b,l,h) in beam.items()}
                continue
            opts=[(i,self.abc[i],self.abc[i].lower(),frame[i]) for i in top if i and frame[i]>=mx-9]
            nx={}
            for s,(a,b,l,h) in beam.items():
                ab=add(a,b)
                rep=b+frame[l] if l else inf
                if s in nx:rep=add(rep,nx[s][1])
                nx[s]=(ab+frame[0],rep,l,h)
                for i,c,ch,w in opts:
                    v=(a if l==i else ab)+w
                    if v==inf:continue
                    if strength:
                        v+=strength*(self.score(h[-6:],ch)+bonus+(self.word(h) if c==' ' else 0))
                    p=s+c
                    if p in nx:
                        old,pre,_,_=nx[p]
                        nx[p]=(old,add(pre,v),i,(h+ch)[-21:])
                    else:nx[p]=(inf,v,i,(h+ch)[-21:])
            ranks=[(add(a,b),s) for s,(a,b,_,_) in nx.items()]
            best=nlargest(width,ranks)
            beam={s:nx[s] for z,s in best if z>=best[0][0]-11}
        winners=nlargest(top_n,beam,key=lambda s:add(*beam[s][:2])+strength*self.word(beam[s][-1]))
        if top_n>1:return winners
        return ud.normalize('NFC',winners[0]).strip()

class HistoricalReader(nn.Module):
    """McCATMuS convolutional and bidirectional recurrent recognition network."""

    def __init__(self, classes):
        super().__init__()
        layers = []
        channels = 1
        for index, (width, filters) in enumerate([(13, 32), (13, 32), (9, 64), (9, 64)]):
            layers.extend([nn.Conv2d(channels, filters, (3, width), padding=(1, width // 2)), nn.ReLU()])
            if index < 3:
                layers.append(nn.MaxPool2d(2))
            channels = filters
        self.features = nn.Sequential(*layers)
        self.recurrent = nn.ModuleList([
            nn.LSTM(size, 200, bidirectional=True, batch_first=True) for size in (960, 400, 400)
        ])
        self.classifier = nn.Linear(400, classes)

    def sequence_features(self, pixels):
        features = self.features(pixels)
        return features.permute(0, 3, 2, 1).flatten(2)

    def forward(self, pixels):
        sequence = self.sequence_features(pixels)
        for layer in self.recurrent:
            sequence, _ = layer(sequence)
        return self.classifier(sequence)

def fwd(net,x):
    for layer in net.recurrent:x=layer(x)[0]
    return net.classifier(x)

def combine(nets,x):return sum(fwd(net,x) for net in nets)/len(nets)

def prepare(im):
 a=np.asarray(im.convert('L'),dtype='float32')
 # Estimate paper shading on a coarser grid and reduce the dark spine outside the text.
 h,w=a.shape
 bg=np.asarray(im.convert('L').resize((max(2,w//35),2)).resize((w,h)),dtype='float32')
 d=np.maximum(bg-a,0)
 for rev in [d,d[:,::-1]]:
  col=rev[:,:int(w*.10)].mean(0)
  edge=np.where(col>np.maximum(19,1.9*np.mean(d)))[0]
  if len(edge)>0:rev[:,:edge[-1]+1]=0
 strength=max(28,np.percentile(d[::2,::2],99.5))
 norm=np.uint8(255-np.minimum(255,d*(255/strength)))
 img=Image.fromarray(norm).resize((max(4,min(2220,round(120*w/h))),120),Image.Resampling.BILINEAR)
 img=ImageOps.expand(img,border=(16,0),fill=255)
 return torch.from_numpy((255-np.asarray(img)).astype('float32')/255)[None,None]

def view(im,method):
    if method=='original':return prepare(im)
    g=im.convert('L')
    w,h=g.size
    a=np.asarray(g,dtype='float32')
    bg=np.asarray(g.resize((max(2,w//35),2)).resize((w,h)),dtype='float32')
    d=np.maximum(bg-a,0)
    for rev in (d,d[:,::-1]):
        col=rev[:,:int(w*.09)]
        idx=np.where(((col>22).mean(0)>.78)&(col.mean(0)>35))[0]
        if len(idx):rev[:,:idx[-1]+1]=0
    strength=max(22,np.percentile(d[::2,::2],99.5))
    img=Image.fromarray(np.uint8(np.minimum(255,d*(255/strength))))
    width=max(4,min(2220,round(120*w/h)))
    if method=='wide':width=round(1.12*width)
    if method=='small':width=round(.89*width)
    height=108 if method=='short' else 120
    img=img.resize((width,height),Image.Resampling.BILINEAR)
    img=ImageOps.expand(img,border=(48,(120-height)//2),fill=0)
    return torch.from_numpy(np.asarray(img).astype('float32')/255)[None,None]

def prior(lm,s):
    h=' '
    z=0.
    for c in s.lower():
        z+=lm.score(h[-6:],c)
        if c==' ':z+=lm.word(h)
        h=(h+c)[-21:]
    return z+lm.word(h)

def alternatives(lm,zs):
    scores=[z.log_softmax(-1) for z in zs]
    choices=list(dict.fromkeys(t for lp in scores for t in lm.read(lp[0].numpy(),.48,1.6,16,5)))
    enc={c:i for i,c in enumerate(lm.abc)}
    y=torch.tensor([enc[c] for s in choices for c in s],dtype=torch.long)
    lens=[len(s) for s in choices]
    prob=[]
    for lp in scores:
        n=len(choices)
        prob.append(-F.ctc_loss(lp.transpose(0,1).expand(-1,n,-1).contiguous(),y,[lp.shape[1]]*n,lens,reduction='none').numpy())
    return choices,np.array(prob),np.array([prior(lm,s) for s in choices]),np.array(lens)

def bestof(alt,weights,strength,bonus):
    choices,prob,p,lens=alt
    visual=np.average(prob,axis=0,weights=weights)
    return ud.normalize('NFC',choices[np.argmax(visual+strength*(p+bonus*lens))]).strip()



def prepare2(im,scale=1.,height=106):
    gray=im.convert('L')
    w,h=gray.size
    a=np.asarray(gray,dtype=np.float32)
    bg=np.asarray(gray.resize((max(3,w//37),2)).resize((w,h)),dtype=np.float32)
    d=np.maximum(0,bg-a)
    strength=max(22,np.percentile(d,99.4))
    for rev in (d,d[:,::-1]):
        col=rev[:,:int(w*.085)]
        idx=np.where(((col>strength*.24).mean(0)>.71)&(col.mean(0)>strength*.28))[0]
        if len(idx):rev[:,:idx[-1]+1]=0
    img=Image.fromarray(np.uint8(np.minimum(255,d*(255/strength))))
    img=img.resize((max(4,min(3600,round(120*scale*w/h))),height),Image.Resampling.BILINEAR)
    img=ImageOps.expand(img,border=(64,(120-height)//2),fill=0)
    return torch.from_numpy(np.asarray(img).astype('float32')/255)[None,None]

def views(im,mode):
    if mode in ['edges','wide','short']:return view(im,mode)
    return prepare2(im,*{'a':(.88,100),'b':(1.,108),'c':(1.16,116),'d':(1.3,112),'e':(1.45,108)}[mode])


def align_logits(base,other):
    # Monotone alignment on CTC posterior vectors. Zero is the blank.
    a,b=base.exp(),other.exp()
    dist=(1-a@b.T).numpy()
    n,m=dist.shape
    cost=np.full((n+1,m+1),np.inf,dtype=np.float32);cost[0,0]=0
    for k in range(2,n+m+1):
        i=np.arange(max(1,k-m),min(n,k-1)+1)
        j=k-i
        cost[i,j]=dist[i-1,j-1]+np.minimum(cost[i-1,j-1],.12+np.minimum(cost[i-1,j],cost[i,j-1]))
    i,j=n,m
    y=np.zeros_like(base.numpy());count=np.zeros(n,dtype=np.float32)
    source=other.numpy()
    while i and j:
        y[i-1]+=source[j-1];count[i-1]+=1
        d=min((cost[i-1,j-1],0),(cost[i-1,j]+.12,1),(cost[i,j-1]+.12,2))[1]
        i-=int(d!=2);j-=int(d!=1)
    assert min(count)>0
    return torch.from_numpy(y/count[:,None])

def expanded(lm,zs):
    lp=[z[0].log_softmax(-1) for z in zs]
    choices=list(dict.fromkeys(t for v in lp for t in lm.read(v.numpy(),.48,1.6,16,5)))
    raw=len(choices)
    base=lp[2]
    aligned=sum(base if s is base else align_logits(base,s) for s in lp)/len(lp)
    for v in [aligned,*lp]:
        for s in lm.read(v.numpy(),.83,1.9,24,8):
            if s not in choices:choices.append(s)
    enc={c:i for i,c in enumerate(lm.abc)}
    y=torch.tensor([enc[c] for s in choices for c in s],dtype=torch.long)
    lens=[len(s) for s in choices]
    prob=[]
    for v in lp:
        n=len(choices)
        prob.append(-F.ctc_loss(v[:,None,:].expand(-1,n,-1).contiguous(),y,[len(v)]*n,lens,reduction='none').numpy())
    return (choices,np.array(prob),np.array([prior(lm,s) for s in choices]),np.array(lens)),raw


def recombine(lm,zs,raw):
    # Build alternative lines by replacing a single word, then score each full
    # line against the four original CTC distributions.
    base=bestof(raw,[1]*4,.65,2.1)
    words=ud.normalize('NFD',base).split(' ')
    variants=set()
    for s in raw[0]:
        other=s.strip().split(' ')
        if len(other)!=len(words):continue
        for i,(a,b) in enumerate(zip(words,other)):
            if a!=b and b:variants.add(' '.join(words[:i]+[b]+words[i+1:]))
    choices=sorted(variants-set(raw[0]))[:60]
    if not choices:return raw
    enc={c:i for i,c in enumerate(lm.abc)}
    y=torch.tensor([enc[c] for s in choices for c in s],dtype=torch.long)
    lens=list(map(len,choices))
    prob=[]
    n=len(choices)
    for z in zs:
        lp=z[0].log_softmax(-1)
        prob.append(-F.ctc_loss(lp[:,None,:].expand(-1,n,-1).contiguous(),y,[len(lp)]*n,lens,reduction='none').numpy())
    return (raw[0]+choices,np.hstack((raw[1],np.array(prob))),np.r_[raw[2],[prior(lm,s) for s in choices]],np.r_[raw[3],lens])

# This module is appended to the frozen v5 optical and decoding primitives.

# Additional local character statistics and word frequencies. No runtime network or prompt.
import re
@lru_cache(maxsize=100000)
def wordbonus(lm,s):
    words=re.findall(r"[^\W\d_]+",ud.normalize('NFC',s).lower(),re.UNICODE)
    value=0.
    for word in words:
        w=ud.normalize('NFD',word)
        n=lm.frequency.get(w,0)
        if n>0:
            value+=min(1,len(word)/3)*(.5+min(2.4,.23*math.log(1+n)))
        elif len(word)>=4:value-=.65
    return value
def straight(x):
    # Correct small residual tilt from the distribution of dark pixels.
    a=x[0,0].numpy()
    h,w=a.shape
    ink=a**1.3
    center=(h-1)*.5
    yy=np.arange(h)[:,None]-center
    xx=np.linspace(-1,1,w)[None,:]
    slope=0
    for _ in range(3):
        delta=yy-slope*xx
        weight=ink*np.exp(-.5*(delta/20)**2)
        slope=float(np.clip((weight*yy*xx).sum()/max(.01,(weight*xx**2).sum()),-23,23))
    offset=np.clip((weight*delta).sum()/max(.01,weight.sum()),-10,10)
    theta=torch.tensor([[[1.,0.,0.],[slope*2/h,1.,float(offset)*2/h]]],dtype=torch.float32)
    grid=F.affine_grid(theta,x.size(),align_corners=False)
    return F.grid_sample(x,grid,align_corners=False)
def alternatives7(lm,zs):
    raw=recombine(lm,zs,expanded(lm,zs)[0])
    return (*raw,np.asarray([wordbonus(lm,s) for s in raw[0]]))
def choose7(raw,c):
    choices,prob,p,lens,lex=raw
    visual=np.average(prob,axis=0,weights=c['views'])
    score=visual+c['strength']*(p+c['bonus']*lens)+c['lex']*lex
    return ud.normalize('NFC',choices[np.argmax(score)]).strip()
def combine7(grid,c):
    w=c['weight']
    return [(grid[m][0]+w*grid[m][1])/(1+w) for m in c['modes']]



def langscore(lm,s):
    words=re.findall('[a-zëç]+',ud.normalize('NFC',s).lower())
    lp=0.
    for w in words:
        f=lm.corpus['words'].get(w,0)
        lp+=min(1,len(w)/3)*(.28*math.log1p(f) if f else -.9)
    for w,v in zip(words,words[1:]):
        ct=lm.corpus['pairs'].get(w+' '+v,0)
        if ct:
            p=ct/(lm.corpus['words'][w]+50)
            lp+=.23*math.log1p(ct)+.15*math.log1p(1000*p)
    return lp

def repair(lm,t):
    # Limit the search to single edits of unrecognized words.
    s=ud.normalize('NFC',t)
    alpha='abcdefghijklmnopqrstuvwxyzëç'
    freq=lm.corpus['words']
    for m in re.finditer('[A-Za-zëçËÇ]{3,18}',s):
        w=m.group().lower()
        if freq.get(w) or ud.normalize('NFD',w) in lm.frequency:continue
        def variants():
            for i in range(len(w)+1):
                x,y=w[:i],w[i:]
                if y:yield x+y[1:]
                if x and y and freq.get(x,0)>200 and freq.get(y,0)>200:yield x+' '+y
                for l in alpha:
                    yield x+l+y
                    if y:yield x+l+y[1:]
        choices=sorted({v for v in variants() if freq.get(v,0)>=15 or ' ' in v},key=lambda v:(-freq.get(v,100),v))[:10]
        for v in choices:
            if m.group().isupper():v=v.upper()
            elif m.group()[0].isupper():v=v.capitalize()
            yield ud.normalize('NFD',s[:m.start()]+v+s[m.end():])



def targeted(lm, zs):
    """Score alternate spellings only when supported by the image."""
    choices,prob,p,lens,lex=alternatives7(lm,zs)
    best=choose7((choices,prob,p,lens,lex),dict(views=[1]*4,strength=.46,bonus=1.7,lex=.45))
    extra=set(repair(lm,best))
    # Add reversible hypotheses for visually similar forms.
    swaps={'c':['ç'],'ç':['c'],'r':['rr'],'rr':['r'],'xh':['x','sh','h'],'x':['xh'],'sh':['xh'],'h':['xh']}
    for m in re.finditer('rr|xh|sh|[cçrxh]',best.lower()):
        for replacement in swaps[m.group()]:
            if best[m.start()].isupper():replacement=replacement.capitalize()
            t=best[:m.start()]+replacement+best[m.end():]
            extra.add(ud.normalize('NFD',t))
    extra=sorted(extra-set(choices))[:96]
    if extra:
        enc={c:i for i,c in enumerate(lm.abc)}
        y=torch.tensor([enc[c] for s in extra for c in s],dtype=torch.long)
        lengths=list(map(len,extra))
        scores=[]
        for z in zs:
            lp=z[0].log_softmax(-1)
            scores.append(-F.ctc_loss(lp[:,None,:].expand(-1,len(extra),-1).contiguous(),y,[lp.shape[0]]*len(extra),lengths,reduction='none').numpy())
        choices=choices+extra
        prob=np.hstack((prob,np.array(scores)))
        p=np.r_[p,[prior(lm,s) for s in extra]]
        lex=np.r_[lex,[wordbonus(lm,s) for s in extra]]
        lens=np.r_[lens,lengths]
    wiki=np.asarray([langscore(lm,t) for t in choices])
    bonus=np.asarray([sum(v.count(g) for g in ('ç','rr','xh')) for v in (ud.normalize('NFC',s).lower() for s in choices)])
    return choices,prob.mean(axis=0),p,lens,lex,wiki,bonus

def choose(raw,c):
    choices,visual,p,lens,lex,wiki,bonus=raw
    score=visual+c['strength']*(p+c['bonus']*lens)+c['lex']*lex+c['wiki']*wiki+c['target']*bonus
    return ud.normalize('NFC',choices[int(np.argmax(score))]).strip()

class Reader:
    def __init__(self,device='cpu'):
        self.device=device
        torch.set_num_threads(1 if device=='cuda' else 3)
        for name,h in json.loads((ROOT/'sha256.json').read_bytes()).items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h:raise ValueError(name)
        self.cfg=json.loads((ROOT/'config.json').read_bytes())
        self.net=HistoricalReader(len(self.cfg['alphabet']))
        self.net.load_state_dict(torch.load(ROOT/'weights.pt',weights_only=True,map_location='cpu'))
        self.net.features.to(memory_format=torch.channels_last)
        self.net.eval().to(device)
        with gzip.open(ROOT/'ngram.json.gz','rt',encoding='utf8') as f:data=json.load(f)
        lm=self.lm=LM.__new__(LM)
        lm.abc=self.cfg['alphabet'];lm.ng=data['ng'];lm.words=data['words'];lm.frequency=data['frequency']
        with gzip.open(ROOT/'sq.json.gz','rt',encoding='utf8') as f:lm.corpus=json.load(f)
        lm.sums={k:sum(v.values()) for k,v in lm.ng.items()}
    @torch.inference_mode()
    def scores(self,image):
        if min(image.size)<4:raise ValueError('Expected a crop of one text line')
        return targeted(self.lm,[self.net(views(image,m).to(self.device)).cpu() for m in self.cfg['modes']])
    def read(self,image):
        return choose(self.scores(image),self.cfg)

if __name__=='__main__':
    if len(sys.argv)<2:raise SystemExit('python lexo.py IMAGE [IMAGE ...]')
    sys.stdout.reconfigure(encoding='utf8')
    reader=Reader()
    for filename in sys.argv[1:]:
        with Image.open(filename) as im:print(reader.read(im))
