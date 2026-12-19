import os,sys,hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
from torch import nn
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
root=Path('pooled')
out=Path('new-context')
out.mkdir(exist_ok=True,parents=True)
meta=pd.read_csv('seed/mn.csv')
vquartets=meta.query("split=='validation' and ensemble=='String Quartet'").id.tolist()
weight=7421747/torch.tensor([4414115.,2628797.,1899097.,1975470.])-1
cut=np.array([.25,.25,.35,.40])
def load(keys):
    rows=[]
    for k in keys:
        with np.load(root/(k+'.npz')) as f:
            rows.append({label:f[label] for label in ['x','m','z','y','ids']})
    return {k:torch.from_numpy(np.concatenate([r[k] for r in rows],0)).float() if k!='ids' else np.concatenate([r[k] for r in rows]) for k in rows[0]}
def inputs(data,width):
    if width==64:return data['x']
    n=data['m'].view(-1,4,64).sum(-1,keepdim=True)
    return ((n*data['x']).sum(1,keepdim=True)/n.sum(1,keepdim=True).clamp_min(1))
def make_data(data,width):
    return {**data,'x':inputs(data,width)}
def predict(model,x,origin,width):
    return (origin.view(len(x),-1,width,4)+model(x).unsqueeze(2)).reshape(origin.shape)
@torch.no_grad()
def validate(model,d,width):
    model.eval()
    z=predict(model,d['x'],d['z'],width)
    p=z>=0
    y=d['y'].bool()
    m=d['m'].bool()
    t=(p & y & m[:,:,None]).sum((0,1)).numpy()
    f=2*t/((p & m[:,:,None]).sum((0,1))+(y & m[:,:,None]).sum((0,1))).clamp_min(1).numpy()
    ids=d['ids']
    pred=(p&m[:,:,None]).sum(1).numpy()
    actual=(y&m[:,:,None]).sum(1).numpy()
    sizes=m.sum(1).numpy()
    exact=0
    for k in np.unique(ids):
        q=ids==k
        exact+=int(np.array_equal(pred[q].sum(0)/sizes[q].sum()>=cut,actual[q].sum(0)>0))
    q=torch.tensor(np.isin(ids,vquartets))
    denom=m[q]&y[q,:,2]
    recall=float((p[q,:,2]&denom).sum()/denom.sum())
    return dict(f1=float(f.mean()),p=f[0],vn=f[1],v=f[2],c=f[3],exact=exact,recall=recall)
def fit_step(model,d,index,width,drop,teacher):

    x=F.dropout(d['x'][index],drop,training=True)
    z0=d['z'][index]
    m=d['m'][index]
    z=predict(model,x,z0,width)
    w=F.binary_cross_entropy_with_logits(z,d['y'][index],pos_weight=weight,reduction='none')
    if teacher:
        anchor=F.binary_cross_entropy_with_logits(z,z0.sigmoid(),reduction='none')
        w=.5*w+.5*anchor
    return (w*m[:,:,None]).sum()/(m.sum()*4)
def train(d,aux,val,width,kind,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    remix_rng=np.random.default_rng(800+seed)
    head=nn.Linear(1536,4)
    nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    opt=torch.optim.AdamW(head.parameters(),lr=.0006,weight_decay=.02)
    log=[]
    for epoch in range(1,13):
        head.train()
        losses=[]
        for batch in np.array_split(rng.permutation(len(d['x'])),36):
            a=fit_step(head,d,batch,width,.20,True)
            if aux is not None:
                b=fit_step(head,aux,remix_rng.integers(len(aux['x']),size=32),width,.20,False)
                a=.85*a+.15*b
            opt.zero_grad(set_to_none=True)
            a.backward()
            opt.step()
            losses.append(a.detach().item())
        if epoch in [1,2,4,8,12]:
            metrics=validate(head,val,width)
            log.append(dict(kind=kind,width=width,seed=seed,epoch=epoch,train_loss=float(np.mean(losses)),**metrics))
            torch.save(head.state_dict(),root/f'{kind}_{width}_{seed}_{epoch}.pt')
    return log

def fit_context():
    d=make_data(load(['train']),256)
    val=make_data(load(['validation']),256)
    for kind,suffix in [('mix',['n','nc','nv','nvc']),('mixsolo',['n','nc','nv','nvc','v','c'])]:
        aux=make_data(load([a+'_'+s for a in ['u24','u26','u36','u38'] for s in suffix]),256)
        for seed in [42,43,44]:
            train(d,aux,val,256,kind,seed)
            h=nn.Linear(1536,4)
            h.load_state_dict(torch.load(root/f'{kind}_256_{seed}_12.pt',weights_only=True))
            if kind=='mixsolo':
                with torch.no_grad():
                    h.weight[:2].zero_()
                    h.bias[:2].zero_()
            torch.save(h.state_dict(),out/f'{kind}_{seed}.pt')

import soundfile as sf
import soxr,librosa
from collections import OrderedDict
SR=22050
HOP=256
T=256
CUTOFFS=np.array([.25,.25,.35,.40])
NAMES=['piano','violin','viola','cello']
ROOT=Path(__file__).resolve().parent
class FrameCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers=OrderedDict()
        for i,(a,b) in enumerate(zip([1,16,32,64],[16,32,64,96]),1):
            layers[f'conv{i}']=nn.Conv2d(a,b,5,padding=2,bias=False)
            layers[f'norm{i}']=nn.BatchNorm2d(b)
            layers[f'relu{i}']=nn.ReLU()
            layers[f'pool{i}']=nn.MaxPool2d((1,2)) if i<3 else (nn.AvgPool2d((1,2)) if i==3 else nn.AvgPool2d((1,3),stride=1,padding=(0,1),count_include_pad=False))
        self.encoder=nn.Sequential(layers)
        self.classifier=nn.Linear(1536,4)
    def forward(self,x):
        h=self.encoder(x)[:,:,8:-8].permute(0,2,1,3).flatten(2)
        return h,self.classifier(h)
def load_model(file=ROOT/'models/solo.pt'):
    model=FrameCNN()
    state=torch.load(file,weights_only=True,map_location='cpu')
    model.load_state_dict(state['model'])
    model.eval()
    return model.to(memory_format=torch.channels_last)
def load_head(file):
    state=torch.load(file,weights_only=True,map_location='cpu')
    assert state['weight'].shape==(4,1536)
    return state
def load_audio(file):
    x,rate=sf.read(file,dtype='float32',always_2d=True)
    x=x.mean(1)
    if rate!=SR:x=soxr.resample(x,rate,SR,quality='HQ')
    assert len(x)>0 and np.isfinite(x).all()
    return x
def mels(x):
    power=librosa.feature.melspectrogram(y=x,sr=SR,n_fft=2048,hop_length=HOP,n_mels=128,fmin=20,center=True,pad_mode='constant',power=2.0,norm='slaney',htk=False)
    a=librosa.power_to_db(power,ref=1.,amin=1e-10,top_db=None).T[:(len(x)+HOP-1)//HOP]
    return a.astype('float16').astype('float32')
def prepare(spec,stats=None):
    if stats is None:
        with np.load(ROOT/'seed/normalization.npz') as s:stats=s['mean'],s['std']
    mu,sd=stats
    n=len(spec)
    a=np.pad((spec.astype('float32')-mu)/sd,((8,8+(-n)%T),(0,0)))
    sections=np.stack([a[j:j+T+16] for j in range(0,n,T)])
    mask=np.arange(len(sections)*T).reshape(-1,T)<n
    return torch.from_numpy(sections[:,None]).contiguous(memory_format=torch.channels_last),torch.from_numpy(mask)
@torch.inference_mode()
def encode(model,x,m):
    hh=[];zz=[]
    for a,b in zip(x.split(8),m.split(8)):
        h,z=model(a)
        pooled=(h*b[:,:,None]).sum(1)/b.sum(1)[:,None].clamp_min(1)
        hh.append(pooled);zz.append(z)
    return torch.cat(hh),torch.cat(zz)
@torch.inference_mode()
def corrected(h,z,head):
    return z+F.linear(h,head['weight'],head['bias'])[:,None]
def scores(h,z,m,head=None):
    a=z if head is None else corrected(h,z,head)
    return a[m].sigmoid().numpy()
def result(probs):
    fraction=(probs>=.5).mean(0)
    return dict(active_fraction=dict(zip(NAMES,fraction.tolist())),lineup=[i for i,p,t in zip(NAMES,fraction,CUTOFFS) if p>=t])

def urmp_test():
    import requests
    items=json.loads(Path('seed/extra-audio.json').read_text())
    folder=Path('urmp');folder.mkdir(exist_ok=True)
    for item in items:
        key=item['path'];file=folder/Path(key).name
        if not file.exists():
            response=requests.get('https://huggingface.co/datasets/Eredis02/URMP/resolve/main/'+key,timeout=90)
            response.raise_for_status()
            file.write_bytes(response.content)
        assert hashlib.sha256(file.read_bytes()).hexdigest()==item['sha256']
    rows=[]
    for work in ['01','12','19']:
        files=[folder/Path(r['path']).name for r in items if r['path'].startswith(work+'_')]
        violin=sum(load_audio(f) for f in files if '_vn_' in f.name)
        cello=sum(load_audio(f) for f in files if '_vc_' in f.name)
        both=violin+cello
        rms=lambda a:np.sqrt(np.mean(a.astype(float)**2))
        gain=min(.98/max(abs(violin).max(),abs(both).max(),abs(cello).max()),10**(-24/20)/rms(both))
        with np.load(Path('ext')/f'u{work}_c.npz') as f:
            active=f['y'][:,3].astype(bool)
            assert np.corrcoef(mels(cello*gain).mean(1),f['x'].astype(float).mean(1))[0,1]>.985
        x,m=zip(*(prepare(mels(a*gain)) for a in [violin,both]))
        x=torch.cat(x);m=torch.cat(m)
        for kind in ['B7H','B7I','B7L']:
            for seed in [42,43,44]:
                h,z=encode(load_model(Path('models')/f'{kind}_{seed}.pt'),x,m)
                before,after=scores(h,z,m)[:,2].reshape(2,-1)[:,active]
                rows.append(dict(work=work,method=kind,seed=seed,before=(before>=.5).mean(),after=(after>=.5).mean()))
    return pd.DataFrame(rows)

def evaluate_holdout(model_file=Path('models/solo.pt'),head_file=None):
    model=load_model(model_file)
    head=load_head(head_file) if head_file else None
    rows=pd.read_csv('seed/mn.csv').query("split=='test'")
    result_rows=[]
    with np.load('seed/labels.npz') as labels:
        for k in rows.set_id:
            x,m=prepare(np.load('mn/'+k+'.npy'))
            h,z=encode(model,x,m)
            prob=scores(h,z,m,head)
            y=labels[k].astype(bool)
            pred=prob>=.5
            counts=[(pred&y).sum(0),(pred&~y).sum(0),(~pred&y).sum(0)]
            result_rows.append(dict(id=k,exact=int(np.array_equal(pred.mean(0)>=CUTOFFS,y.any(0))),**{c+'_'+q:int(v) for q,arr in zip(['tp','fp','fn'],counts) for c,v in zip(['p','vn','v','c'],arr)}))
    return pd.DataFrame(result_rows)
