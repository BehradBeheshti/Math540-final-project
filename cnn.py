import os, math, time, sys, json, hashlib, shutil, copy, csv, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

device='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(3)
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
target=Path(os.getenv('SAVE','study'))
target.mkdir(exist_ok=True,parents=True)
B=32
T=256
H=8
COLS=('p','vn','v','c')
WEIGHT=7421747/torch.tensor([4414115.,2628797.,1899097.,1975470.],device=device)-1
CUT=np.array([.25,.25,.35,.40])
WARM=['B7H','B7I','B7L']
U=['u24','u26','u36','u38']
N=0
def log(*args):
    print(*args,flush=True)
def jsonsave(path,x):
    p=path.with_suffix('.tmp')
    p.write_text(json.dumps(x,indent=1,allow_nan=False))
    p.replace(path)
def flat(x):
    return [q for items in x for q in items]
class Block(nn.Module):
    def __init__(self,incoming,outgoing,shortcut):
        super().__init__()
        self.conv1=nn.Conv2d(incoming,outgoing,3,padding=1)
        self.bn1=nn.BatchNorm2d(outgoing)
        self.conv2=nn.Conv2d(outgoing,outgoing,3,padding=1)
        self.bn2=nn.BatchNorm2d(outgoing)
        self.skip=nn.Conv2d(incoming,outgoing,1)
        self.downsample=nn.Conv2d(outgoing,outgoing,(1,2),stride=(1,2))
        self.shortcut=shortcut
        if not shortcut:self.skip.requires_grad_(False)
    def forward(self,x):
        h=F.leaky_relu(self.bn1(self.conv1(x)))
        h=F.leaky_relu(self.bn2(self.conv2(h)))
        return self.downsample(h+self.skip(x) if self.shortcut else h)

class Model(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.res=name in ['A7on','A7off']
        self.encoder=nn.Sequential()
        if self.res:
            self.encoder=nn.Sequential(Block(1,16,name=='A7on'),Block(16,32,name=='A7on'),Block(32,64,name=='A7on'))
            self.head=nn.Sequential(nn.Linear(1024,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,4))
            return
        pattern='mmaa'
        widths=[1,16,32,64,96]
        for i,k in enumerate(pattern,1):
            stride=(1,2) if k=='s' and i<4 else 1
            add=self.encoder.add_module
            add(f'conv{i}',nn.Conv2d(widths[i-1],widths[i],5,padding=2,stride=stride,bias=False))
            add(f'norm{i}',nn.BatchNorm2d(widths[i]))
            add(f'relu{i}',nn.ReLU())
            if k=='s':pool=nn.Identity()
            else:
                ker=(1,2) if i<4 else (1,3)
                st=(1,2) if i<4 else 1
                pad=0 if i<4 else (0,1)
                pool=nn.AvgPool2d(ker,st,pad,count_include_pad=False) if k=='a' else nn.MaxPool2d(ker,st,pad)
            add(f'pool{i}',pool)
            if i<3:add(f'dropout{i}',nn.Dropout(0 if name=='A4' else .25))
        self.classifier=nn.Linear(1536,4)
    def forward(self,x):
        h=self.encoder(x)[:,:,H:-H].permute(0,2,1,3).flatten(2)
        return self.head(h) if self.res else self.classifier(h)

def concat(xs):
    return np.concatenate(xs,axis=0)
def ht(arr,dtype=None):
    return torch.as_tensor(arr,device=device,dtype=dtype)
class Data:
    def __init__(self,tiny=False,external=False):
        self.tiny=tiny
        mn=pd.read_csv('seed/mn.csv')
        self.m=mn
        
        self.meta=pd.read_csv('seed/ext.csv')
        if not external:self.meta=self.meta.iloc[:0]
        self.groups={k:g.set_id.tolist() for k,g in mn.groupby('split')}
        self.aux=[]
        self.ids=mn.set_id.tolist()+self.meta.id.tolist()
        self.splits={**dict(zip(mn.set_id,mn.split)),**dict(zip(self.meta.id,self.meta.split))}
        self.lens={**dict(zip(mn.set_id,mn.frames)),**dict(zip(self.meta.id,self.meta.frames))}
        self.norm=np.load('seed/normalization.npz')
        assert mn.groupby('work_id').split.nunique().max()==1
        assert set(self.norm['training_ids'])==set(mn.query('split=="train"').id)
        if tiny:self.lens={k:min(v,1600) for k,v in self.lens.items()}
        self.windows={};self.complete={};self.label={}
        n=sum(self.lens.values())+len(self.ids)*(2*H+T)
        self.X=torch.empty((n,128),device=device,dtype=torch.float16)
        self.Y=torch.zeros((n,4),device=device,dtype=torch.uint8)
        self.V=torch.zeros(n,device=device,dtype=torch.bool)
        starts=0
        rng=np.random.default_rng(366)
        with np.load('seed/labels.npz') as labels:
            for k in self.ids:
                size=self.lens[k]
                start=starts+H
                if k.startswith('mn'):
                    y=labels[k][:size]
                    x=np.load('mn/'+k+'.npy',allow_pickle=False)[:size] if not tiny else rng.normal(size=(size,128)).astype(np.float16)
                else:
                    with np.load('ext/'+k+'.npz') as z:
                        x,y=z['x'][:size],z['y'][:size]
                assert x.shape==(size,128) and y.shape==(size,4) and np.isfinite(x).all(),k
                self.label[k]=y
                self.X[start:start+size].copy_(torch.from_numpy(x))
                self.Y[start:start+size].copy_(torch.from_numpy(y))
                self.V[start:start+size]=True
                self.windows[k]=np.arange(0,size,T)+start
                self.complete[k]=np.arange(0,size-T+1,T)+start
                starts+=size+2*H+T
        self.X.masked_fill_(~self.V[:,None],0)
        self.dx=ht(np.arange(-H,T+H))
        self.dy=ht(np.arange(T))
        self.raw_mean=self.norm['mean']
        self.raw_sd=self.norm['std']
        self.trainids=self.groups['train']
        self.configure('A5',42)
        check=concat([self.label[k] for k in self.trainids])
        if not tiny:
            assert check.sum(0).tolist()==[4414115,2628797,1899097,1975470]
            assert len(check)==7421747
            assert len(self.groups['validation'])==41 and len(self.groups['test'])==53
        self.full_steps=math.ceil(len(self.win(self.trainids))/B)
        log('Inputs',len(self.ids),n,'frames including pads',self.full_steps,'steps per pass',device)
    def win(self,ids):
        return concat([self.windows[k] for k in ids])
    def configure(self,run,seed):
        self.trainids=self.groups['train']
        self.mean=ht(self.raw_mean)
        self.inv=ht(1/self.raw_sd)
    def batch(self,pos):
        idx=pos[:,None]+self.dx
        target=pos[:,None]+self.dy
        x=((self.X[idx].float()-self.mean)*self.inv)*self.V[idx].unsqueeze(-1)
        return x[:,None],self.Y[target].float(),self.V[target]
    def matched(self,rng,n,run):
        assert n%20==0
        names=U

        opts=[(k,j) for k in names for j in range(len(self.complete[k+'_nvc']))]
        take=n//20
        ids=concat([rng.permutation(len(opts)) for _ in range(math.ceil(take/len(opts)))])[:take]
        spec={'B7H':10,'B7I':5,'B7L':2}[run]
        choices=['nvc']*spec+['nc']*(10-spec)+['nv']*(10-spec)+['n']*spec
        planned=[]
        for index in ids:
            name,j=opts[index]
            reorder=rng.permutation(choices)
            for mix in reorder:
                planned.append(self.complete[name+'_'+mix][j])
        return rng.permutation(planned)
    def schedule(self,run,seed,epoch,steps):
        rng=np.random.default_rng(seed*100000+epoch)
        train=self.trainids
        aux=[]
        frac=0
        if run in WARM:
            frac=4
            aux=self.matched(np.random.default_rng(seed*9999+epoch),steps*frac,run)
        total=steps*(B-frac)
        pool=self.win(train)
        selected=concat([rng.permutation(pool) for _ in range(math.ceil(total/len(pool)))])[:total]
        if frac:order=np.hstack((selected.reshape(steps,-1),aux.reshape(steps,-1)))
        else:order=selected.reshape(steps,B)
        assert order.shape==(steps,B)
        return ht(order),frac
def loss(z,y,mask,weighted=True):
    result=F.binary_cross_entropy_with_logits(z.float(),y,pos_weight=WEIGHT if weighted else None,reduction='none')
    return (result*mask[:,:,None]).sum()/(mask.sum()*4)
def counts(z,y,valid):
    h=z>=0
    true=y.bool()
    return torch.stack([((a&valid.unsqueeze(2)).sum((0,1))) for a in [h&true,h&~true,~h&true]])
def metric(cnt):
    tp,fp,fn=cnt
    values=2*tp/np.maximum(2*tp+fp+fn,1)
    return dict(macro=float(values.mean()),**dict(zip(COLS,values.tolist())))
def score_logits(z,y):
    prob=1/(1+np.exp(np.clip(-z,-45,45)))
    calls=prob>=.5
    true=y.astype(bool)
    stats=np.stack([(calls&true).sum(0),(calls&~true).sum(0),(~calls&true).sum(0)])
    fraction=calls.mean(0)
    return dict(n=len(y),exact=int(np.array_equal(fraction>=CUT,true.any(0))),**metric(stats),
        **{c+'_'+m:float(q) for c,values in zip(COLS,zip(*stats,fraction,prob.mean(0))) for m,q in zip(['tp','fp','fn','share','mean'],values)})
@torch.inference_mode()
def evaluate(net,data,keys,per=False,detail=None):
    net.eval()
    win=data.win(keys)
    count=torch.zeros((3,4),device=device,dtype=torch.long)
    denom=torch.zeros((),device=device)
    ls=torch.zeros(2,device=device)
    all_z=[]
    for ix in ht(win).split(B*2):
        x,y,m=data.batch(ix)

        z=net(x)
        n=m.sum()
        ls+=torch.stack((loss(z,y,m),loss(z,y,m,False)))*n
        count+=counts(z,y,m)
        denom+=n
        if per:all_z.append(z.reshape(-1,4))
    metrics=metric(count.cpu().numpy())
    metrics['bce'],metrics['plain']=(ls/denom).cpu().tolist()
    metrics['frames']=int(denom)
    assert metrics['frames']==sum(data.lens[k] for k in keys)
    if not per:return metrics
    matrix=torch.cat(all_z).float().cpu().numpy()
    assert np.isfinite(matrix).all()
    perkey={}
    start=0
    for k in keys:
        raw=matrix[start:start+data.lens[k]]
        perkey[k]=score_logits(raw,data.label[k])
        if detail is not None and k in ('mn2220','mn2178'):
            np.savez_compressed(detail/(k+'.npz'),z=raw.astype('float16'),y=data.label[k])
        start+=len(data.windows[k])*T
    assert start==len(matrix)
    metrics['exact']=sum(x['exact'] for x in perkey.values())
    return metrics,perkey
def train_epoch(net,d,opt,scaler,schedule,frac,run):
    net.train()
    losses=torch.zeros((),device=device)
    cnt=torch.zeros((3,4),device=device,dtype=torch.long)
    summary=torch.zeros((2,7),device=device,dtype=torch.long)
    for idx in schedule:
        x,y,valid=d.batch(idx)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
            z=net(x)

        score=loss(z,y,valid)
        scaler.scale(score).backward()
        scaler.step(opt)
        scaler.update()
        losses+=score.detach()
        cnt+=counts(z.detach(),y,valid)
        with torch.no_grad():
            a=y.bool()&valid[:,:,None]
            for row,sl in enumerate([slice(None,-frac or None),slice(-frac,None)] if frac else [slice(None)]):
                lab=a[sl]
                summary[row,:4]+=lab.sum((0,1))
                summary[row,4]+=(lab[:,:,2]&lab[:,:,3]).sum()
                summary[row,5]+=valid[sl].sum()
                summary[row,6]+=((lab.sum(2)==1)&lab[:,:,1:].any(2)).sum()
    return dict(bce=float(losses/len(schedule)),**metric(cnt.cpu().numpy()),exposure=summary.cpu().tolist())
def test_report(net,d,output):
    test,by=evaluate(net,d,d.groups['test'],True,output)
    extra={}
    solo=d.m.query("split=='test' and ensemble=='Solo Cello'").set_id
    q=d.m.query("split=='test' and ensemble=='String Quartet'").set_id
    def tot(rows,key):return sum(by[k][key] for k in rows)
    test.update(solo_correct=tot(solo,'exact'),va_per_min=60*tot(solo,'v_fp')/tot(solo,'n'),
                quartet_recall=tot(q,'v_tp')/(tot(q,'v_tp')+tot(q,'v_fn')),
                solo_cello_recall=tot(solo,'c_tp')/(tot(solo,'c_tp')+tot(solo,'c_fn')))

    for k in extra:
        if k.startswith(('arm','bwv')):
            extra[k]={n:v for n,v in extra[k].items() if n in ('exact','n') or n.endswith(('_share','_mean'))}
    pd.DataFrame.from_dict({**by,**extra},orient='index').rename_axis('id').to_csv(output/'by_recording.csv',float_format='%.8g')
    return test
def run_one(d,run,seed,epochs,tiny=False):
    start=time.monotonic()
    output=target/(run+'_'+str(seed))
    output.mkdir(exist_ok=True)
    if (output/'complete.json').is_file():return
    d.configure(run,seed)
    torch.manual_seed(seed)
    net=Model(run)
    warm=run in WARM
    if warm or run=='Current':net.load_state_dict(torch.load('models/solo.pt',map_location='cpu',weights_only=True)['model'])
    net=net.to(device,memory_format=torch.channels_last)
    steps=400 if warm else int(math.ceil(d.full_steps/10)*10)
    if run=='Current':epochs=0
    elif warm:epochs=2
    if tiny:
        steps=10
        if epochs:epochs=1
    lr=0.000035 if warm else 0.001
    opt=torch.optim.Adam(net.parameters(),lr=lr,foreach=False)
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda',init_scale=256.,growth_interval=1000000)
    history=[]
    meta=dict(run=run,seed=seed,train_recordings=len(d.trainids),warm=warm,params=sum(p.numel() for p in net.parameters() if p.requires_grad),
              steps=steps,epochs=epochs,lr=lr,device=torch.cuda.get_device_name() if device=='cuda' else 'cpu',
              torch=str(torch.__version__),batch=B)
    ck=output/'resume.pt'
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        assert state['meta']==meta
        net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scale'])
        history=state['history']
    log('Start',run,seed,meta['epochs'],'epochs',len(d.trainids),'train')
    for epoch in range(len(history)+1,epochs+1):
        t=time.monotonic()
        schedule,frac=d.schedule(run,seed,epoch,steps)
        torch.manual_seed(seed*100000+epoch)
        fit=train_epoch(net,d,opt,scaler,schedule,frac,run)
        val=evaluate(net,d,d.groups['validation'])

        train=evaluate(net,d,d.trainids) if run=='A5' and not tiny else {}
        current=dict(epoch=epoch,fit=fit,val=val,train=train,seconds=time.monotonic()-t)
        assert np.isfinite(fit['bce']) and np.isfinite(val['bce'])
        if not history or val['macro']>max(q['val']['macro'] for q in history):
            torch.save(dict(model=net.state_dict(),epoch=epoch),output/'best.pt')
        history.append(current)
        jsonsave(output/'history.json',history)
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),scale=scaler.state_dict(),history=history,meta=meta),output/'temp.pt')
        (output/'temp.pt').replace(ck)
        log(run,seed,epoch,round(fit['bce'],4),round(val['bce'],4),round(val['macro'],4),round(current['seconds'],1))
    if not history:
        val=evaluate(net,d,d.groups['validation'])
        best=val;best_epoch=0
    else:
        val=history[-1]['val']
        chosen=max(history,key=lambda q:q['val']['macro'])
        best_epoch=chosen['epoch'];best=chosen['val']

    torch.save(dict(model=net.state_dict(),epoch=epochs),output/'last.pt')
    test=test_report(net,d,output)
    if best_epoch!=epochs:
        net.load_state_dict(torch.load(output/'best.pt',map_location='cpu',weights_only=True)['model'])
        second=output/'validation_best';second.mkdir(exist_ok=True)
        if not tiny:other=test_report(net,d,second)
        else:other=test
    else:other=test
    results=dict(**meta,test=test,val=val,best_epoch=best_epoch,best=best,best_test=other,elapsed=time.monotonic()-start)
    jsonsave(output/'complete.json',results)
    ck.unlink(missing_ok=True)
    log('Done',run,seed,'val %.4f'%val['macro'],'test %.4f'%test['macro'],'exact',test['exact'],'soloFP %.2f'%test['va_per_min'],'qr %.3f'%test['quartet_recall'],'seconds',round(results['elapsed']))

from torch.utils.data import Dataset, DataLoader, RandomSampler
from copy import deepcopy
import random

class FullChunks(Dataset):
    def __init__(self, split, halo):
        self.halo=halo
        rows=pd.read_csv('seed/mn.csv').query('split==@split')
        with np.load('seed/normalization.npz') as n:
            self.mean,self.std=n['mean'],n['std']
        self.arrays={}
        self.windows=[]
        with np.load('seed/labels.npz') as labels:
            for k in rows.set_id:
                x=np.load('mn/'+k+'.npy',mmap_mode='r')
                y=labels[k]
                self.arrays[k]=(x,y)
                self.windows.extend((k,a) for a in range(0,len(x),T))
        self.frames=int(rows.frames.sum())
    def __len__(self):
        return len(self.windows)
    def __getitem__(self,index):
        k,start=self.windows[index]
        x,y=self.arrays[k]
        h=self.halo
        l,r=max(0,start-h),min(len(x),start+T+h)
        a=np.zeros((T+2*h,128),np.float32)
        off=l-start+h
        a[off:off+r-l]=(x[l:r]-self.mean)/self.std
        n=min(T,len(x)-start)
        b=np.zeros((T,4),np.float32)
        b[:n]=y[start:start+n]
        return a[None],b,np.arange(T)<n
class BaseCNN(Model):
    def __init__(self,residual=False):
        super().__init__('A7on' if residual else 'A5')
        self.halo=6 if residual else 8
    def forward(self,x):
        h=self.encoder(x)[:,:,self.halo:-self.halo].permute(0,2,1,3).flatten(2)
        return self.head(h) if self.res else self.classifier(h)
def masked_bce(logits, targets, mask, weight=None):
    loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weight, reduction='none')
    return (loss * mask[..., None]).sum() / (mask.sum() * targets.shape[-1])

def epoch(model, loader, device, weight, optimizer=None, scaler=None):
    model.train(optimizer is not None)
    total, frames = 0., 0
    counts = torch.zeros(3, len(weight), device=device)
    with torch.set_grad_enabled(optimizer is not None):
        for x, y, mask in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            with torch.autocast(device_type=device.type, enabled=scaler is not None and device.type == 'cuda'):
                logits = model(x)
                loss = masked_bce(logits, y, mask, weight)
            assert torch.isfinite(loss), 'Nonfinite loss'
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            n = int(mask.sum())
            total, frames = total + loss.item() * n, frames + n
            predicted, actual = logits.detach() >= 0, y.bool()
            for j, values in enumerate((predicted & actual, predicted & ~actual, ~predicted & actual)):
                counts[j] += (values & mask[..., None]).sum((0, 1))
    assert frames == loader.dataset.frames
    tp, fp, fn = counts.cpu().numpy()
    return total / frames, float((2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean())

def fit_base(residual=False,output='new-base',seed=42):
    from torch.utils.data import DataLoader,RandomSampler
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    dev=torch.device(device)
    net=BaseCNN(residual).to(dev,memory_format=torch.channels_last)
    train=FullChunks('train',net.halo)
    val=FullChunks('validation',net.halo)
    loader=DataLoader(train,batch_size=32,sampler=RandomSampler(train,generator=torch.Generator()))
    valid=DataLoader(val,batch_size=32)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
    path=Path(output);path.mkdir(exist_ok=True)
    best=-1
    for n in range(1,13):
        loader.sampler.generator.manual_seed(seed*100000+n)
        torch.manual_seed(seed*100000+n)
        tr=epoch(net,loader,dev,WEIGHT,opt,scaler)
        va=epoch(net,valid,dev,WEIGHT)
        print(n,tr,va)
        if va[1]>best:
            best=va[1]
            torch.save(dict(model=net.state_dict(),epoch=n),path/'best.pt')

from data import targets
SEED = 42
PASSES = 6
CHECKPOINT_PASSES = (2, 6)
SOLO_SHARES = (0.0, 0.45)
BATCH = 512
LR = 0.0002

def collect_examples(rows, folder, *, isolated=False):
    examples = []
    paths = sorted(folder.glob("*.npz")) if isolated else [folder / f"{rid}.npz" for rid in rows]
    for path in paths:
        with np.load(path, allow_pickle=False) as bundle:
            x, mask = bundle["x"], bundle["mask"]
            if isolated:
                recording = str(bundle["id"].item())
                assert rows[recording]["work_id"] == bundle["work"].item()
                labels = targets(rows[recording])
                y = np.stack([labels[s:s + mask.shape[1]] for s in bundle["starts"]])
                assert (y.any(axis=(0, 1)) == bundle["labels"]).all()
            else:
                y = bundle["y"]
        assert y.shape[:2] == mask.shape and len(y) == len(x)
        examples.append((x, y, mask))
    return tuple(np.concatenate([entry[index] for entry in examples]) for index in range(3))

@torch.inference_mode()
def frame_features(model, data, device):
    x, y, mask = data
    all_x, all_y = [], []
    for start in range(0, len(x), 16):
        stop = start + 16
        batch = torch.from_numpy(x[start:stop]).to(device)
        encoded = model.encoder(batch)[:, :, model.halo:-model.halo].permute(0, 2, 1, 3).flatten(2)
        if start == 0:
            expected = model(batch[:2])
            torch.testing.assert_close(model.classifier(encoded[:2]), expected, atol=1e-4, rtol=1e-4)

        frame = np.arange(mask.shape[1])[None, :]
        offset = np.arange(start, min(stop, len(x)))[:, None]
        selected = mask[start:stop] & ((frame + offset) % 4 == 0)
        all_x.append(encoded[torch.from_numpy(selected).to(device)].cpu())
        all_y.append(torch.from_numpy(y[start:stop][selected]).float())
    return torch.cat(all_x), torch.cat(all_y)

def fit(initial, ordinary, isolated, positive_weight, device, share, *, observe=None):
    features, labels = (value.to(device) for value in ordinary)
    solo_features, solo_labels = (value.to(device) for value in isolated)
    teacher = nn.Linear(initial.in_features, initial.out_features).to(device)
    teacher.load_state_dict(initial.state_dict())
    teacher.requires_grad_(False)
    model = nn.Linear(initial.in_features, initial.out_features).to(device)
    model.load_state_dict(initial.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    generator = torch.Generator().manual_seed(SEED)
    solo_generator = torch.Generator().manual_seed(SEED + 1)
    predictions = teacher(features).sigmoid()
    results = {}
    for epoch in range(1, PASSES + 1):
        losses = []
        for index in torch.randperm(len(features), generator=generator).split(BATCH):
            index = index.to(device)
            output = model(features[index])
            target_loss = F.binary_cross_entropy_with_logits(output, labels[index], pos_weight=positive_weight)
            replay_loss = F.binary_cross_entropy_with_logits(output, predictions[index])
            loss = (1 - share) * (0.5 * target_loss + 0.5 * replay_loss)
            if share:
                extra = torch.randint(len(solo_features), (len(index),), generator=solo_generator).to(device)
                iso_output = model(solo_features[extra])
                iso_loss = F.binary_cross_entropy_with_logits(iso_output, solo_labels[extra],
                                                              pos_weight=positive_weight)
                loss = loss + share * iso_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        assert np.isfinite(losses).all()
        print(f"{share:.0%} solo objective, pass {epoch}, loss {np.mean(losses):.4f}", flush=True)
        if observe is not None:
            observe(share, epoch, model, float(np.mean(losses)))
        if epoch in CHECKPOINT_PASSES:
            results[f"solo{int(share * 100):02d}_pass{epoch}"] = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
    return results

def refine(cache=Path('replay_data'), checkpoint=Path('models/base.pt'),output=Path('new-refinement')):
    rows={row['id']:row for row in csv.DictReader(open('seed/recordings.csv')) if row['split']=='train'}
    model=BaseCNN().eval().to('cpu',memory_format=torch.channels_last)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(state['model'])
    regular=frame_features(model,collect_examples(rows,cache/'train'),'cpu')
    solo=frame_features(model,collect_examples(rows,cache/'train_solo',isolated=True),'cpu')
    assert (len(regular[0]),len(solo[0]))==(36614,3680)
    output.mkdir(exist_ok=True)
    initial=deepcopy(model.classifier)
    for share in SOLO_SHARES:
        for name,head in fit(initial,regular,solo,WEIGHT.cpu(),'cpu',share).items():
            model.classifier.load_state_dict(head)
            torch.save(dict(model=model.state_dict(),epoch=state['epoch']),output/(name+'.pt'))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--runs',nargs='+',choices=['A4','A5',*WARM],required=True)
    cli.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    args=cli.parse_args()
    d=Data(external=any(run in WARM for run in args.runs))
    for seed in args.seeds:
        for name in args.runs:
            run_one(d,name,seed,6)
