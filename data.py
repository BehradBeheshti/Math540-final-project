import hashlib,os,time,io,threading,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import pandas as pd,numpy as np,soundfile as sf,requests,soxr,librosa
from threadpoolctl import threadpool_limits
import torch
path=Path('mn')
seed=Path('seed')
url='https://huggingface.co/datasets/DreamyWanderer/MusicNet/resolve/15078b3037afe83bdcacb9cea14232e4debffd2b/data/'
lock=threading.Lock()
use_cuda=torch.cuda.is_available()
device='cuda' if use_cuda else 'cpu'
def spectral(wave):
    n=(len(wave)+255)//256
    if use_cuda:
        with lock,torch.inference_mode():

            x=torch.from_numpy(wave).to(device=device)
            mel=[]
            for i in range(0,n,8192):
                a=i*256
                b=min(i+8192,n)*256
                seg=x[max(0,a-1024):b+1024]
                p=torch.stft(seg,2048,hop_length=256,window=window,pad_mode='constant',return_complex=True)
                first=0 if a==0 else 4
                f=p[:,first:first+(b-a)//256]
                mel.append((10*torch.log10((bank@(f.real.square()+f.imag.square())).clip(min=1e-10))).T)
            return torch.cat(mel).cpu().numpy()
    p=librosa.feature.melspectrogram(y=wave,sr=22050,n_fft=2048,hop_length=256,n_mels=128,fmin=20,center=True,pad_mode='constant',power=2.0,norm='slaney',htk=False)
    return librosa.power_to_db(p,ref=1.0,amin=1e-10,top_db=None).T[:n]
def fetch(row):
    loc=Path(os.environ.get('MUSICNET_AUDIO','raw'))/row.wav_path
    if loc.is_file():
        data=loc.read_bytes()
    else:
        r=requests.get(url+row.wav_path,timeout=(15,90))
        if not r.ok:raise RuntimeError('HTTP '+str(r.status_code))
        data=r.content
    assert hashlib.sha256(data).hexdigest()==row.wav_hash, 'wrong digest'
    wave,rate=sf.read(io.BytesIO(data),dtype='float32')
    assert rate==44100 and wave.shape==(row.samples,)
    return soxr.resample(wave,rate,22050,'HQ')
def one(row):
    f=path/(row.set_id+'.npy')
    if f.exists() and np.load(f,mmap_mode='r').shape==(row.frames,128):return
    wave=fetch(row)
    x=spectral(wave)
    assert x.shape==(row.frames,128) and np.isfinite(x).all()
    if use_cuda and row.id in (1727,1759,2217):
        p=librosa.feature.melspectrogram(y=wave,sr=22050,n_fft=2048,hop_length=256,n_mels=128,fmin=20,center=True,pad_mode='constant',power=2.0,norm='slaney',htk=False)
        error=np.abs(librosa.power_to_db(p,ref=1.0,amin=1e-10,top_db=None).T[:row.frames]-x)
        print(row.id,'mean dB error vs librosa',float(error.mean()),flush=True)
        assert error.mean()<.02
    with f.with_suffix('.tmp').open('wb') as h:np.save(h,x.astype(np.float16))
    f.with_suffix('.tmp').replace(f)
def prepare():
    global window,bank
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    path.mkdir(exist_ok=True)
    rows=pd.read_csv(seed/'mn.csv')
    assert len(rows)==325 and rows.groupby('work_id').split.nunique().max()==1
    window=torch.hann_window(2048,device=device)
    bank=torch.from_numpy(librosa.filters.mel(sr=22050,n_fft=2048,n_mels=128,fmin=20,norm='slaney',htk=False)).to(device)
    print('Log-mel preparation',torch.cuda.get_device_name(0) if use_cuda else 'CPU',len(rows),flush=True)
    todo=list(rows.itertuples())
    t=time.time()
    for attempt in range(5):
        failed=[]
        with threadpool_limits(limits=1),ThreadPoolExecutor(int(os.getenv('WORKERS','5'))) as workers:
            tasks={workers.submit(one,r):r for r in todo}
            for i,job in enumerate(as_completed(tasks)):
                try:job.result()
                except Exception as exc:
                    failed.append(tasks[job])
                    if len(failed)<=4:print('Retry needed',tasks[job].id,type(exc).__name__,str(exc)[:80],flush=True)
                    if i<9 and len(failed)==8:
                        for task in tasks:task.cancel()
                        raise RuntimeError('Initial downloads failed. Check source access.') from exc
                if i%25==0 or i+1==len(todo):print('Prepared',len(list(path.glob('mn*.npy'))),'of 325',int(time.time()-t),'s',flush=True)
        if not failed:break
        todo=failed
        time.sleep(10*2**attempt)
    if failed:raise RuntimeError([r.id for r in failed])
    print('MUSICNET READY',flush=True)

def unpack(name, folder='inputs'):
    import zipfile
    folder=Path(folder)
    f=folder/name
    if name=='context.zip' and not f.exists():
        with f.open('wb') as out:
            for i in range(5):
                with (folder/f'context.zip.part{i:02d}').open('rb') as source:
                    import shutil
                    shutil.copyfileobj(source,out)
    expected=json.loads((seed/'input-hashes.json').read_text())[name]
    with f.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==expected
    with zipfile.ZipFile(f) as archive:
        assert all(not Path(x).is_absolute() and '..' not in Path(x).parts for x in archive.namelist())
        archive.extractall('.')

import csv,math,struct
from collections import defaultdict
HERE = Path(__file__).resolve().parent
PROJECT = HERE
OUT = HERE / "replay_data"
LOCAL_AUDIO = Path(os.environ.get("MUSICNET_DATA", "raw"))
BASE = "https://huggingface.co/datasets/DreamyWanderer/MusicNet/resolve/15078b3037afe83bdcacb9cea14232e4debffd2b/data/"
IDS = (1, 41, 42, 43)
LENGTH, HALO, SAMPLES_PER_FRAME = 256, 8, 512
THREAD = threading.local()
NORMALIZATION = np.load(PROJECT / "seed/normalization.npz")
MEAN, STD = NORMALIZATION["mean"], NORMALIZATION["std"]

def section(row, start, end):
    local = LOCAL_AUDIO / row["wav_path"]
    if local.is_file():
        with local.open("rb") as wav:
            wav.seek(start)
            return wav.read(end + 1 - start)
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
    base = BASE + row["wav_path"]
    last_error = None
    for attempt in range(4):
        try:
            url = f"{base}?section={start}-{end}"
            with THREAD.session.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(12, 35)) as response:
                response.raise_for_status()
                expected = f"bytes {start}-{end}/"
                if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                    raise ValueError(f"Unexpected byte range for recording {row['id']}")
                data = response.content
            if len(data) != end + 1 - start:
                raise ValueError(f"Short WAV read for recording {row['id']}")
            return data
        except (requests.RequestException, ValueError) as exc:
            last_error = f"{type(exc).__name__} {getattr(getattr(exc, 'response', None), 'status_code', '')}"
            if attempt < 3:
                time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"{row['id']}: range {start}-{end} failed ({last_error})")

def wav_layout(row):
    head = section(row, 0, 255)
    assert head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    i = 12
    while i + 8 <= len(head):
        kind, size = struct.unpack_from("<4sI", head, i)
        offset = i + 8
        if kind == b"fmt ":
            fmt, channels, rate, _, block, bits = struct.unpack_from("<HHIIHH", head, offset)
            assert (fmt, channels, rate, block, bits) == (3, 1, 44100, 4, 32)
        if kind == b"data":
            assert size == int(row["samples"]) * 4
            return offset
        i = offset + size + size % 2
    raise ValueError(f"No WAV data header for {row['id']}")

def targets(row):
    path = LOCAL_AUDIO / row["csv_path"]
    if not path.is_file():
        path = HERE / "annotation_cache" / row["csv_path"]
        if not path.is_file():
            response = requests.get(BASE + row["csv_path"], timeout=(12, 35))
            response.raise_for_status()
            raw = response.content
            if hashlib.sha256(raw).hexdigest() != row["annotation_sha256"]:
                raise ValueError(f"Annotation digest mismatch for {row['id']}")
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            temp.write_bytes(raw)
            temp.replace(path)
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["annotation_sha256"]
    n = (int(row["samples"]) + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME
    delta = np.zeros((n + 1, len(IDS)), dtype=np.int32)
    for note in csv.DictReader(io.StringIO(raw.decode())):
        instrument = int(note["instrument"])
        if instrument in IDS:
            col = IDS.index(instrument)
            start, end = ((int(note[k]) + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME for k in ("start_time", "end_time"))
            delta[start, col] += 1
            delta[end, col] -= 1
    return np.cumsum(delta[:-1], axis=0) > 0

def sample_starts(row, frames):
    n = math.ceil(frames / LENGTH)
    stride = 72 if row["split"] == "train" else 40
    count = min(n, max(2, math.ceil(n / stride)))
    rng = np.random.default_rng(np.random.SeedSequence([540, int(row["id"])]))
    edges = np.linspace(0, n, count + 1, dtype=int)
    return [LENGTH * int(rng.integers(a, b)) for a, b in zip(edges, edges[1:])]

def feature_window(row, offset, start, frames):

    first = max(0, start - HALO - 16) * SAMPLES_PER_FRAME
    stop = min(int(row["samples"]), (start + LENGTH + HALO + 16) * SAMPLES_PER_FRAME)
    raw = section(row, offset + 4 * first, offset + 4 * stop - 1)
    wav = np.frombuffer(raw, dtype="<f4")
    audio = soxr.resample(wav, 44100, 22050, quality="HQ")
    if len(audio) < math.ceil(len(wav) / 2):
        audio = np.pad(audio, (0, 1))
    power = librosa.feature.melspectrogram(y=audio, sr=22050, n_fft=2048, hop_length=256,
            n_mels=128, fmin=20, center=True, pad_mode="constant", power=2., norm="slaney", htk=False)
    db = librosa.power_to_db(power, ref=1.0, amin=1e-10, top_db=None).T
    idx = np.arange(start - HALO, start + LENGTH + HALO)
    valid = (idx >= 0) & (idx < frames)
    x = np.zeros((1, LENGTH + 2 * HALO, 128), dtype=np.float32)
    x[0, valid] = (db[idx[valid] - first // SAMPLES_PER_FRAME] - MEAN) / STD
    return x, valid

def prepare_one(row):
    destination = OUT / row["split"] / f"{row['id']}.npz"
    if destination.is_file():
        return
    all_y = targets(row)
    offset = wav_layout(row)
    starts = sample_starts(row, len(all_y))
    xs, ys, masks, contexts = [], [], [], []
    for s in starts:
        x, context = feature_window(row, offset, s, len(all_y))
        active = min(LENGTH, len(all_y) - s)
        y = np.zeros((LENGTH, len(IDS)), dtype=bool)
        y[:active] = all_y[s:s + active]
        xs.append(x)
        contexts.append(context)
        ys.append(y)
        masks.append(np.arange(LENGTH) < active)
    temporary = destination.with_suffix(".tmp.npz")
    np.savez(temporary, x=np.stack(xs), y=np.stack(ys), mask=np.stack(masks), context=np.stack(contexts),
             starts=starts, full_positive=all_y.sum(0), full_frames=len(all_y), work=row["work_id"])
    temporary.replace(destination)

SOLO_INSTRUMENTS = (41, 42, 43)
SOLO_LENGTH = 128
CONTEXT = 16
LIMIT = 24

def find_passages(row):
    targets(row)
    loc=LOCAL_AUDIO / row["csv_path"]
    digest=(loc if loc.is_file() else HERE / "annotation_cache" / row["csv_path"]).read_bytes()
    assert hashlib.sha256(digest).hexdigest() == row["annotation_sha256"]
    ids = {int(value): i for i, value in enumerate(row["instrument_ids"].split(";"))}
    frames = math.ceil(int(row["samples"]) / SAMPLES_PER_FRAME)
    delta = np.zeros((frames + 1, len(ids)), dtype=np.int64)
    for note in csv.DictReader(io.StringIO(digest.decode())):
        instrument = ids[int(note["instrument"])]
        start, end = [(int(note[key]) + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME
                      for key in ("start_time", "end_time")]
        delta[min(start, frames), instrument] += 1
        delta[min(end, frames), instrument] -= 1
    active = np.cumsum(delta[:-1], axis=0) > 0
    total = active.sum(axis=1)
    choices = {}
    for instrument in SOLO_INSTRUMENTS:
        if instrument not in ids:
            continue
        target = active[:, ids[instrument]]
        others = np.r_[0, np.cumsum(total - target > 0)]
        target_count = np.r_[0, np.cumsum(target)]
        start = np.arange(CONTEXT, frames - SOLO_LENGTH - CONTEXT + 1)
        isolated = others[start + SOLO_LENGTH + CONTEXT] == others[start - CONTEXT]
        sounding = target_count[start + SOLO_LENGTH] - target_count[start]
        available = start[isolated & (sounding >= SOLO_LENGTH * 0.45)]
        if len(available):
            first = int(available[0])
            last = int(available[-1])
            choices[instrument] = [first, last] if last - first >= SOLO_LENGTH else [first]
    return choices

def input_for(example, root):
    row, instrument, starts = example
    folder = root / f"{row['split']}_solo"
    path = folder / f"{row['id']}_{instrument}.npz"
    if path.is_file():
        return path.name
    offset = wav_layout(row)
    frames = math.ceil(int(row["samples"]) / SAMPLES_PER_FRAME)
    inputs = [feature_window(row, offset, start, frames)[0] for start in starts]
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, x=np.stack(inputs), mask=np.ones((len(inputs), SOLO_LENGTH), dtype=bool),
                        labels=np.array([value == instrument for value in IDS]),
                        id=int(row["id"]), work=row["work_id"], starts=starts)
    temp.replace(path)
    return path.name

def prepare_refinement():
    global LENGTH
    rows=sorted((r for r in csv.DictReader((seed/'recordings.csv').open()) if r['split']=='train'),key=lambda row:(row['work_id'],int(row['id'])))
    LENGTH=256
    (OUT/'train').mkdir(parents=True,exist_ok=True)
    for row in rows:
        prepare_one(row)
    groups=defaultdict(list)
    LENGTH=128
    for row in rows:
        for instrument,starts in find_passages(row).items():
            groups[instrument].append((row,instrument,starts))
    (OUT/'train_solo').mkdir(exist_ok=True)
    for instrument, examples in sorted(groups.items()):
        works={}
        for example in examples:
            works.setdefault(example[0]['work_id'],example)
        diverse=list(works.values())
        chosen=(diverse+[e for e in examples if e not in diverse])[:24 if instrument!=43 else len(examples)]
        for example in chosen:
            input_for(example,OUT)
    LENGTH=256
