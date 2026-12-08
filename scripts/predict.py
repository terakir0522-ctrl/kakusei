"""WAV classification at half-second intervals. NumPy/SciPy only for inference."""
import argparse
import csv
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.signal.windows import hann
from scipy.fft import rfft

RATE = 16000
CHUNK = RATE//2
FRAME = 2048
HOP = 256
WINDOW = hann(FRAME, sym=False)
EDGES = np.unique(np.r_[np.arange(3,73), np.rint(np.geomspace(72,769,57)).astype(int)])
GROUPS = np.array_split(np.arange(len(EDGES)-1),20)
FORMAT = 'synthetic-engine-in-drone-halfsecond-v1'
LABELS = ('ドローンのプロペラ音のみ','エンジン音＋ドローンのプロペラ音')
MODEL = Path(__file__).resolve().parent/'output'/'model.npz'


def load_wav(path):
    rate, data = wavfile.read(path)
    if rate<=0 or data.ndim not in (1,2) or len(data)==0:
        raise ValueError('WAVの形式または録音時間を確認してください。')
    if data.dtype==np.uint8:
        audio = (data.astype(float)-128)/128
    elif np.issubdtype(data.dtype,np.signedinteger):
        audio = data.astype(float)/(-int(np.iinfo(data.dtype).min))
    elif np.issubdtype(data.dtype,np.floating):
        audio = data.astype(float)
    else:
        raise ValueError('PCM形式または浮動小数点のWAVを指定してください。')
    if audio.ndim==2:
        audio = audio.mean(axis=1)
    if not np.isfinite(audio).all():
        raise ValueError('WAVに読み取れないサンプルがあります。')
    if rate!=RATE:
        n = len(audio)*RATE//rate
        div = gcd(rate,RATE)
        audio = resample_poly(audio,RATE//div,rate//div)[:n]
    return audio


def segments(x):
    for start in range(0,len(x)-CHUNK+1,CHUNK):
        yield start, x[start:start+CHUNK]


def spectrum(x):
    """Summarize one spectrogram in four successive short time regions."""
    if len(x)!=CHUNK:
        raise ValueError('1区間は0.5秒です。')
    ac = x - x.mean()
    if np.max(np.abs(ac)) < 1e-8:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(ac,FRAME)[::HOP]
    power = np.abs(rfft(frames*WINDOW,axis=1))**2
    power = power.reshape(4,len(frames)//4,-1).mean(axis=1)
    bands = np.add.reduceat(power[:,EDGES[0]:EDGES[-1]],EDGES[:-1]-EDGES[0],axis=1)/np.diff(EDGES)
    floor = np.maximum(bands.max(axis=1,keepdims=True),1e-30)
    relative = np.maximum(bands/floor,1e-9)
    shape = relative**.34
    shape /= np.maximum(np.linalg.norm(shape,axis=1,keepdims=True),1e-12)
    level = np.maximum(10*np.log10(relative),-60)/60
    return shape, level


def features(spectra, engine_bank, drone_bank, cross):
    shape, level = spectra
    e = np.clip(shape@engine_bank.T,0,1)
    d = np.clip(shape@drone_bank.T,0,1)
    # Fit a nonnegative combination of one drone and one engine template.
    de, ee = d[:,:,None], e[:,None,:]
    denom = np.maximum(1-cross**2,1e-6)
    drone_w = (de-cross*ee)/denom
    engine_w = (ee-cross*de)/denom
    one = np.maximum(de*de,ee*ee)
    both = np.where((drone_w>0)&(engine_w>0),de*drone_w+ee*engine_w,one)
    pair_score = np.clip(both.max(axis=(1,2)),0,1)
    drone_score = d.max(axis=1)**2
    gain = (pair_score-drone_score)/np.maximum(1-drone_score,.025)
    comparison = np.column_stack([e.max(axis=1),d.max(axis=1),pair_score,gain])
    coarse = np.column_stack([level[:,g].mean(axis=1) for g in GROUPS])
    return np.r_[e.mean(axis=0),d.mean(axis=0),comparison.mean(axis=0),comparison.std(axis=0),
                 coarse.mean(axis=0),coarse.std(axis=0)]


def load_model(path):
    with np.load(path,allow_pickle=False) as z:
        if str(z['format'])!=FORMAT:
            raise ValueError('モデル形式が一致しません。')
        engine, drone = z['engine_bank'], z['drone_bank']
        mean,scale,beta,bias = z['mean'],z['scale'],z['weight'],float(z['bias'].item())
    dimension = len(engine)+len(drone)+8+2*len(GROUPS)
    if (engine.ndim!=2 or drone.ndim!=2 or engine.shape[1]!=len(EDGES)-1
        or drone.shape[1]!=engine.shape[1] or min(len(engine),len(drone))<1
        or any(v.shape!=(dimension,) for v in [mean,scale,beta]) or np.any(scale<=0)
        or not all(np.isfinite(v).all() for v in [engine,drone,mean,scale,beta,bias])):
        raise ValueError('モデルの数値または特徴量の形を確認してください。')
    return engine,drone,drone@engine.T,mean,scale,beta,bias


def predict_segment(x,model):
    spec = spectrum(x)
    if spec is None:
        return -1,None
    engine,drone,cross,mean,scale,beta,bias = model
    values = features(spec,engine,drone,cross)
    score = float(((values-mean)/scale)@beta+bias)
    return int(score>=0),score


def classify_audio(audio, model):
    """各区間の開始サンプル・判定・スコアを画像とCSVで共有する。"""
    if len(audio) < CHUNK:
        raise ValueError('判定には0.5秒以上の録音が必要です。')
    rows = []
    for start, part in segments(audio):
        label, score = predict_segment(part, model)
        rows.append((start, label, score))
    return rows


def write_predictions(destination, rows):
    if destination.suffix.lower()!='.csv':
        raise ValueError('出力の拡張子は .csv を指定してください。')
    with destination.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['開始_秒','終了_秒','判定','エンジンあり側のスコア'])
        for start,label,score in rows:
            writer.writerow([f'{start/RATE:.1f}',f'{(start+CHUNK)/RATE:.1f}',
                             LABELS[label] if label>=0 else '無音（判定外）',
                             '' if score is None else f'{score:.5f}'])


def classify_file(path, destination, model):
    rows = classify_audio(load_wav(path), model)
    write_predictions(destination, rows)
    return [sum(label == kind for _, label, _ in rows) for kind in (0, 1, -1)]


def main():
    parser=argparse.ArgumentParser(description='ドローンが動作中のWAVを0.5秒ごとに二択判定します。')
    parser.add_argument('wav',type=Path)
    parser.add_argument('--model',type=Path,default=MODEL)
    parser.add_argument('--csv',type=Path)
    args=parser.parse_args()
    out=args.csv or args.wav.with_name(args.wav.stem+'_判定.csv')
    try:
        counts=classify_file(args.wav,out,load_model(args.model))
        print(f'{LABELS[0]} {counts[0]}区間 / {LABELS[1]} {counts[1]}区間 / 無音 {counts[2]}区間')
        print(f'結果　{out}')
    except (OSError,ValueError,KeyError) as err:
        parser.exit(2,f'{err}\n')


if __name__=='__main__':
    main()
