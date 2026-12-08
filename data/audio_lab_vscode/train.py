"""合成した差分音で代表スペクトルを学び、合成音と指定フォルダーのWAVで2クラスを学習する。"""
import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from scipy.io import wavfile
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from predict import (FORMAT, LABELS, RATE, features, load_model, load_wav, predict_segment,
                     segments, spectrum)
from synthesize import ENGINE_TO_DRONE_DB, SECONDS, make_scene

BANK_SEEDS = range(91000,91040)
TRAIN_SEEDS = range(167000,167080)
TEST_SEEDS = range(796000,796040)
ROOT = Path(__file__).resolve().parent


def write_demo_audio(where, e, d):
    # Common integer units preserve sample-exact subtraction in all exported stems.
    where.mkdir(parents=True,exist_ok=True)
    eg = np.rint(e*32767).astype(np.int32)
    dr = np.rint(d*32767).astype(np.int32)
    mix = eg+dr
    same = mix-dr
    for name,pcm in [('01_engine.wav',eg),('02_drone.wav',dr),
                     ('03_engine_plus_drone.wav',mix),('04_mixture_minus_drone.wav',same)]:
        if pcm.min() < -32768 or pcm.max() > 32767:
            raise ValueError('PCM range exceeded.')
        wavfile.write(where/name,RATE,pcm.astype('<i2'))
    return eg,dr


def scenes(seeds, split, manifest, export_dir):
    for index,seed in enumerate(seeds):
        ratio=ENGINE_TO_DRONE_DB[index%len(ENGINE_TO_DRONE_DB)]
        e,d,m,r=make_scene(seed,ratio)
        manifest.append((split,seed,ratio,SECONDS))
        if export_dir:
            write_demo_audio(export_dir/split/str(seed),e,d)
        yield seed,ratio,d,m,r


def templates(seeds,manifest,export):
    engine_shapes=[]; drone_shapes=[]
    for _,_,d,_,r in scenes(seeds,'templates',manifest,export):
        for stem,target in ((r,engine_shapes),(d,drone_shapes)):
            for _,part in segments(stem):
                shape,_=spectrum(part)
                target.extend(shape)
    banks=[]
    for rows in (engine_shapes,drone_shapes):
        km=KMeans(n_clusters=24,n_init=5,random_state=1503,max_iter=170)
        centers=km.fit(np.asarray(rows)).cluster_centers_
        centers/=np.linalg.norm(centers,axis=1,keepdims=True)
        banks.append(centers)
    return banks


def standard_features(seeds,banks,manifest,export):
    engine,drone=banks
    cross=drone@engine.T
    x=[]; y=[]
    for _,_,d,m,_ in scenes(seeds,'classifier_train',manifest,export):
        for label,track in enumerate([d,m]):
            for _,part in segments(track):
                x.append(features(spectrum(part),engine,drone,cross)); y.append(label)
    return np.asarray(x),np.asarray(y)


def recording_features(data_dir, banks):
    """ユーザーがフォルダーに入れたWAVを、フォルダー名の正解ラベルで学習する。"""
    engine, drone = banks
    cross = drone @ engine.T
    examples, labels, recordings = [], [], []
    for label, folder in enumerate(('drone_only', 'mix')):
        base = data_dir / folder
        for path in sorted(base.rglob('*')):
            if not path.is_file() or path.suffix.lower() != '.wav':
                continue
            count = 0
            for _, part in segments(load_wav(path)):
                spec = spectrum(part)
                if spec is not None:
                    examples.append(features(spec, engine, drone, cross))
                    labels.append(label)
                    count += 1
            name = path.relative_to(data_dir).as_posix()
            if not count:
                print(f'学習から除外　{name}（有効な0.5秒区間がありません）', flush=True)
            recordings.append({'file': name, 'label': LABELS[label], 'segments': count})
    return examples, labels, recordings


def test_model(model,seeds,manifest,export):
    overall=np.zeros((2,2),dtype=int)
    by_level={level:np.zeros((2,2),dtype=int) for level in ENGINE_TO_DRONE_DB}
    rows=[]
    for seed,ratio,d,m,_ in scenes(seeds,'heldout_test',manifest,export):
        for target,track in enumerate([d,m]):
            for start,part in segments(track):
                pred,score=predict_segment(part,model)
                assert pred in (0,1) and score is not None
                overall[target,pred]+=1
                by_level[ratio][target,pred]+=1
                rows.append((seed,ratio if target else '',start/RATE,LABELS[target],LABELS[pred],round(score,5)))
    return overall,by_level,rows


def write_csv(path,header,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(header);writer.writerows(rows)


def run(out,export=None,data_dir=ROOT/'data'):
    out.mkdir(exist_ok=True,parents=True)
    manifest=[]
    with threadpool_limits(limits=1):
        print('合成した差分エンジン音とプロペラ音のスペクトル学習',flush=True)
        engine,drone=templates(BANK_SEEDS,manifest,export)
        print('混合音とプロペラ音のみを使った境界の学習',flush=True)
        x,y=standard_features(TRAIN_SEEDS,(engine,drone),manifest,export)
        extra_x, extra_y, recordings = recording_features(data_dir, (engine, drone))
        if extra_x:
            x = np.vstack((x, extra_x))
            y = np.concatenate((y, extra_y))
        print(f'data フォルダーから学習に追加した区間　{len(extra_y)}個', flush=True)
        mean=x.mean(axis=0)
        std=np.maximum(x.std(axis=0),.018)
        fit=LogisticRegression(C=.18,solver='lbfgs',max_iter=2000,tol=1e-8,class_weight='balanced')
        fit.fit((x-mean)/std,y)
        path = out / 'model.npz'
        with NamedTemporaryFile(dir=out, suffix='.npz', delete=False) as target:
            working_path = Path(target.name)
        try:
            np.savez_compressed(working_path, format=FORMAT, engine_bank=engine, drone_bank=drone,
                                mean=mean, scale=std, weight=fit.coef_[0], bias=fit.intercept_[0])
            model = load_model(working_path)
            working_path.replace(path)
        finally:
            working_path.unlink(missing_ok=True)
        print('学習に使用しなかった合成音源で検証',flush=True)
        counts,levels,rows=test_model(model,TEST_SEEDS,manifest,export)
    report={'labels_in_order':list(LABELS),'unit_seconds':.5,'scene_seconds':SECONDS,
            'template_pairs':len(BANK_SEEDS),'classifier_training_pairs':len(TRAIN_SEEDS),'test_pairs':len(TEST_SEEDS),
            'template_halfseconds_per_source_type':len(BANK_SEEDS)*SECONDS*2,
            'classifier_training_counts':np.bincount(y).tolist(),
            'additional_recordings':recordings,
            'confusion_rows_true_cols_predicted':counts.tolist(),
            'synthetic_test_accuracy':float(counts.trace()/counts.sum()),
            'by_engine_relative_to_drone_db':{str(k):v.tolist() for k,v in levels.items()}}
    (out/'synthetic_test.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write_csv(out/'synthetic_test.csv',
              ['合成ペアseed','エンジン対ドローン比_dB（混合音）','開始_秒','正解','判定','スコア'],rows)
    write_csv(out/'source_groups.csv',['区分','再生成用seed','混合時のエンジン対ドローン比_dB','音源長_秒'],manifest)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description='合成音源から判定器を再学習します。')
    p.add_argument('--out',type=Path,default=ROOT/'output')
    p.add_argument('--export-audio',type=Path,help='指定時は全ペアの4種類のWAVも保存します。')
    args=p.parse_args()
    report=run(args.out,args.export_audio)
    print(json.dumps(report,ensure_ascii=False,indent=2))
