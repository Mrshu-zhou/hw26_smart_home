"""真实 WAV 头核对；导出 3 条/类的人工试听清单和前后处理图。"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from src.config import *
from src.audio import load_waveform,mfcc_stat_vector
from src.utils import ensure_dirs,setup_matplotlib,save_json

def main():
    ensure_dirs();setup_matplotlib()
    import matplotlib.pyplot as plt
    out=RESULTS_DIR/'audit';out.mkdir(exist_ok=True)
    rows=[];bad=[]
    for split in ['train','val','test']:
        df=pd.read_csv(SPLITS_DIR/f'{split}.csv')
        for row in df.itertuples():
            try:
                a=sf.info(RAW_DATA_DIR/row.rel_path)
                rows.append({'rel_path':row.rel_path,'split':split,'speaker':row.speaker,'label':row.label,'sr':a.samplerate,'frames':a.frames,'channels':a.channels,'seconds':a.duration,'subtype':a.subtype})
            except Exception as e:bad.append({'path':row.rel_path,'error':str(e)})
    frame=pd.DataFrame(rows);frame.to_csv(out/'wav_headers.csv',index=False)
    summary={'n_files':len(frame),'bad_files':bad,'sample_rates':{str(k):int(v) for k,v in frame.sr.value_counts().items()},'channels':{str(k):int(v) for k,v in frame.channels.value_counts().items()},'duration_min':float(frame.seconds.min()),'duration_max':float(frame.seconds.max()),'shorter_than_1s':int((frame.frames<16000).sum())}
    for split in ['train','val','test']:
        for kind in ['svm','logmel']:
            p=CACHE_DIR/f'{kind}_{split}.npy'
            if p.exists():summary[f'{kind}_{split}_finite']=bool(np.isfinite(np.load(p,mmap_mode='r')).all())
    save_json(out/'data_quality.json',summary)
    train=pd.read_csv(SPLITS_DIR/'train.csv');example=[]
    for label in COMMANDS:
        for row in train[train.label==label].sort_values('rel_path').head(3).itertuples():
            y=load_waveform(RAW_DATA_DIR/row.rel_path,preemphasis=0)
            example.append({'label':label,'rel_path':row.rel_path,'speaker':row.speaker,'rms':float(np.sqrt(np.mean(y*y))),'zcr':float(librosa.feature.zero_crossing_rate(y).mean()),'listening_notes':'待组员实际试听后填写：停顿/含混/语速/噪声；客观量不代表人工听感'})
    pd.DataFrame(example).to_csv(out/'listening_checklist_30.csv',index=False)
    # choose naturally shortest training example, not test performance selection
    short=frame[frame.split=='train'].sort_values('seconds').iloc[0]
    raw,sr=sf.read(RAW_DATA_DIR/short.rel_path,dtype='float32');processed=load_waveform(RAW_DATA_DIR/short.rel_path)
    fig,axs=plt.subplots(3,1,figsize=(10,7),constrained_layout=True)
    axs[0].plot(np.arange(len(raw))/sr,raw,linewidth=.7);axs[0].set_title(f'原始波形 {short.rel_path} / {len(raw)/sr:.3f}s')
    axs[1].plot(np.arange(len(processed))/SAMPLE_RATE,processed,linewidth=.7);axs[1].set_title('16kHz + 预加重0.97 + 尾部补零/截断至1秒')
    rms=librosa.feature.rms(y=processed,frame_length=400,hop_length=160)[0];zcr=librosa.feature.zero_crossing_rate(processed,frame_length=400,hop_length=160)[0]
    axs[2].plot(np.arange(len(rms))*.01,rms,label='RMS');axs[2].plot(np.arange(len(zcr))*.01,zcr,label='ZCR');axs[2].legend();axs[2].set_title('短时 RMS 与过零率（40? 无：400点窗/160点帧移）')
    axs[2].set_title('短时 RMS 与过零率（400 点窗 / 160 点帧移）')
    for ax in axs:ax.set_xlim(0,1);ax.set_xlabel('时间 / s')
    fig.savefig(out/'preprocess_rms_zcr.png');plt.close(fig)
    # explicit final feature table with anonymous speakers and dimensions
    train['svm_dim']=240;train['cnn_shape']='1x40x101';train.head(10).to_csv(out/'feature_table_example.csv',index=False)
    (out/'mfcc_vector_example.txt').write_text(str(mfcc_stat_vector(processed)[:20].tolist()),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
