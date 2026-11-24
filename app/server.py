"""自定义语音控制实验室 HTTP 服务。只做已保存模型推理，不训练/重评测试集。"""
from __future__ import annotations
import io,json,threading
from pathlib import Path
from contextlib import asynccontextmanager
import numpy as np
import soundfile as sf
import librosa
from fastapi import FastAPI,UploadFile,File,HTTPException
from fastapi.responses import FileResponse,JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from src.config import COMMANDS,SAMPLE_RATE,N_SAMPLES,PREEMPHASIS,PROJECT_ROOT
from src.audio import load_waveform,logmel_spectrogram
from src.predict import CNNPredictor,SVMPredictor

ROOT=PROJECT_ROOT; WEB=ROOT/'app/web'; MAX_BYTES=2*1024*1024
ZH={'on':'开启照明','off':'关闭照明','yes':'确认操作','no':'取消操作','up':'升起窗帘','down':'放下窗帘','stop':'停止移动','go':'开始移动','left':'向左移动','right':'向右移动'}
MODELS={};LOCK=threading.Lock()
@asynccontextmanager
async def lifespan(app):
    MODELS['svm']=SVMPredictor();MODELS['cnn']=CNNPredictor()
    yield

app=FastAPI(title='语音控制实验室',lifespan=lifespan,docs_url=None,redoc_url=None)
app.mount('/static',StaticFiles(directory=WEB),name='static')
@app.middleware('http')
async def safety_headers(request,call_next):
    if request.url.path=='/api/predict':
        raw=request.headers.get('content-length')
        if raw:
            try:
                if int(raw)>MAX_BYTES+65536:
                    return JSONResponse({'detail':'文件超过 2 MB，请使用更短的 WAV。'},status_code=413)
            except ValueError:
                return JSONResponse({'detail':'无效请求长度。'},status_code=400)
    response=await call_next(request)
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['Referrer-Policy']='no-referrer'
    response.headers['Cache-Control']='no-store' if request.url.path.startswith('/api/') else 'no-cache'
    response.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    return response

@app.get('/')
def home():return FileResponse(WEB/'index.html',media_type='text/html')
@app.get('/api/status')
def status():
    metrics=json.loads((ROOT/'results/metrics/test_metrics.json').read_text(encoding='utf-8'))
    return {'ready':bool(MODELS),'commands':[{'word':c,'action':ZH[c]} for c in COMMANDS], 'models':{k:{'accuracy':metrics[k]['accuracy'],'macro_f1':metrics[k]['macro_f1']} for k in ['svm','cnn']},'n_test':metrics['n_test'],'sample_rate':SAMPLE_RATE,'simulation_only':True}
@app.get('/api/samples/{word}/audio')
def audio(word:str):
    if word not in COMMANDS:raise HTTPException(404,'没有这条公开样本。')
    return FileResponse(ROOT/'samples'/f'{word}.wav',media_type='audio/wav')

def _prediction(y,source,duration,offset=0):
    if not np.isfinite(y).all():raise HTTPException(422,'音频含无效数值，请重新录音。')
    rms=float(np.sqrt(np.mean(y*y)))
    if rms<1e-6:raise HTTPException(422,'没有检测到有效声音，请靠近麦克风再试一次。')
    out={}
    with LOCK:
        for key,model in MODELS.items():
            label,confidence,proba=model.predict_wave(y)
            probabilities=[{'word':word,'probability':float(p)} for word,p in zip(model.commands,proba)]
            out[key]={'word':label,'action':ZH[label],'confidence':confidence,'probabilities':sorted(probabilities,key=lambda p:p['probability'],reverse=True)}
        mel=logmel_spectrogram(y)
    # 400个真实波形峰值包络；图不是装饰数据
    envelope=np.max(np.abs(y).reshape(400,40),axis=1);maxv=max(float(envelope.max()),1e-6)
    return {'source':source,'input_seconds':duration,'selected_offset_seconds':offset,'processed_seconds':1,'sample_rate':SAMPLE_RATE,'primary':out['cnn'],'svm':out['svm'],'cnn':out['cnn'],'agree':out['svm']['word']==out['cnn']['word'],'waveform':(envelope/maxv).round(4).tolist(),'mel':mel.round(3).tolist(),'simulation_only':True}

@app.post('/api/samples/{word}/predict')
async def sample(word:str):
    if word not in COMMANDS:raise HTTPException(404,'没有这条公开样本。')
    path=ROOT/'samples'/f'{word}.wav';info=sf.info(path)
    return await run_in_threadpool(_prediction,load_waveform(path),f'公开样本 · {word}',info.duration)

def _decode(data:bytes,filename:str):
    # 不调用shell、ffmpeg或外部解码服务；只接受RIFF PCM/float WAV容器
    if not filename.lower().endswith('.wav') or len(data)<44 or data[:4]!=b'RIFF' or data[8:12]!=b'WAVE':
        raise HTTPException(415,'请选择 WAV 音频。录音会在浏览器中自动转成 WAV。')
    try:
        f=sf.SoundFile(io.BytesIO(data))
        if f.samplerate<8000 or f.samplerate>96000 or f.channels not in [1,2] or f.frames/f.samplerate>8:
            raise HTTPException(422,'请使用 8 秒以内、8–96 kHz 的单声道或双声道 WAV。')
        if f.frames<max(80,int(f.samplerate*.05)):raise HTTPException(422,'音频太短，请完整说出一条指令。')
        duration=f.frames/f.samplerate;sr=f.samplerate;y=f.read(dtype='float32',always_2d=True).mean(axis=1);f.close()
    except HTTPException:raise
    except Exception as e:raise HTTPException(422,'无法读取这段 WAV，请换一个音频文件。') from e
    if not np.isfinite(y).all():raise HTTPException(422,'音频含无效数值，请换一个文件。')
    if sr!=SAMPLE_RATE:y=librosa.resample(y,orig_sr=sr,target_sr=SAMPLE_RATE)
    offset=0
    if len(y)>N_SAMPLES:
        # 对现场录音取能量最高的连续1秒，避免开头等待麦克风导致截掉单词；不改变正式数据协议
        starts=np.arange(0,len(y)-N_SAMPLES+1,160)
        starts=np.unique(np.r_[starts,len(y)-N_SAMPLES])
        sums=np.r_[0,np.cumsum(y.astype(np.float64)**2)]
        start=int(starts[np.argmax(sums[starts+N_SAMPLES]-sums[starts])]);offset=start/SAMPLE_RATE;y=y[start:start+N_SAMPLES]
    if PREEMPHASIS:y=np.r_[y[0],y[1:]-PREEMPHASIS*y[:-1]]
    y=np.pad(y,(0,max(0,N_SAMPLES-len(y))))[:N_SAMPLES].astype(np.float32)
    return y,duration,offset

@app.post('/api/predict')
async def predict(file:UploadFile=File(...)):
    try:
        data=await file.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES:raise HTTPException(413,'文件超过 2 MB，请上传更短的 WAV。')
        y,duration,offset=await run_in_threadpool(_decode,data,file.filename or '')
        return await run_in_threadpool(_prediction,y,'本地音频',duration,offset)
    finally:await file.close()
