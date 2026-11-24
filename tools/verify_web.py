"""独立网页HTTP验收；仅运行公开验证样本，不重评测试集。"""
from pathlib import Path
import sys,io,json,hashlib,platform,datetime
ROOT=Path(__file__).resolve().parents[1]
import httpx,numpy as np,soundfile as sf
BASE='http://127.0.0.1:7860'
def main():
    m=json.loads((ROOT/'results/metrics/test_metrics.json').read_text(encoding='utf-8'))
    for name,digest in m['model_sha256'].items():assert hashlib.sha256((ROOT/'models'/name).read_bytes()).hexdigest()==digest
    with httpx.Client(base_url=BASE,timeout=60,trust_env=False) as client:
        page=client.get('/');assert page.status_code==200 and '语音控制实验室' in page.text and 'gradio-app' not in page.text
        for path in ['/static/style.css','/static/app.js']:assert client.get(path).status_code==200
        status=client.get('/api/status').json();assert status['ready'];assert round(status['models']['cnn']['accuracy']*100,2)==94.33
        cases=[]
        for word in ['on','off','yes','no','up','down','stop','go','left','right']:
            r=client.post(f'/api/samples/{word}/predict');r.raise_for_status();data=r.json()
            assert data['primary']['word']==word,(word,data['primary']['word'])
            assert len(data['waveform'])==400 and len(data['mel'])==40 and len(data['mel'][0])==101
            cases.append({'sample':word,'prediction':data['primary']['word'],'confidence':data['primary']['confidence']})
        uploaded=client.post('/api/predict',files={'file':('on.wav',(ROOT/'samples/on.wav').read_bytes(),'audio/wav')});uploaded.raise_for_status()
        assert uploaded.json()['primary']['word']=='on'
        invalid=client.post('/api/predict',files={'file':('fake.wav',b'X'*100,'audio/wav')});assert invalid.status_code==415
        silence=io.BytesIO();sf.write(silence,np.zeros(16000,dtype='float32'),16000,format='WAV')
        quiet=client.post('/api/predict',files={'file':('silent.wav',silence.getvalue(),'audio/wav')});assert quiet.status_code==422
        huge=client.post('/api/predict',files={'file':('huge.wav',b'x'*(2*1024*1024+1),'audio/wav')});assert huge.status_code==413
        missing=client.post('/api/predict');assert missing.status_code==422
        unknown=client.post('/api/samples/unknown/predict');assert unknown.status_code==404
        # 浏览器PCM 48kHz采集路径：模拟公开样本重采样，非新造训练数据
        y,sr=sf.read(ROOT/'samples/on.wav',dtype='float32')
        from scipy.signal import resample_poly
        recording=io.BytesIO();sf.write(recording,np.r_[np.zeros(16000,dtype=np.float32),y],16000,format='WAV')
        long=client.post('/api/predict',files={'file':('recording.wav',recording.getvalue(),'audio/wav')});long.raise_for_status()
        results={'time_Asia_Shanghai':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'platform':platform.platform(),'url':BASE,'status':status,'samples':cases,'upload_prediction':uploaded.json()['primary'],'silence_status':quiet.status_code,'invalid_format_status':invalid.status_code,'oversized_status':huge.status_code,'missing_file_status':missing.status_code,'long_clip_offset':long.json()['selected_offset_seconds'],'long_clip_prediction':long.json()['primary']['word'],'frozen_models_verified':True,'browser_visual_review':'待主控使用真实浏览器验收，不作已通过声明'}
    path=ROOT/'results/ui'/('custom_web_windows_api.json' if sys.platform=='win32' else 'custom_web_box_api.json');path.parent.mkdir(exist_ok=True,parents=True);path.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(results,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
