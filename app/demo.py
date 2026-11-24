"""双击入口：自定义 HTML/CSS/JS + FastAPI。"""
from pathlib import Path
import sys,threading,webbrowser,urllib.request,json
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
if __name__=='__main__':
    url='http://127.0.0.1:7860'
    try:
        with urllib.request.urlopen(url+'/api/status',timeout=1) as response:
            status=json.load(response)
        if status.get('ready') and status.get('simulation_only'):
            webbrowser.open(url)
            raise SystemExit(0)
    except (OSError,ValueError):
        pass
    from app.server import app
    import uvicorn
    threading.Timer(3,lambda:webbrowser.open(url)).start()
    uvicorn.run(app,host='127.0.0.1',port=7860,log_level='info')
