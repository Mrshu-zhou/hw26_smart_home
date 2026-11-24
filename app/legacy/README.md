# 恢复默认 Gradio 页面

当前 `app/demo.py` 为「智能家居语音实验控制台」改版。

若需回到改版前的默认 Gradio 界面：

```bat
cd /d D:\homework\yuyin\hw26_smart_home
copy /Y app\legacy\demo_gradio_default.py app\demo.py
```

或使用 Git（基线提交 `a870122d284a16f1793b0af772215d8afc8815a3`）：

```bat
git checkout a870122d284a16f1793b0af772215d8afc8815a3 -- app/demo.py
```

然后重新运行 `run_demo.bat`。模型权重与冻结测试结果不受页面回滚影响。

## 独立网页改版前版本

第二版（深色Gradio）备份在 `gradio_console/`。从Git恢复改版前页面：

```bat
git restore --source=1cf761de479e524dc9983e0f6c794ce2d15af456 -- app/demo.py app/static/console.css
```

若旧页面依赖缺失，安装 `requirements-legacy.txt`。不要恢复模型或冻结结果；页面回滚不需要改动它们。
