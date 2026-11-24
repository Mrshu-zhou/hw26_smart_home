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
