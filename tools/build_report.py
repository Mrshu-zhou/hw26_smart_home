"""保留用户 Word 模板布局填写报告草稿；不捏造分工或人工听感。"""
from pathlib import Path
import json,shutil
import pandas as pd
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
ROOT=Path(__file__).resolve().parents[1]
TEMPLATE=ROOT/'reports'/'课程报告原始模板.docx'
def load_authors():
    path = ROOT/'reports'/'author.local.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    return {
        'member_a_name': '组员甲',
        'member_a_id': '学号待填',
        'member_b_name': '组员乙',
        'member_b_id': '学号待填',
    }

AUTHORS = load_authors()
OUTPUT = ROOT/'reports'/f"{AUTHORS['member_a_id']}_{AUTHORS['member_b_id']}_智能家居语音指令识别_报告草稿.docx"

def main():
 d=Document(TEMPLATE)
 paragraphs=list(d.paragraphs)
 m=json.loads((ROOT/'results/metrics/test_metrics.json').read_text())
 log=json.loads((ROOT/'models/cnn_train_log.json').read_text())
 text={
 0:'《语音信号处理》课程大作业实验报告（草稿）',
 1:'AI 协助生成，待组员独立复核修改；不得直接声明独立完成。班级、提交日期及实际分工待确认。',
 5:'研究问题：仅根据约1秒的短语音，能否在说话人不重叠的条件下区分十类英文智能家居指令？比较 MFCC 统计特征 SVM 与 log-Mel 小型 CNN。',
 8:'分类：on、off、yes、no、up、down、stop、go、left、right，共10类闭集。每类约3723–4044条，近似平衡；不同说话人贡献条数可能不均。',
 11:'面向英文智能家居开关、方向与确认命令的离线识别演示。仅模拟分类，不连接真实家电，不声称具备开放集拒识或安全控制能力。',
 14:'主报告 macro-F1，辅助报告 Accuracy、weighted-F1、逐类 precision/recall/F1 与混淆矩阵。SVM选择按验证准确率、同分再比较macro-F1；CNN按验证准确率选择检查点。未按测试结果改模型。',
 17:'Google Speech Commands v0.02，真实公开语音。https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz 。SHA-256：af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58。下图为训练集真实音频的波形/谱图，不是伪造数据。',
 20:'共38546条，2492位匿名说话人。训练30769条/2008人；验证3703条/245人；测试4074条/239人。核对全部WAV头：38546条均16kHz单声道；3571条短于1秒；最短0.298625s，最长1s；0条损坏，特征均有限。见results/audit/data_quality.json。',
 23:'使用官方validation_list.txt与testing_list.txt，其余归训练。随机种子42；speaker ID取文件名_nohash_之前。train/val、train/test、val/test均0位说话人交集。同一人的同源片段及增强只能留在同一集合。不能按条随机分，否则同一说话人的声纹会泄漏并高估新说话人性能。',
 26:'核心代码src/audio.py::load_waveform：soundfile读取→转单声道→librosa.resample到16kHz→预加重y[t]-0.97y[t-1]→尾补零/截断到16000点。未做降噪或VAD，以免额外裁掉词尾；预加重强调高频但改变音色，截断长录音可能丢失后部。正式数据原长≤1秒，主要是补零。下图包含真实短录音处理前后及RMS/ZCR。',
 29:'已按路径固定选择训练集每类3条，共30条，导出results/audit/listening_checklist_30.csv（匿名speaker、路径、RMS、ZCR）。人工试听的停顿、含混、语速与噪声听感尚待组员实际播放后填写，不用客观数值冒充已试听。samples/另附每类1条公开验证集WAV供演示，非独立测试。',
 32:'核心代码src/audit_data.py：RMS=sqrt(mean(frame²))，ZCR=符号变化比例，帧长400、帧移160点；波形以t=n/16000绘制。下图显示短录音补零后的尾部静音，填充不增加真实语音。预加重后幅度不可直接与原始能量当作同一量比较。',
 35:'核心代码librosa.stft(y,n_fft=400,hop_length=160,win_length=400,center=True)，输出20log10幅度/最大幅度。25ms窗、10ms帧移，频点间距40Hz；较短窗有利于定位短辅音但频率分辨率有限。图上可见发音段能量及频带差异；不据此强行估计未可靠辨识的基频或谐波。',
 38:'观察：on/off、go/no等共享元音结构，短辅音与时序可能更重要；统计池化会丢时序，保留时频结构的CNN值得对照。该结论基于图形观察，具体听感仍需人工核实。',
 41:'SVM：20维MFCC及Δ、ΔΔ，分别沿帧取mean/std/max/median，20×3×4=240维。CNN：40 Mel频带×101帧，按句零均值/单位方差归一化。代码src/audio.py::mfcc_stat_vector/logmel_spectrogram，特征缓存src/features.py。',
 44:'本次box版本：librosa 1.0.1、soundfile 0.14.0、scikit-learn 1.9.1、PyTorch 2.15.0+cpu，Python 3.13.5；Windows本机Python3.12独立venv验证另见local_verification.json。窗400点/25ms，帧移160点/10ms；Mel40，MFCC20。',
 47:'SVM使用StandardScaler，只在训练集fit；验证/测试只transform。保留240维不做筛选，因维数相对样本数较小。额外PCA仅对训练集拟合用于可视化，不输入分类器；前2主成分解释约16.47%方差，二维投影类别重叠，不代表高维不可分。代码src/feature_viz.py。',
 50:'data/splits/*.csv字段：rel_path、label、label_id、speaker、split、filename。SVM训练30769×240、验证3703×240、测试4074×240；CNN分别N×1×40×101；y为0–9标签。特征缓存顺序与CSV一致，实例表见results/audit/feature_table_example.csv。',
 54:'SVM：StandardScaler+LinearSVC或RBF-SVC，实际在30769条训练集拟合。SmallCNN：Conv(1,16)/BN/ReLU/Pool→Conv(16,32)/BN/ReLU/Pool→Conv(32,64)/BN/ReLU/Pool→GAP→FC64→Dropout0.3→FC10，28330可训练参数；不是预训练推理。入口src/train_svm.py、src/train_cnn.py。',
 56:'统一官方说话人划分。SVM统计MFCC作为传统基线，小CNN保留局部时频结构。验证集比较Linear C=0.1/1/10与RBF C=1/10，gamma=scale；最优Linear C=10。未继续基于测试集增加候选。',
 59:'CNN AdamW，lr=1e-3、weight_decay=1e-4、batch64，最多25轮，验证准确率学习率调度/早停耐心6轮。仅训练时±8帧时间平移。CPU训练约339.7秒，最佳验证0.9476（第20轮）；已跑25轮，未触发早停。日志models/cnn_train_log.json。单种子一次实验，不声称跨种子稳定性。',
 61:'joblib.dump保存SVM及仅用验证集拟合的概率校准器；torch.save保存CNN state_dict。models/svm_best.joblib、cnn_best.pt；cnn_last.pt保留续训状态。src/predict.py重新加载权重供系统复用；程序不在演示时训练。冻结测试结果后禁止原位重训，需新的独立输出目录。',
 64:'1. 实验结果记录表（统一4074条独立测试样本；主指标macro-F1）',
 68:'核心代码src/evaluate.py；逐类指标与混淆矩阵如下。SVM accuracy 0.7732、macro-F1 0.7726；CNN accuracy 0.9433、macro-F1 0.9433。CNN准确率提升17.01个百分点；测试错误率由22.68%降至5.67%。单次实验无方差估计，未验证现场噪声域。测试预测保存后错误分析只读缓存，不再次推理或调参。',
 70:'核心代码src/error_analysis.py读取test_predictions.npz，按频繁混淆对选取高/低置信误判，每模型12例。下面列6个匿名CNN案例及其波形/Mel证据，统计为真实预测；原因仅是基于图谱的可能解释，未经人工听感确认，不能当作录音质量事实。CNN常见go→no16次，no→go13次，go→down12次，down→go11次，up→off11次。',
 74:'Gradio本地页面：音频录制/上传或公开样例→统一预处理→SVM统计特征/CNN log-Mel→加载持久化模型→显示类别与概率。只在127.0.0.1:7860监听，不开启公网share；音频不上传外部推理服务，演示不控制家电。',
 77:'用户可录音/上传wav，选择samples中公开验证样本，同时比较两模型概率。空输入给提示、读取错误显示错误、静音/非有限值拒绝。长于1秒仅前1秒，过短补零，可能丢信息；最高概率不能替代正确性保证。界面实拍截图待补（当前执行子任务无浏览器截图工具，不伪造截图）；启动/接口证据见results/local_verification.json。',
 80:'Windows：项目根目录 .venv\\Scripts\\python.exe app\\demo.py；默认http://127.0.0.1:7860，或双击run_demo.bat。已交付模型无需完整数据集即可运行；训练数据由src/download_data.py下载并SHA-256验证，缓存均在项目内部。实际启动与公开样例推理测试见local_verification.json；完整本机依赖锁见requirements-lock-windows.txt。',
 82:'在说话人无泄漏的十类英文指令任务上，小型CNN测试准确率94.33%、macro-F1 94.33%，显著高于MFCC统计SVM的77.32%/77.26%。本组统计特征上RBF未优于线性，保留局部时频结构比换核更有效。系统将训练模型转为可上传/录音的离线演示，但仍是闭集识别，没有可靠未知词拒识。下一步应在预先定义的新说话人/真实噪声集上验证，而非继续用现有测试集调参。人工试听、实际分工与诚信合规仍待组员核实。',
 85:'本项目在课程作业助手协助下完成工程实现与调试；代码及报告草稿由 AI 协助生成，实验设计、数据划分、训练与结果由本项目脚本复现。尚待学生独立阅读、复核和修改，不声称已独立完成。测试集未用于调参。若课程仅允许 AI 辅助调试、润色，本草稿尚不符合该范围，需依教师要求调整。'
 }
 for i,value in text.items():
    paragraphs[i].text=value
    for r in paragraphs[i].runs:r.font.color.rgb=RGBColor(0,0,0)
 # remove blue colors from remaining headings, retained styles/layout
 for p in d.paragraphs:
    for r in p.runs:r.font.color.rgb=RGBColor(0,0,0)
 cover=d.tables[0]
 vals=['基于语音特征的智能家居语音指令识别','26（进阶级，分类）',f"{AUTHORS['member_a_name']} / {AUTHORS['member_a_id']} / 班级待填", f"{AUTHORS['member_b_name']} / {AUTHORS['member_b_id']} / 班级待填",'Gradio本地录音/上传界面；SVM与小型CNN对照','待成员填写（本稿生成日期：2026-11-24）','实际分工待两位组员确认；不虚构个人完成模块。代码及报告为AI协助生成草稿，需各自理解并修改。']
 for r,v in zip(cover.rows,vals):r.cells[1].text=v
 table=d.tables[1]
 for row,key,name in [(table.rows[1],'svm','MFCC统计特征+线性SVM (C=10)'),(table.rows[2],'cnn','log-Mel+SmallCNN（28330参数）')]:
    b=m[key]
    vals=[name,'官方说话人分组；无泄漏',f'{b["accuracy"]:.4f}',f'{b["macro_f1"]:.4f}',f'{min(x["recall"] for x in b["per_class"]):.4f}','独立测试4074条，仅评估一次']
    for c,v in zip(row.cells,vals):c.text=v
 def add_after(anchor,text='',image=None,code=False):
    p=d.add_paragraph()
    anchor._p.addnext(p._p)
    if image:
        p.add_run().add_picture(str(ROOT/image),width=Inches(6.0))
    else:
        r=p.add_run(text)
        if code:r.font.name='Consolas';r.font.size=Pt(8)
    return p
 for idx,img in [(17,'results/timefreq/logmel_grid.png'),(26,'results/audit/preprocess_rms_zcr.png'),(35,'results/timefreq/per_class/on.png'),(41,'results/timefreq/confusable_pairs.png'),(47,'results/audit/train_pca.png'),(59,'results/figures/cnn_training_curves.png')]:
    add_after(paragraphs[idx],image=img)
 anchor=paragraphs[68]
 for img in ['results/figures/per_class_f1_compare.png','results/figures/svm_confusion_counts.png','results/figures/cnn_confusion_counts.png']:
    anchor=add_after(anchor,image=img)
 # per-class table after evaluation figures
 pc=d.add_table(rows=1,cols=5);pc.style=d.tables[1].style
 for c,v in zip(pc.rows[0].cells,['类别','SVM P/R/F1','CNN P/R/F1','测试数','备注']):c.text=v
 for s,c in zip(m['svm']['per_class'],m['cnn']['per_class']):
    cells=pc.add_row().cells
    vals=[s['label'],f"{s['precision']:.3f}/{s['recall']:.3f}/{s['f1']:.3f}",f"{c['precision']:.3f}/{c['recall']:.3f}/{c['f1']:.3f}",str(c['support']),'同一测试划分']
    for cell,v in zip(cells,vals):cell.text=v
 anchor._p.addnext(pc._tbl)
 # six actual anonymous error cases, preserve order
 cases=json.loads((ROOT/'results/errors/error_analysis.json').read_text())['SmallCNN']['cases']
 anchor=paragraphs[70]
 for i in [0,1,2,4,6,8]:
    c=cases[i]
    anchor=add_after(anchor,f"案例：{c['rel_path']}；匿名说话人{c['speaker']}；真实{c['true']}→预测{c['pred']}；预测概率{c['confidence']:.3f}。可能解释（待试听）：{c['comment']}")
    anchor=add_after(anchor,image=c['figure'])
 # critical short source excerpts, references to full runnable files
 add_after(paragraphs[26],"y = librosa.resample(y, orig_sr=file_sr, target_sr=16000)\ny = np.append(y[0], y[1:] - 0.97*y[:-1])\ny = np.pad(y, (0, max(0, 16000 - len(y))))[:16000]\n# 完整边界处理见src/audio.py；此处为流程摘录。",code=True)
 add_after(paragraphs[41],"for feat in (mfcc, delta, delta2):\n    parts.extend([feat.mean(1), feat.std(1), feat.max(1), np.median(feat,axis=1)])\nreturn np.concatenate(parts).astype(np.float32)",code=True)
 add_after(paragraphs[59],"logits = model(xb); loss = criterion(logits, yb)\noptimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()\n# 验证集准确率提升时保存cnn_best.pt，完整早停与检查点逻辑见src/train_cnn.py。",code=True)
 # actual source mapping/auditable state
 d.add_heading('附录：复现与提交前核对',level=1)
 d.add_paragraph('README.md给出Windows安装、下载与运行命令；models含两模型权重，results含真实指标、图表与24个错误案例。测试冻结校验模型SHA-256，禁止原位反复重评。重新完整训练请复制纯代码与配置到新的空目录，不混用本稿指标。')
 d.add_paragraph('待完成：两位组员独立理解与修改代码；按课程AI政策决定可提交内容；填写班级、提交日期、真实分工；实际试听30条清单；录制现场录音并补多张真实界面截图。没有证明完成的事项不作完成声明。')
 d.add_paragraph('参考：Warden 2018, arXiv:1804.03209；数据CC BY4.0许可证见samples/LICENSE_SPEECH_COMMANDS.txt。工具来源：https://github.com/librosa/librosa 、https://github.com/scikit-learn/scikit-learn 、https://github.com/pytorch/pytorch 、https://github.com/gradio-app/gradio 。仅调用公开工具API；模型结构、数据核对和训练脚本由本项目/AI协助编写，没有从上述仓库整体搬运应用。')
 d.save(OUTPUT)
 # verify zip payload and expected texts
 re=Document(OUTPUT)
 assert len(re.inline_shapes)>=12
 assert AUTHORS['member_b_name'] in '\n'.join(c.text for t in re.tables for r in t.rows for c in r.cells)
 print(OUTPUT, 'images',len(re.inline_shapes),'paragraphs',len(re.paragraphs),'tables',len(re.tables))

if __name__=='__main__':main()
