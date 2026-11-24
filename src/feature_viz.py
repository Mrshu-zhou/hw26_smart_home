"""仅在训练集拟合 PCA 作可视化，不用于模型特征变换。"""
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from src.config import *
from src.utils import setup_matplotlib

def main():
    setup_matplotlib()
    import matplotlib.pyplot as plt
    out=RESULTS_DIR/'audit';out.mkdir(exist_ok=True)
    X=np.load(CACHE_DIR/'svm_train.npy');y=np.load(CACHE_DIR/'y_train.npy')
    Xs=StandardScaler().fit_transform(X)
    pca=PCA(n_components=10,random_state=42);z=pca.fit_transform(Xs)
    fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    axs[0].plot(np.arange(1,11),np.cumsum(pca.explained_variance_ratio_),'o-');axs[0].set_xlabel('主成分数');axs[0].set_ylabel('累计解释方差比');axs[0].set_title('仅训练集 PCA：仅作可视化，不用于分类器')
    rng=np.random.default_rng(42)
    for c,label in enumerate(COMMANDS):
        ids=rng.choice(np.where(y==c)[0],min(250,(y==c).sum()),replace=False)
        axs[1].scatter(z[ids,0],z[ids,1],s=3,alpha=.4,label=label)
    axs[1].legend(ncol=2,markerscale=2,fontsize=7);axs[1].set_xlabel('PC1');axs[1].set_ylabel('PC2');axs[1].set_title('训练特征投影：类别存在明显重叠')
    fig.savefig(out/'train_pca.png');plt.close(fig)
    (out/'pca.json').write_text(json.dumps({'explained_variance_ratio':pca.explained_variance_ratio_.tolist(),'fit_split':'train','used_for_classifier':False},indent=2))

if __name__=='__main__':main()
