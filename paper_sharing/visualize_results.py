"""Automatic three-method and local vs. long-range image grids."""
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from config import OUT, METHODS, CONDITIONS
from summarize_results import load_results

VIS=OUT/'visualizations'

def save(fig, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=160,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def show(ax,r):
    with Image.open(OUT/r.image) as im: ax.imshow(im.convert('RGB'))
    ax.axis('off')
    label=f'CLIP {r.clip_score:.4f}  |  {r.latency_sec:.2f} s'
    if r.safety_flagged == True: label+='  |  safety flagged'
    ax.set_title(METHODS[r.method]+'\n'+label,fontsize=10,pad=8)

def grids():
    df=load_results()
    for (scene,cond,seed),g in df.groupby(['scene','condition','seed'],sort=False):
        fig,axes=plt.subplots(1,3,figsize=(13,5),layout='constrained')
        for ax,m in zip(axes,METHODS): show(ax,g[g.method==m].iloc[0])
        fig.suptitle(f'{scene.title()} | {cond.replace("_"," ").title()} | Seed {seed}',fontsize=17)
        save(fig,VIS/'three_method'/f'{scene}_{cond}_s{seed}.png')
    for (scene,seed),g in df.groupby(['scene','seed'],sort=False):
        fig,axes=plt.subplots(2,3,figsize=(13,9.5),layout='constrained')
        for i,cond in enumerate(CONDITIONS):
            for j,m in enumerate(METHODS):
                ax=axes[i,j]; show(ax,g[(g.method==m)&(g.condition==cond)].iloc[0])
                if j==0: ax.text(-.04,.5,cond.replace('_',' ').title(),transform=ax.transAxes,rotation=90,va='center',ha='right',fontsize=13,weight='bold')
        fig.suptitle(f'{scene.title()} | Local vs. Long-Range | Seed {seed}',fontsize=17)
        save(fig,VIS/'local_vs_long_range'/f'{scene}_s{seed}.png')
    print('V1: 30 grids; V2: 15 grids')

def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd',required=True)
    sub.add_parser('grids')
    a=ap.parse_args()
    if a.cmd=='grids': grids()

if __name__=='__main__': main()
