"""Render figures from stored aggregate evidence only; no training or network access.
Usage: python analysis/render_research_figures.py   (requires matplotlib)
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / 'analysis/research_evidence.json').read_text())
OUT = ROOT / 'assets/research'
OUT.mkdir(parents=True, exist_ok=True)
C = {'AMTC-E':'#087E8B','AMTC-P':'#6758C8','BERT':'#D56C1E','MARBERT':'#D56C1E',
     'Morphology LSTM':'#64748B','Word LSTM':'#64748B','Character LSTM':'#A0AABD'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':'#334155',
 'axes.titlecolor':'#102638','text.color':'#102638','xtick.color':'#334155',
 'ytick.color':'#334155','axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.spines.bottom':False,'axes.facecolor':'#FFFFFF',
 'figure.facecolor':'#FFFFFF','svg.fonttype':'none','svg.hashsalt':'AMTC-evidence-v1'})
def format_ax(ax):
    ax.grid(axis='y',color='#E3E9EF',linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
def finish(fig,name,headline,subtitle,foot,wspace=.28):
    fig.text(.035,.955,headline,fontsize=23,fontweight='bold',va='top')
    fig.text(.035,.897,subtitle,fontsize=11,color='#52667A',va='top')
    fig.text(.035,.035,foot,fontsize=9,color='#52667A',va='bottom')
    fig.subplots_adjust(left=.075,right=.97,bottom=.18,top=.77,wspace=wspace)
    fig.savefig(OUT/name,format='svg',metadata={'Date':None})
    plt.close(fig)

# Operating points: actual held-out results; no fitted or interpolated curve.
fig,axs=plt.subplots(1,3,figsize=(15,5.6))
eng=DATA['english']
internal=next(v for k,v in eng.items() if k.startswith('Internal'))
external=next(v for k,v in eng.items() if k.startswith('TweetEval'))
for ax,rows,title,base in [
    (axs[0],internal,'English • internal','Word LSTM'),
    (axs[1],DATA['arabic'],'Arabic • official','Morphology LSTM'),
    (axs[2],external,'English • external','Character LSTM')]:
    fmt=[r for r in rows if r['model'] in (base,'AMTC-E','AMTC-P','BERT','MARBERT')]
    fmt.sort(key=lambda r:r['calls_pct'])
    for r in fmt:
        x,y=r['calls_pct'],r['f1_pct']; model=r['model']
        ax.scatter(x,y,s=86,color=C[model],zorder=4,edgecolor='white',linewidth=1)
        ax.annotate(f"{model}\n{y:.2f}%",(x,y),xytext=(-7 if x>=75 else 7, 9 if x>=75 else -13),
                    textcoords='offset points',ha='right' if x>=75 else 'left',
                    va='bottom' if x>=75 else 'top',fontsize=10,color=C[model],fontweight='bold')
    ax.set_xlim(-7,108); ys=[r['f1_pct'] for r in fmt]; ax.set_ylim(min(ys)-3.4,max(ys)+4.4)
    ax.set_xticks([0,20,40,60,80,100]); ax.xaxis.set_major_formatter(PercentFormatter())
    ax.set_xlabel('Transformer calls'); ax.set_title(title,fontweight='bold',loc='left',pad=12)
    ax.set_ylabel('Macro F1 (%)');format_ax(ax)
finish(fig,'operating-points.svg','Selective computation, measured on held-out data',
       'A quality–cost view of the strongest lightweight baseline, two AMTC operating points and the Transformer.',
       'English: seed 42, Sentiment140 n=88,174 and TweetEval n=6,345 (original pipeline). Arabic: mean across three seeds, n=11,520. Discrete measured points only.')

# Actual validation and loss curves from the four Arabic selection trials.
fig,axs=plt.subplots(1,2,figsize=(12.5,5.5))
colors={('MARBERT',1):'#087E8B',('MARBERT',2):'#52AEB4',('ARBERT',1):'#6758C8',('ARBERT',2):'#A797DB'}
for (model,cfg),color in colors.items():
    rows=[r for r in DATA['arabic_transformer_selection'] if r['model']==model and r['config']==cfg]
    x=[r['epoch'] for r in rows]; label=f'{model} · config {cfg}'
    axs[0].plot(x,[r['val_f1']*100 for r in rows],marker='o',lw=2.6,color=color,label=label,ls='-' if cfg==1 else '--')
    axs[1].plot(x,[r['train_loss'] for r in rows],marker='o',lw=2.6,color=color,label=label,ls='-' if cfg==1 else '--')
    for ax,key,scale in [(axs[0],'val_f1',100),(axs[1],'train_loss',1)]:
        last=rows[-1][key]*scale
        ax.annotate(f'{last:.2f}' if scale==100 else f'{last:.3f}',(2,last),xytext=(6,0),textcoords='offset points',va='center',fontsize=9,color=color)
for ax,title,ylabel in [(axs[0],'Validation selection','Macro F1 (%)'),(axs[1],'Optimization trace','Training loss')]:
    ax.set_title(title,fontweight='bold',loc='left',pad=10);ax.set_xticks([1,2]);ax.set_xlim(.88,2.25)
    ax.set_xlabel('Epoch (recorded)');ax.set_ylabel(ylabel);format_ax(ax)
axs[1].legend(loc='upper right',frameon=False,fontsize=9)
finish(fig,'arabic-training-curves.svg','Why MARBERT was selected',
       'Four real model-selection runs captured in the official Arabic notebook (not the smoke test).',
       'Selection seed 42. Config 1: batch 16, max length 128, freeze 8. Config 2: batch 32, max length 64, freeze 10. LR = 2e-5.')

# Three-seed replication and routing ablation; sample SD, not CI.
fig,axs=plt.subplots(1,2,figsize=(13.5,5.9))
for model in ['Morphology LSTM','AMTC-E','AMTC-P','MARBERT']:
    rows=[r for r in DATA['arabic_per_seed'] if r['model']==model]
    byseed={r['seed']:r for r in rows}
    for i,seed in enumerate([42,123,2026]):
        axs[0].scatter(i,byseed[seed]['f1_pct'],s=70,color=C[model],label=model if i==0 else None,zorder=3)
axs[0].set_xticks(range(3),['42','123','2026']);axs[0].set_ylim(60.5,76)
axs[0].set_ylabel('Macro F1 (%)');axs[0].set_xlabel('Training seed');axs[0].set_title('Repeatability across training seeds',loc='left',fontweight='bold')
axs[0].legend(loc='lower right',frameon=False,fontsize=9);format_ax(axs[0])
names=['Two-stage LSTM only','Confidence-only cascade','AMTC-E','Learned-risk cascade']
m={r['model']:r for r in DATA['arabic']};labels=['Two-stage LSTM','Confidence only','AMTC-E / quality','Learned risk']
for i,name in enumerate(names):
    r=m[name];color=C.get(name,'#64748B')
    axs[1].errorbar(r['f1_pct'],i,xerr=r['f1_sd_pct'],fmt='o',ms=7,capsize=3,color=color)
    axs[1].annotate(f"{r['f1_pct']:.2f}% · {r['calls_pct']:.2f}% routed",(r['f1_pct']+r['f1_sd_pct'],i),xytext=(5,0),textcoords='offset points',fontsize=9,color=color,va='center')
axs[1].set_yticks(range(len(labels)),labels);axs[1].invert_yaxis();axs[1].set_xlim(62,74.5)
axs[1].set_xlabel('Macro F1 (%)');axs[1].set_title('Routing ablation: mean ± sample SD',loc='left',fontweight='bold');format_ax(axs[1])
finish(fig,'arabic-seeds-ablation.svg','Ablation and repeatability',
       'Full official ASTC test, n=11,520; separated from historical V4.1 and smoke-test results.',
       'Quality, confidence-only and learned-risk routing have similar F1. The Transformer-free cascade is lower. Descriptive results, not significance claims.',wspace=.52)

# Timing: deliberately separate axes and cohorts.
fig,axs=plt.subplots(1,2,figsize=(12,5.3))
for ax,rows,title in [(axs[0],DATA['latency']['english_external'],'English external resource benchmark'),
                      (axs[1],DATA['latency']['arabic_official'],'Arabic official timing benchmark')]:
    labels=[r['model'] for r in rows];v=[r['ms'] for r in rows];pos=np.arange(len(rows))
    ax.barh(pos,v,color=[C[k] for k in labels],height=.49,xerr=[r.get('sd_ms',0) for r in rows],capsize=3,zorder=2)
    for i,r in enumerate(rows):
        ax.text(r['ms']+r.get('sd_ms',0)+max(v)*.04,i,f"{r['ms']:.3f}" if title.startswith('English') else f"{r['ms']:.2f}",va='center',fontweight='bold')
    ax.set_yticks(pos,labels);ax.invert_yaxis();ax.set_xlim(0,max(v)*1.3)
    ax.set_xlabel('Milliseconds / text (lower is better)');ax.set_title(title,loc='left',fontweight='bold',fontsize=12)
    ax.grid(axis='x',color='#E3E9EF');ax.set_axisbelow(True);ax.tick_params(length=0)
finish(fig,'latency.svg','Saved Transformer calls ≠ guaranteed acceleration',
       'Measured timing reveals the extra cost of tokenization, routing and sequential stages.',
       'English: 2.208× speedup within external benchmark. Arabic: Tesla T4, mean ± SD across three seeds. Different cohorts/hardware; compare within panels only.')
