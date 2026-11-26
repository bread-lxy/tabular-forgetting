"""Plots of saved predictions and validation losses; no model evaluation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/'real_task_diagnostics.json').read_text(encoding='utf-8'))
frame=pd.DataFrame(data)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'savefig.facecolor':'white','figure.facecolor':'white'})

binary=frame[frame.classes==2].sort_values('score',ascending=False).reset_index(drop=True)
fig,ax=plt.subplots(figsize=(12.4,12.5))
for i,r in binary.iterrows():
    ax.plot([r.fold_min,r.fold_max],[i,i],color='#bac3ce',lw=2,zorder=1)
    ax.plot([r.repeat_min,r.repeat_max],[i,i],color='#31557b',lw=5,zorder=2)
    ax.scatter(r.score,i,s=29,c='#b64c35' if r.score<.7 else '#155c98',zorder=3)
    ax.text(1.005,i,f'{r.score:.3f}',va='center',fontsize=10)
ax.axvline(.5,color='#777777',ls='--',lw=1)
labels=[r['name'].replace('_',' ')+(' *' if r['outside_training_feature_range'] else '') for _,r in binary.iterrows()]
ax.set_yticks(np.arange(len(binary)),labels)
ax.invert_yaxis()
ax.set_xlim(.45,1.065)
ax.set_xticks([.5,.6,.7,.8,.9,1.0])
ax.set_xlabel('ROC-AUC (higher is better)')
ax.grid(axis='x',alpha=.16)
ax.set_title('W0: all 30 binary tasks\nRanges describe observed splits; they are not confidence intervals',loc='left',pad=50)
legend=[Line2D([0],[0],marker='o',color='none',markerfacecolor='#155c98',markeredgecolor='#155c98',label='Task mean'),
        Line2D([0],[0],color='#31557b',lw=5,label='Range of repeat means'),
        Line2D([0],[0],color='#bac3ce',lw=2,label='Range of individual folds')]
ax.legend(handles=legend,loc='lower left',bbox_to_anchor=(-.01,1.005),ncol=3,frameon=False,fontsize=9)
fig.text(.38,.022,'* More than 100 input features. Dashed line: random-ranking reference.',fontsize=9)
fig.subplots_adjust(left=.38,right=.98,top=.88,bottom=.07)
fig.savefig(HERE/'binary_task_review.png',dpi=160)
fig.savefig(HERE/'binary_task_review.pdf')
plt.close(fig)

multi=frame[frame.classes>2].sort_values('relative_ll_gain',ascending=False).reset_index(drop=True)
fig,axes=plt.subplots(1,2,figsize=(12.6,5.0),gridspec_kw={'width_ratios':[1.6,1]},sharey=True)
y=np.arange(len(multi))
axes[0].barh(y-.16,multi.frequency_log_loss,height=.3,color='#bac3ce',label='Context-frequency reference')
axes[0].barh(y+.16,multi.log_loss,height=.3,color='#155c98',label='W0')
axes[0].set_yticks(y,[r.replace('_',' ') for r in multi.name])
axes[0].set_xlabel('Log loss (lower is better)')
axes[0].legend(loc='lower right',fontsize=9,frameon=False)
axes[1].barh(y,multi.balanced_accuracy,height=.5,color='#487e6f')
for i,r in multi.iterrows():
    axes[1].text(r.balanced_accuracy+.015,i,f'{r.balanced_accuracy:.3f}',va='center',fontsize=9)
axes[1].set_xlim(0,1.13)
axes[1].set_xlabel('Mean per-class recall at argmax')
axes[0].invert_yaxis()
for ax in axes:ax.grid(axis='x',alpha=.15)
fig.suptitle('W0: all 8 multiclass tasks',x=.31,ha='left',fontsize=14)
fig.text(.31,.016,'Reference probabilities use only the existing context labels. No models were trained.',fontsize=9)
fig.subplots_adjust(left=.31,right=.98,top=.88,bottom=.13,wspace=.18)
fig.savefig(HERE/'multiclass_task_review.png',dpi=160)
fig.savefig(HERE/'multiclass_task_review.pdf')
plt.close(fig)
print('Saved binary and multiclass descriptive figures.')
