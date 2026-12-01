import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
O='output/'
t=pd.read_csv(O+'table1_cohort_by_wave.csv'); fc=pd.read_csv(O+'forecast_2036.csv'); bc=pd.read_csv(O+'backcast.csv')
titles={'believing':'Believing\n(believes in God)','belonging':'Belonging\n(belongs to a denomination)','practising':'Practising\n(attends at least monthly)'}
INK='#222'; GRID='#e6e6e6'
def style(ax):
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.grid(axis='y',color=GRID,lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=INK,labelsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1,decimals=0))
# Fig 1
cohs=['<1930','1930s','1940s','1950s','1960s','1970s','1980s','1990s']
cmap=matplotlib.colormaps['Blues']; col={c:cmap(0.35+0.6*i/7) for i,c in enumerate(cohs)}
fig,axs=plt.subplots(1,3,figsize=(13,4.3),sharex=True)
for ax,y in zip(axs,titles):
    for c in cohs:
        g=t[(t.outcome==y)&(t.cohort==c)&(~t.low_n)].sort_values('wave')
        if len(g)<2: 
            ax.scatter(g.wave,g.p,color=col[c],s=18,zorder=3); 
        else: ax.plot(g.wave,g.p,color=col[c],lw=1.6,marker='o',ms=4)
        if len(g): ax.annotate(c,(g.wave.iloc[-1]+.6,g.p.iloc[-1]),fontsize=7.5,color=INK,va='center')
    a=t[(t.outcome==y)&(t.cohort=='ALL')].sort_values('wave')
    ax.plot(a.wave,a.p,color='#111',lw=2.6,marker='o',ms=5,zorder=5)
    ax.set_title(titles[y],fontsize=10.5,color=INK); ax.set_xticks([1991,1999,2008,2017]); ax.set_xlim(1988,2023); style(ax)
axs[0].annotate('all adults',(1993,.30),fontsize=8,fontweight='bold')
fig.suptitle('Bulgaria: share by birth cohort and wave (cells with n<30 omitted; black = all adults)',fontsize=11,color=INK,x=.01,ha='left')
fig.tight_layout(); fig.savefig(O+'fig1_cohorts_by_wave.png',dpi=170); plt.close()
# Fig 2
fig,axs=plt.subplots(1,3,figsize=(13,4.3),sharex=True)
for ax,y in zip(axs,titles):
    a=t[(t.outcome==y)&(t.cohort=='ALL')].sort_values('wave'); f=fc[fc.outcome==y].iloc[0]
    ax.plot(a.wave,a.p,color='#111',lw=2.4,marker='o',ms=5)
    p17=a.p.iloc[-1]
    ax.fill_between([2017,2036],[p17,f.range_lo],[p17,f.range_hi],color='#cfe0f3',alpha=.7,lw=0)
    ax.fill_between([2017,2036],[p17,f.central_ci_lo],[p17,f.central_ci_hi],color='#7fa9d8',alpha=.75,lw=0)
    ax.plot([2017,2036],[p17,f.central],color='#1f5fa8',lw=2.2,ls='--')
    ax.scatter([2036],[f.plateau],marker='_',s=160,color='#444',zorder=5)
    ax.annotate(f'{f.central:.0%}',(2036.6,f.central),fontsize=9,fontweight='bold',color='#1f5fa8',va='center')
    ax.set_title(titles[y],fontsize=10.5,color=INK); ax.set_xticks([1991,1999,2008,2017,2036]); ax.set_xlim(1988,2041); ax.set_ylim(0,1); style(ax)
axs[0].text(1989,.06,'dark band: most likely (bootstrap 90%)\nlight band: stress range (scenarios)\ntick: plateau (drift stops)',fontsize=7.5,color=INK)
fig.suptitle('Forecast to 2036 (adults 18+)',fontsize=11,color=INK,x=.01,ha='left')
fig.tight_layout(); fig.savefig(O+'fig2_forecast_2036.png',dpi=170); plt.close()
# Fig 3
b=bc[bc.test=='9 years, 3 waves']
fig,axs=plt.subplots(1,3,figsize=(13,3.8))
for ax,y in zip(axs,titles):
    r=b[b.outcome==y].iloc[0]
    ax.vlines(0,r.range_lo,r.range_hi,color='#cfe0f3',lw=14)
    ax.vlines(0,r.central_ci_lo,r.central_ci_hi,color='#7fa9d8',lw=14)
    ax.scatter([0],[r.model_central],color='#1f5fa8',s=50,zorder=4,label='model')
    ax.scatter([0],[r.naive_last_wave],color='#888',marker='x',s=50,zorder=4,label='"no change" (2008 value)')
    ax.scatter([0],[r.actual],color='#111',marker='D',s=45,zorder=5,label='actual 2017')
    ax.set_xlim(-1,1.6); ax.set_xticks([]); ax.set_ylim(0,1); style(ax); ax.set_title(titles[y],fontsize=10.5,color=INK)
    ax.text(.15,r.actual,f'actual {r.actual:.0%}\nmodel {r.model_central:.0%} (err {r.err_model_pp:+.1f} pp)\nno-change err {r.err_naive_pp:+.1f} pp',fontsize=8,va='center',color=INK)
axs[0].legend(loc='lower left',fontsize=7.5,frameon=False)
fig.suptitle('Self-test: model trained on 1991, 1999, 2008 "predicts" 2017 (dark = most likely band, light = stress range)',fontsize=11,color=INK,x=.01,ha='left')
fig.tight_layout(); fig.savefig(O+'fig3_backcast_2017.png',dpi=170); plt.close()
