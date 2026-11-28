from pathlib import Path
import torch
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.patches import FancyBboxPatch
from scipy.stats import rankdata
import textwrap,json
W=Path(__file__).resolve().parent;O=W/'figures';R=W/'results'
RED='#CD5559';TEAL='#288F93';PURPLE='#9381B0';INK='#263D49';GRAY='#A7B5BD';GRID='#E6EBEF'
plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'axes.labelsize':12,'axes.titlesize':13,'axes.titleweight':'bold','axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#B9C6CD','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
rng=np.random.default_rng(20261103)
def panel(ax,label,title):
 ax.text(-.12,1.07,label,transform=ax.transAxes,fontweight='bold',fontsize=18,va='bottom');ax.set_title(title,loc='left',pad=15)
def save(fig,name):
 for ext in ['png','pdf','svg']:fig.savefig(O/(name+'.'+ext),dpi=450,bbox_inches='tight',pad_inches=.16)
 fig.savefig(O/(name+'_preview.png'),dpi=110,bbox_inches='tight',pad_inches=.16);plt.close(fig)
def pf(p):return f'{p:.2g}' if p>=.001 else f'{p:.1e}'
v=pd.read_csv(R/'miRNA_top10_external_validation.csv');names=v[v.dataset=='GSE59856'].sort_values('type_rank').rna.tolist();labels=[x.replace('hsa-','') for x in names]
mr=pd.read_csv(R/'mRNA_tissue_validation.csv');mlong=pd.read_csv(R/'mRNA_tissue_expression_long.csv');long=pd.read_csv(R/'miRNA_top10_expression_long.csv')
fig,axs=plt.subplots(2,2,figsize=(13.5,10),gridspec_kw={'height_ratios':[1.2,1],'hspace':.48,'wspace':.48})
for ax,acc,color,letter,ntext in zip(axs[0],['GSE59856','GSE85589'],[TEAL,RED],['A','B'],['100 cancers / 150 controls','88 cancers / 19 controls']):
 d=v[v.dataset==acc].set_index('rna').loc[names];y=np.arange(10);a=d.auc_fixed_direction.to_numpy();ax.errorbar(a,y,xerr=np.array([a-d.auc_ci_low,d.auc_ci_high-a]),fmt='o',color=color,elinewidth=1.8,capsize=3,markersize=5)
 ax.axvline(.5,color=GRAY,lw=1,ls='--');ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,1.06);ax.set_xlabel('AUC with direction fixed in GSE59856');ax.grid(axis='x',color=GRID);ax.set_axisbelow(True)
 for i,(_,rr) in enumerate(d.iterrows()):ax.text(1.025,i,f'{rr.auc_fixed_direction:.2f}',fontsize=9,ha='right',va='center')
 panel(ax,letter,acc+'  |  '+ntext)
ax=axs[1,0];d=v[v.dataset=='GSE59856'].set_index('rna').loc[names];y=np.arange(10)
ax.barh(y,d.modal_value_fraction*100,color=[RED if f>=.9 else TEAL for f in d.modal_value_fraction],height=.65);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,110);ax.axvline(90,ls=':',color=GRAY);ax.set_xlabel('Samples at the most frequent value (%)');ax.grid(axis='x',color=GRID);ax.set_axisbelow(True)
for i,a in enumerate(d.modal_value_fraction*100):ax.text(a+1,i,f'{a:.1f}',va='center',fontsize=9)
panel(ax,'C','GSE59856 measurement resolution')
ax=axs[1,1];d=mr.head(10);d=d[d.status=='mapped'];y=np.arange(len(d));a=d.median_paired_difference_log2.to_numpy();lo=d.paired_median_ci_low.to_numpy();hi=d.paired_median_ci_high.to_numpy();ax.errorbar(a,y,xerr=[a-lo,hi-a],fmt='o',color=PURPLE,elinewidth=2,capsize=4);ax.axvline(0,color=GRAY,ls='--');ax.set_yticks(y,d.gene);ax.invert_yaxis();ax.set_xlabel('Paired tumor − adjacent difference (log₂)');ax.grid(axis='x',color=GRID);ax.set_axisbelow(True)
panel(ax,'D','Fixed top-10 mRNAs  |  60 tissue pairs')
save(fig,'Figure_M3_R2Rank_external_validation')

def violin(ax,df,groups,colors):
 for i,(group,color) in enumerate(zip(groups,colors)):
  a=df.loc[df.group==group,'expression'].dropna().to_numpy();parts=ax.violinplot(a,positions=[i],widths=.65,showextrema=False)
  for body in parts['bodies']:body.set_facecolor(color);body.set_edgecolor(color);body.set_alpha(.24)
  ax.scatter(rng.normal(i,.065,len(a)),a,s=11,c=color,alpha=.55,edgecolors='none',zorder=2)
  ax.boxplot([a],positions=[i],widths=.16,showfliers=False,patch_artist=True,boxprops={'facecolor':'white','edgecolor':color},medianprops={'color':INK,'linewidth':1.6},whiskerprops={'color':color},capprops={'color':color})
 ax.set_xticks(range(len(groups)),[g+'\n(n='+str(int(((df.group==g)&df.expression.notna()).sum()))+')' for g in groups]);ax.grid(axis='y',color=GRID);ax.set_axisbelow(True)
def roc(pos,neg):
 s=np.r_[pos,neg];lab=np.r_[np.ones(len(pos)),np.zeros(len(neg))];idx=np.argsort(-s,kind='stable');y=lab[idx];ss=s[idx];ends=np.r_[np.where(np.diff(ss)!=0)[0],len(s)-1];return np.r_[0,np.cumsum(1-y)[ends]/len(neg)],np.r_[0,np.cumsum(y)[ends]/len(pos)]
fig,axs=plt.subplots(2,2,figsize=(13,9),gridspec_kw={'hspace':.5,'wspace':.4})
d=long[(long.dataset=='GSE85589')&(long.rna=='hsa-miR-335-5p')&long.group.isin(['Healthy control','Pancreatic cancer'])];rr=v[(v.dataset=='GSE85589')&(v.rna=='hsa-miR-335-5p')].iloc[0]
ax=axs[0,0];violin(ax,d,['Healthy control','Pancreatic cancer'],[TEAL,RED]);ax.set_ylabel('Normalized expression (log₂)');panel(ax,'A','miR-335-5p in serum  |  GSE85589');ax.text(.03,.96,'BH q = '+pf(rr.q_top10),transform=ax.transAxes,va='top')
ax=axs[0,1];pos=d.loc[d.group=='Pancreatic cancer','expression'].dropna().to_numpy();neg=d.loc[d.group=='Healthy control','expression'].dropna().to_numpy()
f,t=roc(pos,neg);ax.plot(f,t,color=RED,lw=2.5,label=f'Higher-expression score: {1-rr.auc_fixed_direction:.3f}\n95% CI {1-rr.auc_ci_high:.3f}–{1-rr.auc_ci_low:.3f}')
f,t=roc(-pos,-neg);ax.plot(f,t,color=TEAL,lw=1.7,ls='--',label=f'Transferred direction: {rr.auc_fixed_direction:.3f}')
ax.plot([0,1],[0,1],color=GRAY,lw=1,ls=':');ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate',ylabel='True positive rate');ax.legend(loc='lower right',frameon=True,facecolor='white',edgecolor='none',framealpha=.95,fontsize=10);panel(ax,'B','Single-cohort ROC and direction check')
ax=axs[1,0];d=mlong[mlong.gene=='MET'];p=d.pivot(index='pair',columns='group',values='expression')
for _,row in p.iterrows():ax.plot([0,1],[row.Adjacent,row.Tumor],color=GRAY,lw=.65,alpha=.45,zorder=1)
violin(ax,d,['Adjacent','Tumor'],[TEAL,RED]);ax.set_ylabel('MET normalized expression (log₂)');rr=mr[mr.gene=='MET'].iloc[0];ax.text(.03,.98,f'Paired median Δ = {rr.median_paired_difference_log2:.2f}\nBH q = {pf(rr.q)}',transform=ax.transAxes,va='top');panel(ax,'C','MET in matched tissue  |  GSE62452')
ax=axs[1,1];ax.axis('off');panel(ax,'D','Literature-supported network connections')
def box(ax,x,y,w,h,text,color):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=.025',facecolor=color+'20',edgecolor=color,lw=1.6,transform=ax.transAxes));ax.text(x+w/2,y+h/2,text,transform=ax.transAxes,ha='center',va='center',fontsize=11)
box(ax,.03,.72,.38,.17,'miR-335-5p\nmiRNA rank 4',RED);box(ax,.62,.72,.32,.17,'MET\nmRNA rank 323',TEAL)
box(ax,.03,.29,.38,.17,'miR-142-3p\nmiRNA rank 2',RED);box(ax,.62,.29,.32,.17,'HSPA1B\nmRNA rank 22',TEAL)
for y in [.805,.375]:ax.annotate('',xy=(.60,y),xytext=(.43,y),xycoords='axes fraction',arrowprops={'arrowstyle':'-[,widthB=1.0,lengthB=.35','lw':1.8,'color':PURPLE})
ax.text(.5,.56,'MET targeting and growth / invasion\nPMID 27822425',ha='center',transform=ax.transAxes,fontsize=10)
ax.text(.5,.13,'HSPA1B targeting and viability rescue\nPMID 23635652',ha='center',transform=ax.transAxes,fontsize=10)
ax.text(.5,-.015,'Both associations occur in the input graph.\nRegulatory direction comes from published experiments.',ha='center',transform=ax.transAxes,fontsize=9.5,color='#607682')
save(fig,'Figure_M4_R2Rank_miR335_MET_case')

ns=pd.read_csv(R/'miRNA_top10_network_summary.csv').sort_values('type_rank');sig=pd.read_csv(R/'miRNA_network_neighborhood_significant.csv').sort_values(['rna','q_across_top10','term_name'])
fig,axs=plt.subplots(1,2,figsize=(15,6),gridspec_kw={'width_ratios':[1,1.15],'wspace':.9})
ax=axs[0];y=np.arange(10);left=np.zeros(10)
for col,color,label in [('mrna_neighbors',TEAL,'mRNA'),('lncrna_neighbors',PURPLE,'lncRNA'),('mirna_neighbors',RED,'miRNA')]:
 vals=ns[col].to_numpy();ax.barh(y,vals,left=left,height=.65,color=color,label=label);left+=vals
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('Number of one-hop network neighbors');ax.legend(frameon=False,ncol=3,loc='lower right');ax.grid(axis='x',color=GRID);ax.set_axisbelow(True)
for i,a in enumerate(ns.degree):ax.text(a+4,i,str(a),va='center',fontsize=10)
ax.set_xlim(0,580);panel(ax,'A','RNA composition of candidate neighborhoods')
ax=axs[1];y=np.arange(len(sig));c=-np.log10(sig.q_across_top10);sc=ax.scatter(sig.fold_enrichment,y,c=c,s=25+sig.overlap*.65,cmap=LinearSegmentedColormap.from_list('t',['#DCEDEC',TEAL,PURPLE]),edgecolors='white',lw=.7)
txt=[rr.rna.replace('hsa-','')+'  |  '+ '\n'.join(textwrap.wrap(rr.term_name,29)) for _,rr in sig.iterrows()];ax.set_yticks(y,txt);ax.invert_yaxis();ax.set_xlabel('Fold enrichment');ax.grid(axis='x',color=GRID);ax.set_axisbelow(True);panel(ax,'B','GO annotations passing joint BH correction')
cb=fig.colorbar(sc,ax=ax,fraction=.05,pad=.05);cb.set_label('−log₁₀(BH q)');ax.set_ylim(len(sig)-.4,-.6)
handles=[ax.scatter([],[],s=25+n*.65,color=GRAY,label=str(n)) for n in [10,100,200]]
ax.legend(handles=handles,title='Overlapping genes',frameon=False,loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3,fontsize=9,title_fontsize=10)
save(fig,'Figure_M5_R2Rank_neighborhood_function')

fig,axs=plt.subplots(2,3,figsize=(13,8),gridspec_kw={'hspace':.6,'wspace':.4})
d=mr.head(10);d=d[d.status=='mapped']
for ax,(_,rr),letter in zip(axs.flat,d.iterrows(),'ABCDEF'):
 df=mlong[mlong.gene==rr.gene];p=df.pivot(index='pair',columns='group',values='expression')
 for _,row in p.iterrows():ax.plot([0,1],[row.Adjacent,row.Tumor],color=GRAY,lw=.6,alpha=.4)
 violin(ax,df,['Adjacent','Tumor'],[TEAL,RED]);ax.set_ylabel('Normalized expression (log₂)');panel(ax,letter,rr.gene);ax.text(.02,.98,f'Paired median Δ = {rr.median_paired_difference_log2:.3f}\nBH q = {pf(rr.q)}',transform=ax.transAxes,va='top',fontsize=10)
save(fig,'Figure_SM1_R2Rank_fixed_top10_mRNA_tissue')

fig,axs=plt.subplots(4,5,figsize=(18,12),gridspec_kw={'hspace':.75,'wspace':.42})
for i,name in enumerate(names):
 for j,acc in enumerate(['GSE59856','GSE85589']):
  ax=axs[j*2+i//5,i%5];df=long[(long.rna==name)&(long.dataset==acc)&long.group.isin(['Healthy control','Pancreatic cancer'])];violin(ax,df,['Healthy control','Pancreatic cancer'],[TEAL,RED]);rr=v[(v.rna==name)&(v.dataset==acc)].iloc[0]
  ax.set_title(name.replace('hsa-','')+'\n'+acc,fontsize=11,loc='left',pad=8);ax.set_xticklabels(['Control','Cancer'],fontsize=9);ax.tick_params(labelsize=9);ax.text(.03,.97,'q = '+pf(rr.q_top10),transform=ax.transAxes,va='top',fontsize=9)
  if i%5==0:ax.set_ylabel('Expression (log₂)',fontsize=10)
save(fig,'Figure_SM2_R2Rank_all_top10_miRNA_expression')
print('Saved five figures in PNG, PDF and SVG.')
