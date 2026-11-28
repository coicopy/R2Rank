from pathlib import Path
import textwrap,json
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.cm import ScalarMappable
W=Path(__file__).resolve().parent;O=W/'figures';O.mkdir(exist_ok=True)
d=pd.read_csv(W/'results/all_tested_terms.csv').fillna('')
s=pd.read_csv(W/'results/analysis_summary.csv')
m=d[d.candidate_set=='Top100']; sig=m[m.significant_BH].copy()
plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'axes.titlesize':13,'axes.labelsize':11,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8C9DA5','axes.labelcolor':'#263D49','xtick.color':'#415A66','ytick.color':'#415A66','savefig.facecolor':'white'})
red='#CD5559';teal='#288F93';purple='#9381B0';light='#F1F5F6'
cmap=LinearSegmentedColormap.from_list('r2rank',['#F1F5F6','#A4CFD0','#9381B0','#CD5559'])
def tag(ax,t,title):ax.set_title(title,loc='left',pad=16,fontweight='bold');ax.text(-.12,1.055,t,transform=ax.transAxes,fontsize=19,fontweight='bold',color='#263D49')
def save(fig,name):
 for ext in ['png','pdf','svg']:fig.savefig(O/(name+'.'+ext),dpi=320,bbox_inches='tight')
 fig.savefig(O/(name+'_preview.png'),dpi=125,bbox_inches='tight');plt.close(fig)
fig=plt.figure(figsize=(17,12));gs=fig.add_gridspec(2,2,width_ratios=[1,1.05],hspace=.62,wspace=.72)
ax=fig.add_subplot(gs[0,0]);tag(ax,'A','Top100: significant GO terms')
sig=sig.sort_values('q_BH');ys=np.arange(len(sig));colors=-np.log10(sig.q_BH.to_numpy(float))
ax.hlines(ys,0,sig.fold_enrichment,color='#DDE6E9',lw=2)
ax.scatter(sig.fold_enrichment,ys,s=35+sig.overlap_x*28,c=colors,cmap=cmap,vmin=0,vmax=4.2,edgecolors='white',linewidths=.8,zorder=3)
ax.set_yticks(ys,[textwrap.fill(f'{r.term_name} [{r.source[3:]}]',30) for r in sig.itertuples()]);ax.invert_yaxis();ax.set_xlim(0,32);ax.set_xlabel('Fold enrichment');ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
for y,r in zip(ys,sig.itertuples()):ax.text(r.fold_enrichment+1.1,y,f'n={r.overlap_x}',va='center',fontsize=10)
fig.colorbar(ScalarMappable(norm=Normalize(0,4.2),cmap=cmap),ax=ax,pad=.02,fraction=.035,label=r'$-\log_{10}(q_{BH})$')
ax=fig.add_subplot(gs[0,1]);tag(ax,'B','GO enrichment across candidate cutoffs')
ids=d[d.significant_BH & d.source.str.startswith('GO')].term_id.unique()
order=(d[d.term_id.isin(ids)].groupby('term_id').q_BH.min().sort_values().index.tolist())
piv=d[d.term_id.isin(order)].pivot(index='term_id',columns='candidate_set',values='q_BH').loc[order,['Top50','Top100','Top200']]
arr=-np.log10(piv.to_numpy(float));im=ax.imshow(arr,cmap=cmap,vmin=0,vmax=4.2,aspect='auto')
names=d.drop_duplicates('term_id').set_index('term_id').term_name
ax.set_yticks(range(len(order)),[textwrap.fill(names[x],31) for x in order],fontsize=9.5)
ax.set_xticks(range(3),['Top50','Top100','Top200']);ax.tick_params(length=0)
for i in range(len(order)):
 for j in range(3):
  q=piv.iloc[i,j];ax.text(j,i,f'{q:.3f}' if q>=.001 else f'{q:.1e}',ha='center',va='center',fontsize=9,color='#263D49',fontweight='bold' if q<.05 else 'normal')
  if q<.05:ax.add_patch(plt.Rectangle((j-.49,i-.49),.98,.98,fill=False,edgecolor=red,lw=1.4))
for spine in ax.spines.values():spine.set_visible(False)
fig.colorbar(im,ax=ax,pad=.02,fraction=.035,label=r'$-\log_{10}(q_{BH})$')
ax=fig.add_subplot(gs[1,0]);tag(ax,'C','Top100: leading KEGG terms (all q > 0.05)')
k=m[m.source=='KEGG'].sort_values(['p_raw','term_id']).head(6);y=np.arange(len(k))
ax.hlines(y,0,k.fold_enrichment,color='#DDE6E9',lw=2)
ax.scatter(k.fold_enrichment,y,s=35+28*k.overlap_x,facecolors='white',edgecolors=teal,lw=1.8,zorder=3)
ax.set_yticks(y,[textwrap.fill(t,30) for t in k.term_name]);ax.invert_yaxis();ax.set_xlim(0,12);ax.set_xlabel('Fold enrichment');ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
for yy,r in zip(y,k.itertuples()):ax.text(r.fold_enrichment+.5,yy,f'q={r.q_BH:.2f}',va='center',fontsize=9)
ax=fig.add_subplot(gs[1,1]);tag(ax,'D','Source-specific annotation coverage')
src=['GO:BP','GO:MF','GO:CC','KEGG'];y=np.arange(4)
for j,(cut,col) in enumerate(zip(['Top50','Top100','Top200'],[purple,red,teal])):
 z=s[s.candidate_set==cut].set_index('source').loc[src];v=z.annotated_input/z.mapped_input
 ax.barh(y+(j-1)*.24,v,height=.21,color=col,label=cut)
 for yy,r,vv in zip(y+(j-1)*.24,z.itertuples(),v):ax.text(vv+.015,yy,f'{r.annotated_input}/{r.mapped_input}',va='center',fontsize=9)
ax.set_yticks(y,src);ax.invert_yaxis();ax.set_xlim(0,1.16);ax.set_xticks([0,.25,.5,.75,1],['0','25','50','75','100']);ax.set_xlabel('Annotated candidates (%)');ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);ax.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.3))
fig.subplots_adjust(left=.24,right=.96,top=.94,bottom=.12)
save(fig,'Figure_M1_R2Rank_GO_KEGG_functional_analysis')
# Exposes gene reuse: four enriched annotations do not imply four independent mechanisms.
genes=sorted(set(';'.join(sig.gene_symbols).split(';')))
membership=np.array([[g in r.gene_symbols.split(';') for g in genes] for r in sig.itertuples()],dtype=int)
ip=W/'inputs/functional_background_mapped.csv'
if not ip.exists():ip=Path('D:/R2Rank/mechanism/02_identity_mapping_20261102/functional_background_mapped.csv')
rank=pd.read_csv(ip).set_index('approved_symbol')
genes=sorted(genes,key=lambda g:int(rank.loc[g,'within_type_rank']));membership=np.array([[g in r.gene_symbols.split(';') for g in genes] for r in sig.itertuples()],dtype=int)
fig,(a,b)=plt.subplots(1,2,figsize=(14,5),gridspec_kw={'width_ratios':[1.5,1]});tag(a,'A','Genes supporting the Top100 GO results');a.imshow(membership,cmap=LinearSegmentedColormap.from_list('binary',['#F1F5F6',teal]),aspect='auto',vmin=0,vmax=1)
a.set_yticks(range(len(sig)),[textwrap.fill(t,29) for t in sig.term_name]);a.set_xticks(range(len(genes)),genes,rotation=45,ha='right');a.tick_params(length=0)
for i in range(len(sig)):
 for j in range(len(genes)):
  if membership[i,j]:a.text(j,i,'●',ha='center',va='center',color='white',fontfamily='DejaVu Sans',fontsize=10)
for sp in a.spines.values():sp.set_visible(False)
tag(b,'B','Positions in the fixed mRNA ranking');vals=[int(rank.loc[g,'within_type_rank']) for g in genes];b.hlines(range(len(genes)),0,vals,color='#E0E8EA',lw=2);b.scatter(vals,range(len(genes)),color=red,s=65);b.set_yticks(range(len(genes)),genes);b.invert_yaxis();b.set_xlabel('Within-mRNA rank (smaller is earlier)');b.set_xlim(0,max(vals)*1.18)
for i,v in enumerate(vals):b.text(v+2.5,i,str(v),va='center')
b.grid(axis='x',alpha=.18);fig.subplots_adjust(left=.22,right=.97,bottom=.22,top=.86,wspace=.5)
save(fig,'Figure_M2_R2Rank_GO_gene_contributions')
sig[['source','term_id','term_name','q_BH','gene_symbols']].to_csv(W/'results/figure_M2_gene_contributions.csv',index=False,encoding='utf-8-sig')
print('Figures saved',O)
