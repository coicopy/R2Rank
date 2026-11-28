from inspect_inputs import *
import hashlib,html as html_std,datetime,platform as platform_std
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
F=B/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
names=['hsa-miR-1292-5p','hsa-miR-135a-3p','hsa-miR-128-1-5p']
ids=pd.read_csv(O/'identity_audit.csv');tests=pd.read_csv(O/'tissue_candidate_tests.csv');long=pd.read_csv(O/'tissue_candidate_expression.csv');cor=pd.read_csv(O/'predicted_target_tumor_correlations.csv');de=pd.read_csv(O/'predicted_target_tissue_DE.csv');du=pd.read_csv(O/'1292_duplex_with_controls.csv');qc=pd.read_csv(O/'miRNA_probe_signal_QC.csv')
source_old=R/'miRNA_top10_external_validation.csv'
serum=pd.read_csv(source_old);serum=serum[serum.rna.isin(names)].copy();serum['reuse_note']='Reused saved analysis from 2026-11-03; not a new holdout or newly recalculated test';serum.to_csv(O/'reused_serum_evidence.csv',index=False,encoding='utf-8-sig')
rank=pd.read_csv(r'D:\R2Rank   final\final_model\results\R2Rank_full_ranking.csv');mi=rank[rank.rna_type.eq('mirna')].copy();mi['type_rank']=np.arange(1,len(mi)+1);mi[mi.rna_name.isin(names)].to_csv(O/'frozen_candidate_ranks.csv',index=False)
lit=[
 dict(miRNA=names[0],PMID='26644397',source_type='Primary abstract + unresolved secondary lead',url='https://onlinelibrary.wiley.com/doi/10.1111/jgh.13253',finding='104 pancreatic tumours; 19-miRNA prognostic classifier. Accessible primary abstract does not list miR-1292; cannot confirm exact mature probe from it.',evidence='Historical-name prognostic-signature lead; exact primary mapping pending',limitation='Secondary review PMID 29069873 lists miR-1292. This is not direct functional evidence; do not claim complete absence of pancreatic literature.'),
 dict(miRNA=names[0],PMID='30094096',source_type='Other cancer primary study',url='https://pubmed.ncbi.nlm.nih.gov/30094096/',finding='miR-1292-5p/DEK functional report concerns gastric cancer.',evidence='Other-cancer mechanism, excluded from PDAC functional evidence',limitation='Cannot transfer disease-specific conclusion to pancreas.'),
 dict(miRNA=names[1],PMID='29050264',source_type='Primary full text Table 3',url='https://www.oncotarget.com/article/19591/text/',finding='Exact MIMAT0004595; 7 PDAC / 4 normal small-RNA sequencing; LogFC=-2.37, p=0.0008, FDR=0.1722.',evidence='Published exploratory tissue-expression evidence',limitation='Not significant at FDR<0.05; functional experiments focus on miR-216, not miR-135a-3p.'),
 dict(miRNA=names[1],PMID='',source_type='Non-journal project report',url='https://kaken.nii.ac.jp/ja/file/KAKENHI-PROJECT-17K09471/17K09471seika.pdf',finding='Project 17K09471; developmental/secretory context.',evidence='Additional preliminary context only',limitation='Does not replace primary PDAC functional validation; old table omitted the 2017 journal expression report.'),
 dict(miRNA=names[1],PMID='28205147',source_type='Search lead not promoted to verified evidence',url='https://pubmed.ncbi.nlm.nih.gov/28205147/',finding='PDAC weighted co-expression network analysis retrieved by search.',evidence='Pending exact-arm/full-table audit',limitation='Not counted as an additional exact-strand validation result.'),
 dict(miRNA=names[2],PMID='38602070',source_type='Primary full text Table 2',url='https://pmc.ncbi.nlm.nih.gov/articles/PMC11214275/',finding='Discovery 185 case-control pairs: OR=1.13, 95% CI 1.04-1.22, p=0.0021, per decile change as defined in paper.',evidence='Discovery-stage epidemiological association',limitation='Not among the three overall replicated principal markers; no direct functional validation inferred.'),
]
pd.DataFrame(lit).to_csv(O/'literature_audit.csv',index=False,encoding='utf-8-sig')
search=[];searchlog=[]
for f in (R).glob('epmc_*pancreas.json'):
 d=json.loads(f.read_text(encoding='utf-8'));searchlog.append(dict(file=f.name,query=d.get('request',{}).get('queryString','See acquisition URL'),hits=d['hitCount'],returned=len(d['resultList']['result'])))
 for r in d['resultList']['result']:search.append(dict(search=f.name,id=r.get('id'),pmcid=r.get('pmcid'),title=r.get('title'),year=r.get('pubYear'),screening='Search result only; relevance/exact arm not implied. Selected assessed sources are in literature_audit.csv.'))
pd.DataFrame(search).to_csv(O/'literature_search_records.csv',index=False,encoding='utf-8-sig');(B/'literature_search_log.json').write_text(json.dumps(searchlog,indent=2),encoding='utf-8')
corrtable=pd.DataFrame([
 dict(miRNA=names[0],overall_rank=6,type_rank=3,revised_evidence='Exact-strand PDAC functional evidence not established; historical-name prognostic-signature lead requires primary verification',reference='26644397 (primary abstract; exact miRNA not verified)',note='Do not describe as never reported in pancreatic cancer.'),
 dict(miRNA=names[1],overall_rank=13,type_rank=9,revised_evidence='Published exploratory tissue-expression evidence; no direct functional validation established',reference='29050264',note='Replace Preliminary non-journal report only. Published FDR=0.1722.'),
 dict(miRNA=names[2],overall_rank=14,type_rank=10,revised_evidence='Discovery-stage epidemiological association',reference='38602070',note='Not a replicated principal marker or functional mechanism.')])
corrtable.to_csv(O/'three_candidate_table_corrections.csv',index=False,encoding='utf-8-sig')
# Integrated table preserves all 17 focus genes; no positive-result selection.
focus='hsa-miR-1292-5p';cc=cor[cor.miRNA.eq(focus)].copy();dd=de[de.miRNA.eq(focus)].copy()
u=du.groupby('gene').agg(n_transcripts=('refseq_version','nunique'),min_energy=('energy','min'),max_energy=('energy','max'),seed_retained_all=('canonical_seed_retained','all'),min_shuffle_q=('shuffle_q_unique_windows','min'),mutation_energy_change=('mutant_minus_WT','min')).reset_index()
integrated=dd[['gene','mean_difference','p','q_all_target_DE','in_original_network_neighborhood']].rename(columns={'mean_difference':'target_DE_log2_difference','p':'target_DE_p'}).merge(cc[['gene','n','rho','p','q_within_miRNA','q_all_target_correlations']].rename(columns={'p':'correlation_p'}),on='gene').merge(u,on='gene')
integrated['interpretation']='Predicted pairing only; no significant miRNA-target correlation; weak miRNA probe signal limits inference'
integrated.to_csv(O/'1292_integrated_evidence_all17.csv',index=False,encoding='utf-8-sig')
# Clinical contrasts shown separately because platforms/scales differ.
fig,axs=plt.subplots(1,3,figsize=(12.8,4.6),layout='constrained');rng=np.random.default_rng(20261108)
combos=[('GSE60978',focus),('GSE41372',focus),('GSE60978',names[1])]
for ax,(dataset,name) in zip(axs,combos):
 d=long[(long.dataset==dataset)&(long.miRNA==name)];r=tests[(tests.dataset==dataset)&(tests.miRNA==name)].iloc[0]
 groups=[d.loc[d.group!='PDAC','value'].values,d.loc[d.group=='PDAC','value'].values]
 bp=ax.boxplot(groups,positions=[0,1],widths=.45,showfliers=False,patch_artist=True)
 for patch,col in zip(bp['boxes'],['#8c9eb0','#3d7b9b']):patch.set(facecolor=col,alpha=.25)
 for i,g in enumerate(groups):ax.scatter(i+rng.uniform(-.12,.12,len(g)),g,s=18,alpha=.65,c=['#718297','#296b90'][i],edgecolors='none')
 bottom,top=ax.get_ylim();ax.set_ylim(bottom,top+(top-bottom)*.13)
 ax.set_xticks([0,1],[f'Nonmalignant\n(n={len(groups[0])})',f'PDAC\n(n={len(groups[1])})'])
 ax.set_title(f'{name.replace("hsa-","")} | {dataset}\np={r.p:.3g}; q (3 candidates)={r.q_fixed_three:.3g}',fontsize=10)
 ax.set_ylabel('Processed log2 expression' if dataset=='GSE60978' else 'log2(normalized count + 1)')
 ax.text(.02,.98,'Weak probe signal' if dataset=='GSE60978' and name==focus else ('Historical probe alias' if dataset=='GSE41372' else f'Whole-platform q={r.q_all_mature:.3f}'),transform=ax.transAxes,va='top',fontsize=9,color='#a35832')
fig.suptitle('External tissue expression: candidate-focused exploratory analysis',fontsize=13)
for ext in ['png','pdf']:fig.savefig(F/f'01_tissue_expression.{ext}',dpi=220)
plt.close(fig)
g=integrated.sort_values('gene');yy=np.arange(len(g));fig,ax=plt.subplots(1,3,figsize=(12,7),layout='constrained',sharey=True)
ax[0].barh(yy,g.target_DE_log2_difference,color=['#437d96' if q<.05 else '#bdc9cf' for q in g.q_all_target_DE]);ax[0].set_yticks(yy,g.gene);ax[0].axvline(0,c='#333333',lw=.7);ax[0].set_xlabel('Tumour - nonmalignant (log2)');ax[0].set_title('Target expression\n49 PDAC / 12 adjacent normal',fontsize=10)
ax[1].barh(yy,g.rho,color='#8c9eb0');ax[1].axvline(0,c='#333333',lw=.7);ax[1].set_xlim(-.5,.5);ax[1].set_xlabel('Spearman correlation');ax[1].set_title('miR-1292 vs target | 48 tumours\nAll within-miRNA q = 0.917',fontsize=10)
ax[2].scatter(g.min_energy,yy,color='#437d96',s=30,label='Wild-type local window');ax[2].scatter(g.min_energy+g.mutation_energy_change,yy,color='#bf7954',s=30,label='Seed-mutant local window');
for _,r in g.reset_index(drop=True).iterrows():ax[2].plot([r.min_energy,r.min_energy+r.mutation_energy_change],[_ ,_],c='#cccccc',zorder=0)
ax[2].set_xlabel('RNAduplex energy (kcal/mol)');ax[2].set_title('Sequence pairing (current 22 nt)\nConditional shuffle q: none < 0.05',fontsize=10);ax[2].legend(loc='upper right',fontsize=7)
fig.suptitle('miR-1292-5p: all 17 externally predicted target genes',fontsize=14)
fig.text(.08,-.085,'Target differential expression and favourable duplex energies do not establish regulation by miR-1292-5p.\nColours in left panel indicate target-family q < 0.05; the miRNA probe itself has low signal.',fontsize=9)
for ext in ['png','pdf']:fig.savefig(F/f'02_all17_target_evidence.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
# Model integrity is checked independently of all statistical results.
MODEL=Path(r'D:\R2Rank   final\final_model');before=json.loads((B/'model_hashes_before.json').read_text(encoding='utf-8'));after={str(p.relative_to(MODEL)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in MODEL.rglob('*') if p.is_file()}
integrity=dict(date='2026-11-08',root=str(MODEL),before_files=len(before),after_files=len(after),unchanged=before==after,changed_or_missing=[k for k,v in before.items() if after.get(k)!=v],added=[k for k in after if k not in before]);assert integrity['unchanged'];(B/'model_integrity_check.json').write_text(json.dumps(integrity,indent=2),encoding='utf-8')
assert len(integrated)==17 and len(cc)==17 and cc.n.eq(48).all()
assert ids.MIMAT.nunique()==3 and dict(zip(ids.miRNA,ids.MIMAT))[focus]=='MIMAT0005943'
assert not (cc.q_within_miRNA<.05).any() and not (du.shuffle_q_unique_windows<.05).any()
assert len(mi[mi.rna_name.isin(names)])==3
assert set(pd.read_csv(O/'matched_PDAC_samples.csv').pair_id)==set(pd.read_csv(O/'matched_expression_long.csv')['sample'])
inventory=[]
for p in list(R.iterdir())+[source_old]:
 if p.is_file() and p.stat().st_size<150_000_000:
  with p.open('rb') as h:sha=hashlib.file_digest(h,'sha256').hexdigest()
  inventory.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha))
(B/'input_integrity_manifest.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
versions=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__,platform=platform_std.platform());(B/'analysis_environment.json').write_text(json.dumps(versions,indent=2),encoding='utf-8')
def table(d):return d.to_html(index=False,border=0,escape=True,float_format=lambda x:f'{x:.4g}')
def link(url,text):return f'<a href="{html_std.escape(url,quote=True)}">{html_std.escape(text)}</a>'
tt=tests[['dataset','miRNA','n_tumor','n_control','mean_difference','ci_low','ci_high','p','q_fixed_three','q_all_mature']].copy();tt.columns=['队列','miRNA','肿瘤数','对照数','均值差','95%CI下限','95%CI上限','P','三候选q','全平台q']
it=ids[['miRNA','MIMAT','sequence','length','seed_2_8']].copy();it.columns=['成熟miRNA','成熟体编号','本次取得序列（5′→3′）','长度','第2–8位种子区']
ss=serum[['dataset','rna','n_case','n_control','mean_difference_log2','p','q_top10']].copy();ss.columns=['旧队列','miRNA','病例数','对照数','log2均值差','旧P','旧前十q']
di=integrated[['gene','target_DE_log2_difference','q_all_target_DE','rho','q_within_miRNA','min_energy','min_shuffle_q','in_original_network_neighborhood']].copy();di.columns=['基因','靶基因表达差','靶基因q','与1292相关系数','相关q','配对能量','条件置换q','原图邻居']
body=f'''<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>三种miRNA核对与计算验证｜2026-11-08</title>
<style>body{{font:16px/1.8 "Microsoft YaHei",sans-serif;color:#203746;max-width:1120px;margin:40px auto;padding:0 24px}}h1{{font-size:29px}}h2{{font-size:23px;border-bottom:1px solid #ccd6dc;padding-bottom:8px;margin-top:36px}}h3{{font-size:18px}}p{{margin:12px 0}}.lead{{background:#edf3f7;border-left:5px solid #39728e;padding:18px}}.caution{{background:#fff5ea;padding:16px}}table{{border-collapse:collapse;width:100%;font-size:13px;line-height:1.65;margin:16px 0;display:block;overflow-x:auto}}th{{border-top:2px solid #263f51;border-bottom:1px solid #263f51;text-align:left}}td,th{{padding:9px 10px;vertical-align:top}}tbody tr:last-child td{{border-bottom:2px solid #263f51}}tr:nth-child(even){{background:#f6f8fa}}img{{width:100%;height:auto}}a{{color:#186c9a}}code{{background:#f0f3f5;padding:2px 5px;overflow-wrap:anywhere}}.small{{font-size:13px;color:#5d6d77}}@media print{{body{{max-width:none;margin:10mm;font-size:11pt}}h2{{break-after:avoid}}table{{display:table;font-size:8pt}}img{{break-inside:avoid}}}}</style>
<h1>三种 miRNA 的身份、文献与计算验证</h1><p class="small">R2Rank 后续研究 · 2026-11-08 · 仅计算分析 · 最终模型只读</p>
<div class="lead"><strong>当前结论：</strong>miR-1292-5p 的成熟体身份已核对，但本轮没有获得足以确认其参与胰腺癌的独立计算证据。两个组织队列未见显著差异；48例配对肿瘤样本中，与17个预测靶基因均无显著相关；序列配对具有可能性，但对照分析不足以证明功能。<br>miR-135a-3p 有已发表的探索性胰腺癌表达记录，原表需要更正。miR-128-1-5p 保留“发现阶段的流行病学关联”分类。</div>
<h2>1. 身份与排名已核对</h2>{table(it)}
<p>三个候选在冻结排名中的总体名次分别为6、13、14，miRNA内名次为3、9、10。没有重新排序，也没有重新训练。</p>
<p><strong>1292版本差异：</strong>本次下载的 miRBase 当前页面和 CURRENT FASTA 均为22 nt；历史25 nt序列为 <code>UGGGAACGGGUUCCGGCAGACGCUG</code>。二者第2–8位种子区相同。计算以当前22 nt为主，25 nt作敏感性分析。MSigDB靶集来自miRBase v22/miRDB v6.0，因此必须保留这一版本差异。当前下载的前体页面标为Medium confidence；数据库身份本身不证明其在胰腺癌中的表达或生物学功能。</p>
<p>旧名称“hsa-miR-1292”在Agilent平台由MIMAT0005943确认；NanoString旧探针只能暂按历史名称映射，探针序列未公开，故该队列标为补充证据。miR-135a的另一条成熟链、miR-128-3p及miR-128-2-5p均未替代本次候选。</p>
<p>身份来源：{link('https://www.mirbase.org/mature/MIMAT0005943','1292-5p')}；{link('https://www.mirbase.org/mature/MIMAT0004595','135a-3p')}；{link('https://www.mirbase.org/mature/MIMAT0026477','128-1-5p')}；{link('https://www.thermofisher.com/order/genome-database/details/mirna/002824','1292历史检测名称/序列')}。</p>
<h2>2. 原文献表怎样修正</h2>
<table><thead><tr><th>候选</th><th>核对结论</th><th>建议表述</th></tr></thead><tbody>
<tr><td>miR-1292-5p</td><td>本次定向检索尚未确认精确成熟链的PDAC直接功能实验。发现旧名miR-1292被综述列入预后特征；原始论文可访问摘要未列完整19个miRNA，原始探针/序列仍待核实。其他癌种中的功能不能作为PDAC功能证据。</td><td>Exact-strand PDAC functional evidence not established; historical-name prognostic-signature evidence requires primary verification.</td></tr>
<tr><td>miR-135a-3p</td><td>2017年原始论文Table 3明确列出MIMAT0004595：7例PDAC、4例正常，LogFC −2.37，P=0.0008，FDR=0.1722。功能实验集中于miR-216家族。</td><td>Published exploratory tissue-expression evidence; direct functional evidence not established.</td></tr>
<tr><td>miR-128-1-5p</td><td>2024年研究发现阶段185对样本：OR=1.13，95%CI 1.04–1.22，P=0.0021；并非总体复现成功的三个主要标志物之一。</td><td>Discovery-stage epidemiological association.</td></tr></tbody></table>
<p>主要文献：{link('https://www.oncotarget.com/article/19591/text/','135a-3p：PMID 29050264，Table 3')}；{link('https://pmc.ncbi.nlm.nih.gov/articles/PMC11214275/','128-1-5p：PMID 38602070，Table 2')}；{link('https://onlinelibrary.wiley.com/doi/10.1111/jgh.13253','1292旧名线索所指原始研究：PMID 26644397')}。1292的二级线索另存于审计记录，未升级为已核实的原始功能证据。</p>
<p class="small">检索范围：Europe PMC三组定向检索共返回187条结果（含重复、参考文献命中及其他疾病），加官方数据库和原文定点核对。所有搜索结果已保存；仅重点相关文献经人工证据分类，不能把全部命中当作文献支持，也不宣称穷尽检索。原始表/文档未被覆盖。</p>
<h2>3. 组织表达：新增计算结果</h2>
<p>GSE60978仅选51例PDAC与6例癌旁组织，排除32例其他壶腹周围恶性肿瘤；没有把癌旁标为健康人组织。GSE41372为9例PDAC与9例正常胰腺。不同平台分别检验，不合并表达值。未能匹配精确成熟链的条目记“无法评估”，不记为无表达。</p>
{table(tt)}<p class="small">均值差=肿瘤−对照；GSE60978为提交者RMA log2数据，GSE41372为log2(归一化计数+1)。95%CI为4000次组内重采样的均值差区间；P为双侧Mann–Whitney渐近检验。三候选q采用固定三候选家族BH，未测候选按P=1保守占位；全平台q按可映射人类成熟miRNA校正，两者不能混用。</p>
<img src="figures/01_tissue_expression.png" alt="组织表达比较">
<p><strong>1292：</strong>两队列分别P=0.866、0.289，未出现显著差异；不能据此证明其无作用。<strong>135a：</strong>GSE60978下调约1.41 log2单位，三候选q=0.039，但全平台q=0.234，属于候选导向的探索性信号；不能写成全转录组显著发现。<strong>128：</strong>这两个组织平台无可靠对应的精确5p探针，无法评价。</p>
<p class="caution"><strong>1292检测质量限制：</strong>在GSE60978全部89个样本中，该探针表达中位数4.577，处于1205种已映射人类成熟miRNA约第1百分位，标准差0.049；约86.5%的样本低于同样本阴性对照行的中位数。提示低信号/背景风险。此为处理后矩阵的诊断，不是正式检测限，也不是证明不存在该RNA；因此不将弱探针产生的相关系数解释为调控证据。</p>
<p>公开数据：{link('https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE60978','GSE60978')}；{link('https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41372','GSE41372')}。</p>
<h2>4. 靶基因与RNA配对：重点1292</h2>
<p>外部MSigDB/miRDB预测靶集包含17个基因、24条RefSeq转录本。逐条下载当前带版本RefSeq，按CDS末端提取3′UTR；在全部24条转录本上发现24个位点，对重复转录本的相同局部窗口去重后为17个窗口。此集合本来就按预测靶标选择，位点存在不是独立重复验证。仅APBB1IP同时属于原R2Rank图中的1292邻居，该重合也不作为独立验证。</p>
<p>GSE60979靶基因表达比较采用49例PDAC、12例癌旁组织；根据显式样本名称，与miRNA队列匹配48例肿瘤样本。在肿瘤内部计算相关，避免由病例/对照分组人为制造负相关。17个靶基因的相关性全部未显著，组内q均约0.917。ITGA11等靶基因自身存在疾病差异，不能反推出1292调控它们。</p>
<p>采用ViennaRNA 2.8.0 RNAduplex在37°C计算RNA–RNA二级结构杂交能量，并做三碱基种子位点突变、每个独特窗口1000次保留种子区且保持碱基组成的侧翼随机置换，共17000次置换。没有做miRNA与蛋白质的三维对接，也没有把能量解释成真实结合自由能/细胞内效应。</p>
<p>1292的24条转录本位点中，23条的最优结构保留所扫描的种子配对；TMT1B最优结构未保留完整种子，单独标记。野生型局部窗口能量约−26.9至−14.7 kcal/mol；三碱基突变后能量均变得较不有利，但种子保留的随机对照比较均未通过校正（最小条件q约0.689）。随机对照检验只问“侧翼是否比同组成随机侧翼更有利”，不能当作疾病关联P值，也不能证明所有位点无效。</p>
<img src="figures/02_all17_target_evidence.png" alt="17个预测靶基因完整证据"><p class="small">右图按基因显示局部窗口计算；所有转录本、坐标、序列、结构、历史25 nt敏感性结果和对照值均保留在CSV中，未只报告最漂亮的一个。</p>
{table(di)}
<p>另对135a-3p的72条预测转录本、128-1-5p的21条有效转录本完成种子扫描，分别记录111、50个转录本层面位点；冗余转录本不可当作独立事件。已知miR-335-5p/MET关系用作流程参照，在指定转录本找到1处位点；它不是对本方法灵敏度/特异度的完整标定。共取得118条RefSeq序列。</p>
<p>来源与方法：{link('https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/MIR1292_5P.html','MSigDB MIR1292_5P预测集')}；{link('https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE60979','GSE60979')}；{link('https://viennarna.readthedocs.io/en/latest/man/RNAduplex.html','RNAduplex方法说明')}。</p>
<h2>5. 既有血清结果复核（不是新验证队列）</h2>{table(ss)}
<p>以上直接复用2026-11-03已保存分析，未重新选择最有利阈值，也未将这两个旧队列冒充本轮新测试集。1292在两队列均未显著、均值方向不一致；128在第一队列有信号，第二队列未复现。表中q是旧分析固定前十miRNA家族校正值，与本轮三候选q不同。</p>
<h2>6. 可用于论文的结论与后续决策</h2>
<p><strong>建议结论：</strong>R2Rank优先排序的候选通过精确成熟体映射、文献复核与公开表达数据进行后续评估。miR-135a-3p获得探索性组织表达支持；miR-128-1-5p有发现阶段流行病学关联。miR-1292-5p虽具有预测的3′UTR配对位点，但当前表达与相关分析未形成一致支持，保留为待验证假设。</p>
<p><strong>不能写：</strong>“分子对接证明miR-1292-5p与胰腺癌相关”“17个靶基因已被实验验证”“前十全部得到验证”“未显著说明不存在生物学作用”。网络控制排序与某一种临床表达差异也不是同一个目标。</p>
<p><strong>下一轮计算的优先级：</strong>先寻找精确覆盖MIMAT0005943的胰腺组织small-RNA-seq原始计数/读段，确认表达量、两端与同源比对后，再考虑临床结局或机制推断。若缺乏可靠信号，不宜用更多对接或挑选显著通路弥补。135a可作为计算证据较明确的并行案例；1292不能为了“验证成功”而改排名或挑结果。</p>
<p class="small">本轮未完成原始small-RNA读段重比对、AGO-CLIP结合证据、可靠精确成熟链的生存分析、肿瘤纯度校正或实验因果验证；3D对接不作为当前证据缺口的替代。外部公开数据与历史网络/文献来源可能重叠，本研究不宣称已排除全部信息泄漏。未做非预设通路富集来寻找阳性。</p>
<h2>7. 文件、复现与模型保护</h2>
<p>运行前后对<code>final_model</code>全部{len(before)}个文件进行了SHA-256核对，文件内容全部一致；没有新增模型文件、修改最终排名或训练参数。</p>
<ul><li><a href="results/three_candidate_table_corrections.csv">三候选原表修订建议</a>、<a href="results/literature_audit.csv">文献审计</a>、<a href="results/identity_audit.csv">身份核对</a></li><li><a href="results/tissue_candidate_tests.csv">组织统计结果</a>、<a href="results/1292_integrated_evidence_all17.csv">1292全部17基因证据表</a></li><li><a href="results/1292_duplex_with_controls.csv">1292逐转录本配对与对照</a>、<a href="results/refseq_3UTR_sequences.csv">带版本的3′UTR序列</a></li><li><a href="model_integrity_check.json">最终模型完整性核对</a>、<a href="protocol.json">预先保存的分析规则</a>、<a href="duplex_method_amendment.json">配对方法与局限</a></li></ul>
<p class="small">结果目录保留完整CSV、每个匹配样本及对照结果；figures包含PNG/PDF。根目录的py文件为本轮分析脚本，raw保留分析必需的公开数据快照。大型冗余GPL14550 family包未纳入交付；实际使用其platform-only注释快照。复现说明见REPRODUCE.txt。</p></html>'''
(B/'三种miRNA_核对与计算验证报告.html').write_text(body,encoding='utf-8')
print('Report generated; final_model unchanged:',integrity['unchanged'],len(before),'files')
print('Results CSVs:',len(list(O.glob('*.csv'))),'figures',len(list(F.glob('*'))))
