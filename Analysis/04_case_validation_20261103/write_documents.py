from pathlib import Path
import csv,json
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
W=Path(__file__).resolve().parent;R=W/'results';O=W/'documents'
def read(name):return list(csv.DictReader((R/name).open(encoding='utf-8-sig')))
ev=read('top10_miRNA_literature_evidence.csv');v=read('miRNA_top10_external_validation.csv');mr=read('mRNA_tissue_validation.csv');adj=read('miRNA_age_sex_adjusted_sensitivity.csv')
def num(x,n=3):
 try:return f'{float(x):.{n}f}' if x else 'Not resolved'
 except:return 'Not resolved'
def pval(x):
 try:
  a=float(x);return f'{a:.3f}' if a>=.001 else f'{a:.2e}'
 except:return 'Not tested'
def doc():
 d=Document();s=d.sections[0];s.page_width=Inches(8.27);s.page_height=Inches(11.69);s.top_margin=s.bottom_margin=Inches(.7);s.left_margin=s.right_margin=Inches(.7)
 for nm in ['Normal','Title','Heading 1','Heading 2']:
  st=d.styles[nm];st.font.name='Times New Roman';st.font.size=Pt(10.5 if nm=='Normal' else (18 if nm=='Title' else 12));st.font.color.rgb=RGBColor(0,0,0);st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体');st.paragraph_format.space_after=Pt(6);st.paragraph_format.line_spacing=1.1
 for e in list(d.styles.element.iter(qn('w:pBdr'))):e.getparent().remove(e)
 for stname in ['Normal','Title','Heading 1','Heading 2']:
  rf=d.styles[stname].element.get_or_add_rPr().rFonts
  for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
   if qn('w:'+attr) in rf.attrib:del rf.attrib[qn('w:'+attr)]
 foot=s.footer.paragraphs[0];foot.alignment=2;foot.add_run('R2Rank  |  Biological interpretation  |  ')
 fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');foot._p.append(fld)
 for r in foot.runs:r.font.size=Pt(8)
 return d
def p(d,t):d.add_paragraph(t)
def h(d,t):d.add_heading(t,1)
def tab(d,headers,rows,widths,fs=9.5):
 t=d.add_table(rows=1,cols=len(headers));t.autofit=False
 for c,w in zip(t.columns,widths):c.width=Inches(w)
 for c,x in zip(t.rows[0].cells,headers):c.text=str(x)
 for row in rows:
  for c,x in zip(t.add_row().cells,row):c.text=str(x)
 for i,row in enumerate(t.rows):
  trpr=row._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
  if i==0:trpr.append(OxmlElement('w:tblHeader'))
  for j,c in enumerate(row.cells):
   c.width=Inches(widths[j]);pr=c._tc.get_or_add_tcPr();bs=OxmlElement('w:tcBorders')
   for edge in ['top','bottom','left','right']:
    q=OxmlElement('w:'+edge);q.set(qn('w:val'),'single' if (i==0 and edge in ['top','bottom']) or (i==len(t.rows)-1 and edge=='bottom') else 'nil');q.set(qn('w:sz'),'8');q.set(qn('w:color'),'000000');bs.append(q)
   pr.append(bs)
   for pa in c.paragraphs:
    pa.paragraph_format.space_before=Pt(3);pa.paragraph_format.space_after=Pt(3);pa.paragraph_format.line_spacing=1.02
    for run in pa.runs:run.font.size=Pt(fs);run.bold=i==0
 return t

d=doc();d.add_paragraph('Table 8 Evidence for the top ranked miRNAs',style='Title')
p(d,'Pancreatic-cancer evidence for the ten highest-ranked miRNAs in the fixed R2Rank ranking. Candidates were retained in rank order regardless of the outcome of literature review or external expression analysis.')
short=[
'Functional targeting of BPTF in a circPDK1-associated mechanism; clinical serum association reported separately.',
'Direct HSPA1B 3′UTR binding and rescue experiments link the miRNA to pancreatic cancer cell viability.',
'No exact-strand pancreatic cancer primary study confirmed in this targeted review.',
'Direct MET targeting; a NEAT1–miR-335-5p–MET study reports effects on growth and invasion.',
'RMND5A perturbation and rescue evidence related to pancreatic cancer cell migration.',
'Functional studies report effects on proliferation and apoptosis, with conflicting directions between studies.',
'Direct targeting of KRAS and ANXA2; functional evidence for tumor growth, invasion and vascular signalling.',
'Exosomal perturbation evidence for Wnt/MAPK-linked metabolism; circulating association studied separately.',
'Preliminary project-report evidence for secretion in a pancreatic progenitor model; not counted as journal-confirmed mechanism.',
'Prediagnostic circulating association in a discovery cohort; not a replicated principal marker in that study.']
tab(d,['Rank','RNA','Evidence in pancreatic cancer','PMID'],[[a['within_type_rank'],a['RNA'].replace('hsa-',''),b,a['PMID'].replace(';','\n') or 'Not confirmed'] for a,b in zip(ev,short)],[.55,1.3,3.9,1.05],9.5)
p(d,'Seven candidates have primary-journal functional evidence. miR-128-1-5p has epidemiological discovery-stage evidence. The remaining two entries are retained with their evidence limitations. These counts describe this targeted review, not predictive precision or a new independent test of the model. Previously published evidence may overlap the historical evaluation databases.')
p(d,'Regulatory signs and experimental effects are attributed to the cited studies. R2Rank assigns priority scores; it does not infer expression direction. The graph contains miR-142-3p–HSPA1B and miR-335-5p–MET associations. BPTF, RMND5A, KRAS, ANXA2 and YAP1 are outside the current graph and are used only as external biological context.')
d.add_page_break();h(d,'Sources and evidence scope')
for a in ev:
 p(d,a['RNA']+' — '+a['evidence_level']+'. '+a['interpretation'])
 if a['source_URL']:p(d,a['source_URL'].replace(';','\n'))
p(d,'Search date: 3 November 2026. Exact mature-strand RNA names were searched with pancreatic cancer. Absence of a confirmed source is not proof that no relevant study exists. Evidence for another cancer, another strand, or a circular transcript was not transferred to the candidate.')
d.save(O/'Table_8_R2Rank_前10位miRNA文献证据.docx')

d=doc();d.add_paragraph('Table 9 External expression validation',style='Title')
p(d,'Independent GEO cohorts were used to examine the biological relevance of the fixed R2Rank candidates. No expression data were added to model training or used to change the final RNA ranking.')
tab(d,['Dataset','Material and platform','Cancer','Control','Primary use'],[
['GSE59856','Serum; GPL18941',100,150,'Set RNA expression direction; assess disease controls'],
['GSE85589','Serum; GPL19117',88,19,'Independent direction-transfer assessment'],
['GSE62452','Pancreatic tissue; GPL6244',69,61,'60 author-confirmed tumor–adjacent pairs']],[1,1.6,.6,.6,3])
h(d,'Sample characteristics')
dem=read('serum_cohort_demographics.csv')
tab(d,['Dataset and group','n','Age median [IQR]','Male n'],[[a['dataset']+' '+a['group'],a['n'],f"{float(a['age_median']):.0f} [{float(a['age_Q1']):.0f}–{float(a['age_Q3']):.1f}]",int(float(a['male']))] for a in dem],[3.4,.5,1.7,1.2])
p(d,'GSE59856 has one pancreatic-cancer sample with unavailable age. GSE85589 controls are younger than cases; age- and sex-adjusted HC3 regression results are supplied as sensitivity analyses. GSE62452 contains 60 complete pairs according to the author’s supplementary spreadsheet; the remaining 9 tumors and 1 adjacent sample are not assumed to form pairs.')
h(d,'Measurement and analysis rules')
p(d,'Processed log-scale expression values were retained without re-logging or cross-platform pooling. miRNAs were mapped by mature MIMAT identifiers using platform annotations. RNA-specific missing values were omitted; GSE59856 miR-335-5p has 99 cancer measurements. Multi-symbol mRNA probes were excluded; multiple unambiguous probes for the same gene were summarized by their median. Excluded candidates were not replaced.')
p(d,'Two-sided Mann–Whitney tests were corrected across the fixed ten miRNAs within each cohort. AUC directions were fixed from the GSE59856 median difference; the mean difference broke exact-zero median ties. The same direction was used in GSE85589. Stratified percentile bootstrap confidence intervals used 2,000 replicates. AUCs refer to individual RNA expression, not to the R2Rank ranking model.')
for acc in ['GSE59856','GSE85589']:
 d.add_page_break();h(d,acc+' fixed top 10 miRNA results')
 vv=[a for a in v if a['dataset']==acc]
 tab(d,['RNA','Case / control n','Median Δ log₂','AUC [95% CI]','BH q'],[[a['rna'].replace('hsa-',''),a['n_case']+' / '+a['n_control'],num(a['median_difference_log2']),f"{num(a['auc_fixed_direction'])} [{num(a['auc_ci_low'])}, {num(a['auc_ci_high'])}]",pval(a['q_top10'])] for a in vv],[1.45,1,1.05,2.1,1.15])
 p(d,'Δ denotes cancer minus healthy-control median expression. AUC uses the direction fixed in GSE59856, including when the transferred AUC is below 0.5. An AUC below 0.5 indicates poor transfer or a reversed association; it was not replaced by 1 − AUC in this table.')
 if acc=='GSE59856':p(d,'Five top-ten miRNAs have at least 90% of observations at a single repeated expression value in the case–control subset. This is consistent with limited assay resolution after the submitter’s background replacement and normalization. It is not a direct detection-call measurement. Small P values for highly tied distributions do not imply strong clinical discrimination.')
 else:
  a=next(a for a in adj if a['dataset']==acc and a['rna']=='hsa-miR-335-5p')
  p(d,f"miR-335-5p is higher in cases in this cohort. A positive-expression score has a descriptive AUC of 0.800 [0.703, 0.891], while its transferred-direction AUC is 0.200. Age/sex-adjusted expression coefficient = {num(a['adjusted_case_coefficient'])}, HC3 95% CI [{num(a['ci_low'])}, {num(a['ci_high'])}], BH q = {pval(a['q_top10'])}. This single-cohort association is not a successful direction-preserving replication.")
  p(d,'No top-ten miRNA meets both-cohort BH q < 0.05 with a consistent direction. Full disease-control comparisons and complete-network miRNA results remain in the accompanying data package.')
d.add_page_break();h(d,'GSE62452 paired tissue analysis')
tab(d,['Gene','Paired median Δ log₂','BH q','Measurement status'],[[a['gene'],num(a.get('median_paired_difference_log2','')),pval(a.get('q','')),'Unique-symbol probe' if a['status']=='mapped' else 'Multi-symbol / unresolved'] for a in mr],[1.15,1.5,1,3.1],9)
p(d,'The first ten rows are the fixed top-ten mRNA candidates; subsequent rows are preidentified literature or pathway context genes. Sixteen of the 22 fixed genes could be uniquely mapped. BH correction covers those 16 available tests. The six uniquely measured top-ten mRNAs all have q < 0.05, but some effect sizes are small. This is not a 100% validation rate for all ten candidates.')
p(d,'All available genes use the same 60 pairs and two-sided Wilcoxon signed-rank test. Paired median confidence intervals, calculated with 5,000 patient-pair bootstrap replicates, are provided in CSV. These intervals target the median; the Wilcoxon test addresses signed-rank distributional differences, so their significance need not coincide.')
d.save(O/'Table_9_R2Rank_外部队列与候选验证.docx')

captions=[
('Figure M3','External expression assessment of the fixed R2Rank candidates.',
'(A, B) Individual-miRNA AUCs for the ten highest-ranked miRNAs in GSE59856 and GSE85589. Points and horizontal lines show AUCs and 95% stratified percentile bootstrap confidence intervals from 2,000 replicates. Expression direction was determined in GSE59856 and transferred unchanged to GSE85589; below-chance AUCs are retained. GSE59856 includes 100 pancreatic cancer and 150 healthy-control samples, except miR-335-5p, which has 99 available cancer measurements. GSE85589 includes 88 cases and 19 controls. (C) Fraction of observations at the most frequent expression value in the GSE59856 case–control subset. Red highlights fractions of at least 90%; this descriptive statistic is not a platform detection-call rate. (D) Paired median tumor-minus-adjacent expression differences and 95% bootstrap intervals for the six uniquely measurable genes among the fixed top-ten mRNAs, using 60 author-confirmed GSE62452 pairs. HBA1, HBA2, HP and CCL3L3 were not resolved by unique-symbol probes and were not replaced. All panels use submitter-processed log-scale measurements. These AUCs describe individual candidate expression, not the classification accuracy of R2Rank.'),
('Figure M4','A literature-supported miR-335-5p–MET case linking RNA prioritization to pancreatic cancer biology.',
'(A) Serum miR-335-5p expression in GSE85589, with 88 pancreatic cancer and 19 healthy-control samples. Violin densities, individual observations and boxplots are shown; box centers indicate medians, boxes the interquartile range, and whiskers extend to observations within 1.5 times the interquartile range. The two-sided Mann–Whitney P value was BH-adjusted over the fixed ten miRNAs. (B) The higher-expression score yields a single-cohort descriptive AUC of 0.800 (95% CI 0.703–0.891). The dashed curve retains the direction fixed in GSE59856 and has AUC 0.200; the discrepancy explicitly identifies failed direction transfer. The favorable descriptive curve is not an independently validated classifier. (C) MET expression in 60 matched tumor–adjacent pairs from GSE62452. Lines connect samples from the same patient. The paired median difference is 1.447 log₂ units; Wilcoxon BH q = 4.35 × 10⁻⁹ across 16 uniquely measured, fixed genes. (D) miR-335-5p–MET and miR-142-3p–HSPA1B associations present in the input graph. Inhibitory signs are taken from published targeting and rescue experiments (PMIDs 27822425 and 23635652), not inferred from graph adjacency or the independent expression cohorts. RNA ranks are within their original network types. Serum miRNA and tissue mRNA were measured in different individuals and cannot establish paired inverse regulation.'),
('Figure M5','Network neighborhoods and functional annotations of the ten highest-ranked miRNAs.',
'(A) One-hop neighbors in the unchanged 3164-node network, separated by the original mRNA, lncRNA and miRNA labels. Counts represent associations in the input graph and are not counts of experimentally validated direct targets. (B) All seven neighborhood–GO term associations passing joint BH q < 0.05. Point position indicates fold enrichment, area scales with the number of overlapping genes, and color indicates −log₁₀(q). Tests used the eligible protein-coding network background and source-specific annotated genes. For each GO branch or KEGG, correction included all represented background terms across all ten neighborhoods, including zero-overlap tests. The five miR-184 cellular-component terms are overlapping annotations, not five independent mechanisms. No GO biological-process or KEGG association passed this joint correction. Lipid binding is a molecular-function term; the remaining displayed terms are cellular-component annotations.'),
('Figure SM1','Paired tissue expression of all uniquely measurable fixed top-ten mRNA candidates.',
'OR2B6, TGM4, HBM, PNLDC1, PLA2G2A and NTRK1 were evaluated in the same 60 author-confirmed GSE62452 tumor–adjacent pairs. Lines connect paired samples. Violin densities and boxplots summarize the individual log-scale observations; medians, interquartile ranges and 1.5-IQR whiskers are displayed. Panel annotations give paired median differences and BH q values from two-sided Wilcoxon signed-rank tests, corrected across 16 available fixed candidate/context genes. All six measurable top-ten candidates are included, regardless of direction or effect size. The four top-ten candidates without unique-symbol measurements are documented in Table 9. PLA2G2A has substantial patient-to-patient heterogeneity; its paired median shift should not be interpreted as a uniform tumor-cell effect.'),
('Figure SM2','Complete serum expression distributions for the fixed top-ten miRNAs.',
'The first two rows show GSE59856 and the last two rows GSE85589; each cohort retains the original within-miRNA ranking order. All available case and healthy-control observations are shown. Violin densities, medians, interquartile ranges and 1.5-IQR whiskers describe submitter-processed log-scale values. P values are from two-sided Mann–Whitney tests with BH correction across the ten fixed miRNAs in each cohort. Group sizes are 100 versus 150 in GSE59856 (99 cancer samples for miR-335-5p because of one missing measurement) and 88 versus 19 in GSE85589. Scales differ by panel because expression distributions and platforms differ. No candidate was removed because its association was weak, reversed or limited by assay resolution.')]
d=doc();d.add_paragraph('R2Rank机制分析图题与图注',style='Title')
p(d,'以下英文图题和图注与PNG、PDF及SVG逐一对应。图内无总标题或页脚，正文可按期刊最终顺序重新编号。所有统计图由Python读取本次真实数据计算绘制。')
for i,(label,title,cap) in enumerate(captions):
 if i in [1,3]:d.add_page_break()
 h(d,label+' '+title.rstrip('.'));p(d,cap)
p(d,'Suggested placement. Figure M4 is the principal biological case. Figure M3 provides the complete external-cohort assessment and should remain accessible alongside the case. Figure M5 provides network-function interpretation. Figures SM1 and SM2 belong in the supplement. Earlier GO/KEGG Figures M1 and M2 are retained as the original functional analysis; they must not be relabelled as cancer-pathway validation.')
d.save(O/'R2Rank机制分析图题与图注.docx')

d=doc();d.add_paragraph('R2Rank生物学解释与机制案例分析',style='Title')
p(d,'本次已完成固定候选的文献核查、三个公开表达队列分析、网络关系核对、邻居功能富集和独立合法背景下的控制解释。结果可以组织成“候选优先级—已知实验机制—外部表达证据”的案例章节。最完整的实例是miR-335-5p与MET；它支持模型筛选结果具有生物学研究价值，但尚不能写成我们新发现并实验证实了这一调控机制。')
h(d,'本次实质性结果')
tab(d,['内容','真实发现','写作作用'],[
['固定前10位miRNA','7项有胰腺癌功能研究；1项为流行病学发现阶段关联','说明模型前列包含值得研究的RNA，不能称为新的独立准确率'],
['网络与文献交叉核对','miR-142-3p—HSPA1B及miR-335-5p—MET两条边均存在','把RNA优先级与具体生物学对象连接起来'],
['血清表达','miR-335-5p在GSE85589中差异显著，正向描述性AUC 0.800','可作单队列支持；跨平台方向未复现'],
['配对组织','MET配对中位差1.447 log₂，q=4.35×10⁻⁹；前10个mRNA中6个可唯一检测且q<0.05','提供与模型训练来源不同的组织证据；保留效应量和4个未解析候选'],
['邻居功能','7个GO关联通过跨10个候选的联合校正；KEGG未显著','解释候选连接的功能范围，不包装成已激活的通路']],[1.05,2.65,3.05])
h(d,'为什么主案例选miR335与MET')
p(d,'miR-335-5p在固定R2Rank总榜第7、miRNA第4位；MET总榜第554、mRNA第323位。它们在原始网络中有连接，文献通过报告基因等实验验证了靶向关系。本次独立组织分析显示MET升高，形成了模型候选、网络关系与组织相关性的连贯证据链。选择它作为主图是在完整前10位分析后组织案例，不能替换预先固定的第一位miR-628-3p或隐藏其他候选的结果。')
p(d,'第二条miR-142-3p—HSPA1B也有清楚的文献机制，且HSPA1B位于mRNA第22位。由于GPL6244探针对HSPA1A、HSPA1B和HSPA1L存在交叉注释，本次不把混合探针信号归给HSPA1B。它作为文献与网络支持的补充案例保留。')
d.add_page_break();h(d,'完整结果怎样解释')
p(d,'两个血清队列共纳入188例胰腺癌和169名健康对照。GSE59856中5个固定候选q<0.05，GSE85589中只有miR-335-5p达到该阈值，没有候选同时满足两队列显著且方向一致。因此我们没有获得一个稳定迁移的血清诊断标志物组合。R2Rank本来输出网络中的候选优先级，这个结果不否定它的网络排序价值，但限制了新增临床诊断主张。')
p(d,'GSE59856中5个前列miRNA至少90%的病例/对照观测值相同。miR-335-5p的该比例约98%，方向主要受少量观测影响。图M3保留这个测量问题；图M4同时展示0.800的单队列正向ROC与0.200的原方向迁移ROC，避免把反向后更好看的曲线当成成功复验。第一位miR-628-3p两队列AUC分别约0.527与0.603，完整保留。')
p(d,'GSE85589的健康对照年龄中位数47岁，病例64岁。年龄与性别调整后，miR-335-5p病例系数为0.482，HC3 95%区间0.267–0.696，前10候选校正q=1.06×10⁻⁴，说明在该队列中的表达关联仍然存在。它不解决另一个平台未复现、健康对照仅19人以及非癌疾病鉴别的问题。')
p(d,'组织数据按作者提供的配对表得到60对，而不是把69个肿瘤和61个邻近组织直接当61对。前10个mRNA仅6个有明确单基因探针；6个均达到本次校正阈值，但OR2B6、TGM4和NTRK1的中位差较小。不能用显著性代替效应大小。PLA2G2A在组织中下降，与先前KRAS细胞模型研究的上调情境不同，不据此宣称脂质代谢被一致激活。')
h(d,'控制模拟的补充检查')
p(d,'使用最终项目原始模拟器，保留局部来源限制、成员顺序和外部邻居判定；未改成另一套全局传播规则。从5条随机合法轨迹生成20%、40%、60%、80%覆盖状态，共20个背景，对当时仍为白色的miRNA逐一模拟。高连接度的miR-142-3p、miR-335-5p等在这些背景中已被控制，无法合法再选择，因而没有可用的新增收益。其余候选只有2–4个可用背景。')
p(d,'这一补充检查没有提供可靠的“这些RNA直接选中后能产生更多控制收益”证据，不能加进优势主图。数据完整保存，便于后续解释排名与主动控制种子集合之间的差别。原先全白控制性能比较不受本次分析影响。')
d.add_page_break();h(d,'Methods draft')
p(d,'Biological interpretation of a fixed ranking. The final R2Rank ranking was frozen before external data analysis. The ten highest-ranked miRNAs and ten highest-ranked mRNA-labelled nodes were retained without outcome-dependent replacement. Mature miRNA identifiers were harmonized to GEO platform annotations using MIMAT accessions. Primary pancreatic-cancer literature was reviewed using exact mature-strand names, distinguishing functional targeting experiments, clinical associations, preliminary evidence and unconfirmed links. Literature support was treated as biological annotation rather than as an independent performance benchmark, because some publications may overlap historical reference databases.')
p(d,'External expression analysis. GSE59856 and GSE85589 provided serum miRNA measurements for 100 pancreatic cancer cases and 150 healthy controls, and 88 cases and 19 controls, respectively. Submitter-processed log-scale values were used without cross-platform pooling. Two-sided Mann–Whitney tests were BH-corrected across the ten fixed miRNAs within each cohort. Missing measurements were omitted per RNA. The direction of each single-RNA score was determined by the cancer-minus-control median in GSE59856, with the mean difference resolving exact-zero median ties, and applied unchanged in GSE85589. AUC intervals were obtained with 2,000 stratified bootstrap replicates. A higher-expression ROC for miR-335-5p in GSE85589 was additionally reported as a clearly identified within-cohort descriptive analysis. Age- and sex-adjusted expression regression with HC3 covariance was used as a sensitivity analysis; its ten P values were separately BH-corrected within each cohort.')
p(d,'Tissue validation. GSE62452 contained 69 tumors and 61 adjacent non-tumor tissues. Sixty complete pairs were verified against the author-supplied sample-pair spreadsheet. Probes with multiple distinct gene-symbol assignments were excluded, and the median across unambiguous probes summarized each gene. The fixed top-ten mRNA candidates and twelve preidentified biological-context genes were assessed without replacement. Sixteen genes had unique measurements. Two-sided Wilcoxon signed-rank P values were BH-corrected across these sixteen tests; paired median differences and 5,000-pair-bootstrap intervals were retained. External context genes absent from the original network were explicitly distinguished from model nodes.')
p(d,'Network interpretation. One-hop mRNA neighbors of all ten fixed miRNAs were mapped using the existing HGNC audit. Enrichment used the eligible network protein-coding background and the same archived g:Profiler annotation version as the initial functional analysis. One-sided hypergeometric tests were computed for every background-represented term, including zero-overlap terms. BH correction was applied jointly across the ten neighborhoods and all terms separately for GO biological process, molecular function, cellular component and KEGG. Input associations were not assumed to be direct regulatory targets; regulatory directions were attributed only to external experiments.')
d.add_page_break();h(d,'Results draft')
p(d,'Biological evidence contextualizes the prioritized miRNAs. Targeted review identified pancreatic-cancer functional studies for seven of the ten highest-ranked miRNAs, encompassing regulatory contexts involving BPTF, HSPA1B, MET, RMND5A, KRAS/ANXA2 and Wnt/MAPK-associated metabolism. Evidence for miR-184 was context-dependent. miR-128-1-5p had discovery-stage epidemiological support, whereas an exact-strand peer-reviewed pancreatic-cancer mechanism was not confirmed for miR-1292-5p or miR-135a-3p. The complete candidate list was retained in Table 8. Two experimentally supported relationships, miR-142-3p–HSPA1B and miR-335-5p–MET, were also present as associations in the input network, providing concrete biological contexts for R2Rank prioritization.')
p(d,'External cohorts reveal candidate relevance and measurement-dependent transfer. All ten miRNAs were mapped in both serum cohorts. Five reached BH q < 0.05 in GSE59856 and one in GSE85589, but none met the prespecified same-direction significance criterion in both cohorts. Five candidates in GSE59856 had at least 90% of case–control observations at one repeated value, indicating limited measurement resolution. In GSE85589, miR-335-5p was elevated in pancreatic cancer (BH q = 4.35 × 10⁻⁴), with a descriptive higher-expression AUC of 0.800 (95% CI 0.703–0.891). The transferred GSE59856 direction yielded AUC 0.200. The within-cohort expression association remained after age/sex adjustment (coefficient 0.482, HC3 95% CI 0.267–0.696; BH q = 1.06 × 10⁻⁴). These results support a cohort-specific association and motivate further validation rather than establishing a transferable serum classifier.')
p(d,'The miR-335-5p–MET relationship provides a focused biological case. R2Rank placed miR-335-5p fourth among miRNAs and seventh overall. MET was connected to this miRNA in the input network and was elevated in sixty matched tumor–adjacent tissue pairs from GSE62452 (paired median difference 1.447 log₂ units; BH q = 4.35 × 10⁻⁹). Published targeting experiments provide the regulatory interpretation of this edge. The serum and tissue measurements were obtained from different individuals; they do not test inverse miRNA–mRNA regulation directly. Among the fixed top-ten mRNAs, six had unique-symbol measurements and all six showed corrected paired-expression differences, although several effect sizes were small. Four unresolved candidates were retained in the reporting denominator.')
p(d,'Neighborhood analysis identified seven corrected GO associations across the ten miRNAs. These comprised overlapping cell-periphery and projection annotations for miR-184, plasma-membrane-region annotation for miR-206, and lipid binding for miR-135a-3p. No GO biological-process or KEGG association passed the joint correction. Together with the curated targeting evidence and paired tissue results, these observations connect network prioritization to testable biological contexts while distinguishing graph topology, expression association and experimental mechanism.')
d.add_page_break();h(d,'论文组织与后续边界')
p(d,'建议新增章节名为 Biological interpretation and external validation。顺序为固定前10位文献表、完整外部队列结果、miR-335-5p—MET案例、邻居功能解释。主文重点放图M4与表8，图M3完整复验结果必须在正文或紧邻补充材料可见；图M5及SM1–SM2可按篇幅安排。不要仅展示正向AUC而省略迁移方向失败。')
p(d,'我们学习参考稿的三线表、散点叠加小提琴图、ROC区间和多面板组织方式。新近Bioinformatics的MCOAN案例采用候选表、网络和富集连接证据；AXOLOTL将排名与独立分子证据并列；Nature Medicine的胰腺癌液体活检工作强调独立队列和临床对照。我们借鉴证据组织方式，不把它们的实验规模或临床效能移植为本研究结论。用户提供的SDCNDA文件标注For Peer Review，不据此假定已经发表。')
p(d,'本次没有增加分子对接或生存曲线。miRNA与mRNA的结合关系不能用蛋白—小分子对接证明；给MET对接一个已知抑制剂只能补充可成药性，也不能证明模型发现了新机制。若下一阶段专门研究干预，可使用已公开的人源野生型MET–capmatinib共晶9SXJ建立有原配体重对接对照的结构研究，作为独立探索任务。当前不报告任何未计算的结合能、RMSD或药效。')
p(d,'当前可充分表述的优势是：框架优先提出了具有胰腺癌功能研究背景的RNA，并能连接具体的异质网络关系和独立组织表达证据。当前新增数据不支持“所有候选都是稳定血清诊断标志物”或“已经发现并实验证明新调控轴”。已有模型性能优势仍应由统一公开排名评价与控制实验承担；机制案例负责解释筛出的对象为什么值得研究。')
h(d,'数据及方法参考')
for a in json.loads((W/'inputs/references_and_design.json').read_text(encoding='utf-8')):
 p(d,a['id']+'  '+a['title']+'\n'+a['url'])
p(d,'候选的逐项PMID和来源见表8及top10_miRNA_literature_evidence.csv。所有计算结果、未显著条目、探针映射、配对表、分析规则和可复现代码随本次文件夹保存。')
d.save(O/'R2Rank机制分析结果与写作稿.docx')
print('Four DOCX documents saved.')
