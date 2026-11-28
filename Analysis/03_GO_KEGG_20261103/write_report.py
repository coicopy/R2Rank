from pathlib import Path
import csv,json
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
W=Path(__file__).resolve().parent;O=W/'documents';O.mkdir(exist_ok=True)
def document():
 d=Document();s=d.sections[0];s.page_width=Inches(8.5);s.page_height=Inches(11);s.top_margin=s.bottom_margin=Inches(.7);s.left_margin=s.right_margin=Inches(.75)
 for nm in ['Normal','Title','Heading 1','Heading 2']:
  st=d.styles[nm];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0);st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体');st.font.size=Pt(11 if nm=='Normal' else (19 if nm=='Title' else 13));st.paragraph_format.space_after=Pt(7);st.paragraph_format.line_spacing=1.12
 for el in d.styles.element.iter(qn('w:pBdr')):el.getparent().remove(el)
 foot=s.footer.paragraphs[0];foot.alignment=2;run=foot.add_run('R2Rank  |  2026-11-03  |  ');run.font.size=Pt(9)
 f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');foot._p.append(f)
 return d
def p(d,t):d.add_paragraph(t)
def h(d,t):d.add_heading(t,level=1)
def table(d,headers,rows,widths):
 t=d.add_table(rows=1,cols=len(headers));t.autofit=False
 for c,w in zip(t.columns,widths):c.width=Inches(w)
 for c,x in zip(t.rows[0].cells,headers):c.text=x
 for row in rows:
  for c,x in zip(t.add_row().cells,row):c.text=str(x)
 for i,row in enumerate(t.rows):
  for j,c in enumerate(row.cells):
   c.width=Inches(widths[j]);pr=c._tc.get_or_add_tcPr();bs=OxmlElement('w:tcBorders')
   for edge in ['top','bottom','left','right']:
    z=OxmlElement('w:'+edge);z.set(qn('w:val'),'single' if ((i==0 and edge in ['top','bottom']) or (i==len(t.rows)-1 and edge=='bottom')) else 'nil');z.set(qn('w:sz'),'8');z.set(qn('w:color'),'000000');bs.append(z)
   pr.append(bs)
   for par in c.paragraphs:
    par.paragraph_format.space_after=Pt(4);par.paragraph_format.space_before=Pt(4)
    for run in par.runs:run.font.size=Pt(10);run.bold=i==0
  trpr=row._tr.get_or_add_trPr();no=OxmlElement('w:cantSplit');trpr.append(no)
 return t
d=document();d.add_paragraph('R2Rank功能富集分析与机制研究决策',style='Title')
p(d,'第一步已完成。我们固定最终模型和RNA排名，在网络内蛋白编码基因背景下分析GO与KEGG。结果提示稳定的血红蛋白相关功能集中，但目前没有显著KEGG通路；后续应先核查信号来源，再建立跨类型RNA机制案例。')
h(d,'分析对象与统计范围')
p(d,'主分析预先采用原网络mRNA类型内Top100。100个节点经HGNC核对得到94个明确蛋白编码基因；g:Profiler当前版本识别93个。Top50与Top200分别有44和193个HGNC可用基因，服务识别43和192个。未识别条目没有用后续排名补齐。')
p(d,'原2353个mRNA标签节点映射并去重后得到2305个背景基因；其中2303个被分析服务识别。GO与KEGG分别使用各自可注释背景。CCL4L1和FAM153B的HGNC Ensembl编号未被该服务版本识别，已单独保存；这不是基因不存在。')
table(d,['注释集合','有效背景','Top50','Top100','Top200'],[['GO生物过程',2058,38,86,172],['GO分子功能',2155,39,88,182],['GO细胞组分',2211,41,91,183],['KEGG',1100,21,44,92]],[2.15,1.1,1.05,1.05,1.05])
h(d,'统计检验与版本')
p(d,'使用单侧超几何检验检验过度代表性。每个候选范围、每个GO分支及KEGG分别进行BH校正；检验家族包括所有至少含一个背景基因的条目，无候选命中的条目保留且P=1。主判定为BH校正q<0.05。GO BP、MF、CC及KEGG分别检验8796、2130、951和340个条目。')
p(d,'注释服务为g:Profiler e114_eg62_p19_9dc92ac8，Ensembl 114，GRCh38.p14；GO类别版本2026-01-23，注释来自BioMart；KEGG FTP Release 2026-03-15。下载日期为2026-11-03。保留自动电子GO注释，使用无序候选集合，不进行最佳截点搜索。')
p(d,'服务返回的q值也完整保留为q_gprofiler。由于校正家族实现不同，本文图与主结论统一使用本地全背景条目BH结果q_BH，不在两者之间择优。第一轮Entrez请求仅为ID诊断，正式分析使用HGNC明确Ensembl编号，消除一对多歧义。')
d.add_page_break();h(d,'实际发现及阈值一致性')
table(d,['Top100显著条目','基因数','BH q'],[['结合珠蛋白与血红蛋白复合物',5,'1.01×10⁻⁴'],['血红蛋白复合物',4,'0.00128'],['内吞囊泡腔',5,'0.00371'],['结合珠蛋白结合',4,'0.00554']],[4.5,1,1])
p(d,'前三个细胞组分条目在Top50、Top100及Top200均达到q<0.05。结合珠蛋白结合在Top50和Top100显著，但Top200 q=0.0553。这是嵌套候选范围的一致性，不是独立样本或五种子验证。四个条目由高度重叠的HBA1、HBA2、HBM、HBB、HP及PGLYRP1驱动，不能作为四个相互独立的机制。')
p(d,'Top200另外出现核小体及染色质相关组分，包括9个组蛋白编码基因；核小体条目q=0.0144。它提示扩大候选范围后出现另一组功能聚集，但不证明染色质调控方向，也不能倒过来以此替换预设Top100主分析。')
p(d,'三个候选范围的GO生物过程和KEGG均无条目达到本地全家族BH q<0.05。Top100醚脂代谢和甘油磷脂代谢涉及PLA2G2A、LPCAT4、PLA2G10，但q均为1.00，只能作为探索性线索。非洲锥虫病条目原始P最小，主要由HBA1、HBA2、HBB与KNG1重叠驱动，不能解释为样本存在该疾病。')
h(d,'下一步如何形成逻辑完整的机制案例')
p(d,'优先工作是核查血红蛋白信号。先比较这些节点在公开基线中的排序、网络连接和度匹配随机集合中的出现频率，再审阅表达来源和细胞类型证据。当前结果既不能确认肿瘤细胞内机制，也不能直接判定为血液污染。所有候选、原排名和主富集结果保留。')
p(d,'机制候选方向一为PLA2G2A相关脂质代谢。PLA2G2A、LPCAT4及PLA2G10分别位于mRNA第8、18和72位。已有胰腺癌实验研究支持PLA2G2A与KRAS驱动的代谢改变有关[2]；下一步核对它们与本网络高排名miRNA或lncRNA的边及原始证据。该方向来自候选排序、探索性功能联系与文献，不来自显著KEGG富集。')
p(d,'机制候选方向二为CXCR2相关免疫微环境。CXCR2与CXCR1分别位于mRNA第35和51位。已有研究支持髓系细胞CXCR2与胰腺癌转移、免疫调节相关[3]。后续必须区分肿瘤细胞与免疫细胞来源，不能凭网络连边直接画成已经证实的ceRNA调控轴。')
p(d,'建议先执行信号来源核查和上述两组候选的网络证据核对，再决定一个主案例。随后做共同背景控制贡献解释；仅在蛋白结构、口袋、配体和参考对照均合适时开展分子对接。无需重训模型。')
d.add_page_break();h(d,'可用于论文的方法与结果草稿')
p(d,'Methods. Functional over-representation analysis was performed on the pre-specified top 100 mRNA-labelled nodes in the fixed R2Rank ranking, with top 50 and top 200 sets used for cutoff sensitivity analysis. RNA identifiers were harmonized against HGNC, and clearly annotated protein-coding genes were retained without replacing excluded candidates. The custom background comprised eligible protein-coding genes in the input network. For each GO branch and KEGG, the candidate and background sets were restricted to genes annotated in that source. One-sided hypergeometric tests were applied to all terms represented in the effective background, including zero-overlap terms. Benjamini–Hochberg correction was performed separately within each source and candidate cutoff, with q < 0.05 defining significance.')
p(d,'Results. In the primary top-100 analysis, significant over-representation was observed for the haptoglobin–hemoglobin complex (q = 1.01 × 10⁻⁴), hemoglobin complex (q = 0.00128), endocytic vesicle lumen (q = 0.00371), and haptoglobin binding (q = 0.00554). The three cellular-component terms remained significant across all three candidate cutoffs. Gene-level inspection showed that these annotations were supported by overlapping hemoglobin-related genes, indicating a concentrated functional signal rather than independent mechanistic pathways. Additional nucleosome-related annotations emerged in the top-200 analysis. No KEGG pathway passed the specified multiple-testing threshold. These results motivate examination of the cellular origin of the hemoglobin-related signal and evidence-based investigation of selected pancreatic-cancer-relevant candidates.')
h(d,'写作与发表衔接')
p(d,'这一步可作为可重复的功能解释结果：主候选、背景、版本、完整检验家族及图形均可追溯。它本身不证明模型优于基线、不确定表达上调或下调，也不等同于因果机制验证。论文可将稳定功能信号放在功能解释部分，将有文献和网络证据的候选放在独立案例部分；补充基线与度匹配对照后，再讨论是否属于模型特有的优先识别能力。')
h(d,'参考资料')
p(d,'[1] g:Profiler API及数据版本说明：https://biit.cs.ut.ee/gprofiler/page/apis 。GO官方背景选择建议：https://geneontology.org/docs/go-enrichment-analysis/ 。')
p(d,'[2] PLA2G2A Phospholipase Promotes Fatty Acid Synthesis and Energy Metabolism in Pancreatic Cancer Cells with K-ras Mutation. 2022. PMID 36233022. https://pubmed.ncbi.nlm.nih.gov/36233022/ 。')
p(d,'[3] Steele et al. CXCR2 Inhibition Profoundly Suppresses Metastases and Augments Immunotherapy in Pancreatic Ductal Adenocarcinoma. Cancer Cell, 2016. PMID 27265504. https://pubmed.ncbi.nlm.nih.gov/27265504/ 。')
d.save(O/'R2Rank_GO_KEGG分析报告与后续机制方案.docx')
caps=document();caps.add_paragraph('R2Rank功能分析图题与图注',style='Title')
h(caps,'图M1中文图题')
p(caps,'R2Rank优先候选的功能富集及候选范围一致性')
h(caps,'图M1中文图注')
p(caps,'A，mRNA类型内Top100中达到BH q<0.05的GO条目。横轴为富集倍数，点大小对应命中基因数，颜色为−log10(q)。B，任一候选范围下显著GO条目在Top50、Top100和Top200中的q值；红框与加粗表示q<0.05。C，Top100中按原始P值排序的前六个KEGG条目；空心点表示全部未达到校正后的显著性门槛，不作已确认通路解释。D，各候选范围在不同数据库中的注释覆盖率，分母为HGNC核对后的44、94和193个候选基因。GO BP、MF、CC及KEGG分别采用2058、2155、2211和1100个有效背景基因。检验采用单侧超几何检验，在每个候选范围及注释来源内对全部背景可检验条目进行BH校正。模型与排名保持固定。')
h(caps,'Figure M1 title')
p(caps,'Functional enrichment and cutoff consistency of R2Rank-prioritized candidates')
h(caps,'Figure M1 legend')
p(caps,'(A) Significant GO terms in the primary within-mRNA top-100 set. Position denotes fold enrichment, point size denotes overlap count, and color denotes −log10(BH-adjusted q). (B) Adjusted q values across the top-50, top-100, and top-200 sets for GO terms significant at any cutoff; red outlines and bold values denote q < 0.05. (C) The six leading KEGG terms ranked by unadjusted P value in the top-100 analysis. All are non-significant after correction, as indicated by open symbols. (D) Source-specific annotation coverage, using the 44, 94, and 193 HGNC-mapped candidates as denominators. Effective background sizes are 2,058, 2,155, 2,211, and 1,100 for GO BP, MF, CC, and KEGG, respectively. One-sided hypergeometric tests and source- and cutoff-specific BH correction over all background-represented terms were used. Model parameters and RNA rankings were unchanged.')
caps.add_page_break();h(caps,'图M2中文图题')
p(caps,'显著GO条目的基因组成及其固定排名位置')
h(caps,'图M2中文图注')
p(caps,'A，Top100分析中四个显著GO条目与其支持基因的对应关系；青色单元格及白点表示该基因具有该条目注释，灰色表示无对应注释。B，这些基因在最终mRNA类型内排名中的位置，数值越小表示越靠前。不同条目共享HBA1、HBA2、HBM、HBB等基因，提示条目之间存在较强的证据重叠。该图用于解释富集信号来源，不用于推断表达变化方向、细胞来源或独立的致癌机制。')
h(caps,'Figure M2 title')
p(caps,'Gene composition and ranking positions underlying significant GO annotations')
h(caps,'Figure M2 legend')
p(caps,'(A) Gene membership of the four significant GO terms in the primary top-100 analysis. Teal cells with white dots indicate annotated membership, whereas gray cells indicate absence of that annotation. (B) Positions of these genes in the fixed within-mRNA ranking, with smaller values indicating higher priority. Shared membership of hemoglobin-related genes reveals substantial overlap among enriched annotations. The figure explains the composition of the enrichment signal and does not establish expression direction, cellular origin, or independent causal mechanisms.')
h(caps,'图形生成与追溯')
p(caps,'两张图均由Python matplotlib读取已保存的统计CSV绘制，未使用AI图像生成。提供PNG、PDF和SVG；字体为Times New Roman，沿用红、青、紫配色，图题和图注独立保存。绘图代码及原始API请求、响应、版本、校验值均随分析文件保存。')
caps.save(O/'R2Rank功能分析图题与图注.docx')
print('Saved reports',O)
