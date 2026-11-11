"""Compose value-linked manuscript paragraphs after complete score verification."""
from pathlib import Path
import json,numpy as np,sys
sys.stdout.reconfigure(encoding='utf-8')
R=Path(__file__).resolve().parent;D=R.parents[1]/'analysis_outputs/rtma_paper_diagnostics_20261022_v1'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
dump=lambda p,x:Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def n(x,k=3):return f'{float(x):.{k}f}'.replace('-','−')
def ci(r,k=4):
    endpoint=lambda x:n(x,6 if x!=0 and round(x,k)==0 else k)
    return '['+endpoint(r['lo'])+', '+endpoint(r['hi'])+']'
def change(x,k=3):return ('降低' if x<0 else '增加')+n(abs(x),k)+' K'
def mean(t,method,pop,metric='RMSE'):return t[method][pop][metric]['mean']

def main():
    assert load(D/'FINAL_VERIFICATION.json')['status']=='PASS'
    q=load(D/'PAPER_RESULTS.json');t=q['table3'];a=np.load(D/'bootstrap_and_metrics.npz')['annual'];st=np.load(D/'bootstrap_and_metrics.npz')['station_annual']
    s=mean(t,'Single15','holdout');sg=mean(t,'Single15','RTMA');ds=mean(t,'Direct-DL','holdout');dg=mean(t,'Direct-DL','RTMA');oi=mean(t,'Stage1+OI','holdout');og=mean(t,'Stage1+OI','RTMA')
    ed={};heat=q['background_heat_range']
    ed[87]=f'第一阶段改善了背景场与RTMA的一致性（图3），陆地RMSE由{n(mean(t,"GFS","RTMA"))}降至{n(mean(t,"Stage1","RTMA"))} K。月份—UTC组合的区域平均温差（RTMA减背景）由{n(heat[0][0],2)}～{n(heat[0][1],2)} K变为{n(heat[1][0],2)}～{n(heat[1][1],2)} K。永久留出站RMSE由3.095降至2.003 K，降低35.3%；平均偏差由0.100增至0.286 K，仍有暖偏差。'
    ed[89]='图3 背景订正前后相对RTMA的气温偏差。（a、b）全年平均偏差；（c、d）月份与UTC时次组合的区域平均偏差。均仅含陆地，偏差为RTMA减GFS或订正背景，正值表示背景偏冷，与表3的Bias符号相反。'
    ed[90]=f'100%覆盖度下，Single15的永久留出站和RTMA陆地格点RMSE为{n(s)}、{n(sg)} K，较Direct-DL降低{n((1-s/ds)*100,1)}%、{n((1-sg/dg)*100,1)}%，两项配对差值区间均低于0（表3，补充表S1）。'
    pair=next(v for v in q['coverage_pairs']if v['coverage']==100 and v['comparator']=='Stage1+OI');p=pair['holdout'];pg=pair['RTMA']
    assert p['lo']<0<p['hi'] and pg['hi']<0
    ed[91]=f'相对本次验证集选定的Stage1+OI，Single15的RTMA陆地RMSE降低{n(-pg["difference"],4)} K，95%配对区间{ci(pg)} K；留出站差值为{n(p["difference"],4)} K，区间{ci(p)} K跨0。同期HRRR与RTMA的陆地RMSE为{n(mean(t,"HRRR","RTMA"))} K，低于所比较的分析方法。'
    ed[95]=f'种子2026的配套敏感性试验中，NoBGReg相对同种子FiveScale的留出站和RTMA陆地RMSE分别{change(st[15,0]-st[3,0])}、{change(a[15,0,0]-a[3,0,0])}；InSampleBG分别{change(st[16,0]-st[3,0])}、{change(a[16,0,0]-a[3,0,0])}。这些比较仅针对五尺度配置。'
    ed[96]=f'Single15的留出站和RTMA陆地RMSE分别较FiveScale低{n(mean(t,"FiveScale","holdout")-s)}、{n(mean(t,"FiveScale","RTMA")-sg,4)} K。总体精度差异较小，其空间响应差异在第4.3节进一步检验。'
    mo=q['monthly_differences'];hs=np.array(mo['holdout_S_minus_D']);gs=np.array(mo['RTMA_S_minus_D']);hso=np.array(mo['holdout_S_minus_OI']);gso=np.array(mo['RTMA_S_minus_OI'])
    if np.all(hs<0) and np.all(gs<0):
        month_text=f'Single15在12个月的两类评价中均低于Direct-DL，月度RMSE降幅分别为{n(-hs.max())}～{n(-hs.min())}、{n(-gs.max())}～{n(-gs.min())} K'
    else:
        month_text=f'Single15分别在{int((hs<0).sum())}、{int((gs<0).sum())}个月的留出站和RTMA格点评价中低于Direct-DL，月度RMSE差分别为{n(hs.min())}～{n(hs.max())}、{n(gs.min())}～{n(gs.max())} K'
    ed[97]=month_text+f'（图4（a、b））。与Stage1+OI相比，留出站在{int((hso<0).sum())}个月较低，RTMA格点在{int((gso<0).sum())}个月较低。'
    sp=q['spatial'];means=sp['elevation_station_mean']+sp['elevation_grid_mean']
    assert all(v<0 for v in sp['elevation_station_mean']) and all(v<0 for v in sp['elevation_grid_mean'][:3]) and sp['elevation_grid_mean'][3]>0
    ed[100]=f'相对Direct-DL，四个海拔组的留出站RMSE差均值均为负，但≥2500 m组仅3站；RTMA格点前三组均值为负，≥2500 m组为+{n(sp["elevation_grid_mean"][3])} K（图4（c、d））。Single15在{n(sp["holdout_improved_percent"],1)}%留出站和{n(sp["RTMA_improved_vs_Direct_percent"],1)}%陆地格点的RMSE较低；相对Stage1+OI，较低的陆地格点占{n(sp["RTMA_improved_vs_OI_percent"],1)}%（图4（g、h））。'
    rp=q['relief_pairs']
    def vals(pop,comp):return [v for v in rp if v['population']==pop and v['comparator']==comp]
    gh=vals('GHCNh permanent holdouts','Stage1+OI');grid=vals('RTMA land','Stage1+OI')
    gd=vals('RTMA land','Direct-DL');hd=vals('GHCNh permanent holdouts','Direct-DL')
    ed[101]=f'按起伏度分组，Single15相对Direct-DL的留出站RMSE降低{n(min(-v["difference"] for v in hd))}～{n(max(-v["difference"] for v in hd))} K，RTMA陆地RMSE降低{n(min(-v["difference"] for v in gd))}～{n(max(-v["difference"] for v in gd))} K。相对Stage1+OI，低、中、高起伏组的留出站RMSE依次{change(gh[0]["difference"])}、{change(gh[1]["difference"])}、{change(gh[2]["difference"])}；RTMA三组分别{change(grid[0]["difference"])}、{change(grid[1]["difference"])}、{change(grid[2]["difference"])}。各组配对区间见补充表S2（图4（e、f））。'
    ob=q['observation'];mse=ob['Single15_real_MSE'];zero=ob['Single15_zero_MSE']
    ed[103]=f'真实观测新息在订正背景之外进一步降低永久留出站误差（图5（a））。Single15的MSE由背景的4.013 K²降至{n(mse)} K²，降低{n((1-mse/4.012814278508742)*100,1)}%；同几何零新息分析为{n(zero)} K²，真实新息较其降低{n(zero-mse)} K²。Direct-DL在零新息状态下已将GFS的MSE由9.576降至5.482 K²，真实新息进一步降至3.274 K²。'
    ed[104]=f'Single15的实际输入站RMSE为{n(ob["Single15_input_RMSE"])} K，较订正背景降低{n(1.9910010826990598-ob["Single15_input_RMSE"])} K，大于留出站的{n(2.0032010080141087-s)} K降幅（图5（b））。其输入站RMSE低于HRRR的1.442 K，留出站则高于HRRR的1.396 K；输入站拟合改善不能代替留出检验。'
    di=q['distance'];resp=di['Single15_response'];gain=di['Single15_grid_gain'];limits=np.array(di['Single15_grid_gain_CI']);hold=di['Single15_holdout_gain']
    neg=int((limits[1]<0).sum());pos=int((limits[0]>0).sum());cross=7-neg-pos
    interval_text='七组95%区间均低于0' if neg==7 else '、'.join(([f'{neg}组95%区间低于0'] if neg else [])+([f'{pos}组高于0']if pos else [])+([f'{cross}组跨0']if cross else []))
    ed[107]=f'Single15的平均绝对联合响应由0—5 km组的{n(resp[0])} K减至≥200 km组的{n(resp[-1])} K（图6（a））。相对订正背景，其RTMA MAE在两组分别{change(gain[0])}、{change(gain[-1])}；{interval_text}（图6（b））。'
    assert np.all(np.array(hold)<0)
    ed[108]=f'相对同几何零新息分析，Single15在七个距离组的留出站RMSE均降低，15—30 km至100—200 km组的降幅由{n(-hold[2])}减至{n(-hold[5])} K（图6（c））。0—5 km和5—15 km组分别仅涉及3和17个留出站，≥200 km组仅459条记录；灰底标出样本覆盖有限的组。'
    ed[111]='Direct-DL具有更大的联合响应，却未取得更低的总体误差，表明响应幅度需与最终分析质量共同评价。格点背景对照与留出站零新息对照的参照不同，图6（b、c）的降幅不能直接等同。第4.3节进一步通过单站扰动考察地形与尺度差异。'
    ed[127]=None
    sn=q['SNOTEL_RTMA'];bp=q['SNOTEL_RTMA_pairs'];S=lambda name:sn[name]['RMSE']['mean']
    ed[131]=f'FiveScale在SNOTEL-only条件下的SNOTEL留出站RMSE为2.057 K，较订正背景2.290 K低10.1%，较同几何零新息2.325 K低11.5%（图10）。其GHCNh留出站RMSE为2.067 K，高于订正背景2.003 K；RTMA陆地RMSE为{n(S("SNOTEL-only"))} K，相对背景{change(S("SNOTEL-only")-S("Stage1"))}，相对零新息{change(S("SNOTEL-only")-S("SNOTEL-only (zero)"))}。'
    jp=bp['Joint minus GHCNh-only']
    ed[132]=f'Joint较GHCNh-only的SNOTEL留出站RMSE降低9.0%，但GHCNh留出站RMSE增加。两者差值分别为−0.205、0.075 K，95%区间[−0.221, −0.191]、[0.062, 0.087] K；RTMA陆地RMSE{change(jp["difference"]) }，区间{ci(jp,3)} K。Joint较SNOTEL-only的GHCNh误差降低，SNOTEL误差略高0.005 K，RTMA误差{change(S("Joint")-S("SNOTEL-only"))}。'
    ed[133]='为诊断站网与训练参考场的一致性，比较实际输入观测与HRRR之差。GHCNh、SNOTEL的RMSE为1.442、2.259 K，去总体均值后为1.440、2.259 K；同一时次、距离≤25 km且高差≤250 m的邻近配对子集中为2.209、2.375 K。该描述性子集含18个GHCNh站、26个SNOTEL站及19448条记录（补充材料S2.3节）。'
    hr=np.load(D/'full/statistics.npz')['hrrr_stats'];hr_rmse=np.sqrt(hr[9:12,:,0].sum(1)/(346174*1460)).mean()
    ed[140]=f'相对RTMA的改善补充了训练监督之外的格点证据；Single15相对HRRR的陆地RMSE为{n(hr_rmse)} K，后者仍属于训练目标重建。格点结果需与留出检验互补，不能据此认定模型精度超过HRRR。Stage1+OI在留出站的相对表现随地形组变化，且验证误差至选参上边界仍下降，扩展搜索可能影响排序。RTMA与HRRR及业务观测系统相关，本研究留出站也可能被上游系统使用。'
    assert jp['difference']>0,'Revise SNOTEL trade-off interpretation if RTMA direction differs'
    ed[152]=f'（3）冻结FiveScale利用SNOTEL观测降低了该站网留出站误差，且优于同几何零新息。Joint较GHCNh-only使其RMSE降低9.0%，同时增加GHCNh留出站和RTMA陆地格点误差，说明新增来源的收益随评价对象而异；该结果界定了所检五尺度配置的跨站网利用范围。'
    ed[84]='主要方法、覆盖度及新增来源比较重采样2000次（种子2026101409）；总体与覆盖度配对区间见补充表S1，起伏度分组见表S2。方向差在共同合格时次上配对比较，图6、图7次数见图注。多源站另作5000次时间块及源站身份重采样。区间均以冻结模型及既定输入为条件，未作多重比较调整。'
    dump(R/'dynamic_edits.json',ed)
    # Minimal supplementary changes; all existing multi-source evidence is retained.
    supp={4:'可训练参数分别为：第一阶段18,176,129，Single15第二阶段18,169,729，FiveScale第二阶段18,171,009，Direct-DL 18,178,689。两阶段权重独立且依次执行；同一预报背景下改变观测时可复用订正背景，仅重算观测特征和第二阶段。下游配置与种子共享正式第一阶段背景，四折模型仅生成训练背景。',
      5:'格距按111.32 km/°换算，经度方向乘平均纬度余弦。平均新息使用归一化高斯核滤波，截断于4倍标准差、域外填0；平滑计数>10⁻⁶时才计算均值。Single15保留稀疏新息、掩码、距离和15 km场四通道。地形模板为索引半径5的圆形81节点，边界取最近值；梯度模长<10⁻⁸时坡向编码为0。年、日周期为365.2425 d、24 h，年内日序从1起算。RTMA读取原生投影及网格元数据，将目标经纬度转换至Lambert坐标后按相邻四节点双线性加权；保持原陆地掩膜，不外推、不作高程订正。',
      16:'Stage1+OI的候选为：Lh取15、30、43、60、100 km，Lz取250、500、1000、2000 m，σo取0.5、0.75、1、1.25、1.5 K，共100组。选定100 km、500 m、1.5 K，σb=1.311849 K。43 km由主文文献[23]表1的42.834 km取整，1 K参照其表2陆地天气观测站设置。σo为有效误差权重参数，各覆盖度冻结所选参数。',
      33:'Table S1. Single15 RMSE differences across input coverages (K).',
      35:'Note: Single15 minus comparator; point estimate [paired 95% CI]. All comparisons use the same times and records. Each neural seed and input subset is scored separately, then averaged; OI is deterministic. CIs use 2,000 paired 7-day circular date-block replicates (seed 2026101409), conditional on frozen models and subsets; no multiple-comparison adjustment.',
      38:'Note: Single15 minus comparator; point estimate [paired 95% CI]. Relief thresholds: 463.6 and 945.9 m; n counts stations or land cells. Methods share times and inputs at 100% coverage. RMSE is pooled within each group, then averaged across neural seeds. Resampling follows Table S1.'}
    dump(R/'supp_edits.json',supp)
    rows1=[['Comparator / coverage','GHCNh holdouts','RTMA land']]
    for coverage in [25,50,75,100]:
      for comp in ['Direct-DL','FiveScale','Stage1+OI']:
        v=next(x for x in q['coverage_pairs'] if x['coverage']==coverage and x['comparator']==comp)
        rows1.append([f'{comp} / {coverage}%',*(n(v[p]['difference'],4)+' '+ci(v[p]) for p in ['holdout','RTMA'])])
    rows2=[['Population / relief','vs Direct-DL','vs FiveScale','vs Stage1+OI']]
    for pop,short,counts in [('GHCNh permanent holdouts','GHCNh holdouts',[57,32,22]),('RTMA land','RTMA land',[115392,115404,115378])]:
      for g,number in zip(['Low relief','Medium relief','High relief'],counts):
        line=[f'{short}\n{g.split()[0]} (n={number:,})']
        for comp in ['Direct-DL','FiveScale','Stage1+OI']:
            v=next(x for x in rp if x['population']==pop and x['group']==g and x['comparator']==comp)
            line.append(n(v['difference'],4)+'\n'+ci(v))
        rows2.append(line)
    dump(R/'supp_tables.json',{'S1':rows1,'S2':rows2})
    print(json.dumps(ed,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
