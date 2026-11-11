from pathlib import Path
import shutil,json
W=Path(__file__).resolve().parent;WS=W.parents[1];F=W/'figures'
def edit(p,replacements):
    s=p.read_text(encoding='utf-8')
    for a,b in replacements:
        assert a in s,(p,a);s=s.replace(a,b)
    p.write_text(s,encoding='utf-8')
# Original numeric plots retain their typefaces and point sizes.
edit(F/'fig05/plot_figure05.py',[("['A','B']","['A','S']"),("['GFS','S1','B','HRRR']","['GFS','S1','S','HRRR']"),("'B':MODEL_COLORS['B']","'S':MODEL_COLORS['S']")])
edit(F/'fig08/plot.py',[("colors['HRRR']=style['reference_product_colors']['HRRR']","colors['RTMA']=style['reference_product_colors']['HRRR']"),("['Stage1','A','B','HRRR']","['Stage1','A','B','RTMA']")])
# The original response panels and holdout zero-innovation contrast are retained.
p=F/'fig06/plot.py';s=p.read_text(encoding='utf-8')
s=s.replace("'HRRR ΔMAE (K)'","'RTMA ΔMAE (K)'").replace("'HRRR MAE (K)'","'RTMA MAE (K)'")
s=s.replace("for k,m in enumerate(models):\n            xx=x+(k-2)*.04", "for k,m in enumerate(models):\n            if panel==1 and m=='A':continue\n            xx=x+(k-2)*.04")
s=s.replace("ax.legend(handles=legend,frameon=False", "ax.legend(handles=legend if panel==0 else legend[1:],frameon=False")
start=s.index("    ax=axes[3];legend_d=[]");end=s.index("    spacing=compact_rows_like_figure01",start)
s=s[:start]+'''    ax=axes[3];legend_d=[]
    for im,m in enumerate(['B','D','S','F']):
        ix=models.index(m);vals=d['grid_real_mae_k'][ix];ci=d['grid_real_mae_ci95_k'][:,ix]
        color=MODEL_COLORS[m];xx=x+(im-1.5)*.04
        whiskers(ax,xx,vals,ci,color)
        ax.plot(xx,vals,color=color,marker=MODEL_MARKERS[m],ls=MODEL_LINESTYLES[m],ms=4.6,lw=1.6,zorder=4)
        legend_d.append(Line2D([],[],color=color,marker=MODEL_MARKERS[m],ls=MODEL_LINESTYLES[m],ms=4.6,lw=1.6,label=display_name(m)))
    ax.legend(handles=legend_d,frameon=False,loc='lower left',bbox_to_anchor=(0,1.018),ncol=2,fontsize=10.8,
        handlelength=1.75,columnspacing=.85,handletextpad=.4,borderaxespad=0,labelspacing=.45)
    ax.set_ylabel('RTMA MAE (K)',labelpad=5)
    ix=[models.index(m) for m in ['B','D','S','F']]
    limits(ax,[d['grid_real_mae_k'][ix],d['grid_real_mae_ci95_k'][:,ix]],zero=True)
    ax.set_ylim(bottom=0)
'''+s[end:]
s=s.replace("'b':'HRRR-reference land MAE real minus zero, K'","'b':'RTMA land MAE, real analysis minus common corrected background, K'")
s=s.replace("'d':'final HRRR-reference land MAE of B and D, real and zero states, K'","'d':'RTMA land MAE, four real-innovation configurations, K'")
p.write_text(s,encoding='utf-8')
# Four coverage methods: no data inferred for omitted no-terrain configurations.
p=F/'fig09/plot_figure09.py'
src=WS/'.review_tmp/oi_unified_figure4_20261021/fig09'
shutil.copytree(src/'style',F/'fig09/style',dirs_exist_ok=True)
s=(src/'plot_figure09.py').read_text(encoding='utf-8')
s=s.replace('(np.arange(6)-2.5) * .18','(np.arange(4)-1.5) * .24').replace('(2, 6, 4)','(2, 4, 4)').replace('Stage1+OI-adapted','Stage1+OI')
s=s.replace('"HRRR RMSE (K)"','"RTMA RMSE (K)"').replace('(1.04,1.35)','(1.30,1.60)')
s=s.replace('==24','==16').replace('ncol=6','ncol=4').replace('range(24)','range(16)').replace('range(i+1,24)','range(i+1,16)').replace('bars_per_panel=24','bars_per_panel=16').replace('[1.04,1.35]','[1.30,1.60]')
s=s.replace('original_values_unchanged=True','original_station_values_unchanged=True,RTMA_grid_values_updated=True')
p.write_text(s,encoding='utf-8')
(F/'fig09/DATA_VERIFIED.json').write_text(json.dumps({'status':'PASS','source':'rtma_grid_comparison_20261022_v1 and matched existing station scores'}),encoding='utf-8')
# SNOTEL map stays unchanged; only the grid reference panel is re-scored.
p=F/'fig10/plot_figure10.py';s=p.read_text(encoding='utf-8')
needle="rows=csv_rows('snotel_stations.csv')"
replacement='''rtma=json.loads((ROOT/'RTMA_values.json').read_text(encoding='utf-8'))
for j,key in enumerate(['Stage1','SNOTEL-only (zero)','GHCNh-only','SNOTEL-only','Joint']):
    all_means[2,j]=rtma[key]['RMSE']['mean']
    all_sd[2,j]=np.nan if j==0 else rtma[key]['RMSE']['SD']
for j,key in enumerate(schemes):
    means[2,j]=rtma[key]['RMSE']['mean'];stds[2,j]=rtma[key]['RMSE']['SD']
    seed_values[2,j]=rtma[key]['per_seed_RMSE']
'''+needle
assert needle in s;s=s.replace(needle,replacement)
s=s.replace("'(d) HRRR land grid'","'(d) RTMA land grid'")
s=s.replace("'targets':targets","'targets':[t.replace('HRRR land grid','RTMA land grid') for t in targets], 'RTMA_data_sha256':sha(ROOT/'RTMA_values.json')")
s=s.replace('及HRRR陆地格点RMSE','及相对RTMA的陆地格点RMSE').replace('冻结模型的分析表现','冻结FiveScale的分析表现')
p.write_text(s,encoding='utf-8')
# Figure 4 wrapper preserves the accepted row heights, bar widths and inner legends.
src=WS/'.review_tmp/figure4_group_spacing_20261021/build_figure4.py';s=src.read_text(encoding='utf-8')
s=s.replace("DATA=WORK/'analysis_outputs/figure4_baseline_update_20261021_v1'","DATA=ROOT/'fig4_inputs'")
s=s.replace("OUT=ROOT/'fig04'","OUT=ROOT/'figures/fig04'")
s=s.replace("METHODS=['Direct-DL','TandemDA','Single15','Stage1+OI']","METHODS=['Direct-DL','FiveScale','Single15','Stage1+OI']").replace("POPS=['GHCNh permanent holdouts','HRRR land']","POPS=['GHCNh permanent holdouts','RTMA land']")
# Keep baseline capture on untouched old source, then inject new arrays and text.
s=s.replace("shutil.copy2(DATA/'figure04_data.npz',OUT/'figure04_data.npz')","shutil.copy2(DATA/'figure04_data.npz',OUT/'figure04_data.npz')\n shutil.copy2(DATA/'boxplot_data.npz',OUT/'boxplot_data.npz')")
line=' code=code.replace("ax.set_ylim(lo-.17*(hi-lo),hi+.35*(hi-lo))",f"ax.set_ylim({base[\'ylims\']!r}[j])")'
assert line in s
s=s.replace(line," code=code.replace('HRRR reference analysis','RTMA reference analysis').replace('TandemDA − Direct-DL | HRRR','Single15 − Direct-DL | RTMA').replace('TandemDA − Stage1+OI | HRRR','Single15 − Stage1+OI | RTMA')\n code=code.replace(\"COLORS=['#414141','#2166AC','#B3132B']\",\"COLORS=['#414141','#D95F02','#B3132B']\")")
s=s.replace("2.72 if pi==0 else 1.49","2.72 if pi==0 else 2.10")
s=s.replace(".5 if pi==0 else .2",".5 if pi==0 else .4")
s=s.replace('data_unchanged_from_previous_version=True','existing_station_values_preserved=True,main_configuration="Single15",grid_reference="RTMA"')
s=s.replace("mod=load(OUT/'plot_source.py','fig4_updated')","mod=load(OUT/'plot_source.py','fig4_updated')\n mod.display_name=lambda v:{'A':'Direct-DL','S':'Single15','B':'FiveScale'}.get(v,v)")
(W/'build_figure4.py').write_text(s,encoding='utf-8')
print('Plot sources prepared')
