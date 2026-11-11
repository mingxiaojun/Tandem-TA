from pathlib import Path
import csv
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Drawing,String,Line
from reportlab.graphics.charts.lineplots import ScatterPlot
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib import colors

ROOT=Path(__file__).resolve().parent
def main():
    pdfmetrics.registerFont(TTFont('SimSun',r'C:\Windows\Fonts\simsun.ttc',subfontIndex=0))
    rows=list(csv.DictReader((ROOT/'stations/station_roles.csv').open(encoding='utf-8-sig')))
    dev=[(float(r['lon']),float(r['lat'])) for r in rows if r['role']=='development']
    held=[(float(r['lon']),float(r['lat'])) for r in rows if r['role']=='permanent_holdout']
    path=ROOT/'station_distribution.pdf'
    c=canvas.Canvas(str(path),pagesize=(842,595));c.setTitle('永久留出站点空间与海拔分布')
    c.setFont('SimSun',19);c.drawString(35,555,'永久留出站点空间与海拔分布')
    c.setFont('SimSun',10);c.setFillColor(colors.HexColor('#536273'))
    c.drawString(35,533,'固定名单 112 / 559 个站点ID；40个有站空间分区全部覆盖；仅按训练期元数据选择')
    d=Drawing(540,430)
    p=ScatterPlot();p.x=40;p.y=40;p.width=480;p.height=365
    p.lineLabelFormat=None;p.xLabel='';p.yLabel='';p.leftPadding=0;p.bottomPadding=0
    p.data=[dev,held];p.xValueAxis.valueMin=-125;p.xValueAxis.valueMax=-102
    p.yValueAxis.valueMin=31;p.yValueAxis.valueMax=49
    p.xValueAxis.valueSteps=[-124,-121,-118,-115,-112,-109,-106,-103]
    p.yValueAxis.valueSteps=[32,35,38,41,44,47]
    p.xValueAxis.labels.fontSize=9;p.yValueAxis.labels.fontSize=9
    for x in range(-124,-102,3):
        xx=40+(x+125)/23*480;d.add(Line(xx,40,xx,405,strokeColor=colors.HexColor('#dfe5ea'),strokeWidth=.5))
    for y in range(32,49,3):
        yy=40+(y-31)/18*365;d.add(Line(40,yy,520,yy,strokeColor=colors.HexColor('#dfe5ea'),strokeWidth=.5))
    for i,col,size in [(0,'#aeb9c4',3),(1,'#d45224',5)]:
        symbol=makeMarker('FilledCircle');symbol.size=size;symbol.fillColor=colors.HexColor(col);symbol.strokeColor=colors.white;symbol.strokeWidth=.35
        p.lines[i].symbol=symbol;p.lines[i].strokeColor=colors.HexColor(col)
    d.add(p);d.add(String(240,10,'Longitude (degrees)',fontName='Helvetica',fontSize=10))
    d.add(String(1,418,'Latitude',fontName='Helvetica',fontSize=10))
    renderPDF.draw(d,c,20,65)
    c.setFillColor(colors.HexColor('#aeb9c4'));c.circle(590,476,3,fill=1,stroke=0)
    c.setFillColor(colors.black);c.setFont('SimSun',11);c.drawString(602,472,'开发 447站')
    c.setFillColor(colors.HexColor('#d45224'));c.circle(590,453,4,fill=1,stroke=0)
    c.setFillColor(colors.black);c.drawString(602,449,'永久留出 112站')
    c.setFont('SimSun',13);c.drawString(578,405,'海拔分层配额')
    c.setFont('SimSun',10)
    c.drawString(578,381,'海拔');c.drawRightString(725,381,'全体');c.drawRightString(786,381,'留出')
    bands=[('低于500 m',214,43),('500至不足1500 m',178,36),('1500至不足2500 m',151,30),('2500 m及以上',16,3)]
    for i,(label,all_n,hn) in enumerate(bands):
        y=355-i*29;c.drawString(578,y,label);c.drawRightString(725,y,str(all_n));c.drawRightString(786,y,str(hn))
    c.setStrokeColor(colors.HexColor('#d9e0e6'));c.line(578,370,794,370);c.line(578,251,794,251)
    notes=['3°×3°空间格网；海拔总配额固定。','每个有站分区至少留1站，稀疏分区','的局部留出比例允许偏离20%。','','1 km以内近邻记录保持同一角色。','留出ID属于110个近邻保护组。','','地图仅显示经纬度位置，不含底图。','完整名单、分层表与哈希见同目录。']
    c.setFont('SimSun',9.5);c.setFillColor(colors.HexColor('#536273'))
    for i,line in enumerate(notes):c.drawString(578,226-i*16,line)
    c.setFont('SimSun',9);c.drawString(35,33,'协议 grs_holdout20_v1    抽样种子 20261007    日期 2026年10月7日')
    c.save();print(path)

if __name__=='__main__':main()
