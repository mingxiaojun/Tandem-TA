"""Style inherited from the manuscript's Times New Roman / blue-green figures."""
import matplotlib.pyplot as plt
from matplotlib import font_manager

DPI=500
BLUE='#325C89'
GREEN='#276B58'
DEV='#2166AC'
HELD='#D95F02'
INK='#263A4C'

def apply_style():
    font_manager.findfont('Times New Roman',fallback_to_default=False)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':14,
          'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,
          'svg.fonttype':'none','savefig.facecolor':'white','axes.linewidth':.8})

def exports(fig,out,name):
    from pathlib import Path
    out=Path(out)
    fig.savefig(out/f'{name}_preview.png',dpi=160,bbox_inches='tight',pad_inches=.07)
    kw=dict(dpi=DPI,bbox_inches='tight',pad_inches=.07)
    fig.savefig(out/f'{name}.png',**kw)
    fig.savefig(out/f'{name}.tiff',pil_kwargs={'compression':'tiff_lzw'},**kw)
    fig.savefig(out/f'{name}.pdf',**kw)
    fig.savefig(out/f'{name}.svg',dpi=DPI,bbox_inches='tight',pad_inches=.07)

# Paper-wide semantic model colors, anchored to the accepted Figure04.
MODEL_COLORS={'A': '#414141', 'B': '#2166AC', 'D': '#777777', 'S': '#D95F02', 'F': '#7B4AB0', 'Stage-1+OI': '#B3132B'}
MODEL_MARKERS={'A': 'o', 'B': 's', 'D': 'o', 'S': '^', 'F': 'D', 'Stage-1+OI': 'D'}
MODEL_LINESTYLES={'A': '--', 'B': '-', 'D': '--', 'S': '-.', 'F': ':'}
