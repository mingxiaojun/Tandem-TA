import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
def diverging_uniform(bounds):
    bounds=np.asarray(bounds,float)
    n=len(bounds)-1
    cmap=ListedColormap(plt.colormaps['RdBu_r']((np.arange(n)+.5)/n))
    cmap.set_under('#053061');cmap.set_over('#67001f')
    return cmap,BoundaryNorm(bounds,cmap.N)
