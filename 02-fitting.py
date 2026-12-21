#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Folder locations: set as environment variables, or edit here
import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.abspath("data"))
PROJECT_DIR = os.environ.get("PROJECT_DIR", os.path.abspath("."))
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(PROJECT_DIR, "figures"))
"""
Created on Tue Apr  7 13:14:13 2026

@author: mahdi
"""

# %% 
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd
#import networkx as nx
from scipy.io import loadmat
from scipy.stats import linregress
from matplotlib.ticker import FormatStrFormatter

# %% 

# Import neurolib modules 

from neurolib.models.hopf import HopfModel
import neurolib.utils.functions as func

# %% 

import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

# %% 

import os 

os.chdir(PROJECT_DIR)

# %% 


from Utilities.synchfunc import Phase_new, phase_coherence

# %% 

# 1 : Fitting with Coupling : 

# %% 

simulation_dir = 'simulation_results/SEEDxK(fNEW)'
directory = simulation_dir 

filename = directory + '/seed_values.npy'
seed_values = np.load(filename)

filename = directory +"/k_parameters.npy"
k_parameters = np.load(filename)


filename = simulation_dir + '/seed30xK.csv'
dg = pd.read_csv(filename)

# %% 


result = dg.groupby('k').agg({
    'fit_fc_ft': ['mean', 'std'],
    'ks_fcd_ft': ['mean', 'std'],
    'fit_fc_pt': ['mean', 'std'],
    'ks_fcd_pt': ['mean', 'std']
}).round(4)

print(result)


# %%
 
k_parameters = dg.k.unique()

#%% 
fig, ax = plt.subplots(2,1, figsize=(5,10))

fig.subplots_adjust(hspace=0.1)

ax[0].plot(k_parameters, result.fit_fc_pt['mean'], '--*', color='red', linewidth=1, label='Mean signal')
ax[0].plot(k_parameters, result.fit_fc_ft['mean'],  '--*', color='blue', linewidth=1, label='Mean signal')

ax[1].plot(k_parameters, result.ks_fcd_pt['mean'],  '--*', color='red', linewidth=1, label='Mean signal')

ax[1].plot(k_parameters, result.ks_fcd_ft['mean'], '--*', color='blue', linewidth=1, label='Mean signal')

# 
# result

# Shade the region for mean ± standard error
ax[0].fill_between(
    k_parameters, 
    result.fit_fc_pt['mean'] - 1.5 * result.fit_fc_pt['std'], 
    result.fit_fc_pt['mean'] + 1.5 * result.fit_fc_pt['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)


ax[0].fill_between(
    k_parameters, 
    result.fit_fc_pt['mean'] - 1.5 * result.fit_fc_pt['std'], 
    result.fit_fc_pt['mean'] + 1.5 * result.fit_fc_pt['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)


# %

# 

# Shade the region for mean ± standard error
ax[1].fill_between(
    k_parameters, 
    result.ks_fcd_pt['mean'] - 1.5* result.ks_fcd_pt['std'], 
    result.ks_fcd_pt['mean'] + 1.5 * result.ks_fcd_pt['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)

ax[1].fill_between(
    k_parameters, 
    result.ks_fcd_ft['mean'] - 1.5* result.ks_fcd_ft['std'], 
    result.ks_fcd_ft['mean'] +  1.5* result.ks_fcd_ft['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)

fontsize = 13

csfont = {'fontname':'serif'}

ax[0].set_ylabel("FC correlation", fontsize = fontsize, labelpad = 6, **csfont)
ax[1].set_ylabel("KS Distance DFC", fontsize = fontsize, labelpad = 6, **csfont)

ax[1].set_xlabel("Global Coupling", fontsize = fontsize, labelpad = 6, **csfont)

labels = ax[0].get_xticklabels()
ax[0].set_xticklabels(labels = labels, fontsize= 10, **csfont)
ax[1].set_xticklabels(labels = labels, fontsize= 10, **csfont)

labels = ax[0].get_yticklabels()
ax[0].set_yticklabels(labels = labels, fontsize= 10, **csfont)

labels = ax[1].get_yticklabels()
ax[1].set_yticklabels(labels = labels, fontsize= 10, **csfont)

#ax[0].set_ylim([0,0.6])
#ax[1].set_ylim([0,1])
ax[0].legend(["PT", "FT"], loc="upper left")
ax[1].legend(["PT", "FT"], loc="upper right")


# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.18 , 1, "A", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


# %% 


col_FT = '#006D77'
col_FT = '#0072B2'
col_PT = '#D95F9F'
col_PT = '#CB181D'

fig, ax = plt.subplots(2,1, figsize=(6,10))

fig.subplots_adjust(hspace=0.1)

ax[0].plot(k_parameters, result.fit_fc_pt['mean'], '--*', color=col_PT, linewidth=1, label='Mean signal')
ax[0].plot(k_parameters, result.fit_fc_ft['mean'],  '--*', color=col_FT,linewidth=1, label='Mean signal')

ax[1].plot(k_parameters, result.ks_fcd_pt['mean'],  '--*', color=col_PT, linewidth=1, label='Mean signal')

ax[1].plot(k_parameters, result.ks_fcd_ft['mean'], '--*', color=col_FT, linewidth=1, label='Mean signal')

# 
# result

# Shade the region for mean ± standard error
ax[0].fill_between(
    k_parameters, 
    result.fit_fc_pt['mean'] - 2 * result.fit_fc_pt['std'], 
    result.fit_fc_pt['mean'] + 2 * result.fit_fc_pt['std'], 
    color=col_PT, 
    alpha=0.3,
    label='Mean ± Std Error'
)


ax[0].fill_between(
    k_parameters, 
    result.fit_fc_pt['mean'] - 2 * result.fit_fc_pt['std'], 
    result.fit_fc_pt['mean'] + 2 * result.fit_fc_pt['std'], 
    color=col_FT, 
    alpha=0.3,
    label='Mean ± Std Error'
)


# %

# 

# Shade the region for mean ± standard error
ax[1].fill_between(
    k_parameters, 
    result.ks_fcd_pt['mean'] - 2* result.ks_fcd_pt['std'], 
    result.ks_fcd_pt['mean'] + 2 * result.ks_fcd_pt['std'], 
    color=col_PT, 
    alpha=0.5,
    label='Mean ± Std Error'
)

ax[1].fill_between(
    k_parameters, 
    result.ks_fcd_ft['mean'] -2* result.ks_fcd_ft['std'], 
    result.ks_fcd_ft['mean'] +  2* result.ks_fcd_ft['std'], 
    color=col_FT, 
    alpha=0.5,
    label='Mean ± Std Error'
)

fontsize = 20

csfont = {'fontname':'Helvetica'}

ax[0].set_ylabel("FC correlation", fontsize = fontsize, labelpad = 10, **csfont)
ax[1].set_ylabel("KS Distance DFC", fontsize = fontsize, labelpad = 10, **csfont)

ax[1].set_xlabel("Global Coupling", fontsize = fontsize, labelpad = 10, **csfont)

labels = ax[0].get_xticklabels()
ax[0].set_xticklabels(labels = labels, fontsize= 12, **csfont)
ax[1].set_xticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[0].get_yticklabels()
ax[0].set_yticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[1].get_yticklabels()
ax[1].set_yticklabels(labels = labels, fontsize= 12, **csfont)

#ax[0].set_ylim([0,0.6])
#ax[1].set_ylim([0,1])
ax[0].legend(["PT", "FT"], loc="upper left")
ax[1].legend(["PT", "FT"], loc="upper right")





# grid 
ax[0].grid(True, color='white', alpha=0.9)
ax[0].set_facecolor("#EAEAEA")
ax[0].set_facecolor("#EAF4FA")
ax[0].set_facecolor("#EAF4FA")


ax[1].grid(True, color='white', alpha=0.9)
ax[1].set_facecolor("#EAEAEA")
ax[1].set_facecolor("#EAF4FA")

ax[0].scatter(dg.k, dg.fit_fc_ft, s=5, color=col_FT)
ax[0].scatter(dg.k, dg.fit_fc_pt, s=5, color=col_PT)
ax[1].scatter(dg.k, dg.ks_fcd_ft, s=5, color=col_FT)
ax[1].scatter(dg.k, dg.ks_fcd_pt, s=5, color=col_PT)


ax[0].legend(
    ["PT", "FT"],
    loc="lower right",
    fontsize=15,
    markerscale=2
)


ax[1].legend(
    ["PT", "FT"],
    loc="lower left",
    fontsize=15,
    markerscale=2
)


ax[1].axvline(x=4, color=col_PT, linestyle="-.", linewidth=2.5)
ax[1].axvline(x=6, color=col_FT, linestyle="-.", linewidth=2.5)

ax[1].text(
    0.66, 0.95, 'FT',
    transform=ax[1].transAxes,
    ha='left', va='top',
    color=col_FT,
    fontsize=13, 
    fontweight='bold'
    
)


ax[1].text(
    0.46, 0.95, 'PT',
    transform=ax[1].transAxes,
    ha='left', va='top',
    color=col_PT,
    fontsize=14, 
    fontweight='bold'
    
)


ax[0].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax[1].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))


# Get ylabel position in display coordinates
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

bbox = ax[0].yaxis.get_label().get_window_extent(renderer)

ylabel_x = ax[0].transAxes.inverted().transform(
    [(bbox.x0 + bbox.x1) / 2, 0]
)[0]

print(ylabel_x)


ax[0].text(
    ylabel_x, 0.95, "a",
    transform=ax[0].transAxes,
    fontsize=30,
    # fontweight='bold',
    fontname='Helvetica',
    va='bottom',
    ha='center',
)

fig.savefig(
    FIG_DIR + '/CM2/imgA.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)
# %% 

# 2 : Scale vs Bias 

# %% 


simulation_dir = 'simulation_results/scalexbiasxxx'
directory = simulation_dir 

filename = directory + '/scale_values.npy'
scale_values = np.load(filename)

filename = directory + '/bias_values.npy'
bias_values = np.load(filename)


filename = simulation_dir + '/hh.csv'
dg = pd.read_csv(filename)


# %% 

from matplotlib.colors import LinearSegmentedColormap


dg['scale'] = dg['scale'].round(4) 
dg['bias'] = dg['bias'].round(4) 

pivot_dg = dg.pivot_table(index='scale', columns='bias', values='ks_fcd_pt')

pivot_dg = pivot_dg.iloc[::1]
pivot_dg = pivot_dg.iloc[:, ::1]

fig, ax = plt.subplots(1,1, figsize=(5, 4.5))



#
vals = pivot_dg.values.flatten()
quantiles = np.quantile(vals, [0, 0.05, 0.15, 0.15, 0.2, 0.8, 1.0])


# --- 1) Define your non-linear color anchors ---
values = np.array([0.0,0.115, 0.12, 0.2, 0.6,  0.8])
#values = np.array([0.4, 0.45, 0.5, 0.55,  0.6])

colors = [
    "#ffffff",  # white / very light
    "#fcfdbf",  # pale yellow
    "#f9973c",  # orange
    "#de4968",  # rose
    "#8c2981",  # magenta
    "#3b0f70",  # violet
    "#0b0620"   # very dark indigo
]

# Normalize quantiles to 0–1
q_norm = (quantiles - quantiles.min()) / (quantiles.max() - quantiles.min())

# Build cmap
cmap = LinearSegmentedColormap.from_list(
    "quantile_cmap",
    list(zip(q_norm, colors)),
    N=256
)


im = ax.imshow(pivot_dg.values,
                cmap=cmap,
                aspect='auto',
                vmin=pivot_dg.values.min(),
                vmax=pivot_dg.values.max())



fontsize = 13

csfont = {'fontname':'Helvetica'}


# Add labels and colorbar
fig.colorbar(im, label='')
ax.set_xlabel('Bias', fontsize = fontsize, labelpad = 8, **csfont)
ax.set_ylabel('Scale', fontsize = fontsize, labelpad = 8, **csfont)
ax.set_title('KS distance DFC (PT)')





step = 5  # or 3, 4 depending on density

ax.set_xticks(
    ticks=range(0, len(pivot_dg.columns), step),
    labels=pivot_dg.columns[::step],
    rotation=90,
    ha='center'
)

ax.set_yticks(
    ticks=range(0, len(pivot_dg.index), step),
    labels=pivot_dg.index[::step]
)

fig.tight_layout()


# Get y-label x-position in axes coordinates
y_label_x = ax.yaxis.get_label().get_position()[0]

# # Add panel label "A" above title, aligned with y-label
# ax.text(-0.18, 1, "B", transform=ax.transAxes,
#         fontsize=20, fontweight='bold', va='bottom', ha='center')



# Mark the cell at scale=26 and bias=-0.18
target_scale = 26
target_bias = -0.18

# Find row and column indices
row_idx = np.where(np.isclose(pivot_dg.index.values, target_scale))[0][0]
col_idx = np.where(np.isclose(pivot_dg.columns.values, target_bias))[0][0]

# Add X marker
ax.text(
    col_idx, row_idx,
    'x',
    color='black',      # choose white if background is dark
    fontsize=12,
    ha='center',
    va='center'
)

plt.show()

# %% 

# 3 - 

# %% 

# 4 - 

# %% 

simulation_dir = 'simulation_results/GG(k=4)-+'
directory = simulation_dir 

filename = directory + '/seed_values.npy'
seed_values = np.load(filename)

filename = directory +"/ratio_values.npy"
ratio_values = np.load(filename)


filename = simulation_dir + '/hh.csv'
dg = pd.read_csv(filename)

# %% 


result_PT = dg.groupby('ratio').agg({
    'fit_fc_pt': ['mean', 'std'],
    'ks_fcd_pt': ['mean', 'std']
}).round(4)

print(result_PT)

# %% 


simulation_dir = 'simulation_results/GG(k=6)-+'
directory = simulation_dir 

filename = directory + '/seed_values.npy'
seed_values = np.load(filename)

filename = directory +"/ratio_values.npy"
ratio_values = np.load(filename)


filename = simulation_dir + '/hh.csv'
dg_FT = pd.read_csv(filename)

# %% 


result_FT = dg_FT.groupby('ratio').agg({
    'fit_fc_ft': ['mean', 'std'],
    'ks_fcd_ft': ['mean', 'std']
}).round(4)

print(result_FT)


# %%
 

#%% 
fig, ax = plt.subplots(2,1, figsize=(5,10))


ax[0].plot(ratio_values, result_PT.fit_fc_pt['mean'],  '--*', color='red', linewidth=1, label='Mean signal')
ax[0].plot(ratio_values, result_FT.fit_fc_ft['mean'],  '--*', color='blue', linewidth=1, label='Mean signal')

# 
# result



ax[0].fill_between(
    ratio_values, 
    result_PT.fit_fc_pt['mean'] - 2 * result_PT.fit_fc_pt['std'], 
    result_PT.fit_fc_pt['mean'] + 2 * result_PT.fit_fc_pt['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)

ax[0].fill_between(
    ratio_values, 
    result_FT.fit_fc_ft['mean'] - 2 * result_FT.fit_fc_ft['std'], 
    result_FT.fit_fc_ft['mean'] + 2 * result_FT.fit_fc_ft['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)


# 



ax[1].plot(ratio_values, result_PT.ks_fcd_pt['mean'],  '--*', color='red', linewidth=1, label='Mean signal')
ax[1].plot(ratio_values, result_FT.ks_fcd_ft['mean'],  '--*', color='blue', linewidth=1, label='Mean signal')

# 
# result



ax[1].fill_between(
    ratio_values, 
    result_PT.ks_fcd_pt['mean'] - 2 * result_PT.fit_fc_pt['std'], 
    result_PT.ks_fcd_pt['mean'] + 2 * result_PT.fit_fc_pt['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)

ax[1].fill_between(
    ratio_values, 
    result_FT.ks_fcd_ft['mean'] - 2 * result_FT.ks_fcd_ft['std'], 
    result_FT.ks_fcd_ft['mean'] + 2 * result_FT.ks_fcd_ft['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)


ax[0].set_ylabel("FC correlation", fontsize = fontsize, labelpad = 6, **csfont)
ax[1].set_ylabel("KS Distance DFC", fontsize = fontsize, labelpad = 6, **csfont)

ax[1].set_xlabel("Gyri-to-gyri Coupling", fontsize = fontsize, labelpad = 6, **csfont)


# Get y-label x-position in axes coordinates
y_label_x = ax[1].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.15 , 1, "B", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')

# style 

ax[0].legend(["PT", "FT"], loc="lower right")
ax[1].legend(["PT", "FT"], loc="lower right")

# %% 

# parameters 

col_FT = '#006D77'
col_FT = '#0072B2'
col_PT = '#D95F9F'
col_PT = '#CB181D'

fig, ax = plt.subplots(2,1, figsize=(6,10))
fig.subplots_adjust(hspace=0.1)


ax[0].plot(ratio_values, result_PT.fit_fc_pt['mean'],  '--*', color=col_PT, linewidth=1, label='Mean signal')
ax[0].plot(ratio_values, result_FT.fit_fc_ft['mean'],  '--*', color=col_FT, linewidth=1, label='Mean signal')

# 
# result



ax[0].fill_between(
    ratio_values, 
    result_PT.fit_fc_pt['mean'] - 2 * result_PT.fit_fc_pt['std'], 
    result_PT.fit_fc_pt['mean'] + 2 * result_PT.fit_fc_pt['std'], 
    color=col_PT, 
    alpha=0.5,
    label='Mean ± Std Error'
)

ax[0].fill_between(
    ratio_values, 
    result_FT.fit_fc_ft['mean'] - 2 * result_FT.fit_fc_ft['std'], 
    result_FT.fit_fc_ft['mean'] + 2 * result_FT.fit_fc_ft['std'], 
    color=col_FT, 
    alpha=0.5,
    label='Mean ± Std Error'
)


# 
ax[1].plot(ratio_values, result_PT.ks_fcd_pt['mean'],  '--*', color=col_PT, linewidth=1, label='Mean signal')
ax[1].plot(ratio_values, result_FT.ks_fcd_ft['mean'],  '--*', color=col_FT, linewidth=1, label='Mean signal')

# 
# result

ax[1].fill_between(
    ratio_values, 
    result_PT.ks_fcd_pt['mean'] - 2 * result_PT.fit_fc_pt['std'], 
    result_PT.ks_fcd_pt['mean'] + 2 * result_PT.fit_fc_pt['std'], 
    color=col_PT, 
    alpha=0.5,
    label='Mean ± Std Error'
)

ax[1].fill_between(
    ratio_values, 
    result_FT.ks_fcd_ft['mean'] - 2 * result_FT.ks_fcd_ft['std'], 
    result_FT.ks_fcd_ft['mean'] + 2 * result_FT.ks_fcd_ft['std'], 
    color=col_FT, 
    alpha=0.5,
    label='Mean ± Std Error'
)

fontsize=20

ax[0].set_ylabel("FC correlation", fontsize = fontsize, labelpad = 10, **csfont)
ax[1].set_ylabel("KS Distance DFC", fontsize = fontsize, labelpad = 10, **csfont)

ax[1].set_xlabel("Gyri-to-gyri Coupling", fontsize = fontsize, labelpad = 10, **csfont)


# legend 

ax[0].legend(["PT", "FT"], loc="lower right")
ax[1].legend(["PT", "FT"], loc="lower right")


# grid 
ax[0].grid(True, color='white', alpha=0.9)
ax[0].set_facecolor("#EAEAEA")
ax[0].set_facecolor("#EAF4FA")
ax[0].set_facecolor("#EAF4FA")


ax[1].grid(True, color='white', alpha=0.9)
ax[1].set_facecolor("#EAEAEA")
ax[1].set_facecolor("#EAF4FA")

ax[0].scatter(dg_FT.ratio, dg_FT.fit_fc_ft, s=5, color=col_FT)
ax[0].scatter(dg.ratio, dg.fit_fc_pt, s=5, color=col_PT)

ax[1].scatter(dg_FT.ratio, dg_FT.ks_fcd_ft, s=5)
ax[1].scatter(dg.ratio, dg.ks_fcd_pt, s=5)


ax[0].legend(
    ["PT", "FT"],
    loc="lower right",
    fontsize=15,
    markerscale=2
)


ax[1].legend(
    ["PT", "FT"],
    loc="lower right",
    fontsize=15,
    markerscale=2
)



ax[1].axvline(x=1.1, color=col_PT, linestyle="-.", linewidth=2.5)
ax[1].axvline(x=2.6, color=col_FT, linestyle="-.", linewidth=2.5)


ax[1].text(
    0.64, 0.95, 'FT',
    transform=ax[1].transAxes,
    ha='left', va='top',
    color=col_FT,
    fontsize=13, 
    fontweight='bold'
    
)


ax[1].text(
    0.23, 0.95, 'PT',
    transform=ax[1].transAxes,
    ha='left', va='top',
    color=col_PT,
    fontsize=14, 
    fontweight='bold'
    
)




labels = ax[0].get_xticklabels()
ax[0].set_xticklabels(labels = labels, fontsize= 12, **csfont)
ax[1].set_xticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[0].get_yticklabels()
ax[0].set_yticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[1].get_yticklabels()
ax[1].set_yticklabels(labels = labels, fontsize= 12, **csfont)





# Get ylabel position in display coordinates
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

bbox = ax[0].yaxis.get_label().get_window_extent(renderer)

ylabel_x = ax[0].transAxes.inverted().transform(
    [(bbox.x0 + bbox.x1) / 2, 0]
)[0]

print(ylabel_x)


ax[0].text(
    ylabel_x, 0.95, "b",
    transform=ax[0].transAxes,
    fontsize=30,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    FIG_DIR + '/CM2/imgB.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)


# %%

# %% 

# 1 - add other ways : 
    
simulation_dir = 'simulation_results/GG(k=4)-SS'
directory = simulation_dir 

filename = directory + '/seed_values.npy'
seed_values = np.load(filename)

filename = directory +"/ratio_values.npy"
ratio_values = np.load(filename)


filename = simulation_dir + '/hh.csv'
dg = pd.read_csv(filename)

# %% 


result_FT = dg.groupby('ratio').agg({
    'fit_fc_ft': ['mean', 'std'],
    'ks_fcd_ft': ['mean', 'std']
}).round(4)

print(result_FT)



# %%

result_PT = dg.groupby('ratio').agg({
    'fit_fc_pt': ['mean', 'std'],
    'ks_fcd_pt': ['mean', 'std']
}).round(4)

print(result_PT) 

#%% 
fig, ax = plt.subplots(2,1, figsize=(5,10))


ax[0].plot(ratio_values, result_PT.fit_fc_pt['mean'],  '--*', color='red', linewidth=1, label='Mean signal')
ax[0].plot(ratio_values, result_FT.fit_fc_ft['mean'],  '--*', color='blue', linewidth=1, label='Mean signal')

# 
# result



ax[0].fill_between(
    ratio_values, 
    result_PT.fit_fc_pt['mean'] - 2 * result_PT.fit_fc_pt['std'], 
    result_PT.fit_fc_pt['mean'] + 2 * result_PT.fit_fc_pt['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)

ax[0].fill_between(
    ratio_values, 
    result_FT.fit_fc_ft['mean'] - 2 * result_FT.fit_fc_ft['std'], 
    result_FT.fit_fc_ft['mean'] + 2 * result_FT.fit_fc_ft['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)


# 



ax[1].plot(ratio_values, result_PT.ks_fcd_pt['mean'],  '--*', color='red', linewidth=1, label='Mean signal')
ax[1].plot(ratio_values, result_FT.ks_fcd_ft['mean'],  '--*', color='blue', linewidth=1, label='Mean signal')

# 
# result



ax[1].fill_between(
    ratio_values, 
    result_PT.ks_fcd_pt['mean'] - 2 * result_PT.fit_fc_pt['std'], 
    result_PT.ks_fcd_pt['mean'] + 2 * result_PT.fit_fc_pt['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)

ax[1].fill_between(
    ratio_values, 
    result_FT.ks_fcd_ft['mean'] - 2 * result_FT.ks_fcd_ft['std'], 
    result_FT.ks_fcd_ft['mean'] + 2 * result_FT.ks_fcd_ft['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)


ax[0].set_ylabel("FC correlation", fontsize = fontsize, labelpad = 6, **csfont)
ax[1].set_ylabel("KS Distance DFC", fontsize = fontsize, labelpad = 6, **csfont)

ax[1].set_xlabel("Sulci-to-sulci Coupling", fontsize = fontsize, labelpad = 6, **csfont)


# Get y-label x-position in axes coordinates
y_label_x = ax[1].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.15 , 1, "C", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')

# style 
ax[0].legend(["PT", "FT"], loc="upper right")
ax[1].legend(["PT", "FT"], loc="center right")
    
# %% 

# new plot 

col_FT = '#006D77'
col_FT = '#0072B2'
col_PT = '#D95F9F'
col_PT = '#CB181D'

fig, ax = plt.subplots(2,1, figsize=(6,10))
fig.subplots_adjust(hspace=0.1)


ax[0].plot(ratio_values, result_PT.fit_fc_pt['mean'],  '--*', color=col_PT, linewidth=1, label='Mean signal')
ax[0].plot(ratio_values, result_FT.fit_fc_ft['mean'],  '--*', color=col_FT, linewidth=1, label='Mean signal')

# 
# result



ax[0].fill_between(
    ratio_values, 
    result_PT.fit_fc_pt['mean'] - 2 * result_PT.fit_fc_pt['std'], 
    result_PT.fit_fc_pt['mean'] + 2 * result_PT.fit_fc_pt['std'], 
    color=col_PT, 
    alpha=0.5,
    label='Mean ± Std Error'
)

ax[0].fill_between(
    ratio_values, 
    result_FT.fit_fc_ft['mean'] - 2 * result_FT.fit_fc_ft['std'], 
    result_FT.fit_fc_ft['mean'] + 2 * result_FT.fit_fc_ft['std'], 
    color=col_FT, 
    alpha=0.5,
    label='Mean ± Std Error'
)


# 



ax[1].plot(ratio_values, result_PT.ks_fcd_pt['mean'],  '--*', color=col_PT, linewidth=1, label='Mean signal')
ax[1].plot(ratio_values, result_FT.ks_fcd_ft['mean'],  '--*', color=col_FT, linewidth=1, label='Mean signal')

# 
# result



ax[1].fill_between(
    ratio_values, 
    result_PT.ks_fcd_pt['mean'] - 2 * result_PT.fit_fc_pt['std'], 
    result_PT.ks_fcd_pt['mean'] + 2 * result_PT.fit_fc_pt['std'], 
    color=col_PT, 
    alpha=0.5,
    label='Mean ± Std Error'
)

ax[1].fill_between(
    ratio_values, 
    result_FT.ks_fcd_ft['mean'] - 2 * result_FT.ks_fcd_ft['std'], 
    result_FT.ks_fcd_ft['mean'] + 2 * result_FT.ks_fcd_ft['std'], 
    color=col_FT, 
    alpha=0.5,
    label='Mean ± Std Error'
)

fontsize=20


ax[0].set_ylabel("FC correlation", fontsize = fontsize, labelpad = 10, **csfont)
ax[1].set_ylabel("KS Distance DFC", fontsize = fontsize, labelpad = 10, **csfont)

ax[1].set_xlabel("Sulci-to-sulci Coupling", fontsize = fontsize, labelpad = 10, **csfont)



# style 
ax[0].legend(["PT", "FT"], loc="upper right")
ax[1].legend(["PT", "FT"], loc="center right")

# legend 

ax[0].legend(["PT", "FT"], loc="lower right")
ax[1].legend(["PT", "FT"], loc="lower right")


# grid 
ax[0].grid(True, color='white', alpha=0.9)
ax[0].set_facecolor("#EAEAEA")
ax[0].set_facecolor("#EAF4FA")
ax[0].set_facecolor("#EAF4FA")


ax[1].grid(True, color='white', alpha=0.9)
ax[1].set_facecolor("#EAEAEA")
ax[1].set_facecolor("#EAF4FA")

ax[0].scatter(dg.ratio, dg.fit_fc_ft, s=5, color=col_FT)
ax[0].scatter(dg.ratio, dg.fit_fc_pt, s=5, color=col_PT)

ax[1].scatter(dg.ratio, dg.ks_fcd_ft, s=5, color=col_FT)
ax[1].scatter(dg.ratio, dg.ks_fcd_pt, s=5, color=col_PT)





labels = ax[0].get_xticklabels()
ax[0].set_xticklabels(labels = labels, fontsize= 12, **csfont)
ax[1].set_xticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[0].get_yticklabels()
ax[0].set_yticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[1].get_yticklabels()
ax[1].set_yticklabels(labels = labels, fontsize= 12, **csfont)



ax[0].legend(
    ["PT", "FT"],
    loc="upper right",
    fontsize=15,
    markerscale=2
)


ax[1].legend(
    ["PT", "FT"],
    loc="center right",
    fontsize=15,
    markerscale=2
)


# Get ylabel position in display coordinates
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

bbox = ax[0].yaxis.get_label().get_window_extent(renderer)

ylabel_x = ax[0].transAxes.inverted().transform(
    [(bbox.x0 + bbox.x1) / 2, 0]
)[0]

print(ylabel_x)


ax[0].text(
    ylabel_x, 0.95, "c",
    transform=ax[0].transAxes,
    fontsize=30,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    FIG_DIR + '/CM2/imgC.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)


# %% 

# 1 - add other ways (2): 
    
simulation_dir = 'simulation_results/GG(k=4)-random-nonGG'
directory = simulation_dir 

filename = directory + '/seed_values.npy'
seed_values = np.load(filename)

filename = directory +"/ratio_values.npy"
ratio_values = np.load(filename)


filename = simulation_dir + '/hh.csv'
dg = pd.read_csv(filename)

# %% 


result_FT = dg.groupby('ratio').agg({
    'fit_fc_ft': ['mean', 'std'],
    'ks_fcd_ft': ['mean', 'std']
}).round(4)

print(result_FT)



# %%

result_PT = dg.groupby('ratio').agg({
    'fit_fc_pt': ['mean', 'std'],
    'ks_fcd_pt': ['mean', 'std']
}).round(4)

print(result_PT) 

#%% 
fig, ax = plt.subplots(2,1, figsize=(5,10))


ax[0].plot(ratio_values, result_PT.fit_fc_pt['mean'],  '--*', color='red', linewidth=1, label='Mean signal')
ax[0].plot(ratio_values, result_FT.fit_fc_ft['mean'],  '--*', color='blue', linewidth=1, label='Mean signal')

# 
# result



ax[0].fill_between(
    ratio_values, 
    result_PT.fit_fc_pt['mean'] - 2 * result_PT.fit_fc_pt['std'], 
    result_PT.fit_fc_pt['mean'] + 2 * result_PT.fit_fc_pt['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)

ax[0].fill_between(
    ratio_values, 
    result_FT.fit_fc_ft['mean'] - 2 * result_FT.fit_fc_ft['std'], 
    result_FT.fit_fc_ft['mean'] + 2 * result_FT.fit_fc_ft['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)


# 



ax[1].plot(ratio_values, result_PT.ks_fcd_pt['mean'],  '--*', color='red', linewidth=1, label='Mean signal')
ax[1].plot(ratio_values, result_FT.ks_fcd_ft['mean'],  '--*', color='blue', linewidth=1, label='Mean signal')

# 
# result



ax[1].fill_between(
    ratio_values, 
    result_PT.ks_fcd_pt['mean'] - 2 * result_PT.fit_fc_pt['std'], 
    result_PT.ks_fcd_pt['mean'] + 2 * result_PT.fit_fc_pt['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)

ax[1].fill_between(
    ratio_values, 
    result_FT.ks_fcd_ft['mean'] - 2 * result_FT.ks_fcd_ft['std'], 
    result_FT.ks_fcd_ft['mean'] + 2 * result_FT.ks_fcd_ft['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)


ax[0].set_ylabel("FC correlation", fontsize = fontsize, labelpad = 6, **csfont)
ax[1].set_ylabel("KS Distance DFC", fontsize = fontsize, labelpad = 6, **csfont)

ax[1].set_xlabel("Random non-GG Coupling", fontsize = fontsize, labelpad = 6, **csfont)


# Get y-label x-position in axes coordinates
y_label_x = ax[1].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.15 , 1, "D", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')

# style 

ax[0].legend(["PT", "FT"], loc="upper right")

ax[1].legend(["PT", "FT"], loc="center right")
    



# %% 
col_FT = '#006D77'
col_FT = '#0072B2'
col_PT = '#D95F9F'
col_PT = '#CB181D'

fig, ax = plt.subplots(2,1, figsize=(6,10))
fig.subplots_adjust(hspace=0.1)


ax[0].plot(ratio_values, result_PT.fit_fc_pt['mean'],  '--*', color=col_PT, linewidth=1, label='Mean signal')
ax[0].plot(ratio_values, result_FT.fit_fc_ft['mean'],  '--*', color=col_FT, linewidth=1, label='Mean signal')

# 
# result



ax[0].fill_between(
    ratio_values, 
    result_PT.fit_fc_pt['mean'] - 2 * result_PT.fit_fc_pt['std'], 
    result_PT.fit_fc_pt['mean'] + 2 * result_PT.fit_fc_pt['std'], 
    color=col_PT, 
    alpha=0.5,
    label='Mean ± Std Error'
)

ax[0].fill_between(
    ratio_values, 
    result_FT.fit_fc_ft['mean'] - 2 * result_FT.fit_fc_ft['std'], 
    result_FT.fit_fc_ft['mean'] + 2 * result_FT.fit_fc_ft['std'], 
    color=col_FT, 
    alpha=0.5,
    label='Mean ± Std Error'
)


# 



ax[1].plot(ratio_values, result_PT.ks_fcd_pt['mean'],  '--*', color=col_PT, linewidth=1, label='Mean signal')
ax[1].plot(ratio_values, result_FT.ks_fcd_ft['mean'],  '--*', color=col_FT, linewidth=1, label='Mean signal')

# 
# result



ax[1].fill_between(
    ratio_values, 
    result_PT.ks_fcd_pt['mean'] - 2 * result_PT.fit_fc_pt['std'], 
    result_PT.ks_fcd_pt['mean'] + 2 * result_PT.fit_fc_pt['std'], 
    color=col_PT, 
    alpha=0.5,
    label='Mean ± Std Error'
)

ax[1].fill_between(
    ratio_values, 
    result_FT.ks_fcd_ft['mean'] - 2 * result_FT.ks_fcd_ft['std'], 
    result_FT.ks_fcd_ft['mean'] + 2 * result_FT.ks_fcd_ft['std'], 
    color=col_FT, 
    alpha=0.5,
    label='Mean ± Std Error'
)

fontsize = 20
ax[0].set_ylabel("FC correlation", fontsize = fontsize, labelpad = 10, **csfont)
ax[1].set_ylabel("KS Distance DFC", fontsize = fontsize, labelpad = 10, **csfont)

ax[1].set_xlabel("Random non-GG Coupling", fontsize = fontsize, labelpad = 10, **csfont)




# style 

ax[0].legend(["PT", "FT"], loc="upper right")

ax[1].legend(["PT", "FT"], loc="center right")


# legend 

ax[0].legend(["PT", "FT"], loc="lower right")
ax[1].legend(["PT", "FT"], loc="lower right")


# grid 
ax[0].grid(True, color='white', alpha=0.9)
ax[0].set_facecolor("#EAEAEA")
ax[0].set_facecolor("#EAF4FA")
ax[0].set_facecolor("#EAF4FA")


ax[1].grid(True, color='white', alpha=0.9)
ax[1].set_facecolor("#EAEAEA")
ax[1].set_facecolor("#EAF4FA")

ax[0].scatter(dg.ratio, dg.fit_fc_ft, s=5, color=col_FT)
ax[0].scatter(dg.ratio, dg.fit_fc_pt, s=5, color=col_PT)

ax[1].scatter(dg.ratio, dg.ks_fcd_ft, s=5, color=col_FT)
ax[1].scatter(dg.ratio, dg.ks_fcd_pt, s=5, color=col_PT)


ax[0].legend(
    ["PT", "FT"],
    loc="upper right",
    fontsize=15,
    markerscale=2
)


ax[1].legend(
    ["PT", "FT"],
    loc="center right",
    fontsize=15,
    markerscale=2
)



labels = ax[0].get_xticklabels()
ax[0].set_xticklabels(labels = labels, fontsize= 12, **csfont)
ax[1].set_xticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[0].get_yticklabels()
ax[0].set_yticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[1].get_yticklabels()
ax[1].set_yticklabels(labels = labels, fontsize= 12, **csfont)


# Get ylabel position in display coordinates
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

bbox = ax[0].yaxis.get_label().get_window_extent(renderer)

ylabel_x = ax[0].transAxes.inverted().transform(
    [(bbox.x0 + bbox.x1) / 2, 0]
)[0]

print(ylabel_x)


ax[0].text(
    ylabel_x, 0.95, "d",
    transform=ax[0].transAxes,
    fontsize=30,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    FIG_DIR + '/CM2/imgD.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)


# %% 
# 2 - save


os.chdir(FIG_DIR + '/fig1+')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgB.png")
img3 = Image.open("imgC.png")
img4 = Image.open("imgD.png")


# Stack vertically

height = max(img1.height, img2.height, img3.height)
width = img1.width + img2.width + img3.width +  img4.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (img1.width + img2.width ,0))
new_img.paste(img4, (img1.width + img2.width + img3.width ,0))

# new_img.paste(img3, (img1.width + img2.width,0))


# new_img.paste(img4, (img2.width+20,img3.height-10))


new_img.save("stacked_image.png")
new_img.show()







# %% 


#
# 5 : a_values 

# %%  

GFC = np.zeros(64)

for i in range(64): 
    GFC[i] = FC_avg_PT[i, :].sum()/64


bias = -0.18
scale = 26


a_values = bias + scale * GFC


# %% 

fig, ax = plt.subplots(figsize=(10.9,4.5))

# ax.plot(a_values, '-x')
ax.bar(range(64), a_values)

plt.hlines(y=0, xmin=-1, xmax=64, color='red', linestyle='--', linewidth=5)

plt.vlines(x=31.5, ymin=-0.11, ymax=0.1, color='black', linestyle='--', linewidth=3)
fontsize = 15

csfont = {'fontname':'serif'}

ax.set_ylabel(r'$a_i$ values',  fontsize = fontsize, **csfont)
ax.set_xlabel("ROIs", fontsize=fontsize, labelpad=10, **csfont)

# Get y-label x-position in axes coordinates
y_label_x = ax.yaxis.get_label().get_position()[0]

# # Add panel label "A" above title, aligned with y-label
# ax.text(y_label_x - 0.085 , 1-0.1, "C", transform=ax.transAxes,
#         fontsize=20, fontweight='bold', va='bottom', ha='center')

ax.set_yticks(ax.get_yticks()[1::1]) 
ax.set_xticks(range(0, 64, 2))  # every 2

ax.text(11, 0.055, 'Gyri', fontsize=18, **csfont)
ax.text(45, 0.055, 'Sulci', fontsize=18, **csfont)

ax.set_ylim([-0.12,0.08])
ax.set_xlim([-2,65])


# %% 

# %% 


# %% 


os.chdir(FIG_DIR + '/fig1')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgB.png")
img3 = Image.open("imgC.png")
img4 = Image.open("imgD.png")


# Stack vertically

height = max(img1.height, img2.height, img3.height)
width = img1.width + img2.width + img3.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (img1.width + img2.width,0))


new_img.paste(img4, (img2.width+20,img3.height-10))


new_img.save("stacked_image.png")
new_img.show()

# %% 


os.chdir(FIG_DIR + '/fig1')

from PIL import Image

# Open saved images
img1 = Image.open("stacked_image.png")
img2 = Image.open("KxGG.png")


# Stack vertically

height =img1.height+ img2.height

width = img1.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (int((img1.width - img2.width)/2) ,img1.height))




new_img.save("123.png")
new_img.show()



# %% 

os.chdir(FIG_DIR + '/CM2')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgB.png")
img3 = Image.open("imgC.png")
img4 = Image.open("imgD.png")


# Stack vertically

# height = max(img1.height, img2.height)
# width = img1.width + img2.width  + img2.width +  img2.width


height = img1.height+ img2.height
width = img1.width + img2.width  


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))

# new_img.paste(img3, (img1.width + img2.width,0))
new_img.paste(img3, (0,img1.height))

# new_img.paste(img4, (img1.width + img2.width + img3.width, 0))
# new_img.paste(img4, (img1.width + img2.width + img3.width, 0))
new_img.paste(img4, (img3.width,img1.height))


new_img.save("stacked_image-V.png")
new_img.show()

# %% 

os.chdir(FIG_DIR + '/CM2')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.tiff")
img2 = Image.open("imgB.tiff")
img3 = Image.open("imgC.tiff")
img4 = Image.open("imgD.tiff")


# Stack horizantlley

height = max(img1.height, img2.height, img3.height, img4.height)
width = img1.width + img2.width  + img2.width +  img2.width


# height = img1.height+ img2.height
# width = img1.width + img2.width  


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
14
new_img.paste(img3, (img1.width + img2.width,0))
# new_img.paste(img3, (0,img1.height))

new_img.paste(img4, (img1.width + img2.width + img3.width, 0))
# new_img.paste(img4, (img1.width + img2.width + img3.width, 0))
new_img.paste(img4, (img3.width,img1.height))


# new_img.save("stacked_image-H.png")

new_img.save(
    "stacked_image.tiff",
    format="TIFF",
    compression="tiff_lzw",
    dpi=(600, 600)
)
new_img.show()


