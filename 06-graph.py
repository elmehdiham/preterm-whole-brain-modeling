#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Folder locations: set as environment variables, or edit here
import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.abspath("data"))
PROJECT_DIR = os.environ.get("PROJECT_DIR", os.path.abspath("."))
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(PROJECT_DIR, "figures"))
"""
Created on Wed Mar 25 20:51:05 2026

@author: mahdi
"""

# %% 

import numpy as np
import matplotlib.pyplot as plt
import pandas as pdob
import networkx as nx
from scipy.io import loadmat

from scipy.stats import ttest_ind
from scipy.stats import levene

import neurolib.utils.functions as func
from scipy.stats import linregress
import pandas as pd
from sklearn.linear_model import LinearRegression
from Utilities import StatisticalSignificance as stsg


from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from matplotlib.ticker import FormatStrFormatter

import seaborn as sns 


# %% 

def fisher_z(fc, eps=1e-7):
    """
    Apply Fisher z-transform to a functional connectivity matrix.

    Parameters
    ----------
    fc : ndarray (N, N)
        Correlation-based FC matrix
    eps : float
        Small value to avoid infinities at r = ±1

    Returns
    -------
    z_fc : ndarray (N, N)
        Fisher z-transformed FC matrix
    """
    fc = np.clip(fc, -1 + eps, 1 - eps)
    return np.arctanh(fc)

# %% 

# Import metadata of subjects  

df_term = pd.read_csv(DATA_DIR + '/matched-term-subjects.csv')
df_preterm = pd.read_csv(DATA_DIR + '/matched-preterm-subjects.csv')

# %% 





BOLD_signal = np.zeros((2, 69, 64, 2300))

for index, row in df_term.iloc[:69].iterrows():

    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load BOLD signal 
    directory =DATA_DIR + '/mean_signals'
    filename = directory + '/' + sub + '_mean_signal.mat'
    BOLD_signal[0, index] = loadmat(filename)['mean_signal']
    
for index, row in df_preterm.iloc[:69].iterrows():
    
    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)


    # Load BOLD signal 
    directory =DATA_DIR + '/mean_signals'
    filename = directory + '/' + sub + '_mean_signal.mat'
    BOLD_signal[1, index] = loadmat(filename)['mean_signal']




# %% 

columns = ['condition', 'sub', 'density', 'global_efficiency', 'average_clustering', 'aspl']
df_graph = pd.DataFrame(columns = columns)

# Compute graph theoric measures : 
   
for condition in range(2): 
    for sub in range(69): 
        print(f"condition: {condition}, sub: {sub}")
        
#        FC = FC_FT[sub]
     #   FC = FCs[condition, sub]
    #    np.fill_diagonal(FC, 0)
    
        FC = func.fc(BOLD_signal[condition,sub])
        
        G = nx.from_numpy_array(FC)
        np.fill_diagonal(FC, 0)
        z_fc = fisher_z(FC)
        G = nx.from_numpy_array(z_fc)

        for desired_den in np.arange(0.05, 0.3, 0.01): 
        
            G2 = nx.minimum_spanning_tree(G)
        
            edges=sorted(G.edges(data=True), key=lambda edge: -edge[2].get('weight', 1))
        
        
            i = 0 
            density = nx.density(G2)
        
            while(density < desired_den): 
        
                if G2.has_edge(edges[i][0], edges[i][1]) == False : 
        
                    G2.add_edge(edges[i][0], edges[i][1], weight=edges[i][2]['weight'])
                    density = nx.density(G2)
        #          print(density)
                i = i + 1 
        
        
            for u, v in G2.edges():
                G2[u][v]['weight'] = 1
        
        
        # Compute the graph-theoric measures 
        
            global_efficiency = nx.global_efficiency(G2)
            average_clustering = nx.average_clustering(G2)
            aspl = nx.average_shortest_path_length(G2)
        
        
        
        # add results to the dataframe         
            new_row = [condition, sub, density, global_efficiency, average_clustering, aspl]
            df_graph.loc[len(df_graph)] = new_row

# %% 

# data preprocessing 
df_graph['density'] = df_graph['density'].round(2)
densities = df_graph.density.unique()

# %% 

# Try AUC 
# 5-10%, 10-15%, 15%-20% 

columns = ['condition', 'sub','rng', 'global_efficiency', 'average_clustering']
df_auc = pd.DataFrame(columns = columns)

for rng in range(5):

    mask_denRange = df_graph['density'].isin(densities[rng*5:(rng+1)*5])
    
    A = df_graph[mask_denRange]
    
    for condition in range(2): 
        for sub in range(69):
        
            mask = (A['condition'] == condition) & (A['sub'] == sub)
            x = A[mask].density
            y = A[mask].global_efficiency
            
            global_efficiency = np.trapz(y, x)/0.05
    
            y =A[mask].average_clustering
            average_clustering = np.trapz(y, x)/0.05
    
            new_row = [condition, sub, rng, global_efficiency, average_clustering]
            df_auc.loc[len(df_auc)] = new_row

# %% 

#  plottting 

fig, ax = plt.subplots(1,2, figsize=(9,5))

plt.subplots_adjust(wspace=0.35)
# FT vs PT new plot 
mask = (df_graph['density'] == 0.2) & (df_graph['condition'] == 0)
x = df_graph[mask].global_efficiency
mask = (df_graph['density'] == 0.2) & (df_graph['condition'] == 1)
y =  df_graph[mask].global_efficiency


data = np.stack((x, y), axis=1)

# Boxplot parameters: 
widths=0.5
labels = ['FT', 'PT']
boxprops = dict(linestyle='--', linewidth=1, alpha=0.5)

bp = ax[0].boxplot(x=data, widths=widths, patch_artist=True, labels=labels,
                 showcaps=False, showfliers=False, boxprops=boxprops,
                   showmeans=True, meanline=True)

colors = ['b', 'r']

for i in range(2): 

    bp['whiskers'][2*i].set_color(colors[i])
    bp['whiskers'][2*i+1].set_color(colors[i])
    bp['boxes'][i].set_color(colors[i])
    bp['boxes'][i].set_facecolor(colors[i])
    bp['medians'][i].set_color(colors[i])

bp['means'][0].set_color('blue')
bp['means'][1].set_color('red')

# Strip plot: 

sns.stripplot(y=data[:,0], x=1, ax=ax[0], legend=False, native_scale=True, color='b', alpha=0.7)
sns.stripplot(y=data[:,1], x=2, ax=ax[0], legend=False, native_scale=True, color='r')

# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)

# ylabels and xlabel 

csfont = {'fontname':'serif'}

fontsize = 13

# Add title and labels :
#ax.set_xlabel(fontsize = fontsize, labelpad = 10, **csfont)
ax[0].set_ylabel(r'Global Efficiency',fontsize = fontsize, labelpad = 6, **csfont)
ax[0].set_xticklabels(labels = labels, fontsize= 10, **csfont)
labels = ax[0].get_yticklabels()
ax[0].set_yticklabels(labels = labels, fontsize= 10, **csfont)

#
# Statistical Significance 
X = data


x1, x2 = 1, 1.95
p_value = ttest_ind(data[:, 0], data[:, 1], alternative='less')[1]
# if tukey.reject[0]:
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax=ax[0], pos=-0.5)


# 




# FT vs PT new plot 

mask = (df_graph['density'] == 0.2) & (df_graph['condition'] == 0)
x = df_graph[mask].average_clustering
mask = (df_graph['density'] == 0.2) & (df_graph['condition'] == 1)
y =  df_graph[mask].average_clustering


data = np.stack((x, y), axis=1)

# Boxplot parameters: 
widths=0.5
labels = ['FT', 'PT']
boxprops = dict(linestyle='--', linewidth=1, alpha=0.5)

bp = ax[1].boxplot(x=data, widths=widths, patch_artist=True, labels=labels,
                 showcaps=False, showfliers=False, boxprops=boxprops,
                   showmeans=True, meanline=True)

colors = ['b', 'r']

for i in range(2): 

    bp['whiskers'][2*i].set_color(colors[i])
    bp['whiskers'][2*i+1].set_color(colors[i])
    bp['boxes'][i].set_color(colors[i])
    bp['boxes'][i].set_facecolor(colors[i])
    bp['medians'][i].set_color(colors[i])

bp['means'][0].set_color('blue')
bp['means'][1].set_color('red')
# bp['means'][2].set_color('orange')

# Strip plot: 

sns.stripplot(y=data[:,0], x=1,ax=ax[1], legend=False, native_scale=True, color='b', alpha=0.7)
sns.stripplot(y=data[:,1], x=2, ax=ax[1], legend=False, native_scale=True, color='r')
# sns.stripplot(y=data[:,2], x=3, legend=False, native_scale=True, color='orange')

# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)

# ylabels and xlabel 

csfont = {'fontname':'serif'}

fontsize = 13

# Add title and labels :
#ax.set_xlabel(fontsize = fontsize, labelpad = 10, **csfont)
ax[1].set_ylabel('Average Clustering',fontsize = fontsize, labelpad = 6, **csfont)
ax[1].set_xticklabels(labels = labels, fontsize= 10, **csfont)
labels = ax[1].get_yticklabels()
ax[1].set_yticklabels(labels = labels, fontsize= 10, **csfont)

#
# Statistical Significance 
X = data

#
x1, x2 = 1, 1.95
p_value = ttest_ind(data[:, 0], data[:, 1], alternative='greater')[1]
# if tukey.reject[0]:
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax[1], pos=-0.5)

# annotation 

# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]


# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.2 , 1, "A", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')



# Get y-label x-position in axes coordinates
y_label_x = ax[1].yaxis.get_label().get_position()[0]


# Add panel label "A" above title, aligned with y-label
ax[1].text(y_label_x -0.2 , 1, "B", transform=ax[1].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


ax[0].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax[1].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

fig.show()


# %% 

# new plot [1]

# new violin plot 

col_FT = '#006D77'
col_FT = '#0072B2'
col_PT = '#D95F9F'
col_PT = '#CB181D'

fig, ax = plt.subplots( figsize=(4,5))

mask = (df_graph['density'] == 0.2) & (df_graph['condition'] == 0)
x = df_graph[mask].global_efficiency
mask = (df_graph['density'] == 0.2) & (df_graph['condition'] == 1)
y =  df_graph[mask].global_efficiency



data = np.concatenate([x,y])
group = ["FT"] * len(x) + ["PT"] * len(y)





# violin
sns.violinplot(
    x=group,
    y=data,
    inner="box",
    palette=[col_FT, col_PT],
    width=0.7,
    alpha=0.5,
    ax=ax
)

#
ax.set_xlim(-0.5, 1.5)

sns.stripplot(
    x=group,
    y=data,
    color='#404040',
    size=5,
    alpha=0.6,
    jitter=0.15,
    ax=ax
)
# 

# format
ax.grid(True, color='white', alpha=0.9)
ax.set_facecolor("#EAEAEA")
ax.set_facecolor("#EAF4FA")

fontsize = 13
csfont = {'fontname':'Helvetica'}
ax.set_ylabel("Global Efficiency", fontsize=15,labelpad = 10, **csfont)

#

# get violin top 
from matplotlib.collections import PolyCollection

violins = [
    collection for collection in ax.collections
    if isinstance(collection, PolyCollection)
]

y_tips = []
for violin in violins:
    vertices = violin.get_paths()[0].vertices
    y_tip = vertices[:, 1].max()
    y_tips.append(y_tip)

pos = max(y_tips)
    
    


pos = pos * 1.01

ax.plot([0, 1], [pos, pos], color='black', lw=0.6)


# Statistical Significance 
X = data
x1, x2 = 1, 1.95
p_value = ttest_ind(x, y, alternative='less')[1]






ax.text(
    0.5, pos * (1+0.01),
    f"p = {p_value:.4f}",
    ha="center",
    va="bottom",
    fontsize=12,
    **csfont
)

ax.set_ylim(top=pos*1.04)





# xticks & yticks 
labels = ax.get_xticklabels()
ax.set_xticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax.get_yticklabels()
ax.set_yticklabels(labels = labels, fontsize= 12, **csfont)

# Annotation 


# Get ylabel position in display coordinates
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

bbox = ax.yaxis.get_label().get_window_extent(renderer)

ylabel_x = ax.transAxes.inverted().transform(
    [(bbox.x0 + bbox.x1) / 2, 0]
)[0]

print(ylabel_x)


ax.text(
    ylabel_x, 0.95, "a",
    transform=ax.transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    FIG_DIR + '/CM6/imgA.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)


# %% 

# new plot [2]

# new violin plot 

col_FT = '#006D77'
col_FT = '#0072B2'
col_PT = '#D95F9F'
col_PT = '#CB181D'

fig, ax = plt.subplots( figsize=(4,5))

mask = (df_graph['density'] == 0.2) & (df_graph['condition'] == 0)
x = df_graph[mask].average_clustering
mask = (df_graph['density'] == 0.2) & (df_graph['condition'] == 1)
y =  df_graph[mask].average_clustering





data = np.concatenate([x,y])
group = ["FT"] * len(x) + ["PT"] * len(y)





# violin
sns.violinplot(
    x=group,
    y=data,
    inner="box",
    palette=[col_FT, col_PT],
    width=0.7,
    alpha=0.5,
    ax=ax
)

#
ax.set_xlim(-0.5, 1.5)

sns.stripplot(
    x=group,
    y=data,
    color='#404040',
    size=5,
    alpha=0.6,
    jitter=0.15,
    ax=ax
)
# 

# format
ax.grid(True, color='white', alpha=0.9)
ax.set_facecolor("#EAEAEA")
ax.set_facecolor("#EAF4FA")

fontsize = 13
csfont = {'fontname':'Helvetica'}
ax.set_ylabel("Average Clustering", fontsize=15,labelpad = 10, **csfont)

#

# get violin top 
from matplotlib.collections import PolyCollection

violins = [
    collection for collection in ax.collections
    if isinstance(collection, PolyCollection)
]

y_tips = []
for violin in violins:
    vertices = violin.get_paths()[0].vertices
    y_tip = vertices[:, 1].max()
    y_tips.append(y_tip)

pos = max(y_tips)
    
    


pos = pos * 1.01

ax.plot([0, 1], [pos, pos], color='black', lw=0.6)


# Statistical Significance 
X = data
x1, x2 = 1, 1.95
p_value = ttest_ind(x, y, alternative='greater')[1]




ax.text(
    0.5, pos * (1+0.01),
    f"p = {p_value:.3f}",
    ha="center",
    va="bottom",
    fontsize=12,
    **csfont
)

ax.set_ylim(top=pos*1.05)

# xticks & yticks 
labels = ax.get_xticklabels()
ax.set_xticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax.get_yticklabels()
ax.set_yticklabels(labels = labels, fontsize= 12, **csfont)


# Annotation 


# Get ylabel position in display coordinates
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

bbox = ax.yaxis.get_label().get_window_extent(renderer)

ylabel_x = ax.transAxes.inverted().transform(
    [(bbox.x0 + bbox.x1) / 2, 0]
)[0]

print(ylabel_x)


ax.text(
    ylabel_x, 0.95, "b",
    transform=ax.transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)


fig.savefig(
    FIG_DIR + '/CM6/imgB.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)






# %% 

mask_FT = df_auc['condition'] == 0 
mask_PT = df_auc['condition'] == 1


glb_eff = np.zeros((2, 5))
avg_cls = np.zeros((2, 5))

glb_eff_err = np.zeros((2, 5))
avg_cls_err = np.zeros((2, 5))

glb_eff_p_val = np.zeros((5))
avg_cls_p_val = np.zeros((5))



for rng in range(5): 
    
    mask_rng = df_auc['rng'] == rng
    
    glb_eff[0, rng] = df_auc[mask_FT & mask_rng].global_efficiency.mean()
    glb_eff_err[0, rng] = df_auc[mask_FT & mask_rng].global_efficiency.std()
    
    glb_eff[1, rng] = df_auc[mask_PT & mask_rng].global_efficiency.mean()
    glb_eff_err[1, rng] = df_auc[mask_PT & mask_rng].global_efficiency.std()
    
    ## statistical test 
    a = df_auc[mask_FT & mask_rng].global_efficiency
    b = df_auc[mask_PT & mask_rng].global_efficiency

    _, glb_eff_p_val[rng] = ttest_ind(a, b, alternative='greater')

    # Average Clustering 
    avg_cls[0, rng] = df_auc[mask_FT & mask_rng ].average_clustering.mean()
    avg_cls_err[0, rng] = df_auc[mask_FT & mask_rng ].average_clustering.std()
    
    
    avg_cls[1, rng] = df_auc[mask_PT & mask_rng ].average_clustering.mean()
    avg_cls_err[1, rng] = df_auc[mask_PT & mask_rng ].average_clustering.std()

    ## statistical test 
    a = df_auc[mask_FT & mask_rng].average_clustering
    b = df_auc[mask_PT & mask_rng].average_clustering

    _, avg_cls_p_val[rng] = ttest_ind(a, b, alternative='greater')


# %% 
def add_sig(ax, x1, x2, y, text):
    ax.plot([x1, x1, x2, x2], [y-0.005, y, y, y-0.01], lw=1, color="black")
    ax.text((x1+x2)/2, y+0.02, text, ha='center', fontsize=8)
# %% 



# %% 
fig, ax = plt.subplots(2,1, figsize=(5.5,6))

# Example data
labels = [0,1,2,3,4]
x = np.arange(len(labels))        # x positions: 0,1,2,3


width = 0.35   # width of each bar

values1 = glb_eff[0]
values2 = glb_eff[1]

# Bars

errors = glb_eff_err[0]
ax[0].bar(x - width/2, values1, width,yerr=errors, label='FT', color='blue')

errors = glb_eff_err[1]
ax[0].bar(x + width/2, values2, width,yerr=errors, label='PT', color='orange')

for i in range(5): 
     add_sig(ax[0], i-width/2, i+width/2, glb_eff[0,i]+0.05, glb_eff_stars[i])




# Average Clustering : 
values1 = avg_cls[0]
values2 = avg_cls[1]

# Bars
errors = avg_cls_err[0]
ax[1].bar(x - width/2, values1, width,yerr=errors, label='FT', color='blue')

errors = avg_cls_err[1]
ax[1].bar(x + width/2, values2, width,yerr=errors, label='PT', color='orange')

for i in range(5): 
    add_sig(ax[1], i-width/2, i+width/2, avg_cls[0,i]+0.05, avg_cls_stars[i])

# style 
fontsize = 13
csfont = {'fontname':'serif'}

# Legend and other 
ax[0].set_xticklabels(['', '5-10%', '10-15%', '15-20%','20-25%', '25-30%'],fontsize=8, **csfont)
ax[1].set_xticklabels(['', '5-10%', '10-15%', '15-20%','20-25%', '25-30%'],fontsize=8, **csfont)

labels
ax[0].set_yticklabels(ax[0].get_yticklabels(), fontsize=8)
ax[1].set_yticklabels(ax[1].get_yticklabels(), fontsize=8)


# x-tick labels
#plt.xticks(x, labels)
ax[0].set_ylabel("Global Efficency",labelpad = 8, fontsize=11, **csfont)
ax[1].set_ylabel("Average Clustering",labelpad = 8,fontsize=11,**csfont)
ax[1].set_xlabel("Sparsity",labelpad = 8,fontsize=11,**csfont)
ax[0].legend()
ax[1].legend()

ax[0].set_ylim([0.0, 0.7])
ax[1].set_ylim([0.0, 0.6])



#plt.xlabel('GG coupling', fontsize = fontsize, labelpad = 10, **csfont)


plt.show()


# %% 

fig, ax = plt.subplots(2, 1, figsize=(5, 10))

# Keep only last 3 values
idx = slice(-3, None)

labels = ['15-20%', '20-25%', '25-30%']
x = np.arange(len(labels))
width = 0.35

# ------------------
# Global Efficiency
# ------------------
values1 = glb_eff[0][idx]
values2 = glb_eff[1][idx]

errors = glb_eff_err[0][idx]
ax[0].bar(x - width/2, values1, width, yerr=errors,
          label='FT', color='blue')

errors = glb_eff_err[1][idx]
ax[0].bar(x + width/2, values2, width, yerr=errors,
          label='PT', color='orange')

for i in range(3):
    add_sig(ax[0],
            i - width/2,
            i + width/2,
            values1[i] + 0.05,
            glb_eff_stars[idx][i])

# ------------------
# Average Clustering
# ------------------
values1 = avg_cls[0][idx]
values2 = avg_cls[1][idx]

errors = avg_cls_err[0][idx]
ax[1].bar(x - width/2, values1, width, yerr=errors,
          label='FT', color='blue')

errors = avg_cls_err[1][idx]
ax[1].bar(x + width/2, values2, width, yerr=errors,
          label='PT', color='orange')

for i in range(3):
    add_sig(ax[1],
            i - width/2,
            i + width/2,
            values1[i] + 0.05,
            avg_cls_stars[idx][i])

# Style
fontsize = 26
csfont = {'fontname': 'serif'}

ax[0].set_xticks(x)
ax[1].set_xticks(x)

ax[0].set_xticklabels(labels, fontsize=8, **csfont)
ax[1].set_xticklabels(labels, fontsize=8, **csfont)

ax[0].tick_params(axis='y', labelsize=8)
ax[1].tick_params(axis='y', labelsize=8)

ax[0].set_ylabel("Global Efficiency", labelpad=8, fontsize=11, **csfont)
ax[1].set_ylabel("Average Clustering", labelpad=8, fontsize=11, **csfont)
ax[1].set_xlabel("Sparsity", labelpad=8, fontsize=11, **csfont)

ax[0].legend()
ax[1].legend()

ax[0].set_ylim([0.0, 0.7])
ax[1].set_ylim([0.0, 0.6])

plt.tight_layout()
plt.show()


# %% 
# p_vals = []
mask_FT = df_auc['condition'] == 0.0
mask_PT = df_auc['condition'] == 1.0

for rng in range(2,5):

 
    mask_rng = df_auc['rng'] == rng
    
    x = df_auc[mask_FT & mask_rng].average_clustering
    y = df_auc[mask_PT & mask_rng].average_clustering
    
    p_vals.append(ttest_ind(x,y, alternative='greater')[1])


# %% 

# %% 

# Graph measures for the simulation (global coupling + gg coupling)

# %% 
# Load simulation data 

simulation_name = "k-linspace-69plus"
simulation_dir = "simulation_results/" + simulation_name 

directory = simulation_dir

filename = directory + '/k_parameters.npy'
k_parameters = np.load(filename)


filename = directory + '/seed_values.npy'
seed_values = np.load(filename)


# %% 
# Compute graph theoric measures : 

columns = ['seed', 'k', 'density', 'global_efficiency', 'average_clustering', 'aspl']
df_graph = pd.DataFrame(columns = columns)

densities = np.arange(0.1,0.5, 0.05)

# for condition in range(2): 
#     for sub in range(30): 
    
for seed in [903]:
    for k in k_parameters:
        print(f"seed:{seed}, k: {k}")
        filename = directory +'/simulated_signals' + '/simulated_bold_seed_' + str(seed) + '_k_' + str(k) + '.npy'
        signal = np.load(filename)

#        FC = FC_FT[sub]
     #   FC = FCs[condition, sub]
    #    np.fill_diagonal(FC, 0)
    
        FC = func.fc(signal)
        
        np.fill_diagonal(FC, 0)
        z_fc = fisher_z(FC)
        G = nx.from_numpy_array(z_fc)

        for desired_den in np.arange(0.05, 0.3, 0.01): 
        
            G2 = nx.minimum_spanning_tree(G)
        
            edges=sorted(G.edges(data=True), key=lambda edge: -edge[2].get('weight', 1))
        
        
            i = 0 
            density = nx.density(G2)
        
            while(density < desired_den): 
        
                if G2.has_edge(edges[i][0], edges[i][1]) == False : 
        
                    G2.add_edge(edges[i][0], edges[i][1], weight=edges[i][2]['weight'])
                    density = nx.density(G2)
        #          print(density)
                i = i + 1 
        
        
            for u, v in G2.edges():
                G2[u][v]['weight'] = 1
        
        
        # Compute the graph-theoric measures 
        
            global_efficiency = nx.global_efficiency(G2)
            average_clustering = nx.average_clustering(G2)
            aspl = nx.average_shortest_path_length(G2)
        
        
        
        # add results to the dataframe         
            new_row = [seed, k, density, global_efficiency, average_clustering, aspl]
            df_graph.loc[len(df_graph)] = new_row

    
# %% 

# data preprocessing 
df_graph['density'] = df_graph['density'].round(2)
densities = df_graph.density.unique()


# %% 


# Try AUC 
# 5-10%, 10-15%, 15%-20% 

columns = ['seed', 'k','rng', 'global_efficiency', 'average_clustering']
df_auc = pd.DataFrame(columns = columns)

for rng in range(5):

    mask_denRange = df_graph['density'].isin(densities[rng*5:(rng+1)*5])
    
    A = df_graph[mask_denRange]
    
    for seed in seed_values[:5]: 
        for k in k_parameters:
        
            mask = (A['seed'] == seed) & (A['k'] == k)
            x = A[mask].density
            y = A[mask].global_efficiency
            
            global_efficiency = np.trapz(y, x)/0.05
    
            y =A[mask].average_clustering
            average_clustering = np.trapz(y, x)/0.05
    
            new_row = [seed, k, rng, global_efficiency, average_clustering]
            df_auc.loc[len(df_auc)] = new_row
            
# %% 

fig, ax= plt.subplots(1,3,figsize=(3*5.5,5))

for i in range(3):

    mask = df_auc['rng'] == 2+i
    
    x = df_auc[mask].k
    y = df_auc[mask].global_efficiency
    
    a, b,c = np.polyfit(x, y, 2)
    
    
    
    
    x = np.array(x)
    
    ax[i].scatter(x, y, color='black', s=20)
    
    
    
    # style 
    fontsize = 13
    
    csfont = {'fontname':'serif'}
    
    ax[i].set_xlabel('Global Coupling', fontsize = fontsize, labelpad = 10, **csfont)
    ax[0].set_ylabel('Global Efficiency ', fontsize = fontsize, labelpad = 10, **csfont)
    
    
    
    X = np.array(x).reshape(-1, 1) 
    Y = np.array(y).reshape(-1, 1)
    model = LinearRegression().fit(X, Y)
    
    
    
    
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    
    
    
    

    
    
    sns.regplot(
        x=x,
        y=y,
        order=2,
        ci=95,
        scatter_kws={"s":15,
                     "alpha": 0.9,
                     "color":'black'
                     },
        
        line_kws={
            "color": "green",     # regression line
            "linewidth":3},
        ax=ax[i])

    
# %% 



# %% 

# %% 
fig, ax= plt.subplots(1,3,figsize=(3*5.5,5))

for i in range(3):

    mask = df_auc['rng'] == 2+i
    
    x = df_auc[mask].k
    y = df_auc[mask].average_clustering
    
    a, b,c = np.polyfit(x, y, 2)
    
    
    x = np.array(x)
    
    ax[i].scatter(x, y, color='black', s=20)
    
    
    # style 
    fontsize = 13
    
    csfont = {'fontname':'serif'}
    
    ax[i].set_xlabel('Global Coupling', fontsize = fontsize, labelpad = 10, **csfont)
    ax[0].set_ylabel('Average Clustering ', fontsize = fontsize, labelpad = 10, **csfont)
    
    
    
    X = np.array(x).reshape(-1, 1) 
    Y = np.array(y).reshape(-1, 1)
    model = LinearRegression().fit(X, Y)
    
    
    
    
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    
    
    
    

    
    sns.regplot(
        x=x,
        y=y,
        order=2,
        ci=95,
        scatter_kws={"s":15,
                     "alpha": 0.9,
                     "color":'black'
                     },
        
        line_kws={
            "color": "green",     # regression line
            "linewidth":3},
        ax=ax[i]
    )



# %% 



# %% 




# %% 
# %% 

fig, ax= plt.subplots(1,2,figsize=(9,5))
plt.subplots_adjust(wspace=0.35)

mask =df_graph['density']==0.2

x = df_graph[mask].k
y = df_graph[mask].global_efficiency

a, b,c = np.polyfit(x, y, 2)



# 
x = np.array(x)

ax[0].scatter(x, y, color='black', s=15)

idx = np.argsort(x)
ax[0].plot(
    x[idx],
    (a*x*x + b*x+ c)[idx],
    'r-', 
    linewidth=3)

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(x.reshape(-1, 1))

model = LinearRegression().fit(X_poly, y)

coeffs = model.coef_
intercept = model.intercept_
r2 = model.score(X_poly, y)

# box of info 
textstr = f" b = {coeffs[1]:.4f}\nR2 = {r2:.2f}"
ax[0].text(0.95, 0.95, textstr, transform=ax[0].transAxes,
           fontsize=12, verticalalignment='top',  # align to bottom
           horizontalalignment='right',             # align to left
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


sns.regplot(
    x=x,
    y=y,
    order=2,
    ci=95,
    scatter_kws={"s":15,
                 "alpha": 0.9,
                 "color":'black'
                 },
    
    line_kws={
        "color": "green",     # regression line
        "linewidth":3},
    ax=ax[0]
)



#
mask =df_graph['density']==0.2

x = df_graph[mask].k
y = df_graph[mask].average_clustering

a, b,c = np.polyfit(x, y, 2)

x = np.array(x)

ax[1].scatter(x, y, color='black', s=20)

a, b,c = np.polyfit(x, y, 2)



# 
x = np.array(x)

ax[1].scatter(x, y, color='black', s=15)

idx = np.argsort(x)
ax[1].plot(
    x[idx],
    (a*x*x + b*x+ c)[idx],
    'r-', 
    linewidth=3)

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(x.reshape(-1, 1))

model = LinearRegression().fit(X_poly, y)

coeffs = model.coef_
intercept = model.intercept_
r2 = model.score(X_poly, y)

# box of info 
textstr = f" b = {coeffs[1]:.4f}\nR2 = {r2:.2f}"
ax[1].text(0.95, 0.05, textstr, transform=ax[1].transAxes,
           fontsize=12, verticalalignment='bottom',  # align to bottom
           horizontalalignment='right',             # align to left
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


sns.regplot(
    x=x,
    y=y,
    order=2,
    ci=95,
    scatter_kws={"s":15,
                 "alpha": 0.9,
                 "color":'black'
                 },
    
    line_kws={
        "color": "green",     # regression line
        "linewidth":3},
    ax=ax[1]
)



# style 
fontsize = 13

csfont = {'fontname':'serif'}

ax[1].set_ylabel('Average Clustering ', fontsize = fontsize, labelpad = 10, **csfont)


# style 
fontsize = 13

csfont = {'fontname':'serif'}

ax[0].set_xlabel('Global Coupling', fontsize = fontsize, labelpad = 10, **csfont)
ax[1].set_xlabel('Global Coupling', fontsize = fontsize, labelpad = 10, **csfont)
ax[0].set_ylabel('Global Efficiency ', fontsize = fontsize, labelpad = 10, **csfont)

# annotation 


ax[0].axvline(x=4, linestyle='--', color='red')
ax[0].axvline(x=6, linestyle='--', color='blue')


ax[1].axvline(x=4, linestyle='--', color='red')
ax[1].axvline(x=6, linestyle='--', color='blue')

# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]


# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.2 , 1, "D", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')



# Get y-label x-position in axes coordinates
y_label_x = ax[1].yaxis.get_label().get_position()[0]


# Add panel label "A" above title, aligned with y-label
ax[1].text(y_label_x -0.2 , 1, "E", transform=ax[1].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


# %% 

# new plot 

col_FT = '#006D77'
col_FT = '#0072B2'
col_PT = '#D95F9F'
col_PT = '#CB181D'


fig, ax= plt.subplots(1,2,figsize=(12,4))
plt.subplots_adjust(wspace=0.25)

mask =df_graph['density']==0.2

x = df_graph[mask].k
y = df_graph[mask].global_efficiency

a, b,c = np.polyfit(x, y, 2)



# 
x = np.array(x)

# ax[0].scatter(x, y, color='black', s=15)

# idx = np.argsort(x)
# ax[0].plot(
#     x[idx],
#     (a*x*x + b*x+ c)[idx],
#     'r-', 
#     linewidth=3)


sns.regplot(x=x,
            y=y, 
            ci=95, 
            ax=ax[0],
            order=2,
            color=col_ci,
            scatter_kws={"s": 25}
            )

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(x.reshape(-1, 1))# grid 


model = LinearRegression().fit(X_poly, y)

coeffs = model.coef_
intercept = model.intercept_
r2 = model.score(X_poly, y)

# box of info 
textstr = f" b = {coeffs[1]:.4f}\nR2 = {r2:.2f}"
ax[0].text(0.95, 0.95, textstr, transform=ax[0].transAxes,
           fontsize=12, verticalalignment='top',  # align to bottom
           horizontalalignment='right',             # align to left
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))



# sns.regplot(
#     x=x,
#     y=y,
#     order=2,
#     ci=95,
#     scatter_kws={"s":15,
#                  "alpha": 0.9,
#                  "color":'black'
#                  },
    
#     line_kws={
#         "color": "green",     # regression line
#         "linewidth":3},
#     ax=ax[0]
# )



#
mask =df_graph['density']==0.2

x = df_graph[mask].k
y = df_graph[mask].average_clustering

a, b,c = np.polyfit(x, y, 2)

x = np.array(x)

ax[1].scatter(x, y, color='black', s=20)

a, b,c = np.polyfit(x, y, 2)



# 
x = np.array(x)

# # ax[1].scatter(x, y, color='black', s=15)

# idx = np.argsort(x)
# ax[1].plot(
#     x[idx],
#     (a*x*x + b*x+ c)[idx],
#     'r-', 
#     linewidth=3)

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(x.reshape(-1, 1))

model = LinearRegression().fit(X_poly, y)

coeffs = model.coef_
intercept = model.intercept_
r2 = model.score(X_poly, y)

# box of info 
textstr = f" b = {coeffs[1]:.4f}\nR2 = {r2:.2f}"
ax[1].text(0.95, 0.05, textstr, transform=ax[1].transAxes,
           fontsize=12, verticalalignment='bottom',  # align to bottom
           horizontalalignment='right',             # align to left
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


# sns.regplot(
#     x=x,
#     y=y,
#     order=2,
#     ci=95,
#     scatter_kws={"s":15,
#                  "alpha": 0.9,
#                  "color":'black'
#                  },
    
#     line_kws={
#         "color": "green",     # regression line
#         "linewidth":3},
#     ax=ax[1]
# )


sns.regplot(x=x,
            y=y, 
            ci=95, 
            ax=ax[1],
            order=2,
            color=col_ci,
            scatter_kws={"s": 25}
            )






# style 
fontsize = 13

csfont = {'fontname':'Helvetica'}

ax[0].set_xlabel('Global Coupling', fontsize = 15, labelpad = 10, **csfont)
ax[1].set_xlabel('Global Coupling', fontsize = 15, labelpad = 10, **csfont)
ax[0].set_ylabel('Global Efficiency ', fontsize = 15, labelpad = 10, **csfont)
ax[1].set_ylabel('Average Clustering ', fontsize = 15, labelpad = 10, **csfont)


# xticks & yticks 
labels = ax[0].get_xticklabels()
ax[0].set_xticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[0].get_yticklabels()
ax[0].set_yticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[1].get_xticklabels()
ax[1].set_xticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[1].get_yticklabels()
ax[1].set_yticklabels(labels = labels, fontsize= 12, **csfont)




# annotation 


ax[0].axvline(x=4, linestyle="-.", linewidth=2.5, color=col_PT)
ax[0].axvline(x=6, linestyle="-.", linewidth=2.5, color=col_FT)


ax[1].axvline(x=4, linestyle="-.", linewidth=2.5, color=col_PT)
ax[1].axvline(x=6, linestyle="-.", linewidth=2.5, color=col_FT)


ax[0].text(
    0.42, 0.95, 'FT',
    transform=ax[0].transAxes,
    ha='left', va='top',
    color=col_FT,
    fontsize=13, 
    fontweight='bold'
    
)


ax[0].text(
    0.26, 0.95, 'PT',
    transform=ax[0].transAxes,
    ha='left', va='top',
    color=col_PT,
    fontsize=13, 
    fontweight='bold'
    
)



ax[1].text(
    0.42, 0.95, 'FT',
    transform=ax[1].transAxes,
    ha='left', va='top',
    color=col_FT,
    fontsize=13, 
    fontweight='bold'
    
)


ax[1].text(
    0.26, 0.95, 'PT',
    transform=ax[1].transAxes,
    ha='left', va='top',
    color=col_PT,
    fontsize=13, 
    fontweight='bold'
    
)



# grid 
ax[0].grid(True, color='white', alpha=0.9)
ax[0].set_facecolor("#EAF4FA")
ax[1].grid(True, color='white', alpha=0.9)
ax[1].set_facecolor("#EAF4FA")


# Panel Annotation 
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
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

# Panel Annotation 
# Get ylabel position in display coordinates
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

bbox = ax[1].yaxis.get_label().get_window_extent(renderer)

ylabel_x = ax[1].transAxes.inverted().transform(
    [(bbox.x0 + bbox.x1) / 2, 0]
)[0]

print(ylabel_x)


ax[1].text(
    ylabel_x, 0.95, "e",
    transform=ax[1].transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    FIG_DIR + '/CM6/imgC.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)



# %% 

# test quadratic statistics 

import statsmodels.api as sm

X_lin = sm.add_constant(x)
model_lin = sm.OLS(y, X_lin).fit()

# ---- Quadratic model ----
X_quad = np.column_stack((x, x**2))
X_quad = sm.add_constant(X_quad)
model_quad = sm.OLS(y, X_quad).fit()
print(model_quad.summary())

# %% 

F = model_quad.fvalue
p = model_quad.f_pvalue
R2 = model_quad.rsquared
df_model = int(model_quad.df_model)
df_resid = int(model_quad.df_resid)

delta_F = anova_results["F"][1]
delta_p = anova_results["Pr(>F)"][1]
df_diff = int(anova_results["df_diff"][1])
df_resid = int(anova_results["df_resid"][1])


beta2 = model_quad.params["x2"]
p_beta2 = model_quad.pvalues["x2"]


# %% 

print(
    f"F({df_model}, {df_resid}) = {F:.1f}, p < 0.001, R² = {R2:.3f}; "
    f"ΔF({df_diff}, {df_resid}) = {delta_F:.2f}, p < 0.001; "
    f"β₂ = {beta2:.4f}, p < 0.001"
)
# %% 

from statsmodels.stats.anova import anova_lm

anova_results = anova_lm(model_lin, model_quad)
print(anova_results)

# %% 

# p_vals  = []
# Stats  

for i in range(2,5): 
    mask = df_auc['rng'] == i
    
    x = df_auc[mask].k
    y = df_auc[mask].average_clustering
    
    # test quadratic statistics 
    
    import statsmodels.api as sm
    
    X_lin = sm.add_constant(x)
    model_lin = sm.OLS(y, X_lin).fit()
    
    # ---- Quadratic model ----
    X_quad = np.column_stack((x, x**2))
    X_quad = sm.add_constant(X_quad)
    model_quad = sm.OLS(y, X_quad).fit()
    # print(model_quad.summary())
    
    #
    
    F = model_quad.fvalue
    p = model_quad.f_pvalue
    R2 = model_quad.rsquared
    df_model = int(model_quad.df_model)
    df_resid = int(model_quad.df_resid)
    
    anova_results = sm.stats.anova_lm(model_lin, model_quad)
    
    delta_F = anova_results["F"][1]
    delta_p = anova_results["Pr(>F)"][1]
    df_diff = int(anova_results["df_diff"][1])
    df_resid = int(anova_results["df_resid"][1])
    
    p_vals.append(delta_p)
    
    beta2 = model_quad.params["x2"]
    p_beta2 = model_quad.pvalues["x2"]
    
    
    beta1 = model_quad.params["x1"]
    p_beta1 = model_quad.pvalues["x1"]
    
    
    #  
    
    print(
        f"F({df_model}, {df_resid}) = {F:.1f}, p < 0.001, R² = {R2:.3f}; "
        f"ΔF({df_diff}, {df_resid}) = {delta_F:.2f}, p < 0.001; "
        f"β₂ = {beta2:.4f}, p = {p_beta2:.3g}; "
        f"β₁ = {beta1:.4f}, p = {p_beta1:.3g}"
)
# %% 
# Same figure for GG coupling: 
    

# %% 
# Load simulation data 

simulation_name = "gg-linspace-69plus+"
simulation_dir = "simulation_results/" + simulation_name 

directory = simulation_dir

filename = directory + '/ratio_values.npy'
ratio_values = np.load(filename)


filename = directory + '/seed_values.npy'
seed_values = np.load(filename)


# %% 
# Compute graph theoric measures : 

columns = ['seed', 'ratio', 'density', 'global_efficiency', 'average_clustering', 'aspl']
df_graph = pd.DataFrame(columns = columns)

densities = np.arange(0.05, 0.3, 0.01) 

# for condition in range(2): 
#     for sub in range(30): 
    
for seed in seed_values:
    for ratio in ratio_values:
        print(f"seed:{seed}, ratio: {ratio}")
        filename = directory +'/simulated_signals' + '/simulated_bold_seed_' + str(seed) + '_ratio_' + str(ratio) + '.npy'
        signal = np.load(filename)

#        FC = FC_FT[sub]
     #   FC = FCs[condition, sub]
    #    np.fill_diagonal(FC, 0)
    
        FC = func.fc(signal)
        
        np.fill_diagonal(FC, 0)
        z_fc = fisher_z(FC)
        G = nx.from_numpy_array(z_fc)

        for desired_den in np.arange(0.05, 0.3, 0.01): 
        
            G2 = nx.minimum_spanning_tree(G)
        
            edges=sorted(G.edges(data=True), key=lambda edge: -edge[2].get('weight', 1))
        
        
            i = 0 
            density = nx.density(G2)
        
            while(density < desired_den): 
        
                if G2.has_edge(edges[i][0], edges[i][1]) == False : 
        
                    G2.add_edge(edges[i][0], edges[i][1], weight=edges[i][2]['weight'])
                    density = nx.density(G2)
        #          print(density)
                i = i + 1 
        
        
            for u, v in G2.edges():
                G2[u][v]['weight'] = 1
        
        
        # Compute the graph-theoric measures 
        
            global_efficiency = nx.global_efficiency(G2)
            average_clustering = nx.average_clustering(G2)
            aspl = nx.average_shortest_path_length(G2)
        
        
        
        # add results to the dataframe         
            new_row = [seed, ratio, density, global_efficiency, average_clustering, aspl]
            df_graph.loc[len(df_graph)] = new_row

    
# %% 

# data preprocessing 
df_graph['density'] = df_graph['density'].round(2)
densities = df_graph.density.unique()

# %% 

# Try AUC 
# 5-10%, 10-15%, 15%-20% 

columns = ['seed', 'ratio','rng', 'global_efficiency', 'average_clustering']
df_auc = pd.DataFrame(columns = columns)

for rng in range(5):

    mask_denRange = df_graph['density'].isin(densities[rng*5:(rng+1)*5])
    
    A = df_graph[mask_denRange]
    
    for seed in seed_values: 
        for ratio in ratio_values:
        
            mask = (A['seed'] == seed) & (A['ratio'] == ratio)
            x = A[mask].density
            y = A[mask].global_efficiency
            
            global_efficiency = np.trapz(y, x)/0.05
    
            y =A[mask].average_clustering
            average_clustering = np.trapz(y, x)/0.05
    
            new_row = [seed, ratio, rng, global_efficiency, average_clustering]
            df_auc.loc[len(df_auc)] = new_row
            
# %% 

# Global Efficiency 

fig, ax= plt.subplots(1,3,figsize=(3*5.5,5))

for i in range(3):
    
    mask = df_auc['rng'] == i+2
    
    x = df_auc[mask].ratio
    y = df_auc[mask].global_efficiency
    
    ax[i].scatter(x, y, color='black', s=20)    
    
    # mask2  =(x >= 0.4) & (x <= 1.7)
    # x = x[mask2]
    # y = y[mask2]
    
    
    a, b = np.polyfit(x, y, 1)
    
    
    x = np.array(x)
    
    
    
    idx = np.argsort(x)
    ax[i].plot(
        x[idx],
        (a*x + b)[idx],
        'r-', 
        linewidth=3)
         
    # style 
    fontsize = 13
    
    csfont = {'fontname':'serif'}
    
    ax[i].set_xlabel('Gyri-to-gyri Coupling', fontsize = fontsize, labelpad = 10, **csfont)
    ax[0].set_ylabel('Global Efficiency', fontsize = fontsize, labelpad = 10, **csfont)

    
    
    X = np.array(x).reshape(-1, 1) 
    Y = np.array(y).reshape(-1, 1)
    model = LinearRegression().fit(X, Y)
    
    slope, intercept, r_value, p_value, std_err = linregress(x, y)

    

    
    sns.regplot(
        x=x,
        y=y,
        order=1,
        ci=95,
        scatter_kws={"s":15,
                     "alpha": 0.9,
                     "color":'black'
                     },
        
        line_kws={
            "color": "green",     # regression line
            "linewidth":3},
        ax=ax[i])


# %

# %% 

# Average Clustering x GG Coupling 
fig, ax= plt.subplots(1,3,figsize=(3*5.5,5))

for i in range(3):

    mask = df_auc['rng'] == i+2
    
    x = df_auc[mask].ratio
    y = df_auc[mask].average_clustering
    
    ax[i].scatter(x, y, color='black', s=20)
    
    
    
    # mask2  =(x >= 0.4) & (x <= 1.7)
    # x = x[mask2]
    # y = y[mask2]
    
    
    a, b = np.polyfit(x, y, 1)
    
    
    x = np.array(x)
    
    
    
    
    idx = np.argsort(x)
    ax[i].plot(
        x[idx],
        (a*x + b)[idx],
        'r-', 
        linewidth=3)
    
    
    # style 
    fontsize = 13
    
    csfont = {'fontname':'serif'}
    
    ax[i].set_xlabel('Gyri-to-gyri Coupling', fontsize = fontsize, labelpad = 10, **csfont)
    ax[0].set_ylabel('Average Clustering', fontsize = fontsize, labelpad = 10, **csfont)
    
    
    
    X = np.array(x).reshape(-1, 1) 
    Y = np.array(y).reshape(-1, 1)
    model = LinearRegression().fit(X, Y)
    
    
    
    
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    
    sns.regplot(
        x=x,
        y=y,
        order=1,
        ci=95,
        scatter_kws={"s":15,
                     "alpha": 0.9,
                     "color":'black'
                     },
        
        line_kws={
            "color": "green",     # regression line
            "linewidth":3},
        ax=ax[i])


# %% 

# %% 

fig, ax= plt.subplots(1,2,figsize=(9,5))
fig.subplots_adjust(wspace=0.35)


mask =df_graph['density']==0.2
mask =df_auc['rng']==3
x = df_auc[mask].ratio
y = df_auc[mask].global_efficiency



# x = df_graph[mask].ratio
# y = df_graph[mask].global_efficiency

a, b,c = np.polyfit(x, y, 2)




x = np.array(x)

ax[0].scatter(x, y, color='black', s=20)

# mask2  =(x >= 1.5) & (x <= 10)
# x = x[mask2]
# y = y[mask2]


a, b = np.polyfit(x, y, 1)


x = np.array(x)




idx = np.argsort(x)
ax[0].plot(
    x[idx],
    (a*x + b)[idx],
    'r-', 
    linewidth=3)




X = np.array(x).reshape(-1, 1) 
Y = np.array(y).reshape(-1, 1)
model = LinearRegression().fit(X, Y)




slope, intercept, r_value, p_value, std_err = linregress(x, y)




# box of info 
textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\np = {p_value:.1e}"
ax[0].text(0.95, 0.05, textstr, transform=ax[0].transAxes,
           fontsize=12, verticalalignment='bottom',  # align to bottom
           horizontalalignment='right',             # align to left
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# 

sns.regplot(
    x=x,
    y=y,
    order=1,
    ci=95,
    scatter_kws={"s":15,
                 "alpha": 0.9,
                 "color":'black'
                 },
    
    line_kws={
        "color": "green",     # regression line
        "linewidth":3},
    ax=ax[0]
)




# 
mask =df_graph['density']==0.2
mask =df_auc['rng']==3
x = df_auc[mask].ratio
y = df_auc[mask].average_clustering


# x = df_graph[mask].ratio
# y = df_graph[mask].average_clustering

a, b,c = np.polyfit(x, y, 2)




x = np.array(x)

ax[1].scatter(x, y, color='black', s=20)

# mask2  =(x >= 1.5) & (x <= 10)
# x = x[mask2]
# y = y[mask2]


a, b = np.polyfit(x, y, 1)


x = np.array(x)




idx = np.argsort(x)
ax[1].plot(
    x[idx],
    (a*x + b)[idx],
    'r-', 
    linewidth=3)




X = np.array(x).reshape(-1, 1) 
Y = np.array(y).reshape(-1, 1)
model = LinearRegression().fit(X, Y)




slope, intercept, r_value, p_value, std_err = linregress(x, y)


# 

# box of info 
textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\np = {p_value:.3f}"
ax[1].text(0.95, 0.05, textstr, transform=ax[1].transAxes,
           fontsize=12, verticalalignment='bottom',  # align to bottom
           horizontalalignment='right',             # align to left
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


sns.regplot(
    x=x,
    y=y,
    order=1,
    ci=95,
    scatter_kws={"s":15,
                 "alpha": 0.9,
                 "color":'black'
                 },
    
    line_kws={
        "color": "green",     # regression line
        "linewidth":3},
    ax=ax[1]
)






# style 
fontsize = 13

csfont = {'fontname':'serif'}



ax[0].set_ylabel("Global Efficiency", fontsize=fontsize,labelpad = 10, **csfont)
ax[1].set_ylabel("Average Clustering", fontsize=fontsize, labelpad = 10, **csfont)

ax[1].set_xlabel("Gyri-to-gyri Coupling", fontsize=fontsize, labelpad = 10, **csfont)

ax[0].set_xlabel("Gyri-to-gyri Coupling", fontsize=fontsize, labelpad = 10, **csfont)

ax[0].axvline(x=1.1, linestyle='--', color='red')
ax[0].axvline(x=2.6, linestyle='--', color='blue')

ax[1].axvline(x=1.1, linestyle='--', color='red')
ax[1].axvline(x=2.6, linestyle='--', color='blue')



# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]


# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.2 , 1, "G", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')



# Get y-label x-position in axes coordinates
y_label_x = ax[1].yaxis.get_label().get_position()[0]


# Add panel label "A" above title, aligned with y-label
ax[1].text(y_label_x -0.2 , 1, "H", transform=ax[1].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')



ax[0].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax[1].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))


fig.show()

# %% 

# new plot 

fig, ax= plt.subplots(1,2,figsize=(12,4))
plt.subplots_adjust(wspace=0.25)


mask =df_graph['density']==0.2
mask =df_auc['rng']==3
x = df_auc[mask].ratio
y = df_auc[mask].global_efficiency



# x = df_graph[mask].ratio
# y = df_graph[mask].global_efficiency

a, b,c = np.polyfit(x, y, 2)


sns.regplot(x=x,
            y=y, 
            ci=95, 
            ax=ax[0],
            order=1,
            color=col_ci,
            scatter_kws={"s": 25}
            )



x = np.array(x)

# ax[0].scatter(x, y, color='black', s=20)

# mask2  =(x >= 1.5) & (x <= 10)
# x = x[mask2]
# y = y[mask2]


a, b = np.polyfit(x, y, 1)


x = np.array(x)




# idx = np.argsort(x)
# ax[0].plot(
#     x[idx],
#     (a*x + b)[idx],
#     'r-', 
#     linewidth=3)




X = np.array(x).reshape(-1, 1) 
Y = np.array(y).reshape(-1, 1)
model = LinearRegression().fit(X, Y)




slope, intercept, r_value, p_value, std_err = linregress(x, y)




# box of info 
textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\np = {p_value:.1e}"
ax[0].text(0.95, 0.05, textstr, transform=ax[0].transAxes,
           fontsize=12, verticalalignment='bottom',  # align to bottom
           horizontalalignment='right',             # align to left
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# 

# sns.regplot(
#     x=x,
#     y=y,
#     order=1,
#     ci=95,
#     scatter_kws={"s":15,
#                  "alpha": 0.9,
#                  "color":'black'
#                  },
    
#     line_kws={
#         "color": "green",     # regression line
#         "linewidth":3},
#     ax=ax[0]
# )




# 
mask =df_graph['density']==0.2
mask =df_auc['rng']==3
x = df_auc[mask].ratio
y = df_auc[mask].average_clustering


# x = df_graph[mask].ratio
# y = df_graph[mask].average_clustering

a, b,c = np.polyfit(x, y, 2)




x = np.array(x)

# ax[1].scatter(x, y, color='black', s=20)

# mask2  =(x >= 1.5) & (x <= 10)
# x = x[mask2]
# y = y[mask2]


a, b = np.polyfit(x, y, 1)


x = np.array(x)




# idx = np.argsort(x)
# ax[1].plot(
#     x[idx],
#     (a*x + b)[idx],
#     'r-', 
#     linewidth=3)




X = np.array(x).reshape(-1, 1) 
Y = np.array(y).reshape(-1, 1)
model = LinearRegression().fit(X, Y)




slope, intercept, r_value, p_value, std_err = linregress(x, y)


# 

# box of info 
textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\np = {p_value:.3f}"
ax[1].text(0.95, 0.05, textstr, transform=ax[1].transAxes,
           fontsize=12, verticalalignment='bottom',  # align to bottom
           horizontalalignment='right',             # align to left
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


# sns.regplot(
#     x=x,
#     y=y,
#     order=1,
#     ci=95,
#     scatter_kws={"s":15,
#                  "alpha": 0.9,
#                  "color":'black'
#                  },
    
#     line_kws={
#         "color": "green",     # regression line
#         "linewidth":3},
#     ax=ax[1]
# )


sns.regplot(x=x,
            y=y, 
            ci=95, 
            ax=ax[1],
            order=1,
            color=col_ci,
            scatter_kws={"s": 25}
            )




# style 
fontsize = 13

csfont = {'fontname':'Helvetica'}



ax[0].set_ylabel("Global Efficiency", fontsize=15,labelpad = 10, **csfont)
ax[1].set_ylabel("Average Clustering", fontsize=15, labelpad = 10, **csfont)

ax[1].set_xlabel("Gyri-to-gyri Coupling", fontsize=15, labelpad = 10, **csfont)

ax[0].set_xlabel("Gyri-to-gyri Coupling", fontsize=15, labelpad = 10, **csfont)

# xticks & yticks 
labels = ax[0].get_xticklabels()
ax[0].set_xticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[0].get_yticklabels()
ax[0].set_yticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[1].get_xticklabels()
ax[1].set_xticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax[1].get_yticklabels()
ax[1].set_yticklabels(labels = labels, fontsize= 12, **csfont)




# annotation 


ax[0].axvline(x=1.1, linestyle="-.", linewidth=2.5, color=col_PT)
ax[0].axvline(x=2.6, linestyle="-.", linewidth=2.5, color=col_FT)


ax[1].axvline(x=1.1, linestyle="-.", linewidth=2.5, color=col_PT)
ax[1].axvline(x=2.6, linestyle="-.", linewidth=2.5, color=col_FT)


ax[0].text(
    0.61, 0.95, 'FT',
    transform=ax[0].transAxes,
    ha='left', va='top',
    color=col_FT,
    fontsize=13, 
    fontweight='bold'
    
)


ax[0].text(
    0.22, 0.95, 'PT',
    transform=ax[0].transAxes,
    ha='left', va='top',
    color=col_PT,
    fontsize=13, 
    fontweight='bold'
    
)



ax[1].text(
    0.61, 0.95, 'FT',
    transform=ax[1].transAxes,
    ha='left', va='top',
    color=col_FT,
    fontsize=13, 
    fontweight='bold'
    
)


ax[1].text(
    0.22, 0.95, 'PT',
    transform=ax[1].transAxes,
    ha='left', va='top',
    color=col_PT,
    fontsize=13, 
    fontweight='bold'
    
)





ax[0].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax[1].yaxis.set_major_formatter(FormatStrFormatter('%.2f'))


# grid 
ax[0].grid(True, color='white', alpha=0.9)
ax[0].set_facecolor("#EAF4FA")
ax[1].grid(True, color='white', alpha=0.9)
ax[1].set_facecolor("#EAF4FA")


# Panel Annotation 
# Get ylabel position in display coordinates
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

bbox = ax[0].yaxis.get_label().get_window_extent(renderer)

ylabel_x = ax[0].transAxes.inverted().transform(
    [(bbox.x0 + bbox.x1) / 2, 0]
)[0]

print(ylabel_x)


ax[0].text(
    ylabel_x, 0.95, "g",
    transform=ax[0].transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

# Panel Annotation 
# Get ylabel position in display coordinates
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

bbox = ax[1].yaxis.get_label().get_window_extent(renderer)

ylabel_x = ax[1].transAxes.inverted().transform(
    [(bbox.x0 + bbox.x1) / 2, 0]
)[0]

print(ylabel_x)


ax[1].text(
    ylabel_x, 0.95, "h",
    transform=ax[1].transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)


fig.savefig(
    FIG_DIR + '/CM6/imgD.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)



# %% 
# # stats FDR for supplementary results 

# p_vals = []

for rng in range(2,5):

 
    mask_rng = df_auc['rng'] == rng
    
    x = df_auc[mask_rng].ratio
    y = df_auc[mask_rng].average_clustering
    
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    
    # print(r_value)
    p_vals.append(p_value)




# %% 

os.chdir(FIG_DIR + '/fig-graph/')

from PIL import Image

# Open saved images
img1 = Image.open("img1.png")
img2 = Image.open("img2.png")
img3 = Image.open("img3.png")

# Stack vertically
# 
height =img1.height+ img2.height+ img3.height
width = max(img1.width, img2.width, img3.width)


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (0,img1.height))
new_img.paste(img3, (0,img1.height + img2.height))


new_img.save("stacked_image-01.png")
new_img.show()


# %% 

os.chdir(FIG_DIR + '/suppl-fig1/')

from PIL import Image

# Open saved images
img0 = Image.open("fig0.png")
img1 = Image.open("fig1.png")
img2 = Image.open("fig2.png")
img3 = Image.open("fig3.png")
img4 = Image.open("fig4.png")

img0 = img0.resize((int(img0.width * 1.9), int(img0.height * 1.9)))

# Stack vertically
# 
height = max(img0.height, img1.height)
width = img0.width + img1.width 


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img0, (0,0))
new_img.paste(img1, (img0.width,0))
new_img.paste(img2, (img0.width,img1.height))
new_img.paste(img3, (img0.width,img1.height + img2.height))
new_img.paste(img4, (img0.width,img1.height + img2.height + img3.height))



# new_img.paste(img1, (0,0))
# new_img.paste(img3, (img1.width + img2.width,0))


new_img.save("hhh.png")
new_img.show()



# %% 

os.chdir(FIG_DIR + '/test6/')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgB.png")
img3 = Image.open("imgC.png")
img4 = Image.open("imgD.png")

# Stack vertically
# 
height =img1.height+ img2.height+ img3.height
width = max(img1.width, img2.width, img3.width)


new_img = Image.new('RGB', (width, height), color=(255,255,255))

x = int((img3.width/2 - img1.width)/2) 
y = int(x + img3.width/2)

new_img.paste(img1, (x,0))
new_img.paste(img2, (y,0))
# new_img.paste(img2, (0,img1.height))
new_img.paste(img3, (0,img1.height))
new_img.paste(img4, (0,img1.height+ img3.height))


new_img.save("stacked_image-01.png")
new_img.show()


#%% 

os.chdir(FIG_DIR + '/CM6/')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.tiff")
img2 = Image.open("imgB.tiff")
img3 = Image.open("imgC.tiff")
img4 = Image.open("imgD.tiff")

# Stack vertically
# 
height =img1.height+ img2.height+ img3.height
width = max(img1.width, img2.width, img3.width)


new_img = Image.new('RGB', (width, height), color=(255,255,255))

x = int((img3.width/2 - img1.width)/2) 
y = int(x + img3.width/2)

new_img.paste(img1, (x,0))
new_img.paste(img2, (y,0))
# new_img.paste(img2, (0,img1.height))
new_img.paste(img3, (0,img1.height))
new_img.paste(img4, (0,img1.height+ img3.height))


# new_img.save("stacked_image-01.png")

new_img.save(
    "stacked_image-01.tiff",
    format="TIFF",
    compression="tiff_lzw",
    dpi=(600, 600)
)


new_img.show()
