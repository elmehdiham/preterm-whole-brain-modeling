#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Folder locations: set as environment variables, or edit here
import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.abspath("data"))
PROJECT_DIR = os.environ.get("PROJECT_DIR", os.path.abspath("."))
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(PROJECT_DIR, "figures"))
"""
Created on Wed Jun 24 13:54:13 2026

@author: mahdi
"""

#%% 
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd
#import networkx as nx
from scipy.io import loadmat
from scipy.stats import linregress
from Utilities import StatisticalSignificance as stsg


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

#current_directory = os.getcwd()

# %% 

# Import metadata of subjects  

df_term = pd.read_csv(DATA_DIR + '/matched-term-subjects.csv')
df_preterm = pd.read_csv(DATA_DIR + '/matched-preterm-subjects.csv')

# %% 

# Import SC matrices 

SC_PT = np.zeros((69,64,64))
SC_FT = np.zeros((69,64,64))


for index, row in df_preterm.iloc[0:69].iterrows():
    
    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load SC
    directory =DATA_DIR + '/sc/preterm-born-term-scan'
    filename = directory + '/' + sub + '_sc.mat'
    # SC[index] = loadmat(filename)['sc']
    
    # For PT you have to change the order of gyri vs sucli 
     
    matrix = loadmat(filename)['sc']
    matrix = np.vstack([matrix[32:], matrix[:32]])
    SC_PT[index] = np.hstack([matrix[:, 32:], matrix[:, :32]])
    
for index, row in df_term.iloc[0:69].iterrows():
    
    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load SC
    directory =DATA_DIR + '/sc/term-born-term-scan'
    filename = directory + '/' + sub + '_sc.mat'
    # SC[index] = loadmat(filename)['sc']
    
    # For PT you have to change the order of gyri vs sucli 
     
    matrix = loadmat(filename)['sc']
    # matrix = np.vstack([matrix[32:], matrix[:32]])
    # SC_PT[index] = np.hstack([matrix[:, 32:], matrix[:, :32]])
    SC_FT[index] = matrix


# Averging and Normalization of SCs : 
SC_avg_PT = np.mean(SC_PT, 0)
SC_norm = SC_avg_PT*0.2 / SC_avg_PT.max()

SC_avg_FT = np.mean(SC_FT, 0)
SC_norm = SC_avg_FT*0.2 / SC_avg_PT.max()


# Time Delay 
Delay = np.zeros((64, 64))

# %% 

# Import FCs and BOLD signals 

FC_FT = np.zeros((69, 64, 64))
FC_PT = np.zeros((69, 64, 64))

BOLD_signal_FT = np.zeros((69, 64, 2300))
BOLD_signal_PT = np.zeros((69, 64, 2300))

for index, row in df_term.iloc[:69].iterrows():

    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load FC 
    directory =DATA_DIR + '/fc/term-born-term-scan'
    filename = directory + '/' + sub + '_fc.mat'
    FC_FT[index] = loadmat(filename)['fc']

    # Load BOLD signal 
    directory =DATA_DIR + '/mean_signals'
    filename = directory + '/' + sub + '_mean_signal.mat'
    BOLD_signal_FT[index] = loadmat(filename)['mean_signal']
    
for index, row in df_preterm.iloc[:69].iterrows():
    
    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load FC 
    directory =DATA_DIR + '/fc/preterm-born-term-scan'
    filename = directory + '/' + sub + '_fc.mat'
    FC_PT[index] = loadmat(filename)['fc']

    # Load BOLD signal 
    directory =DATA_DIR + '/mean_signals'
    filename = directory + '/' + sub + '_mean_signal.mat'
    BOLD_signal_PT[index] = loadmat(filename)['mean_signal']
    
# Averaging of FCs and BOLD signals 

FC_avg_FT = np.mean(FC_FT, axis =0)
FC_avg_PT = np.mean(FC_PT, axis =0)
BOLD_avg_FT = np.mean(BOLD_signal_FT, axis=0)
BOLD_avg_PT = np.mean(BOLD_signal_PT, axis=0)

# %% 

# Compute Coupling (AVG)


from scipy.stats import pearsonr
from scipy.stats import spearmanr

SC = SC_avg_PT
FC = FC_avg_PT

sc_edges = SC[np.triu_indices_from(SC, k=1)]
fc_edges = FC[np.triu_indices_from(FC, k=1)]

rho, p = spearmanr(sc_edges, fc_edges)
print(rho)


# %% 

rho_PT = []

for sub in range(69): 
    
    SC = np.log1p(SC_PT)[sub, 32:, 32:]
    FC = FC_PT[sub, 32:, 32:]
    
    sc_edges = SC[np.triu_indices_from(SC, k=1)]
    fc_edges = FC[np.triu_indices_from(FC, k=1)]
    
    rho, p = spearmanr(sc_edges, fc_edges)
    rho_PT.append(rho)
    
    
#
rhoGG_PT = []

for sub in range(69): 
    
    SC = np.log1p(SC_PT)[sub, :32, :32]
    FC = FC_PT[sub, :32, :32]
    
    sc_edges = SC[np.triu_indices_from(SC, k=1)]
    fc_edges = FC[np.triu_indices_from(FC, k=1)]
    
    rho, p = spearmanr(sc_edges, fc_edges)
    rhoGG_PT.append(rho)
    

# 
    
rho_FT = []

for sub in range(69): 
    SC = np.log1p(SC_FT)[sub, 32:, 32:]
    FC = FC_FT[sub, 32:, 32:]
    
    sc_edges = SC[np.triu_indices_from(SC, k=1)]
    fc_edges = FC[np.triu_indices_from(FC, k=1)]
    
    rho, p = spearmanr(sc_edges, fc_edges)
    rho_FT.append(rho)
    
rhoGG_FT = []

for sub in range(69): 
    SC = np.log1p(SC_FT)[sub, :32, :32]
    FC = FC_FT[sub, :32, :32]
    
    sc_edges = SC[np.triu_indices_from(SC, k=1)]
    fc_edges = FC[np.triu_indices_from(FC, k=1)]
    
    rho, p = spearmanr(sc_edges, fc_edges)
    rhoGG_FT.append(rho)


# %% 
fig, ax = plt.subplots(2,1, figsize=(3.5,10))
plt.subplots_adjust(hspace=0.28)

x = rho_FT
y = rho_PT 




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
# bp['means'][2].set_color('orange')

# Strip plot: 
# sns.stripplot(y=data[:, 0], x=2, ax=ax[0],legend=False, color='b', alpha=0.7)
# sns.stripplot(y=data[:, 1], x=3, ax=ax[0], color='r', alpha=0.7)
sns.stripplot(y=data[:,0], x=1, ax=ax[0], legend=False, native_scale=True, color='b', alpha=0.7)
sns.stripplot(y=data[:,1], x=2, ax=ax[0], legend=False, native_scale=True, color='r')
# ylabels and xlabel 

csfont = {'fontname':'serif'}

fontsize = 13

# Add title and labels :
ax[0].set_ylabel(r'SC-FC Coupling',fontsize = fontsize, labelpad = 6, **csfont)
ax[0].set_xticklabels(labels = labels, fontsize= 10, **csfont)
labels = ax[0].get_yticklabels()
ax[0].set_yticklabels(labels = labels, fontsize= 10, **csfont)

#
# Statistical Significance 
X = data
x1, x2 = 1, 1.95
p_value = ttest_ind(data[:, 0], data[:, 1], alternative='greater')[1]
# if tukey.reject[0]:
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax[0], pos=-0.5)

# 

#

# Second    
x = rhoGG_FT
y = rhoGG_PT 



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
# sns.stripplot(y=data[:, 0], x=2, ax=ax[0],legend=False, color='b', alpha=0.7)
# sns.stripplot(y=data[:, 1], x=3, ax=ax[0], color='r', alpha=0.7)
sns.stripplot(y=data[:,0], x=1, ax=ax[1], legend=False, native_scale=True, color='b', alpha=0.7)
sns.stripplot(y=data[:,1], x=2, ax=ax[1], legend=False, native_scale=True, color='r')
# ylabels and xlabel 

csfont = {'fontname':'serif'}

fontsize = 13

# Add title and labels :
ax[1].set_ylabel(r'SC-FC Coupling (GG)',fontsize = fontsize, labelpad = 6, **csfont)
ax[1].set_xticklabels(labels = labels, fontsize= 10, **csfont)
labels = ax[1].get_yticklabels()
ax[1].set_yticklabels(labels = labels, fontsize= 10, **csfont)

#
# Statistical Significance 
X = data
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
ax[1].text(y_label_x - 0.2 , 1, "B", transform=ax[1].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


fig.show()


# %% 

# new violin plot 

col_FT = '#006D77'
col_FT = '#0072B2'
col_PT = '#D95F9F'
col_PT = '#CB181D'

fig, ax = plt.subplots( figsize=(3.5,5))

x = rho_FT
y = rho_PT 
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
ax.set_ylabel("SC-FC Coupling", fontsize=fontsize,labelpad = 10, **csfont)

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
    
    


pos = pos * 1.05

ax.plot([0, 1], [pos, pos], color='black', lw=0.6)



# Statistical Significance 
X = data
x1, x2 = 1, 1.95
p_value = ttest_ind(x, y, alternative='greater')[1]



# text 
ax.text(
    0.5, pos * (1+0.01),
    f"p = {p_value:.4f}",
    ha="center",
    va="bottom",
    fontsize=10,
    **csfont
)

ax.set_ylim(top=pos*1.1)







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
    FIG_DIR + '/CM3/imgA.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)



# %% 

# new violin plot (2) 
col_FT = '#006D77'
col_FT = '#0072B2'
col_PT = '#D95F9F'
col_PT = '#CB181D'

fig, ax = plt.subplots( figsize=(3.5,5))

x = rhoGG_FT
y = rhoGG_PT 
 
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
ax.set_ylabel("SC-FC Coupling", fontsize=fontsize,labelpad = 10, **csfont)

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
    
    


pos = pos * 1.05

ax.plot([0, 1], [pos, pos], color='black', lw=0.6)


# Statistical Significance 
X = data
x1, x2 = 1, 1.95
p_value = ttest_ind(x, y, alternative='greater')[1]



ax.text(
    0.5, pos * (1+0.01),
    f"p = {p_value:.4f}",
    ha="center",
    va="bottom",
    fontsize=10,
    **csfont
)

ax.set_ylim(top=pos*1.1)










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
    FIG_DIR + '/CM3/imgB.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)




#%% 


simulation_name = "SEEDxK(fNEW)"
simulation_dir = "simulation_results/" + simulation_name 

directory = simulation_dir






filename = directory + '/seed_values.npy'
seed_values = np.load(filename)

filename = directory + '/k_parameters.npy'
k_parameters = np.load(filename)




# %% 


columns = ['seed', 'k', 'rho', 'rho_gg', 'rho_ss']


dg = pd.DataFrame(columns=columns)


# %% 

seed_values = [119, 128, 138, 161, 171]
for seed in seed_values[:5]:
    for k in k_parameters[:10]: 

            print(len(dg))
            filename = directory + '/simulated_signals/simulated_bold_seed_' + str(seed) + '_k_' + str(k) + '.npy'
            
            signal = np.load(filename)
            
            
            SC =  k * SC_norm
            FC = func.fc(signal)
    
            sc_edges = SC[np.triu_indices_from(SC, k=1)]
            fc_edges = FC[np.triu_indices_from(FC, k=1)]

            rho, p = spearmanr(sc_edges, fc_edges)


            SC =  k * SC_norm[:32, :32]
            FC = func.fc(signal)[:32, :32]
    
            sc_edges = SC[np.triu_indices_from(SC, k=1)]
            fc_edges = FC[np.triu_indices_from(FC, k=1)]

            rho_gg, p = spearmanr(sc_edges, fc_edges)
            
            SC =  k * SC_norm[32:, 32:]
            FC = func.fc(signal)[32:, 32:]
    
            sc_edges = SC[np.triu_indices_from(SC, k=1)]
            fc_edges = FC[np.triu_indices_from(FC, k=1)]

            rho_ss, p = spearmanr(sc_edges, fc_edges)


            
            new_row = [seed, k, rho, rho_gg, rho_ss]    

            
            dg.loc[len(dg)] = new_row

# %% 

result = dg.groupby('k').agg({
    'rho': ['mean', 'std'],
    'rho_gg': ['mean', 'std'],
    'rho_ss': ['mean', 'std']

}).round(4)

print(result)


# %% 

fig, ax = plt.subplots(figsize=(5.5,4))
fig, ax = plt.subplots( figsize=(5,4.5))


x = k_parameters[:10]
y = result.rho['mean']
z = result.rho_gg['mean']
a = result.rho_ss['mean']


ax.plot(x,y, '*-')
ax.plot(x,z, '*-')

ax.fill_between(
    x, 
    result.rho['mean'] - 1 * result.rho['std'], 
    result.rho['mean'] + 1 * result.rho['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)


ax.fill_between(
    x, 
    result.rho_gg['mean'] - 1 * result.rho_gg['std'], 
    result.rho_gg['mean'] + 1 * result.rho_gg['std'], 
    color='orange', 
    alpha=0.15,
    label='Mean ± Std Error'
)



csfont = {'fontname':'Helvetica'}
fontsize = 13



# ax.plot(x,a, '*-')


ax.set_xlabel("Global Coupling ",fontsize = fontsize, labelpad = 6, **csfont)
ax.set_ylabel('SC-FC Coupling', fontsize = fontsize, labelpad = 6, **csfont)

ax.legend(['SC-FC global Coupling' ,'SC-FC GG Coupling'])


from matplotlib.ticker import FormatStrFormatter

ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

# grid 
ax.grid(True, color='white', alpha=0.9)
ax.set_facecolor("#EAEAEA")
ax.set_facecolor("#EAF4FA")



# fontsize = 13
# csfont = {'fontname':'serif'}

# ax.set_xlabel("Global Coupling", fontsize=fontsize, labelpad = 10, **csfont)
# ax.set_ylabel("Mean Synchronization", fontsize=fontsize,labelpad = 10, **csfont)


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
    ylabel_x, 0.95, "c",
    transform=ax.transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)



fig.show()

fig.savefig(
    FIG_DIR + '/CM3/imgC.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)


# %% 

simulation_name = "GG(k=4)-+"
simulation_dir = "simulation_results/" + simulation_name 

directory = simulation_dir






filename = directory + '/seed_values.npy'
seed_values = np.load(filename)

filename = directory + '/ratio_values.npy'
ratio_values = np.load(filename)




# %% 


columns = ['seed', 'ratio', 'rho', 'rho_gg', 'rho_ss']


dg = pd.DataFrame(columns=columns)


# %% 

# seed_values = [119, 128, 138, 161, 171]
for seed in seed_values[:5]:
    # for k in k_parameters[:10]: 
    for ratio in ratio_values: 

            print(len(dg))
            filename = directory + '/simulated_signals/simulated_bold_seed_' + str(seed) + '_ratio_' + str(ratio) + '.npy'
            
            signal = np.load(filename)
            
            
            SC =  ratio * SC_avg_PT
            FC = func.fc(signal)
    
            sc_edges = SC[np.triu_indices_from(SC, k=1)]
            fc_edges = FC[np.triu_indices_from(FC, k=1)]

            rho, p = spearmanr(sc_edges, fc_edges)


            SC =  ratio * SC_avg_PT[:32, :32]
            FC = func.fc(signal)[:32, :32]
    
            sc_edges = SC[np.triu_indices_from(SC, k=1)]
            fc_edges = FC[np.triu_indices_from(FC, k=1)]

            rho_gg, p = spearmanr(sc_edges, fc_edges)
            
            SC =  ratio * SC_avg_PT[32:, 32:]
            FC = func.fc(signal)[32:, 32:]
    
            sc_edges = SC[np.triu_indices_from(SC, k=1)]
            fc_edges = FC[np.triu_indices_from(FC, k=1)]

            rho_ss, p = spearmanr(sc_edges, fc_edges)

            
            
            new_row = [seed, ratio, rho, rho_gg, rho_ss]    

            
            dg.loc[len(dg)] = new_row

# %% 

result = dg.groupby('ratio').agg({
    'rho': ['mean', 'std'],
    'rho_gg': ['mean', 'std'],
    'rho_ss': ['mean', 'std']


}).round(4)

print(result)


# %% 

fig, ax = plt.subplots(figsize=(5.5,4))
fig, ax = plt.subplots( figsize=(5,4.5))


x = ratio_values
y = result.rho['mean']
z = result.rho_gg['mean']
a = result.rho_ss['mean']


ax.plot(x,y, '*-')
ax.plot(x,z, '*-')


ax.fill_between(
    x, 
    result.rho['mean'] - 1 * result.rho['std'], 
    result.rho['mean'] + 1 * result.rho['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)


ax.fill_between(
    x, 
    result.rho_gg['mean'] - 1 * result.rho_gg['std'], 
    result.rho_gg['mean'] + 1 * result.rho_gg['std'], 
    color='orange', 
    alpha=0.15,
    label='Mean ± Std Error'
)

# ax.plot(x,a, '*-')


csfont = {'fontname':'Helvetica'}
fontsize = 13



# ax.plot(x,a, '*-')



ax.set_xlabel("Gyri-to-Gyri Coupling ", fontsize = fontsize, labelpad = 6, **csfont)
ax.set_ylabel('SC-FC Coupling', fontsize = fontsize, labelpad = 6, **csfont)

ax.legend(['SC-FC global Coupling' ,'SC-FC GG Coupling'])

from matplotlib.ticker import FormatStrFormatter

ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))


# grid 
ax.grid(True, color='white', alpha=0.9)
ax.set_facecolor("#EAEAEA")
ax.set_facecolor("#EAF4FA")



# fontsize = 13
# csfont = {'fontname':'serif'}

# ax.set_xlabel("Gyri-to-gyri Coupling", fontsize=fontsize, labelpad = 10, **csfont)
# ax.set_ylabel("Mean Synchronization", fontsize=fontsize,labelpad = 10, **csfont)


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
    ylabel_x, 0.95, "d",
    transform=ax.transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)


fig.show()

fig.savefig(
    FIG_DIR + '/CM3/imgD.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

# %% 

def cohens_d(x1, x2):
    n1, n2 = len(x1), len(x2)

    pooled_sd = np.sqrt(
        ((n1-1)*np.var(x1, ddof=1) +
         (n2-1)*np.var(x2, ddof=1))
        /(n1+n2-2)
    )

    return (np.mean(x1) - np.mean(x2))/pooled_sd

# %% 

d_gg = cohens_d(
    rho_FT,
    rho_PT
)

# %% 

d_gg

# %% 

d_ss = cohens_d(
    rhoGG_FT,
    rhoGG_PT
)

# %% 


d_ss

# %% 

os.chdir(FIG_DIR + '/figs-coupling')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgB.png")
img3 = Image.open("imgC.png")


# Stack vertically

height = max(img1.height, img2.height+img3.height)
width = img1.width + img2.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img3, (img1.width,img2.height-15))
new_img.paste(img2, (img1.width,0))




new_img.save("stacked_image.png")
new_img.show()


# %% 

os.chdir(FIG_DIR + '/test3')

from PIL import Image
fig, ax = plt.subplots( figsize=(5,5))

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgB.png")
img3 = Image.open("imgC.png")
img4 = Image.open("imgD.png")



# Stack vertically

height =max(img1.height+img2.height, img3.height+img4.height)
width = img1.width + img3.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (0,img1.height))
new_img.paste(img3, (img1.width,0))
new_img.paste(img4, (img1.width,img3.height+7))




new_img.save("stacked_image.png")
new_img.show()


# %% 
os.chdir(FIG_DIR + '/CM3')

from PIL import Image
fig, ax = plt.subplots( figsize=(5,5))

# Open saved images
img1 = Image.open("imgA.tiff")
img2 = Image.open("imgB.tiff")
img3 = Image.open("imgC.tiff")
img4 = Image.open("imgD.tiff")



# Stack vertically

height =max(img1.height+img2.height, img3.height+img4.height)
width = img1.width + img3.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (0,img1.height))
new_img.paste(img3, (img1.width,0))
new_img.paste(img4, (img1.width,img3.height+60))




new_img.save(
    "stacked_image.tiff",
    format="TIFF",
    compression="tiff_lzw",
    dpi=(600, 600)
)

new_img.show()
