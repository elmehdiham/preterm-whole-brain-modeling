#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Folder locations: set as environment variables, or edit here
import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.abspath("data"))
PROJECT_DIR = os.environ.get("PROJECT_DIR", os.path.abspath("."))
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(PROJECT_DIR, "figures"))
"""
Created on Wed Mar 25 15:46:44 2026

@author: mahdi
"""

# %% 
# import modules 

# %% 

# script : 
# 1- import modules 
# 2- import data 
# 3- calculate synch 
# 4- plot figures 

# %% 

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd
from scipy.io import loadmat
from scipy.stats import linregress

# Import neurolib modules 
from neurolib.models.hopf import HopfModel
import neurolib.utils.functions as func

import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

import os 
from Utilities.synchfunc import Phase_new, phase_coherence

from Utilities import StatisticalSignificance as stsg

# %% 

os.chdir(PROJECT_DIR)


# %% 

simulation_name = "k-linspace-69plus"
simulation_dir = "simulation_results/" + simulation_name 

directory = simulation_dir + '/simulated_signals'

# Load parameters 
filename = simulation_dir + '/k_parameters.npy'
k_parameters = np.load(filename)

filename = simulation_dir + '/seed_values.npy'
seed_values = np.load(filename)

# filename = simulation_dir + '/ratio_values.npy'
# ratio_values = np.load(filename)

# %% 

# Compute global synch and metastability
columns = ['seed', 'k', 'mean_synch', 'metastability']

dg = pd.DataFrame(columns=columns)
# %% 

dg['mean_synch'] = 0
dg['metastability'] = 0

# %% 

#for index, row in dg.iterrows():
# for k in k_parameters: 
for seed in seed_values:
    for k in k_parameters:
    # for ratio in ratio_values:


        print(len(dg))
    
        
        #seed = int(dg.iloc[index].seed)
        #k = dg.iloc[index].k
        
        filename = directory + '/simulated_bold_seed_' + str(seed) + '_k_' + str(k) + '.npy'
        # filename = directory + '/simulated_bold_seed_' + str(seed) + '_ratio_' + str(ratio) + '.npy'
        # filename = directory + '/simulated_bold_k_' + str(k) + '_ratio_' + str(ratio) + '.npy'

        signal = np.load(filename)
    
        signal = signal[:, 50:-50]
        a = Phase_new(signal, [0.02, 0.1])
        b = phase_coherence(a)
        kop=b[50:-50]
        mean_synch = kop.mean()
        metastability = kop.std()
        
        
        new_row = [seed,k, mean_synch, metastability]    
        # new_row = [seed,ratio, mean_synch, metastability]    
        # new_row = [k,ratio, mean_synch, metastability]    


        dg.loc[len(dg)] = new_row
        
        

        
        #dg.loc[index, 'mean_synch'] = mean_synch
        #dg.loc[index, 'metastability'] = metastability


# %% 

result = dg.groupby('k').agg({
    'mean_synch': ['mean', 'std'],
    'metastability': ['mean', 'std']
}).round(4)  # Round to 4 decimal places for readability

print(result)



# %% 

fig, ax = plt.subplots(2,1, figsize=(5,9))
fig.subplots_adjust(hspace=0.15)


# Synchronization
x = dg.k.to_numpy()
y = dg.mean_synch.to_numpy()
ax[0].scatter(x, y, s=10, color='black')

a, b = np.polyfit(x, y, 1)
x = np.array(x)

idx = np.argsort(x)
ax[0].plot(
    x[idx],
    (a*x + b)[idx],
    'r-', 
    linewidth=3)

slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\nP = {p_value:.1e}"
ax[0].text(0.95, 0.05, textstr, transform=ax[0].transAxes,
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
    ax=ax[0])

# 
# Metastability 
x = dg.k.to_numpy()
y = dg.metastability.to_numpy()

ax[1].scatter(x, y, s=10, color='black')


# regression line : 
a, b = np.polyfit(x, y, 1)
x = np.array(x)

idx = np.argsort(x)
ax[1].plot(
    x[idx],
    (a*x + b)[idx],
    'b-', 
    linewidth=3)

slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\np = {p_value:.1e}"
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

# ax[1].collections[-1].set_alpha(0.2)
# ax[1].collections[-1].set_facecolor("red")

# plt.show()

# 
# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.18 , 1, "B", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')



# style 
fontsize = 13

csfont = {'fontname':'serif'}


ax[0].set_ylabel("Mean Synchronization", fontsize=fontsize,labelpad = 10, **csfont)
ax[1].set_ylabel("Metastability", fontsize=fontsize, labelpad = 10, **csfont)

ax[1].set_xlabel("Global Coupling", fontsize=fontsize, labelpad = 10, **csfont)


# %% 

# new plot 


col_ci = '#6B5B95'
col_ci = 'darkgreen'


fig, ax = plt.subplots(2,1, figsize=(5,9))
fig.subplots_adjust(hspace=0.15)


# Synchronization
x = dg.k.to_numpy()
y = dg.mean_synch.to_numpy()
ax[0].scatter(x, y, s=10, color='black')

a, b = np.polyfit(x, y, 1)
x = np.array(x)

idx = np.argsort(x)
# ax[0].plot(
#     x[idx],
#     (a*x + b)[idx],
#     col_ci, 
#     linewidth=3)

slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\nP = {p_value:.1e}"
ax[0].text(0.95, 0.05, textstr, transform=ax[0].transAxes,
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
#     ax=ax[0])

# grid 
ax[0].grid(True, color='white', alpha=0.9)
ax[0].set_facecolor("#EAEAEA")
ax[0].set_facecolor("#EAF4FA")


sns.regplot(x=x,
            y=y, 
            ci=95, 
            ax=ax[0],
            color=col_ci,
            scatter_kws={"s": 25}
            )

fontsize = 13
csfont = {'fontname':'Helvetica'}

ax[1].set_xlabel("Global Coupling", fontsize=fontsize, labelpad = 10, **csfont)
ax[1].set_ylabel("Mean Synchronization", fontsize=fontsize,labelpad = 10, **csfont)





# 
# Metastability 
x = dg.k.to_numpy()
y = dg.metastability.to_numpy()



ax[1].scatter(x, y, s=10, color='black')


# regression line : 
a, b = np.polyfit(x, y, 1)
x = np.array(x)

idx = np.argsort(x)
# ax[1].plot(
#     x[idx],
#     (a*x + b)[idx],
#     'b-', 
#     linewidth=3)

slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\np = {p_value:.1e}"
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
#         "linewidth":3},green
#     ax=ax[1]
# )

# ax[1].collections[-1].set_alpha(0.2)
# ax[1].collections[-1].set_facecolor("red")

# plt.show()


# style 
fontsize = 13

csfont = {'fontname':'Helvetica'}


ax[0].set_ylabel("Mean Synchronization", fontsize=fontsize,labelpad = 10, **csfont)
ax[1].set_ylabel("Metastability", fontsize=fontsize, labelpad = 10, **csfont)

ax[1].set_xlabel("Global Coupling", fontsize=fontsize, labelpad = 10, **csfont)


# grid 
ax[1].grid(True, color='white', alpha=0.9)
ax[1].set_facecolor("#EAEAEA")
ax[1].set_facecolor("#EAF4FA")


sns.regplot(
    x=x,
    y=y,
    ci=95,
    ax=ax[1],
    color=col_ci,
    scatter_kws={"s": 25}
)

fontsize = 13
csfont = {'fontname':'Helvetica'}

ax[1].set_xlabel("Global Coupling", fontsize=fontsize, labelpad = 10, **csfont)
ax[1].set_ylabel("Metastability", fontsize=fontsize,labelpad = 10, **csfont)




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
    ylabel_x, 0.95, "b",
    transform=ax[0].transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)


fig.savefig(
    FIG_DIR + '/CM5/imgB.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)




fig.show()


# %% 

# gg coupling 


# %%% 
simulation_name = "gg-linspace-69plus+"
simulation_dir = "simulation_results/" + simulation_name 

directory = simulation_dir + '/simulated_signals'

# Load parameters 
# filename = simulation_dir + '/k_parameters.npy'
# k_parameters = np.load(filename)

filename = simulation_dir + '/seed_values.npy'
seed_values = np.load(filename)

filename = simulation_dir + '/ratio_values.npy'
ratio_values = np.load(filename)

# %% 

# Compute global synch and metastability
columns = ['seed', 'ratio', 'mean_synch', 'metastability']

dg = pd.DataFrame(columns=columns)
# %% 

dg['mean_synch'] = 0
dg['metastability'] = 0

# %% 

#for index, row in dg.iterrows():
# for k in k_parameters: 
for seed in seed_values:
    # for k in k_parameters:
    for ratio in ratio_values:


        print(len(dg))
    
        
        #seed = int(dg.iloc[index].seed)
        #k = dg.iloc[index].k
        
        # filename = directory + '/simulated_bold_seed_' + str(seed) + '_k_' + str(k) + '.npy'
        filename = directory + '/simulated_bold_seed_' + str(seed) + '_ratio_' + str(ratio) + '.npy'
        # filename = directory + '/simulated_bold_k_' + str(k) + '_ratio_' + str(ratio) + '.npy'

        signal = np.load(filename)
    
        signal = signal[:, 50:-50]
        a = Phase_new(signal, [0.02, 0.1])
        b = phase_coherence(a)
        kop=b[50:-50]
        mean_synch = kop.mean()
        metastability = kop.std()
        
        
        # new_row = [seed,k, mean_synch, metastability]    
        new_row = [seed,ratio, mean_synch, metastability]    
        # new_row = [k,ratio, mean_synch, metastability]    


        dg.loc[len(dg)] = new_row
        
        

        
        #dg.loc[index, 'mean_synch'] = mean_synch
        #dg.loc[index, 'metastability'] = metastability


# %% 

result = dg.groupby('ratio').agg({
    'mean_synch': ['mean', 'std'],
    'metastability': ['mean', 'std']
}).round(4)  # Round to 4 decimal places for readability

print(result)



# %% 

fig, ax = plt.subplots(2,1, figsize=(5,9))
fig.subplots_adjust(hspace=0.15)


# Synchronization
x = dg.ratio.to_numpy()
y = dg.mean_synch.to_numpy()
ax[0].scatter(x, y, s=10, color='black')

a, b = np.polyfit(x, y, 1)
x = np.array(x)

idx = np.argsort(x)
ax[0].plot(
    x[idx],
    (a*x + b)[idx],
    'r-', 
    linewidth=3)

slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\nP = {p_value:.3f}"
ax[0].text(0.95, 0.05, textstr, transform=ax[0].transAxes,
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
    ax=ax[0]
)

# 
# Metastability 
x = dg.ratio.to_numpy()
y = dg.metastability.to_numpy()

ax[1].scatter(x, y, s=10, color='black')


# regression line : 
a, b = np.polyfit(x, y, 1)
x = np.array(x)

idx = np.argsort(x)
ax[1].plot(
    x[idx],
    (a*x + b)[idx],
    'b-', 
    linewidth=3)

slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\np = {p_value:.1e}"
ax[1].text(0.95, 0.05, textstr, transform=ax[1].transAxes,
           fontsize=12, verticalalignment='bottom',  # align to bottom
           horizontalalignment='right',             # align to left
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


# annotation 

# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.18 , 1, "C", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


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


ax[0].set_ylabel("Mean Synchronization", fontsize=fontsize,labelpad = 10, **csfont)
ax[1].set_ylabel("Metastability", fontsize=fontsize, labelpad = 10, **csfont)

ax[1].set_xlabel("Gyri-to-gyri Coupling", fontsize=fontsize, labelpad = 10, **csfont)



fig.show()

# %% 

# new plot 

col_ci = '#6B5B95'
col_ci = 'darkgreen'



fig, ax = plt.subplots(2,1, figsize=(5,9))
fig.subplots_adjust(hspace=0.15)


# Synchronization
x = dg.ratio.to_numpy()
y = dg.mean_synch.to_numpy()
ax[0].scatter(x, y, s=10, color='black')

a, b = np.polyfit(x, y, 1)
x = np.array(x)

idx = np.argsort(x)
# ax[0].plot(
#     x[idx],
#     (a*x + b)[idx],
#     'r-', 
#     linewidth=3)

slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\nP = {p_value:.3f}"
ax[0].text(0.95, 0.05, textstr, transform=ax[0].transAxes,
           fontsize=12, verticalalignment='bottom',  # align to bottom
           horizontalalignment='right',             # align to left
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))


# grid 
ax[0].grid(True, color='white', alpha=0.9)
ax[0].set_facecolor("#EAEAEA")
ax[0].set_facecolor("#EAF4FA")


sns.regplot(x=x,
            y=y, 
            ci=95, 
            ax=ax[0],
            color=col_ci,
            scatter_kws={"s": 25}
            )

fontsize = 13
csfont = {'fontname':'Helvetica'}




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
# Metastability 
x = dg.ratio.to_numpy()
y = dg.metastability.to_numpy()

ax[1].scatter(x, y, s=10, color='black')


# regression line : 
a, b = np.polyfit(x, y, 1)
x = np.array(x)

idx = np.argsort(x)
# ax[1].plot(
#     x[idx],
#     (a*x + b)[idx],
#     'b-', 
#     linewidth=3)

slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\np = {p_value:.1e}"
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
# style 
fontsize = 13

csfont = {'fontname':'Helvetica'}


ax[0].set_ylabel("Mean Synchronization", fontsize=fontsize,labelpad = 10, **csfont)
ax[1].set_ylabel("Metastability", fontsize=fontsize, labelpad = 10, **csfont)

ax[1].set_xlabel("Gyri-to-gyri Coupling", fontsize=fontsize, labelpad = 10, **csfont)




# grid 
ax[1].grid(True, color='white', alpha=0.9)
ax[1].set_facecolor("#EAEAEA")
ax[1].set_facecolor("#EAF4FA")


sns.regplot(x=x,
            y=y, 
            ci=95, 
            ax=ax[1],
            color=col_ci,
            scatter_kws={"s": 25}
            )

fontsize = 13
csfont = {'fontname':'Helvetica'}

ax[1].set_xlabel("Gyri-to-gyri Coupling", fontsize=fontsize, labelpad = 10, **csfont)
ax[1].set_ylabel("Metastability", fontsize=fontsize,labelpad = 10, **csfont)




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
    ylabel_x, 0.95, "c",
    transform=ax[0].transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.show()


fig.savefig(
    FIG_DIR + '/CM5/imgC.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)


# %% 

# Add FT vs PT 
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

columns = ['condition', 'sub', 'mean_synch', 'metastability']
dg = pd.DataFrame(columns = columns)

# Compute graph theoric measures : 
   
for condition in range(2): 
    for sub in range(69): 
        print(f"condition: {condition}, sub: {sub}")
        
#        FC = FC_FT[sub]
     #   FC = FCs[condition, sub]
    #    np.fill_diagonal(FC, 0)
    
        signal = BOLD_signal[condition,sub]
        
        signal = signal[:, 50:-50]
        a = Phase_new(signal, [0.02, 0.1])
        b = phase_coherence(a)
        kop=b[50:-50]
        mean_synch = kop.mean()
        metastability = kop.std()
        
        
        new_row = [condition, sub, mean_synch, metastability]    


        dg.loc[len(dg)] = new_row
        
        


 
# %% 


fig, ax = plt.subplots(2,1, figsize=(3.5,9))

# FT vs PT new plot 
mask = dg['condition'] == 0
x = dg[mask].mean_synch
mask = dg['condition'] == 1
y =  dg[mask].mean_synch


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
ax[0].set_ylabel(r'Mean Synchronization',fontsize = fontsize, labelpad = 6, **csfont)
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

# metastability : 
    
mask = dg['condition'] == 0
x = dg[mask].metastability
mask = dg['condition'] == 1
y =  dg[mask].metastability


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
ax[1].set_ylabel(r'Metastability',fontsize = fontsize, labelpad = 6, **csfont)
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
ax[0].text(y_label_x - 0.18 , 1, "A", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


fig.show()

# %% 

# new plot 


# new violin plot 

col_FT = '#006D77'
col_FT = '#0072B2'
col_PT = '#D95F9F'
col_PT = '#CB181D'

fig, ax = plt.subplots(2,1, figsize=(3.5,9))

# FT vs PT new plot 
mask = dg['condition'] == 0
x = dg[mask].mean_synch
mask = dg['condition'] == 1
y =  dg[mask].mean_synch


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
    ax=ax[0]
)

#
ax[0].set_xlim(-0.5, 1.5)

sns.stripplot(
    x=group,
    y=data,
    color='#404040',
    size=5,
    alpha=0.6,
    jitter=0.15,
    ax=ax[0]
)
# 

# format
ax[0].grid(True, color='white', alpha=0.9)
ax[0].set_facecolor("#EAEAEA")
ax[0].set_facecolor("#EAF4FA")

fontsize = 13
csfont = {'fontname':'Helvetica'}
ax[0].set_ylabel("Mean Synchronization", fontsize=fontsize,labelpad = 10, **csfont)

#

# get violin top 
from matplotlib.collections import PolyCollection

violins = [
    collection for collection in ax[0].collections
    if isinstance(collection, PolyCollection)
]

y_tips = []
for violin in violins:
    vertices = violin.get_paths()[0].vertices
    y_tip = vertices[:, 1].max()
    y_tips.append(y_tip)

pos = max(y_tips)
    


pos = pos * 1.005

ax[0].plot([0, 1], [pos, pos], color='black', lw=0.6)

# Statistical Significance 
X = data
x1, x2 = 1, 1.95
p_value = ttest_ind(x, y, alternative='greater')[1]


#


ax[0].text(
    0.5, pos * (1+0.002),
    f"p = {p_value:.4f}",
    ha="center",
    va="bottom",
    fontsize=10,
    **csfont
)

ax[0].set_ylim(top=pos*1.015)

# metastability : 
    
mask = dg['condition'] == 0
x = dg[mask].metastability
mask = dg['condition'] == 1
y =  dg[mask].metastability


data = np.stack((x, y), axis=1)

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
    ax=ax[1]
)

#
ax[1].set_xlim(-0.5, 1.5)

sns.stripplot(
    x=group,
    y=data,
    color='#404040',
    size=5,
    alpha=0.6,
    jitter=0.15,
    ax=ax[1]
)
# 

# format
ax[1].grid(True, color='white', alpha=0.9)
ax[1].set_facecolor("#EAEAEA")
ax[1].set_facecolor("#EAF4FA")

fontsize = 13
csfont = {'fontname':'Helvetica'}
ax[1].set_ylabel("Mean Synchronization", fontsize=fontsize,labelpad = 10, **csfont)

#

# get violin top 
from matplotlib.collections import PolyCollection

violins = [
    collection for collection in ax[1].collections
    if isinstance(collection, PolyCollection)
]

y_tips = []
for violin in violins:
    vertices = violin.get_paths()[0].vertices
    y_tip = vertices[:, 1].max()
    y_tips.append(y_tip)

pos = max(y_tips)
    


pos = pos * 1.03

ax[1].plot([0, 1], [pos, pos], color='black', lw=0.6)


# Statistical Significance 
X = data
x1, x2 = 1, 1.95
p_value = ttest_ind(x, y, alternative='greater')[1]


ax[1].text(
    0.5, pos * (1+0.01),
    f"p = {p_value:.4f}",
    ha="center",
    va="bottom",
    fontsize=10,
    **csfont
)

ax[1].set_ylim(top=pos*1.1)

# Annotation 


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
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    FIG_DIR + '/CM5/imgA.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)



# %% 





os.chdir(FIG_DIR + '/fig2')

from PIL import Image

# Open saved images
img1 = Image.open("img1.png")
img2 = Image.open("img2.png")
img3 = Image.open("img3.png")

# Stack vertically

height = max(img1.height, img2.height, img3.height)
width = img1.width + img2.width + img3.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (img1.width + img2.width,0))


new_img.save("stacked_image.png")
new_img.show()

# %% 

os.chdir(FIG_DIR + '/test5')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgB.png")
img3 = Image.open("imgC.png")


# Stack vertically

height = max(img1.height, img2.height, img3.height)
width = img1.width + img2.width + img3.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (img1.width + img2.width,0))


new_img.save("stacked_image.png")
new_img.show()


# %% 

os.chdir(FIG_DIR + '/CM5')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.tiff")
img2 = Image.open("imgB.tiff")
img3 = Image.open("imgC.tiff")


# Stack vertically

height = max(img1.height, img2.height, img3.height)
width = img1.width + img2.width + img3.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (img1.width + img2.width,0))


new_img.save("stacked_image.png")
new_img.show()

new_img.save(
    "stacked_image.tiff",
    format="TIFF",
    compression="tiff_lzw",
    dpi=(600, 600)
)


# %% 

os.chdir(FIG_DIR + '/test5')

from PIL import Image

# Open saved images
img1 = Image.open("stacked_image.png")
img2 = Image.open("KxGG(synch).png")

# Stack vertically

# Stack vertically

height =img1.height+ img2.height

width = img1.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (int((img1.width - img2.width)/2) ,img1.height))





new_img.save("hhhhh.png")
new_img.show()


# %% 

os.chdir(FIG_DIR + '/CM5')

from PIL import Image

# Open saved images
img1 = Image.open("stacked_image.tiff")
img2 = Image.open("KxGG(synch).tiff")

# Stack vertically

# Stack vertically

height =img1.height+ img2.height

width = img1.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (int((img1.width - img2.width)/2) ,img1.height))



new_img.save(
    "hhhhh.tiff",
    format="TIFF",
    compression="tiff_lzw",
    dpi=(600, 600)
)


new_img.show()

