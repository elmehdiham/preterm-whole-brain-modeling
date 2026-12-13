#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar 27 16:38:07 2026

@author: mahdi
"""

# %% 

# Import necessary modules 

import numpy as np
from scipy.io import loadmat
import mat73
import pandas as pd
import matplotlib.pyplot as plt

import dynfc
from sklearn.cluster import KMeans
from itertools import groupby
from collections import defaultdict
from collections import Counter 
from scipy import stats

from itertools import product
from scipy.stats import linregress
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score

from scipy.stats import ttest_ind
import seaborn as sns
from Utilities import StatisticalSignificance as stsg
from matplotlib.patches import Circle

from sklearn.linear_model import LinearRegression


# %% 

# LeiDA for FT vs PT 


# %% 
# Import metadata of subjects  

df_term = pd.read_csv('/home/mahdi/PhD/preterm_gyri_sucli/matched-term-subjects.csv')
df_preterm = pd.read_csv('/home/mahdi/PhD/preterm_gyri_sucli/matched-preterm-subjects.csv')



# %% 
# Import FCs and BOLD signals 

FC_FT = np.zeros((69, 64, 64))
FC_PT = np.zeros((69, 64, 64))

BOLD_signal_FT = np.zeros((69, 64, 2300))
BOLD_signal_PT = np.zeros((69, 64, 2300))

for index, row in df_term.iloc[:69].iterrows():

    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load FC 
    directory ='/home/mahdi/PhD/Data/1/fc/term-born-term-scan'
    filename = directory + '/' + sub + '_fc.mat'
    FC_FT[index] = loadmat(filename)['fc']

    # Load BOLD signal 
    directory ='/media/mahdi/drive2/mahdi/C/mean_signals2'
    filename = directory + '/' + sub + '_mean_signal.mat'
    BOLD_signal_FT[index] = loadmat(filename)['mean_signal']
    
for index, row in df_preterm.iloc[:69].iterrows():
    
    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load FC 
    directory ='/home/mahdi/PhD/Data/1/fc/preterm-born-term-scan'
    filename = directory + '/' + sub + '_fc.mat'
    FC_PT[index] = loadmat(filename)['fc']

    # Load BOLD signal 
    directory ='/media/mahdi/drive2/mahdi/C/mean_signals2'
    filename = directory + '/' + sub + '_mean_signal.mat'
    BOLD_signal_PT[index] = loadmat(filename)['mean_signal']
    
# Averaging of FCs and BOLD signals 

FC_avg_FT = np.mean(FC_FT, axis =0)
FC_avg_PT = np.mean(FC_PT, axis =0)
BOLD_avg_FT = np.mean(BOLD_signal_FT, axis=0)
BOLD_avg_PT = np.mean(BOLD_signal_PT, axis=0)


# %% 

X = np.zeros((2266, 64, 69*2))


# %% 

X = np.transpose(np.vstack((BOLD_signal_FT, BOLD_signal_PT)))


# %% 

a = dynfc.run_multiPatLEiDA(X, delt= 0.392, flp=0.02, fhi=0.1, k=4)

# %% 

B = np.zeros((2280 * 69 *  2, 64))

for sub in range(69*2):
    
    B[2280*sub:2280*(sub+1)] = a[2][:,:,sub]

# %% 


# %% 

ch_scores = []
db_scores = []

for k in range(2, 20):
    km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(B)
    ch_scores.append(calinski_harabasz_score(B, km.labels_))
    db_scores.append(davies_bouldin_score(B, km.labels_))
    
# %% 

fig, (ax1, ax2) = plt.subplots(1,2, figsize=(15,5))

ax1.plot(range(2, 20), ch_scores, 'k*-')
ax2.plot(range(2, 20), db_scores, 'k*-')

ax1.axvline(x=5, color='red', linestyle='--', linewidth = 3)
ax2.axvline(x=5, color='red', linestyle='--', linewidth = 3)


ax1.set_xticks(list(range(2, 20)))
ax2.set_xticks(list(range(2, 20)))

csfont = {'fontname':'serif'}

fontsize = 15


ax1.set_xlabel('# of clusters' , fontsize = fontsize, **csfont)
ax2.set_xlabel('# of clusters',  fontsize = fontsize, **csfont)
ax1.set_ylabel('ch scores' ,fontsize = fontsize, **csfont)
ax2.set_ylabel('db scores' ,fontsize = fontsize, **csfont)

ax1.set_title('Calinski-Harabasz', fontsize = fontsize, **csfont) 
ax2.set_title('Davies-Bouldin', fontsize = fontsize, **csfont)



# %% 


# %% 



# kmeans = KMeans(n_clusters=6, random_state=None, n_init='auto').fit(B)
kmeans = KMeans(n_clusters=5, n_init=50, random_state=0).fit(B)
labels = kmeans.labels_
centers = kmeans.cluster_centers_

# %% 


# %% 
rank = [1, 3, 2, 0, 4]

# rank = [0,1,2,3,4,5]
#rank = [4, 1, 0, 5, 3, 2]
state_name = ['Glb st 1','Glb st2','Glb st3', 'Occ. st', 'FP. st' ]

# Plot the eigenvectors : 

fig, ax = plt.subplots(5, figsize=(12.5,25))
fig.subplots_adjust(hspace=0.1)


csfont = {'fontname':'serif'}
fontsize = 13



for i in range(5):
    
    # normalization
    V1 = centers[rank[i]]
    V1_scaled = V1 / np.max(np.abs(V1))
    
    colors = np.where(V1_scaled > 0, 'orange', 'black') 
    
    ax[i].bar(range(64), V1_scaled, color=colors)
    ax[i].set_ylim([-1.1,+1.1])
    ax[i].set_ylabel(f"{state_name[i]}", fontsize=20, **csfont)
    

ax[0].set_title("LeiDA Vectors", size=30,**csfont)
    
ax[-1].set_xlabel("ROIs", fontsize=20, **csfont)

# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.1 , 1, "A", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


# %% 

# Calculate the meanDT for all subjects 

columns = ['condition', 'sub', 'meanDT_0', 'meanDT_1', 'meanDT_2', 'meanDT_3', 'meanDT_4']
df_meanDT = pd.DataFrame(columns=columns)

# Calculate the FO for all subjects 

columns = ['condition', 'sub','FO_0', 'FO_1', 'FO_2', 'FO_3', 'FO_4']
df_FO = pd.DataFrame(columns=columns)

for condition in [0,1]: 
    for sub in range(0,69):
    
    # mean Dwell time 
    
        SUB = condition * 69 + sub
    
        dwell_times = [(cluster, len(list(group))) for cluster, group in groupby(labels[2280*SUB:2280*(SUB+1)])]
        
        df = pd.DataFrame(dwell_times, columns=['cluster', 'dwell_time'])
        cluster_stats = df.groupby('cluster')['dwell_time'].agg(['mean', 'median', 'std', 'count'])
        
        
        meanDT = {i: 0 for i in range(5)}
    
        for ind in cluster_stats.index: 
            meanDT[ind] = cluster_stats['mean'][ind]
        
        
        #new_row = list(cluster_stats['mean'])
        new_row = [condition, sub, meanDT[0], meanDT[1], meanDT[2],
                   meanDT[3], meanDT[4]]
        
        
        df_meanDT.loc[len(df_meanDT)] = new_row
    
    
    # FO 
    
        cluster_counts = Counter(labels[2246*SUB:2246*(SUB+1)])
        # Total number of data points
        total_time = len(labels[2246*SUB:2246*(SUB+1)])
        
        # Fractional occupancy = (time in cluster) / (total time)
        frac_occupancy = {cluster: count / total_time for cluster, count in cluster_counts.items()}
        #    print("Fractional Occupancy:")
        #    print(frac_occupancy)
       
        #new_row = list(frac_occupancy.values())
        
        FO = {i: 0 for i in range(5)}
    
        for ind in frac_occupancy.keys(): 
            FO[ind] = frac_occupancy[ind]
        
        
        new_row = [condition, sub, FO[0], FO[1], FO[2],
               FO[3], FO[4]]
    
            
        df_FO.loc[len(df_FO)] = new_row

# %% 

# Stats mean DT

for state in range(5):
    mask = df_meanDT.condition == 0.0
    x = df_meanDT[mask].iloc[:, 2+state]
    
    mask = df_meanDT.condition == 1.0
    y = df_meanDT[mask].iloc[:, 2+state]
    
    p = ttest_ind(x,y, alternative='greater')[1]
    print(state, p)

# %% 

# Stats mean FO

for state in range(5):
    mask = df_meanDT.condition == 0.0
    x = df_FO[mask].iloc[:, 2+state]
    
    mask = df_meanDT.condition == 1.0
    y = df_FO[mask].iloc[:, 2+state]
    
    p = ttest_ind(x,y, alternative='greater')[1]
    print(state, p)
    
    
# %% 


#  plottting  mean DT

fig, ax = plt.subplots(5,1, figsize=(5,25))
fig.subplots_adjust(hspace=0.1)

for axis in range(5):

    state = rank[axis]    
    # FT vs PT new plot 
    mask = df_meanDT.condition == 0.0
    x = df_meanDT[mask].iloc[:, 2+state]
    
    mask = df_meanDT.condition == 1.0
    y = df_meanDT[mask].iloc[:, 2+state]
    
    
    data = np.stack((x, y), axis=1)
    
    # Boxplot parameters: 
    widths=0.5
    labels = ['FT', 'PT']
    boxprops = dict(linestyle='--', linewidth=1, alpha=0.5)
    
    bp = ax[axis].boxplot(x=data, widths=widths, patch_artist=True, labels=labels,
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
    
    sns.stripplot(y=data[:,0], x=1, ax=ax[axis], legend=False, native_scale=True, color='b', alpha=0.7)
    sns.stripplot(y=data[:,1], x=2, ax=ax[axis], legend=False, native_scale=True, color='r')
    
    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)
    
    # ylabels and xlabel 
    
    csfont = {'fontname':'serif'}
    
    fontsize = 13
    
    # Add title and labels :
    #ax.set_xlabel(fontsize = fontsize, labelpad = 10, **csfont)
    ax[axis].set_xticklabels(labels = labels, fontsize= 10, **csfont)
    labels = ax[axis].get_yticklabels()
    ax[axis].set_yticklabels(labels = labels, fontsize= 10, **csfont)
    
    #
    # Statistical Significance 
    X = data
    
    
    x1, x2 = 1, 1.95
    p_value = ttest_ind(data[:, 0], data[:, 1], alternative='greater')[1]
    # if tukey.reject[0]:
    text = stsg.stat_significance_text(p_value)
    stsg.stat_significance_plot(X, x1, x2, text, ax=ax[axis], pos=-0.5)
    
    
ax[0].set_title("mean DT", size=30, **csfont)    
    
    
# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.1 , 1, "C", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


fig.show()

# %% 

# %% 

#  plottting 

fig, ax = plt.subplots(5,1, figsize=(5,25))
fig.subplots_adjust(hspace=0.1)

for axis in range(5):

    state=rank[axis]
    # FT vs PT new plot 
    mask = df_meanDT.condition == 0.0
    x = df_FO[mask].iloc[:, 2+state]
    
    mask = df_meanDT.condition == 1.0
    y = df_FO[mask].iloc[:, 2+state]
    
    
    data = np.stack((x, y), axis=1)
    
    # Boxplot parameters: 
    widths=0.5


    labels = ['FT', 'PT']
    boxprops = dict(linestyle='--', linewidth=1, alpha=0.5)
    
    bp = ax[axis].boxplot(x=data, widths=widths, patch_artist=True, labels=labels,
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
    
    sns.stripplot(y=data[:,0], x=1, ax=ax[axis], legend=False, native_scale=True, color='b', alpha=0.7)
    sns.stripplot(y=data[:,1], x=2, ax=ax[axis], legend=False, native_scale=True, color='r')
    
    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)
    
    # ylabels and xlabel 
    
    csfont = {'fontname':'serif'}
    
    fontsize = 13
    
    # Add title and labels :
    #ax.set_xlabel(fontsize = fontsize, labelpad = 10, **csfont)
    ax[axis].set_xticklabels(labels = labels, fontsize= 10, **csfont)
    labels = ax[axis].get_yticklabels()
    ax[axis].set_yticklabels(labels = labels, fontsize= 10, **csfont)
    
    #
    # Statistical Significance 
    X = data
    
    
    x1, x2 = 1, 1.95
    p_value = ttest_ind(data[:, 0], data[:, 1], alternative='greater')[1]
    # if tukey.reject[0]:
    text = stsg.stat_significance_text(p_value)
    if p_value < 0.05 :
        text = stsg.stat_significance_text(p_value)
        stsg.stat_significance_plot(X, x1, x2, text, ax=ax[axis], pos=-0.5)
    
        
    if p_value > 0.95 : 
        p_value = ttest_ind(data[:, 1], data[:, 0], alternative='greater')[1]
        text = stsg.stat_significance_text(p_value)
        stsg.stat_significance_plot(X, x1, x2, text, ax=ax[axis], pos=-0.5)
    
    
    
    

ax[0].set_title("mean FO", size=30, **csfont)    

# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.1 , 1, "D", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')

fig.show()

# %% 

# new plot [Leida Vectors]

rank = [1, 3, 2, 0, 4]

# rank = [0,1,2,3,4,5]
#rank = [4, 1, 0, 5, 3, 2]
state_name = ['Global state 1','Global state 2','Global state 3', 'Occipital state', 'Frontoparietal state' ]

# Plot the eigenvectors : 

fig, ax = plt.subplots(5, figsize=(12.5,25))
fig.subplots_adjust(hspace=0.2)


csfont = {'fontname':'Helvetica'}
fontsize = 13



for i in range(5):
    
    # normalization
    V1 = centers[rank[i]]
    V1_scaled = V1 / np.max(np.abs(V1))
    
    colors = np.where(V1_scaled > 0, 'orange', 'black') 
    
    ax[i].bar(range(64), V1_scaled, color=colors)
    ax[i].set_ylim([-1.1,+1.1])
    ax[i].set_ylabel(f"{state_name[i]}", fontsize=25, **csfont)
    
    
    #     # format
    ax[i].grid(True, color='white', alpha=0.9)
    ax[i].set_facecolor("#EAF4FA")
    
    # Add title and labels :
    labels = ax[i].get_xticklabels()
    
    
    ax[i].set_xticklabels(labels = labels, fontsize= 15, **csfont)
    
    ax[i].set_xticks(range(0,64,3))
    ax[i].set_xticklabels(range(0,64,3), fontsize=15,rotation=0, **csfont)
    
    # labels = ax[i].get_yticklabels()
    # ax[i].set_yticklabels(labels = labels, fontsize= 15, **csfont)

    labels = ax[i].get_yticklabels()[::2]
    ax[i].set_yticks(ax[i].get_yticks()[::2])
    ax[i].set_yticklabels(labels = labels, fontsize= 15, **csfont)


ax[0].set_title("LeiDA Vectors", size=30,pad= 25, **csfont)
    
ax[-1].set_xlabel("Regions of Interest (ROIs)", fontsize=25,labelpad = 13, **csfont)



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
    ylabel_x , 1.05, "a",
    transform=ax[0].transAxes,
    fontsize=40,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)


fig.savefig(
    "/home/mahdi/Desktop/figs/CM7/imgA.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)



# %% 

# new plot [meanDT]
    
fig, ax = plt.subplots(5,1, figsize=(5,25))
fig.subplots_adjust(hspace=0.1)

for axis in range(5):    # format
    ax[axis].grid(True, color='white', alpha=0.9)
    ax[axis].set_facecolor("#EAF4FA")


    state = rank[axis]    
    # FT vs PT new plot 
    mask = df_meanDT.condition == 0.0
    x = df_meanDT[mask].iloc[:, 2+state]
    
    mask = df_meanDT.condition == 1.0
    y = df_meanDT[mask].iloc[:, 2+state]
    
    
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
        ax=ax[axis]
    )
    
    #
    ax[axis].set_xlim(-0.5, 1.5)
    
    sns.stripplot(
        x=group,
        y=data,
        color='#404040',
        size=5,
        alpha=0.6,
        jitter=0.15,
        ax=ax[axis]
    )
    
    
    # statistical annotation 
    
    # get violin top 
    from matplotlib.collections import PolyCollection

    violins = [
        collection for collection in ax[axis].collections
        if isinstance(collection, PolyCollection)
    ]

    y_tips = []
    for violin in violins:
        vertices = violin.get_paths()[0].vertices
        y_tip = vertices[:, 1].max()
        y_tips.append(y_tip)

    pos = max(y_tips)
        
        


    pos = pos * 1.03

    ax[axis].plot([0, 1], [pos, pos], color='black', lw=0.6)

    # Statistical Significance 
    x1, x2 = 1, 1.95
    p_value = ttest_ind(x, y, alternative='less')[1]
    text = f"p = {p_value:.4f}"


    if p_value > 0.95 :
        p_value = ttest_ind(x, y, alternative='greater')[1]
        text = f"p = {p_value:.4f}"

    elif p_value >0.05 :
        text = 'ns'
        
    
    ax[axis].text(
        0.5, pos * (1+0.01),
    text,
        ha="center",
        va="bottom",
        fontsize=15,
        **csfont
    )

    ax[axis].set_ylim(top=pos*1.15)

    
    
    # format
    ax[axis].grid(True, color='white', alpha=0.9)
    ax[axis].set_facecolor("#EAF4FA")

    # Add title and labels :
    labels = ax[axis].get_xticklabels()
    ax[axis].set_xticklabels(labels = labels, fontsize= 15, **csfont)
    labels = ax[axis].get_yticklabels()
    ax[axis].set_yticklabels(labels = labels, fontsize= 15, **csfont)
    

ax[0].set_title("mean DT", size=30,pad=25, **csfont)    
    
    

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
    ylabel_x - 0.02, 1.05, "c",
    transform=ax[0].transAxes,
    fontsize=40,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    "/home/mahdi/Desktop/figs/CM7/imgC.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)



# %% 

# new plot [df_meanDT]

fig, ax = plt.subplots(5,1, figsize=(5,25))
fig.subplots_adjust(hspace=0.1)

for axis in range(5):

    state = rank[axis]    
    # FT vs PT new plot 
    mask = df_FO.condition == 0.0
    x = df_FO[mask].iloc[:, 2+state]
    
    mask = df_FO.condition == 1.0
    y = df_FO[mask].iloc[:, 2+state]
    
    
    
    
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
        ax=ax[axis]
    )
    
    #
    ax[axis].set_xlim(-0.5, 1.5)
    
    sns.stripplot(
        x=group,
        y=data,
        color='#404040',
        size=5,
        alpha=0.6,
        jitter=0.15,
        ax=ax[axis]
    )
    
    
    # statistical annotation 
    
    # get violin top 
    from matplotlib.collections import PolyCollection

    violins = [
        collection for collection in ax[axis].collections
        if isinstance(collection, PolyCollection)
    ]

    y_tips = []
    for violin in violins:
        vertices = violin.get_paths()[0].vertices
        y_tip = vertices[:, 1].max()
        y_tips.append(y_tip)

    pos = max(y_tips)
        
        


    pos = pos * 1.03

    ax[axis].plot([0, 1], [pos, pos], color='black', lw=0.6)

    # Statistical Significance 
    x1, x2 = 1, 1.95
    p_value = ttest_ind(x, y, alternative='less')[1]
    text = f"p = {p_value:.4f}"


    if p_value > 0.95 :
        p_value = ttest_ind(x, y, alternative='greater')[1]
        text = f"p = {p_value:.4f}"

    elif p_value >0.05 :
        text = 'ns'
        
    
    ax[axis].text(
        0.5, pos * (1+0.01),
    text,
        ha="center",
        va="bottom",
        fontsize=15,
        **csfont
    )


    ax[axis].set_ylim(top=pos*1.15)

    
    
    # format
    ax[axis].grid(True, color='white', alpha=0.9)
    ax[axis].set_facecolor("#EAF4FA")


    # Add title and labels :
    labels = ax[axis].get_xticklabels()
    ax[axis].set_xticklabels(labels = labels, fontsize= 15, **csfont)
    labels = ax[axis].get_yticklabels()
    ax[axis].set_yticklabels(labels = labels, fontsize= 15, **csfont)



ax[0].set_title("mean FO", size=30,pad=25, **csfont)    
    
    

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
    ylabel_x - 0.02, 1.05, "d",
    transform=ax[0].transAxes,
    fontsize=40,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    "/home/mahdi/Desktop/figs/CM7/imgD.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)



# %%     # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)
    
    # ylabels and xlabel 
    
    csfont = {'fontname':'serif'}
    
    fontsize = 13
    
    # Add title and labels :
    #ax.set_xlabel(fontsize = fontsize, labelpad = 10, **csfont)
    ax[axis].set_xticklabels(labels = labels, fontsize= 10, **csfont)
    labels = ax[axis].get_yticklabels()
    ax[axis].set_yticklabels(labels = labels, fontsize= 10, **csfont)
    
    #
    # Statistical Significance 
    X = data
    
    
    x1, x2 = 1, 1.95
    p_value = ttest_ind(data[:, 0], data[:, 1], alternative='greater')[1]
    # if tukey.reject[0]:
    text = stsg.stat_significance_text(p_value)
    stsg.stat_significance_plot(X, x1, x2, text, ax=ax[axis], pos=-0.5)
    
    
ax[0].set_title("mean DT", size=30, **csfont)    
    
    
# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.1 , 1, "C", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


fig.show()




# %% 

os.chdir('/home/mahdi/Desktop/figs/fig4/')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgB.png")
img3 = Image.open("imgC.png")

# Stack vertically
# 
height = max(img1.height, img2.height, img3.height)
width = img1.width + img2.width + img3.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (img1.width + img2.width,0))


new_img.save("hhh.png")
new_img.show()







# %% 
# Save the centers 
directory =  '/home/mahdi/PhD/whole-brain-modeling/leida-results'
filename = '/centers.npy'
np.save(directory+filename, centers) 

# %% 
directory =  '/home/mahdi/PhD/whole-brain-modeling/leida-results'

filename = '/df_meanDT.csv'
df_meanDT.to_csv(directory+filename, index=False) 

# %% 

directory =  '/home/mahdi/PhD/whole-brain-modeling/leida-results'

filename = '/df_FO.csv'
df_FO.to_csv(directory+filename, index=False) 

# %% 
directory =  '/home/mahdi/PhD/whole-brain-modeling/leida-results'

filename = '/df_FO.csv'

df_F0 = pd.read_csv(directory+filename)

# %% 

directory =  '/home/mahdi/PhD/whole-brain-modeling/leida-results'

filename = '/df_meanDT.csv'

df_meanDT = pd.read_csv(directory+filename)


#%% 

## Delete stuffs 
del a, B, X, BOLD_signal_FT, BOLD_signal_PT


# %% 



#%% 


# %% 
# Leida for global coupling : 

simulation_name = "k-linspace-69plus"
simulation_dir = "simulation_results/" + simulation_name 

directory = simulation_dir + '/simulated_signals'

# Load parameters 

filename = simulation_dir + '/k_parameters.npy'
k_parameters = np.load(filename)

filename = simulation_dir + '/seed_values.npy'
seed_values = np.load(filename)

# %% 

# %% 

X = np.zeros((2266, 64, 69))


# %% 

i = 0

for seed in seed_values:
    for k in k_parameters:
        
        filename = directory + '/simulated_bold_seed_' + str(seed) + '_k_' + str(k) + '.npy'

        signal = np.load(filename)

        X[:, :, i]  = np.transpose(signal)
        i = i + 1 


# %%

a = dynfc.run_multiPatLEiDA(X, delt= 0.392, flp=0.02, fhi=0.1, k=4)

# %% 

B = np.zeros((2246 * 69, 64))

for sub in range(69):
    
    B[2246*sub:2246*(sub+1)] = a[2][:,:,sub]

# %% 

directory =  '/home/mahdi/PhD/whole-brain-modeling/leida-results'
filename = '/centers.npy'
centers = np.load(directory+filename) 



# %% 
kmeans = KMeans(
    n_clusters=5,
    init=centers,   # start at your precomputed centroids
    n_init=1,         # do not re-initialize
    max_iter=1,       # only one iteration (no update of centroids)
    random_state=0
).fit(B)

# %% 
labels = kmeans.labels_
# centers = kmeans.cluster_centers_

# %% 


# %% 


# %% 

states = ['Glb 2', 'Glb  3', 'Glb  1', 'Occ.', 'Temp.-pari. ', ' FP.']

rank = [0,1,2,3,4,5]
#rank = [4, 1, 0, 5, 3, 2]
# rank = [0,3, 1,2,4,5]

# Plot the eigenvectors : 

fig, ax = plt.subplots(6, figsize=(5,10))
for i in range(6):
    
    # normalization
    V1 = centers[rank[i]]
    V1_scaled = V1 / np.max(np.abs(V1))
    
    colors = np.where(V1_scaled > 0, 'red', 'blue') 
    
    ax[i].bar(range(64), V1_scaled, color=colors)
    ax[i].set_ylim([-1.1,1.1])
    ax[i].set_ylabel(f"State {i+1} \n {states[i]}")


    
ax[-1].set_xlabel("ROIs")


# %% 
from scipy.spatial.distance import cdist
X_new = B
distances = cdist(X_new, centers, metric='euclidean')
labels_new = np.argmin(distances, axis=1)


# %% 

tuple_list = list(product(seed_values, k_parameters))

# %% 

labels = labels_new

# %% 

# Calculate the meanDT for all subjects 

columns = ['seed', 'k', 'meanDT_0', 'meanDT_1', 'meanDT_2', 'meanDT_3', 'meanDT_4', 'meanDT_5']
df_meanDT = pd.DataFrame(columns=columns)

# Calculate the FO for all subjects 

columns = ['seed', 'k','FO_0', 'FO_1', 'FO_2', 'FO_3', 'FO_4', 'FO_5']
df_FO = pd.DataFrame(columns=columns)

for sub in range(0,69):

# mean Dwell time 

    dwell_times = [(cluster, len(list(group))) for cluster, group in groupby(labels[2246*sub:2246*(sub+1)])]
    
    df = pd.DataFrame(dwell_times, columns=['cluster', 'dwell_time'])
    cluster_stats = df.groupby('cluster')['dwell_time'].agg(['mean', 'median', 'std', 'count'])
    
    
    meanDT = {i: 0 for i in range(6)}

    for ind in cluster_stats.index: 
        meanDT[ind] = cluster_stats['mean'][ind]
    
    
    #new_row = list(cluster_stats['mean'])
    new_row = [tuple_list[sub][0], tuple_list[sub][1], meanDT[0], meanDT[1], meanDT[2],
               meanDT[3], meanDT[4], meanDT[5]]
    
    
    df_meanDT.loc[len(df_meanDT)] = new_row


# FO 

    cluster_counts = Counter(labels[2246*sub:2246*(sub+1)])
    # Total number of data points
    total_time = len(labels[2246*sub:2246*(sub+1)])
    
    # Fractional occupancy = (time in cluster) / (total time)
    frac_occupancy = {cluster: count / total_time for cluster, count in cluster_counts.items()}
    #    print("Fractional Occupancy:")
    #    print(frac_occupancy)
   
    #new_row = list(frac_occupancy.values())
    
    FO = {i: 0 for i in range(6)}

    for ind in frac_occupancy.keys(): 
        FO[ind] = frac_occupancy[ind]
    
    
    new_row = [tuple_list[sub][0], tuple_list[sub][1], FO[0], FO[1], FO[2],
           FO[3], FO[4], FO[5]]

        
    df_FO.loc[len(df_FO)] = new_row

# %% 

fig, ax = plt.subplots(5,2, figsize=(8,10))
rank = [1, 3, 2, 0, 4]

for i in range(5): 
    
    state = rank[i]
    x = df_meanDT.k
    y = df_meanDT.iloc[:, 2+state]
    # ax[i, 0].plot(x,y)
    ax[i, 0].scatter(x, y, color='black', s=20)
    
    a, b,c = np.polyfit(x, y, 2)
    
    
    x = np.array(x)

    
    idx = np.argsort(x)
    ax[i, 0].plot(
        x[idx],
        (a*x*x + b*x + c)[idx],
        'r-', 
        linewidth=3)
    
    


    
    x = df_FO.k
    y = df_FO.iloc[:, 2+state]
    # ax[i, 1].plot(x,y)
    ax[i, 1].scatter(x, y, color='black', s=20)
    
    a, b,c = np.polyfit(x, y, 2)
    
    
    x = np.array(x)

    
    idx = np.argsort(x)
    ax[i, 1].plot(
        x[idx],
        (a*x*x + b*x + c)[idx],
        'r-', 
        linewidth=3)


ax[0,0].set_title("mean DT")
ax[0,1].set_title("mean FO")


for i in range(5): 
    for j in range(2):
        if qvals[2*i+j] < 0.05:

            value = qvals[2*i + j]

            textstr = f"{value:.3f}" if value >= 0.001 else "<0.001"
            
            ax[i, j].text(0.95, 0.05, textstr, transform=ax[i, j].transAxes,
                       fontsize=12, verticalalignment='bottom',  # align to bottom
                       horizontalalignment='right',             # align to left
                       bbox=dict(boxstyle='round', facecolor='white', alpha=1))
            
ax[-1, 0].set_xlabel("Global Coupling")            
ax[-1, 1].set_xlabel("Global Coupling")            

ax[0,0].set_ylabel("Global State 1 ")            
ax[1,0].set_ylabel("Global State 1 ")          
ax[2,0].set_ylabel("Global State 3 ")         
ax[3,0].set_ylabel("Occip. State ")         
ax[4,0].set_ylabel("FP. State ")          

import matplotlib.ticker as mticker
ax[2,0].yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))


# Get y-label x-position in axes coordinates
y_label_x = ax[0,0].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0,0].text(y_label_x - 0.18 , 1, "A", transform=ax[0,0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


# %% 


stats = []

from statsmodels.stats.anova import anova_lm

p_vals = []

import statsmodels.api as sm

fig, ax = plt.subplots(5,2, figsize=(8,10))
rank = [1, 3, 2, 0, 4]

for i in range(5): 
    
    state = rank[i]
    x = df_meanDT.k
    y = df_meanDT.iloc[:, 2+state]
    # ax[i, 0].plot(x,y)
    


    X_lin = sm.add_constant(x)
    model_lin = sm.OLS(y, X_lin).fit()
    
    # ---- Quadratic model ----
    X_quad = np.column_stack((x, x**2))
    X_quad = sm.add_constant(X_quad)
    model_quad = sm.OLS(y, X_quad).fit()
    # print(model_quad.summary())

 
    F = model_quad.fvalue
    p = model_quad.f_pvalue
    R2 = model_quad.rsquared
    df_model = int(model_quad.df_model)
    df_resid = int(model_quad.df_resid)
    
    anova_results = anova_lm(model_lin, model_quad)
    
    delta_F = anova_results["F"][1]
    delta_p = anova_results["Pr(>F)"][1]
    df_diff = int(anova_results["df_diff"][1])
    df_resid = int(anova_results["df_resid"][1])
    
    beta2 = model_quad.params["x2"]
    p_beta2 = model_quad.pvalues["x2"]
    
    beta1 = model_quad.params["x1"]
    p_beta1 = model_quad.pvalues["x1"]
    
    p_vals.append(delta_p)
    
    stats.append([F, p, R2, delta_F, delta_p, beta2, p_beta2, beta1, p_beta1])

    state = rank[i]
    x = df_FO.k
    y = df_FO.iloc[:, 2+state]
    # ax[i, 0].plot(x,y)
        


    X_lin = sm.add_constant(x)
    model_lin = sm.OLS(y, X_lin).fit()
    
    # ---- Quadratic model ----
    X_quad = np.column_stack((x, x**2))
    X_quad = sm.add_constant(X_quad)
    model_quad = sm.OLS(y, X_quad).fit()
    # print(model_quad.summary())

 
    F = model_quad.fvalue
    p = model_quad.f_pvalue
    R2 = model_quad.rsquared
    df_model = int(model_quad.df_model)
    df_resid = int(model_quad.df_resid)
    
    anova_results = anova_lm(model_lin, model_quad)
    
    delta_F = anova_results["F"][1]
    delta_p = anova_results["Pr(>F)"][1]
    df_diff = int(anova_results["df_diff"][1])
    df_resid = int(anova_results["df_resid"][1])
    
    
    beta2 = model_quad.params["x2"]
    p_beta2 = model_quad.pvalues["x2"]
    
    beta1 = model_quad.params["x1"]
    p_beta1 = model_quad.pvalues["x1"]

    # qvals
    p_vals.append(delta_p)
    
    stats.append([F, p, R2, delta_F, delta_p, beta2, p_beta2, beta1, p_beta1])



reject, qvals, _, _ = multipletests(p_vals, method='fdr_bh')

print(qvals)

# %% 

# Stats 

columns = ['F', 'p', 'R2', 'delta_F', 'delta_p', 'beta2', 'p_beta2', 'beta1', 'p_beta1']
df_NEW = pd.DataFrame(stats, columns=columns)

df_NEW['delta_p'] = qvals.copy()

df_NEW['F'] = df_NEW['F'].round(2)
df_NEW['delta_F'] = df_NEW['delta_F'].round(4)

df_NEW["R2"] = df_NEW["R2"].map(lambda x: f"{x:.2g}")

df_NEW["beta2"] = df_NEW["beta2"].map(lambda x: f"{x:.2g}")
df_NEW["beta1"] = df_NEW["beta1"].map(lambda x: f"{x:.2g}")

# df_NEW["p"] = df_NEW["p"].map(lambda x: f"{x:.1E}")
# df_NEW["delta_p"] = df_NEW["delta_p"].map(lambda x: f"{x:.1E}")
# df_NEW["p_beta2"] = df_NEW["p_beta2"].map(lambda x: f"{x:.1E}")
# df_NEW["p_beta1"] = df_NEW["p_beta1"].map(lambda x: f"{x:.1E}")


df_NEW["p"] = df_NEW["p"].apply(
    lambda x: "< 0.001" if x < 0.001 else f"{np.floor(x * 1000) / 1000:.3f}"
)

df_NEW["delta_p"] = df_NEW["delta_p"].apply(
    lambda x: "< 0.001" if x < 0.001 else f"{np.floor(x * 1000) / 1000:.3f}"
)

df_NEW["p_beta2"] = df_NEW["p_beta2"].apply(
    lambda x: "< 0.001" if x < 0.001 else f"{np.floor(x * 1000) / 1000:.3f}"
)

df_NEW["p_beta1"] = df_NEW["p_beta1"].apply(
    lambda x: "< 0.001" if x < 0.001 else f"{np.floor(x * 1000) / 1000:.3f}"
)


df_selected = df_NEW[reject]

# %% 

df_selected.to_csv('stats-leida-K.csv', index=False)
# formatting
# replace qval
# save csv 


# %% 

df_selected = pd.read_csv('stats-leida-K.csv')


# %% 

# NEW : 

fig, ax = plt.subplots(1,2, figsize=(8,4))
plt.subplots_adjust(wspace=0.3)


csfont = {'fontname':'serif'}
fontsize = 13




rank = [1, 3, 2, 0, 4]

i= 4
    
state = rank[i]
x = df_meanDT.k
y = df_meanDT.iloc[:, 2+state]
# ax[i, 0].plot(x,y)
ax[0].scatter(x, y, color='black', s=20)

a, b,c = np.polyfit(x, y, 2)


x = np.array(x)


idx = np.argsort(x)
ax[0].plot(
    x[idx],
    (a*x*x + b*x + c)[idx],
    'r-', 
    linewidth=3)





x = df_FO.k
y = df_FO.iloc[:, 2+state]
# ax[i, 1].plot(x,y)
ax[1].scatter(x, y, color='black', s=20)

a, b,c = np.polyfit(x, y, 2)


x = np.array(x)


idx = np.argsort(x)
ax[1].plot(
    x[idx],
    (a*x*x + b*x + c)[idx],
    'r-', 
    linewidth=3)



fig.suptitle("FP. State", fontsize = fontsize, **csfont)

for j in range(2):
    if qvals[2*i+j] < 0.05:

        value = qvals[2*i + j]

        textstr = f"{value:.3f}" if value >= 0.001 else "<0.001"
        
        ax[j].text(0.95, 0.05, textstr, transform=ax[j].transAxes,
                   fontsize=12, verticalalignment='bottom',  # align to bottom
                   horizontalalignment='right',             # align to left
                   bbox=dict(boxstyle='round', facecolor='white', alpha=1))
            
ax[0].set_xlabel("Global Coupling", fontsize = fontsize, labelpad = 6, **csfont)            
ax[1].set_xlabel("Global Coupling", fontsize = fontsize, labelpad = 6, **csfont)            

ax[0].set_ylabel("mean DT ", fontsize = fontsize, labelpad = 6, **csfont)    
ax[1].set_ylabel("mean FO ", fontsize = fontsize, labelpad = 6, **csfont)            
        
# ax[1,0].set_ylabel("Global State 1 ")          
# ax[2,0].set_ylabel("Global State 3 ")         
# ax[3,0].set_ylabel("Occip. State ")         
# ax[4,0].set_ylabel("FP. State ")          

import matplotlib.ticker as mticker
ax[0].yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))


# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.18 , 1, "C", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')




# %% 

# new plot [k]

fig, ax= plt.subplots(1,2,figsize=(12,4))
plt.subplots_adjust(wspace=0.3)


csfont = {'fontname':'Helvetica'}
fontsize = 13

rank = [1, 3, 2, 0, 4]

i= 1
    
state = rank[i]
x = df_meanDT.k
y = df_meanDT.iloc[:, 2+state]
# ax[i, 0].plot(x,y)
# ax[0].scatter(x, y, color='black', s=20)

a, b,c = np.polyfit(x, y, 2)


# x = np.array(x)


# idx = np.argsort(x)
# ax[0].plot(
#     x[idx],
#     (a*x*x + b*x + c)[idx],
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



# mean FO 
x = df_FO.k
y = df_FO.iloc[:, 2+state]
# ax[i, 1].plot(x,y)
# ax[1].scatter(x, y, color='black', s=20)

a, b,c = np.polyfit(x, y, 2)


x = np.array(x)


# idx = np.argsort(x)
# ax[1].plot(
#     x[idx],
#     (a*x*x + b*x + c)[idx],
#     'r-', 
#     linewidth=3)


sns.regplot(x=x,
            y=y, 
            ci=95, 
            ax=ax[1],
            order=2,
            color=col_ci,
            scatter_kws={"s": 25}
            )




# format 
fig.suptitle("Global State 2", fontsize = 25, y=1.025, **csfont)

for j in range(2):
    if qvals[2*i+j] < 0.05:

        value = qvals[2*i + j]

        textstr = f"{value:.3f}" if value >= 0.001 else "<0.001"
        
        ax[j].text(0.95, 0.05, textstr, transform=ax[j].transAxes,
                   fontsize=15, verticalalignment='bottom',  # align to bottom
                   horizontalalignment='right',             # align to left
                   bbox=dict(boxstyle='round', facecolor='white', alpha=1))
            
ax[0].set_xlabel("Global Coupling", fontsize = 20, labelpad = 10, **csfont)            
ax[1].set_xlabel("Global Coupling", fontsize = 20, labelpad = 10, **csfont)            

ax[0].set_ylabel("mean DT ", fontsize = 20, labelpad = 10, **csfont)    
ax[1].set_ylabel("mean FO ", fontsize = 20, labelpad = 10, **csfont)            
        
# ax[1,0].set_ylabel("Global State 1 ")          
# ax[2,0].set_ylabel("Global State 3 ")         
# ax[3,0].set_ylabel("Occip. State ")         
# ax[4,0].set_ylabel("FP. State ")          

import matplotlib.ticker as mticker
ax[0].yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))


# # Get y-label x-position in axes coordinates
# y_label_x = ax[0].yaxis.get_label().get_position()[0]

# # Add panel label "A" above title, aligned with y-label
# ax[0].text(y_label_x - 0.18 , 1, "C", transform=ax[0].transAxes,
#         fontsize=20, fontweight='bold', va='bottom', ha='center')



# grid 
ax[0].grid(True, color='white', alpha=0.9)
ax[0].set_facecolor("#EAF4FA")
ax[1].grid(True, color='white', alpha=0.9)
ax[1].set_facecolor("#EAF4FA")


# Add title and labels :
labels = ax[0].get_xticklabels()
ax[0].set_xticklabels(labels = labels, fontsize= 15, **csfont)
labels = ax[0].get_yticklabels()
ax[0].set_yticklabels(labels = labels, fontsize= 15, **csfont)

labels = ax[1].get_xticklabels()
ax[1].set_xticklabels(labels = labels, fontsize= 15, **csfont)
labels = ax[1].get_yticklabels()
ax[1].set_yticklabels(labels = labels, fontsize= 15, **csfont)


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
    ylabel_x, 1.05, "b",
    transform=ax[0].transAxes,
    fontsize=30,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    "/home/mahdi/Desktop/figs/CM8/imgB.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)


# %% 

os.chdir('/home/mahdi/Desktop/figs/fig5/')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgB.png")

# Stack vertically
# 
height = max(img1.height, img2.height)
width = img1.width + img2.width 


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))


new_img.save("hhh.png")
new_img.show()


















# %% 


# %% 
pvals = []

rank = [1, 3, 2, 0, 4]
DT_k = {}

for i in range(5): 
    # x = df_meanDT.ratio
    # y = df_meanDT.iloc[:, 2+i]
    state = rank[i]
    
    mask = df_meanDT.k > 3
    
    x = df_meanDT[mask].k
    y = df_meanDT[mask].iloc[:, 2+state]
    
    X = np.array(x).reshape(-1, 1) 
    Y = np.array(y).reshape(-1, 1)

    model = LinearRegression().fit(X, Y)

    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    pvals.append(p_value)

    # print(f'{slope:.4f}, {p_value:.3f}')
    
    DT_k[i] = {
    'slope': slope,
    'intercept': intercept,
    'r_value': r_value,
    'p_value': p_value
}





# %% 
FO_k = {}
rank = [1, 3, 2, 0, 4]

for i in range(5): 
    # x = df_meanDT.ratio
    # y = df_meanDT.iloc[:, 2+i]
    
    state = rank[i]
    
    x = df_FO.k
    y = df_FO.iloc[:, 2+state]
    
    X = np.array(x).reshape(-1, 1) 
    Y = np.array(y).reshape(-1, 1)

    model = LinearRegression().fit(X, Y)

    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    pvals.append(p_value)

    # print(f'{slope:.4f}, {p_value:.3f}')
    
    FO_k[i] = {
    'slope': slope,
    'intercept': intercept,
    'r_value': r_value,
    'p_value': p_value
}


# %% 

reject, pvals_corr, _, _ = multipletests(pvals, method='fdr_bh')

# %% 
for i in range(5): 
    
    x = df_meanDT.k
    y = df_meanDT.iloc[:, 2+i]
    
    x = x[20:]
    y = y[20:]
    
    plt.plot(x,y)
    
    
    X = np.array(x).reshape(-1, 1) 
    Y = np.array(y).reshape(-1, 1)
    
    model = LinearRegression().fit(X, Y)
    
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    
    print(i, slope, p_value)



# %% 
a, b, c = np.polyfit(x, y, 2)


x = np.array(x)




idx = np.argsort(x)
plt.plot(
    x[idx],
    (a*x*x + b*x + c)[idx],
    'r-', 
    linewidth=3)









# %% 

simulation_name = "gg-linspace-69plus+"
simulation_dir = "simulation_results/" + simulation_name 

directory = simulation_dir + '/simulated_signals'

# Load parameters 

filename = simulation_dir + '/ratio_values.npy'
ratio_values = np.load(filename)


filename = simulation_dir + '/seed_values.npy'
seed_values = np.load(filename)

# %% 

X = np.zeros((2266, 64, 69))


# %% 

i = 0

for seed in seed_values:
    for ratio in ratio_values:
        
        filename = directory + '/simulated_bold_seed_' + str(seed) + '_ratio_' + str(ratio) + '.npy'

        signal = np.load(filename)

        X[:, :, i]  = np.transpose(signal)
        i = i + 1 


# %%

a = dynfc.run_multiPatLEiDA(X, delt= 0.392, flp=0.02, fhi=0.1, k=4)

# %% 

B = np.zeros((2246 * 69, 64))

for sub in range(69):
    
    B[2246*sub:2246*(sub+1)] = a[2][:,:,sub]

# %% 

directory =  '/home/mahdi/PhD/whole-brain-modeling/leida-results'
filename = '/centers.npy'
centers = np.load(directory+filename) 



# %% 
kmeans = KMeans(
    n_clusters=5,
    init=centers,   # start at your precomputed centroids
    n_init=1,         # do not re-initialize
    max_iter=1,       # only one iteration (no update of centroids)
    random_state=0
).fit(B)

# %% 
labels = kmeans.labels_
# centers = kmeans.cluster_centers_

# %% 

from scipy.spatial.distance import cdist
X_new = B
distances = cdist(X_new, centers, metric='euclidean')
labels_new = np.argmin(distances, axis=1)


# %% 

tuple_list = list(product(seed_values, ratio_values))

# %% 

labels = labels_new

# %% 

# Calculate the meanDT for all subjects 

columns = ['seed', 'ratio', 'meanDT_0', 'meanDT_1', 'meanDT_2', 'meanDT_3', 'meanDT_4', 'meanDT_5']
df_meanDT = pd.DataFrame(columns=columns)

# Calculate the FO for all subjects 

columns = ['seed', 'ratio','FO_0', 'FO_1', 'FO_2', 'FO_3', 'FO_4', 'FO_5']
df_FO = pd.DataFrame(columns=columns)

for sub in range(0,69):

# mean Dwell time 

    dwell_times = [(cluster, len(list(group))) for cluster, group in groupby(labels[2246*sub:2246*(sub+1)])]
    
    df = pd.DataFrame(dwell_times, columns=['cluster', 'dwell_time'])
    cluster_stats = df.groupby('cluster')['dwell_time'].agg(['mean', 'median', 'std', 'count'])
    
    
    meanDT = {i: 0 for i in range(6)}

    for ind in cluster_stats.index: 
        meanDT[ind] = cluster_stats['mean'][ind]
    
    
    #new_row = list(cluster_stats['mean'])
    new_row = [tuple_list[sub][0], tuple_list[sub][1], meanDT[0], meanDT[1], meanDT[2],
               meanDT[3], meanDT[4], meanDT[5]]
    
    
    df_meanDT.loc[len(df_meanDT)] = new_row


# FO 

    cluster_counts = Counter(labels[2246*sub:2246*(sub+1)])
    # Total number of data points
    total_time = len(labels[2246*sub:2246*(sub+1)])
    
    # Fractional occupancy = (time in cluster) / (total time)
    frac_occupancy = {cluster: count / total_time for cluster, count in cluster_counts.items()}
    #    print("Fractional Occupancy:")
    #    print(frac_occupancy)
   
    #new_row = list(frac_occupancy.values())
    
    FO = {i: 0 for i in range(6)}

    for ind in frac_occupancy.keys(): 
        FO[ind] = frac_occupancy[ind]
    
    
    new_row = [tuple_list[sub][0], tuple_list[sub][1], FO[0], FO[1], FO[2],
           FO[3], FO[4], FO[5]]

        
    df_FO.loc[len(df_FO)] = new_row

# %% 

stats = []
p_vals = []
fig, ax = plt.subplots(5,2, figsize=(8,10))
rank = [1, 3, 2, 0, 4]


for i in range(5): 
    
    state = rank[i]

    x = df_meanDT.ratio
    y = df_meanDT.iloc[:, 2+state]
    # ax[i, 0].plot(x,y)
    
    
    ax[i, 0].scatter(x, y, color='black', s=20)
    
    a, b = np.polyfit(x, y, 1)
    
    
    x = np.array(x)

    
    idx = np.argsort(x)
    ax[i, 0].plot(
        x[idx],
        (a*x + b )[idx],
        'r-', 
        linewidth=3)
    
    slope, intercept, r_value, p_value, std_err = linregress(x, y)

    p_vals.append(p_value)
    
    stats.append([slope, r_value, p_value])



    
    x = df_FO.ratio
    y = df_FO.iloc[:, 2+state]
    # ax[i, 1].plot(x,y)
    
    ax[i, 1].scatter(x, y, color='black', s=20)
    
    a, b = np.polyfit(x, y, 1)
    
    
    x = np.array(x)

    
    idx = np.argsort(x)
    ax[i, 1].plot(
        x[idx],
        (a*x + b )[idx],
        'r-', 
        linewidth=3)
    
    slope, intercept, r_value, p_value, std_err = linregress(x, y)

    stats.append([slope, r_value, p_value])

    p_vals.append(p_value)


ax[0,0].set_title("mean DT")
ax[0,1].set_title("mean FO")


from statsmodels.stats.multitest import multipletests

reject, qvals, _, _ = multipletests(p_vals, method='fdr_bh')

print(qvals)

for i in range(5): 
    for j in range(2):
        
        value = qvals[2*i + j]
        
        if value < 0.05:

            textstr = f"{value:.3f}" if value >= 0.001 else "<0.001"

#            textstr = f" {qvals[2*i+j]:.3f}"
            ax[i, j].text(0.95, 0.05, textstr, transform=ax[i, j].transAxes,
                       fontsize=12, verticalalignment='bottom',  # align to bottom
                       horizontalalignment='right',             # align to left
                       bbox=dict(boxstyle='round', facecolor='white', alpha=1))
            
ax[-1,0].set_xlabel("Gyri--tp-gyri Coupling")            
ax[-1,1].set_xlabel("Gyri--tp-gyri Coupling")  

ax[0,0].set_ylabel("Global State 1 ")            
ax[1,0].set_ylabel("Global State 1 ")          
ax[2,0].set_ylabel("Global State 3 ")         
ax[3,0].set_ylabel("Occip. State")         
ax[4,0].set_ylabel("FP. State")          


import matplotlib.ticker as mticker
ax[1,0].yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))


# Get y-label x-position in axes coordinates
y_label_x = ax[0,0].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0,0].text(y_label_x - 0.18 , 1, "B", transform=ax[0,0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')

          

    # %% 


columns = ['slope', 'r_value', 'p_value']
df_NEW = pd.DataFrame(stats, columns=columns)

df_NEW['p_value'] = qvals.copy()
df_NEW["r_value"] = df_NEW["r_value"].map(lambda x: f"{x:.2g}")
df_NEW["slope"] = df_NEW["slope"].map(lambda x: f"{x:.2g}")


df_NEW["p_value"] = df_NEW["p_value"].apply(
    lambda x: "< 0.001" if x < 0.001 else f"{np.floor(x * 1000) / 1000:.3f}"
)

df_selected = df_NEW[reject]

df_selected.to_csv('selected_rowsRATIO.csv', index=False)

# %% 


# %% 

df_NEW['F'] = df_NEW['F'].round(2)
df_NEW['delta_F'] = df_NEW['delta_F'].round(2)


df_NEW["beta2"] = df_NEW["beta2"].map(lambda x: f"{x:.2g}")
df_NEW["beta1"] = df_NEW["beta1"].map(lambda x: f"{x:.2g}")



for idx, val in enumerate(qvals): 
    if val < 0.05 :
        print('good')
        print(int(idx /2))
        print(idx %2)

        


# %% 


fig, ax = plt.subplots(5,2, figsize=(8,10))
rank = [1, 3, 2, 0, 4]

for i in range(5): 
    
    state = rank[i]
    x = df_meanDT.ratio
    y = df_meanDT.iloc[:, 2+state]
    ax[i, 0].plot(x,y)
    # ax[i, 0].scatter(x,y)

    
    x = df_FO.ratio
    y = df_FO.iloc[:, 2+state]
    ax[i, 1].plot(x,y)
    # ax[i, 1].scatter(x,y)




ax[0,0].set_title("mean DT")
ax[0,1].set_title("mean FO")

# %% 

DT_gg = {}

for i in range(5): 
    # x = df_meanDT.ratio
    # y = df_meanDT.iloc[:, 2+i]
    
    state = rank[i]
    
    x = df_meanDT.ratio
    y = df_meanDT.iloc[:, 2+state]
    
    X = np.array(x).reshape(-1, 1) 
    Y = np.array(y).reshape(-1, 1)

    model = LinearRegression().fit(X, Y)

    slope, intercept, r_value, p_value, std_err = linregress(x, y)

    # print(f'{slope:.4f}, {p_value:.3f}')
    
    DT_gg[i] = {
    'slope': slope,
    'intercept': intercept,
    'r_value': r_value,
    'p_value': p_value
}





# %% 
FO_gg = {}
pvals = [] 

for i in range(5): 
    # x = df_meanDT.ratio
    # y = df_meanDT.iloc[:, 2+i]
    
    state = rank[i]
    
    x = df_FO.ratio
    y = df_FO.iloc[:, 2+state]
    
    X = np.array(x).reshape(-1, 1) 
    Y = np.array(y).reshape(-1, 1)

    model = LinearRegression().fit(X, Y)

    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    pvals.append(p_value)

    # print(f'{slope:.4f}, {p_value:.3f}')
    
    FO_gg[i] = {
    'slope': slope,
    'intercept': intercept,
    'r_value': r_value,
    'p_value': p_value
}

# %% 
reject, pvals_corr, _, _ = multipletests(pvals, method='fdr_bh')



# %% 
x = df_meanDT.ratio
y = df_FO.iloc[:, 2+i]
plt.plot(x,y)


a, b, c = np.polyfit(x, y, 2)


x = np.array(x)



idx = np.argsort(x)
plt.plot(
    x[idx],
    (a*x*x + b*x + c)[idx],
    'r-', 
    linewidth=3)

# %% 

import statsmodels.api as sm


for i in range(5): 
    x = df_FO.ratio
    y = df_FO.iloc[:, 2+i]

    X = x 
    X = sm.add_constant(X)  # adds intercept
    
    model = sm.OLS(y, X).fit()
    
    
    t_stats = model.tvalues
    print(t_stats)
# %% 
# %%
# %% 

# NEW (GG): 

fig, ax = plt.subplots(1,2, figsize=(8,4))
plt.subplots_adjust(wspace=0.3)


csfont = {'fontname':'serif'}
fontsize = 13




rank = [1, 3, 2, 0, 4]

i= 4
    
state = rank[i]
x = df_meanDT.ratio
y = df_meanDT.iloc[:, 2+state]
# ax[i, 0].plot(x,y)
ax[0].scatter(x, y, color='black', s=20)

a, b,c = np.polyfit(x, y, 2)


x = np.array(x)


idx = np.argsort(x)
ax[0].plot(
    x[idx],
    (a*x*x + b*x + c)[idx],
    'r-', 
    linewidth=3)





x = df_FO.ratio
y = df_FO.iloc[:, 2+state]
# ax[i, 1].plot(x,y)
ax[1].scatter(x, y, color='black', s=20)

a, b,c = np.polyfit(x, y, 2)


x = np.array(x)


idx = np.argsort(x)
ax[1].plot(
    x[idx],
    (a*x*x + b*x + c)[idx],
    'r-', 
    linewidth=3)



fig.suptitle("FP. State", fontsize = fontsize, **csfont)

for j in range(2):
    if qvals[2*i+j] < 0.05:

        value = qvals[2*i + j]

        textstr = f"{value:.3f}" if value >= 0.001 else "<0.001"
        
        ax[j].text(0.95, 0.05, textstr, transform=ax[j].transAxes,
                   fontsize=12, verticalalignment='bottom',  # align to bottom
                   horizontalalignment='right',             # align to left
                   bbox=dict(boxstyle='round', facecolor='white', alpha=1))
            
ax[0].set_xlabel("Global Coupling", fontsize = fontsize, labelpad = 6, **csfont)            
ax[1].set_xlabel("Global Coupling", fontsize = fontsize, labelpad = 6, **csfont)            

ax[0].set_ylabel("mean DT ", fontsize = fontsize, labelpad = 6, **csfont)    
ax[1].set_ylabel("mean FO ", fontsize = fontsize, labelpad = 6, **csfont)            
        
# ax[1,0].set_ylabel("Global State 1 ")          
# ax[2,0].set_ylabel("Global State 3 ")         
# ax[3,0].set_ylabel("Occip. State ")         
# ax[4,0].set_ylabel("FP. State ")          

import matplotlib.ticker as mticker
ax[0].yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))


# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.18 , 1, "F", transform=ax[0].transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')

# %% 

# new plot [GG]
fig, ax= plt.subplots(1,2,figsize=(12,4))
plt.subplots_adjust(wspace=0.3)

csfont = {'fontname':'Helvetica'}
fontsize = 13




rank = [1, 3, 2, 0, 4]

i= 1
    
state = rank[i]
x = df_meanDT.ratio
y = df_meanDT.iloc[:, 2+state]
# ax[i, 0].plot(x,y)
# ax[0].scatter(x, y, color='black', s=20)

a, b,c = np.polyfit(x, y, 2)


x = np.array(x)


# idx = np.argsort(x)
# ax[0].plot(
#     x[idx],
#     (a*x*x + b*x + c)[idx],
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




x = df_FO.ratio
y = df_FO.iloc[:, 2+state]
# ax[i, 1].plot(x,y)
# ax[1].scatter(x, y, color='black', s=20)

a, b,c = np.polyfit(x, y, 2)


x = np.array(x)


sns.regplot(x=x,
            y=y, 
            ci=95, 
            ax=ax[1],
            order=2,
            color=col_ci,
            scatter_kws={"s": 25}
            )



# idx = np.argsort(x)
# ax[1].plot(
#     x[idx],
#     (a*x*x + b*x + c)[idx],
#     'r-', 
#     linewidth=3)

fig.suptitle("Global State 2", fontsize = 25, y=1.025, **csfont)

for j in range(2):
    if qvals[2*i+j] < 0.05:

        value = qvals[2*i + j]

        textstr = f"{value:.3f}" if value >= 0.001 else "<0.001"
        
        ax[j].text(0.95, 0.85, textstr, transform=ax[j].transAxes,
                   fontsize=15, verticalalignment='bottom',  # align to bottom
                   horizontalalignment='right',             # align to left
                   bbox=dict(boxstyle='round', facecolor='white', alpha=1))
            
ax[0].set_xlabel("Gyri-to-gyri Coupling", fontsize = 20, labelpad = 10, **csfont)            
ax[1].set_xlabel("Gyri-to-gyri Coupling", fontsize = 20, labelpad = 10, **csfont)            

ax[0].set_ylabel("mean DT ", fontsize = 20, labelpad = 10, **csfont)    
ax[1].set_ylabel("mean FO ", fontsize = 20, labelpad = 10, **csfont)            
        
# ax[1,0].set_ylabel("Global State 1 ")          
# ax[2,0].set_ylabel("Global State 3 ")         
# ax[3,0].set_ylabel("Occip. State ")         
# ax[4,0].set_ylabel("FP. State ")          

import matplotlib.ticker as mticker
ax[0].yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))


# # Get y-label x-position in axes coordinates
# y_label_x = ax[0].yaxis.get_label().get_position()[0]

# # Add panel label "A" above title, aligned with y-label
# ax[0].text(y_label_x - 0.18 , 1, "F", transform=ax[0].transAxes,
#         fontsize=20, fontweight='bold', va='bottom', ha='center')


# grid 
ax[0].grid(True, color='white', alpha=0.9)
ax[0].set_facecolor("#EAF4FA")
ax[1].grid(True, color='white', alpha=0.9)
ax[1].set_facecolor("#EAF4FA")


# Add title and labels :
labels = ax[0].get_xticklabels()
ax[0].set_xticklabels(labels = labels, fontsize= 15, **csfont)
labels = ax[0].get_yticklabels()
ax[0].set_yticklabels(labels = labels, fontsize= 15, **csfont)

labels = ax[1].get_xticklabels()
ax[1].set_xticklabels(labels = labels, fontsize= 15, **csfont)
labels = ax[1].get_yticklabels()
ax[1].set_yticklabels(labels = labels, fontsize= 15, **csfont)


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
    ylabel_x, 1.05, "e",
    transform=ax[0].transAxes,
    fontsize=30,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    "/home/mahdi/Desktop/figs/CM8/imgE.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)



# %% 


os.chdir('/home/mahdi/Desktop/figs/figs-leida/')

from PIL import Image

# Open saved images
img1 = Image.open("img1.png")
img2 = Image.open("img2.png")
img3 = Image.open("img3.png")
img4 = Image.open("img4.png")
img5 = Image.open("img5.png")
img6 = Image.open("img6.png")


# Stack vertically
# 
height = img1.height + img2.height + img3.height
width = img1.width + img2.width 


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (0,img1.height))
new_img.paste(img3, (0,img1.height + img2.height))

new_img.paste(img4, (img1.width,0))
new_img.paste(img5, (img1.width,img1.height))
new_img.paste(img6, (img1.width,img1.height + img2.height))



new_img.save("hhh.png")
new_img.show()

# %% 

# new plot 

os.chdir('/home/mahdi/Desktop/figs/test8/')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgB.png")
img3 = Image.open("imgC.png")
img4 = Image.open("imgD.png")
img5 = Image.open("imgE.png")
img6 = Image.open("imgF.png")


# Stack vertically
# 
height = img1.height + img2.height + img3.height
width = img1.width + img2.width 



new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (0,img1.height))
new_img.paste(img3, (0,img1.height + img2.height))

new_img.paste(img4, (img1.width,0))
new_img.paste(img5, (img1.width,img1.height))
new_img.paste(img6, (img1.width,img1.height + img2.height))



new_img.save("hhh.png")
new_img.show()


# %% 

# new plot 

os.chdir('/home/mahdi/Desktop/figs/CM8/')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.tiff")
img2 = Image.open("imgB.tiff")
img3 = Image.open("imgC.tiff")
img4 = Image.open("imgD.tiff")
img5 = Image.open("imgE.tiff")
img6 = Image.open("imgF.tiff")


# Stack vertically
# 
height = img1.height + img2.height + img3.height
width = img1.width + img2.width 



new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (0,img1.height))
new_img.paste(img3, (0,img1.height + img2.height))

new_img.paste(img4, (img1.width,0))
new_img.paste(img5, (img1.width,img1.height))
new_img.paste(img6, (img1.width,img1.height + img2.height))



# new_img.save("hhh.png")

new_img.save(
    "hhhhh.tiff",
    format="TIFF",
    compression="tiff_lzw",
    dpi=(600, 600)
)


new_img.show()


# %% 

# LeiDA for K and GG 
fig, ax = plt.subplots( figsize=(15,25))


plt.xlim([0,4])

plt.ylim([0,5])



for key, values in DT_k.items():
    if values['p_value'] < 0.05:
        if values['slope'] > 0 :
            color = 'blue'
        else: 
            color ='red'

        # add circle at (1,1)
        circle = Circle((0.5, 4.5-key), radius=0.4, edgecolor=color, facecolor='none', linewidth=5)
        ax.add_patch(circle)
        text = (
            f"slope = {values['slope']:.2f}\n"
            f"p_val = {values['p_value']:.1e}\n"
            f"r_val = {values['r_value']:.2f}"
)        
        ax.text(0.5, 4.5-key, text, ha='center', va='center', color=color, size=20)

for key, values in FO_k.items():
    if values['p_value'] < 0.05:
        if values['slope'] > 0 :
            color = 'blue'
        else: 
            color ='red'

        # add circle at (1,1)
        circle = Circle((1.5, 4.5-key), radius=0.4, edgecolor=color, facecolor='none', linewidth=5)
        ax.add_patch(circle)
        text = (
            f"slope = {values['slope']:.2f}\n"
            f"p_val = {values['p_value']:.1e}\n"
            f"r_val = {values['r_value']:.2f}"
)        
        ax.text(1.5, 4.5-key, text, ha='center', va='center', color=color, size=20)




for key, values in DT_gg.items():
    if values['p_value'] < 0.05:
        if values['slope'] > 0 :
            color = 'blue'
        else: 
            color ='red'

        # add circle at (1,1)
        circle = Circle((2.5, 4.5-key), radius=0.4, edgecolor=color, facecolor='none', linewidth=5)
        ax.add_patch(circle)
        text = (
            f"slope = {values['slope']:.2f}\n"
            f"p_val = {values['p_value']:.1e}\n"
            f"r_val = {values['r_value']:.2f}"
)        
        ax.text(2.5, 4.5-key, text, ha='center', va='center', color=color, size=20)


for key, values in FO_gg.items():
    if values['p_value'] < 0.05:
        if values['slope'] > 0 :
            color = 'blue'
        else: 
            color ='red'

        # add circle at (1,1)
        circle = Circle((3.5, 4.5-key), radius=0.4, edgecolor=color, facecolor='none', linewidth=5)
        ax.add_patch(circle)
        text = (
            f"slope = {values['slope']:.2f}\n"
            f"p_val = {values['p_value']:.1e}\n"
            f"r_val = {values['r_value']:.2f}"
)        
        ax.text(3.5, 4.5-key, text, ha='center', va='center', color=color, size=20)




ax.set_xticks([0, 1, 2, 3, 4])
ax.grid(True)

ax.text(0.2,5.1, " Dwelling Time", size=20)
ax.text(1.2,5.1, "Fractional Occupency", size=20)

ax.text(2.2,5.1, " Dwelling  Time", size=20)
ax.text(3.2,5.1, "Fractional Occupency", size=20)

ax.text(0.5,-0.2, "Global Coupling", size=25)
ax.text(2.2,-0.2, "Gyri-to-gyri Coupling", size=25)


# %% 


os.chdir('/home/mahdi/Desktop/figs/fig4/')

from PIL import Image

# Open saved images
img1 = Image.open("hhh.png")
img2 = Image.open("imgD.png")

# Stack vertically
# 
height = max(img1.height, img2.height, img3.height)
width = img1.width + img2.width 


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (img1.width + img2.width,0))


new_img.save("AAA.png")
new_img.show()


# %% 


for i in range(6):
    t, p = ttest_ind(FO_pop1[:, i], FO_pop2[:, i], equal_var=False)
    tvals.append(t)
    pvals.append(p)
from statsmodels.stats.multitest import multipletests

# FDR (recommended)
reject, pvals_corrected, _, _ = multipletests(pvals, alpha=0.05, method='fdr_bh')


# %% 


# %% 

x = np.linspace(0,5)
y = -2 + 3 * x + 5 * np.random.random(size=50)
plt.plot(x, y, '*')

# %% 



# %% 

# new analysis : 
    
# %% 


v1 = centers[2] * centers[2]
# %% 

fc = np.outer(v1, v1)

# %% 

plt.imshow(fc)

# %% 

import numpy as np

global_synchrony = []

for s in range(5):

    v = centers[s]  # 64-element LEiDA centroid

    # Reconstruct state-specific phase-locking matrix
    state_matrix = np.outer(v, v)

    # Mean absolute phase-locking across all unique pairs
    upper = np.triu_indices(64, k=1)

    synchrony = np.mean(np.abs(state_matrix[upper]))

    global_synchrony.append(synchrony)

global_synchrony = np.array(global_synchrony)

print(global_synchrony)

# %% 
 
plt.plot(global_synchrony)

# %% 

global_synchrony_norm = global_synchrony / np.max(global_synchrony)

# %% 


fig, ax = plt.subplots(5,1, figsize=(3,25))

for i in range(5):

    ax[i].bar(0.5,global_synchrony_norm[i], width=0.15, color='green')
    ax[i].set_xlim([0.3, 0.7])
    ax[i].set_ylim([0,1.1])

ax[0].set_title('Normalized Global \n Synchrony')

# %% 


os.chdir('/home/mahdi/Desktop/figs/fig4/')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgANew.png")
img3 = Image.open("imgB.png")
img4 = Image.open("imgC.png")

# Stack vertically
# 
height = max(img1.height, img2.height, img3.height, img4.width)
width = img1.width + img2.width + img3.width + img4.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (img1.width + img2.width,0))
new_img.paste(img4, (img1.width + img2.width + img3.width,0))


new_img.save("hhh.png")
new_img.show()

# %% 

os.chdir('/home/mahdi/Desktop/figs/test7/')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgANew.png")
img3 = Image.open("imgC.png")
img4 = Image.open("imgD.png")

# Stack vertically
# 
height = max(img1.height, img2.height, img3.height, img4.width)
width = img1.width + img2.width + img3.width + img4.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (img1.width + img2.width,0))
new_img.paste(img4, (img1.width + img2.width + img3.width,0))


new_img.save("hhh.png")
new_img.show()



# %% 

i= 1

rank = [1, 3, 2, 0, 4]

fig, ax = plt.subplots(5,1, figsize=(5,25))

for i in range(5):

    v1 = centers[rank[i]] * centers[rank[i]]

    fc = np.outer(v1, v1)


    ax[i].imshow(fc)
    
    ax[i].set_xlabel(f'GS_n = {global_synchrony_norm[rank[i]]:.2f}', fontsize=20, **csfont)


ax[0].set_title('V × Vᵀ', size=30,pad=25, **csfont)

# Get y-label x-position in axes coordinates
y_label_x = ax[0].yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax[0].text(y_label_x - 0.15 , 1.05, "B", transform=ax[0].transAxes,
        fontsize=40, fontweight='bold', va='bottom', ha='center')

# %% 

# new plot [matrices]

i= 1

rank = [1, 3, 2, 0, 4]

fig, ax = plt.subplots(5,1, figsize=(5,25))

for i in range(5):

    v1 = centers[rank[i]] * centers[rank[i]]

    fc = np.outer(v1, v1)


    ax[i].imshow(fc)
    
    ax[i].set_xlabel(f'GS_n = {global_synchrony_norm[rank[i]]:.2f}', fontsize=20, **csfont)


ax[0].set_title('V × Vᵀ', size=30,pad=25, **csfont)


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
    ylabel_x - 0.02 , 1.05, "b",
    transform=ax[0].transAxes,
    fontsize=40,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    "/home/mahdi/Desktop/figs/CM7/imgB.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

#%% 

os.chdir('/home/mahdi/Desktop/figs/CM7/')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.tiff")
img2 = Image.open("imgB.tiff")
img3 = Image.open("imgC.tiff")
img4 = Image.open("imgD.tiff")

# Stack vertically
# 
height = max(img1.height, img2.height, img3.height, img4.width)
width = img1.width + img2.width + img3.width + img4.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (img1.width + img2.width,0))
new_img.paste(img4, (img1.width + img2.width + img3.width,0))


# new_img.save("hhh.png")

new_img.save(
    "600.tiff",
    format="TIFF",
    compression="tiff_lzw",
    dpi=(600, 600)
)

new_img.show()
