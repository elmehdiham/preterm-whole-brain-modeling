#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 26 17:18:21 2026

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

df_term = pd.read_csv('/home/mahdi/PhD/preterm_gyri_sucli/matched-term-subjects.csv')
df_preterm = pd.read_csv('/home/mahdi/PhD/preterm_gyri_sucli/matched-preterm-subjects.csv')

# %% 


BOLD_signal = np.zeros((2, 69, 64, 2300))

for index, row in df_term.iloc[:69].iterrows():

    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load BOLD signal 
    directory ='/media/mahdi/drive2/mahdi/C/mean_signals2'
    filename = directory + '/' + sub + '_mean_signal.mat'
    BOLD_signal[0, index] = loadmat(filename)['mean_signal']
    
for index, row in df_preterm.iloc[:69].iterrows():
    
    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)


    # Load BOLD signal 
    directory ='/media/mahdi/drive2/mahdi/C/mean_signals2'
    filename = directory + '/' + sub + '_mean_signal.mat'
    BOLD_signal[1, index] = loadmat(filename)['mean_signal']

# %% 


# 1 - compute small-world for data

# %%

columns = ['condition', 'sub', 'density', 'small_world']
df_sw = pd.DataFrame(columns = columns)


# %% 
# Compute graph theoric measures : 
   
for condition in range(2): 
    for sub in range(30,69): 
        print(f"condition: {condition}, sub: {sub}")
        
#        FC = FC_FT[sub]
     #   FC = FCs[condition, sub]
    #    np.fill_diagonal(FC, 0)
    
        FC = func.fc(BOLD_signal[condition,sub])
        
        G = nx.from_numpy_array(FC)
        np.fill_diagonal(FC, 0)
        z_fc = fisher_z(FC)
        G = nx.from_numpy_array(z_fc)

      #  for desired_den in np.arange(0.05, 0.3, 0.01): 
        for desired_den in np.arange(0.15, 0.3, 0.01): 

            print(f"desired_den: {desired_den}")
        #for desired_den in np.arange(0.05, 0.25, 0.01): 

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
        
         #   global_efficiency = nx.global_efficiency(G2)
          #  average_clustering = nx.average_clustering(G2)
           # aspl = nx.average_shortest_path_length(G2)
        
            small_world = nx.omega(G2, niter=10, nrand=5, seed=None)

        
        # add results to the dataframe         
            new_row = [condition, sub, density,small_world]
            df_sw.loc[len(df_sw)] = new_row

# %% 

# df_sw.to_csv('PTvsFTsw-2.csv')

# %% 
# %% 
df_sw = pd.read_csv('PTvsFTsw-2.csv')

# %% 



# %% 

# %% 


# %% 
# directory = "simulation_results/FTvsPT"
# df_sw = pd.read_csv(directory + '/PTvsFTsw.csv')


# %% 


# data preprocessing |
df_sw['density'] = df_sw['density'].round(2)
densities = df_sw.density.unique()


# %% 

# add auc
# Try AUC 
# 15-20%, 20-25%, 25-30% 

columns = ['condition', 'sub','rng', 'small_world']
df_auc = pd.DataFrame(columns = columns)

for rng in range(3):

    mask_denRange = df_sw['density'].isin(densities[rng*5:(rng+1)*5])
    
    A = df_sw[mask_denRange]
    
    for condition in range(2): 
        for sub in range(69):
        
            mask = (A['condition'] == condition) & (A['sub'] == sub)
            x = A[mask].density
    
            y =A[mask].small_world
            small_world = np.trapz(y, x)/0.05
    
            new_row = [condition, sub, rng, small_world]
            df_auc.loc[len(df_auc)] = new_row


# %% 

#  plottting (new) 

fig, ax = plt.subplots(1,1, figsize=(4.5,5))

# FT vs PT new plot 
mask = (df_auc['rng'] == 1.0) & (df_auc['condition'] == 0)
x = df_auc[mask].small_world
mask = (df_auc['rng'] == 1.0) & (df_auc['condition'] == 1)
y =  df_auc[mask].small_world


data = np.stack((x, y), axis=1)

# Boxplot parameters: 
widths=0.5
labels = ['FT', 'PT']
boxprops = dict(linestyle='--', linewidth=1, alpha=0.5)

bp = ax.boxplot(x=data, widths=widths, patch_artist=True, labels=labels,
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

sns.stripplot(y=data[:,0], x=1, ax=ax, legend=False, native_scale=True, color='b', alpha=0.7)
sns.stripplot(y=data[:,1], x=2, ax=ax, legend=False, native_scale=True, color='r')

# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)

# ylabels and xlabel 

csfont = {'fontname':'serif'}

fontsize = 13

# Add title and labels :
#ax.set_xlabel(fontsize = fontsize, labelpad = 10, **csfont)
ax.set_ylabel(r'Small-worldness (ω)',fontsize = fontsize, labelpad = 6, **csfont)
ax.set_xticklabels(labels = labels, fontsize= 10, **csfont)
labels = ax.get_yticklabels()
ax.set_yticklabels(labels = labels, fontsize= 10, **csfont)

#
# Statistical Significance 
X = data


x1, x2 = 1, 1.95
p_value = ttest_ind(data[:, 0], data[:, 1], alternative='less')[1]
# if tukey.reject[0]:
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax=ax, pos=-0.5)


# Get y-label x-position in axes coordinates
y_label_x = ax.yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax.text(y_label_x - 0.18 , 1, " ", transform=ax.transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


# Get y-label x-position in axes coordinates
y_label_x = ax.yaxis.get_label().get_position()[0]


# Add panel label "A" above title, aligned with y-label
ax.text(y_label_x - 0.2 , 1, "C", transform=ax.transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


fig.show()

# %% 

# new plot 


# new violin plot 

col_FT = '#006D77'
col_FT = '#0072B2'
col_PT = '#D95F9F'
col_PT = '#CB181D'

fig, ax = plt.subplots( figsize=(4,5))

# FT vs PT new plot 
mask = (df_auc['rng'] == 1.0) & (df_auc['condition'] == 0)
x = df_auc[mask].small_world
mask = (df_auc['rng'] == 1.0) & (df_auc['condition'] == 1)
y =  df_auc[mask].small_world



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
# ax.set_ylabel("Global Efficiency", fontsize=fontsize,labelpad = 10, **csfont)
ax.set_ylabel(r'Small-worldness (ω)',fontsize = 15, labelpad = 10, **csfont)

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
p_value = ttest_ind(x, y, alternative='less')[1]




ax.text(
    0.5, pos * (1+0.01),
    f"p = {p_value:.4f}",
    ha="center",
    va="bottom",
    fontsize=12,
    **csfont
)

ax.set_ylim(top=pos*1.17)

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
    ylabel_x, 0.95, "c",
    transform=ax.transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    "/home/mahdi/Desktop/figs/CM6/imgE.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

# %% 


mask_FT = df_auc['condition'] == 0 
mask_PT = df_auc['condition'] == 1


glb_eff = np.zeros((2, 3))
avg_cls = np.zeros((2, 3))

glb_eff_err = np.zeros((2, 3))
avg_cls_err = np.zeros((2, 3))

glb_eff_p_val = np.zeros((3))
avg_cls_p_val = np.zeros((3))



for rng in range(3): 
    
    mask_rng = df_auc['rng'] == rng
    
    vals = df_auc[mask_FT & mask_rng].small_world
    glb_eff[0, rng] = vals.mean()
    glb_eff_err[0, rng] = vals.std() / np.sqrt(len(vals))
    
    vals = df_auc[mask_PT & mask_rng].small_world
    glb_eff[1, rng] = vals.mean()
    glb_eff_err[1, rng] = vals.std() / np.sqrt(len(vals))    
    ## statistical test 
    a = df_auc[mask_FT & mask_rng].small_world
    b = df_auc[mask_PT & mask_rng].small_world

    _, glb_eff_p_val[rng] = ttest_ind(a, b, alternative='less')



# %% 

def add_sig(ax, x1, x2, y, text):
    ax.plot([x1, x1, x2, x2], [y-0.001, y, y, y-0.001], lw=1, color="black")
    ax.text((x1+x2)/2, y+0.0, text, ha='center', fontsize=8)




# %% 

fig, ax = plt.subplots(1, 1, figsize=(5, 5))

# # Keep only last 3 values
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
ax.bar(x - width/2, values1, width, yerr=errors,
          label='FT', color='blue')

errors = glb_eff_err[1][idx]
ax.bar(x + width/2, values2, width, yerr=errors,
          label='PT', color='orange')

for i in range(3):
    add_sig(ax,
            i - width/2,
            i + width/2,
            values2[i] + 0.02,
            glb_eff_stars[idx][i])


#
# Style
fontsize = 26
csfont = {'fontname': 'serif'}

ax.set_xticks(x)

ax.set_xticklabels(labels, fontsize=8, **csfont)

ax.tick_params(axis='y', labelsize=8)

ax.set_ylabel("Small-world (ω)", labelpad=8, fontsize=11, **csfont)
ax.set_xlabel("Sparsity", labelpad=8, fontsize=11, **csfont)

ax.legend()

ax.set_ylim([0.0, 0.2])

plt.tight_layout()
plt.show()



#%% 
#  plottting 

fig, ax = plt.subplots(1,1, figsize=(3.9,4.5))

# FT vs PT new plot 
mask = (df_sw['density'] == 0.2) & (df_sw['condition'] == 0)
x = df_sw[mask].small_world
mask = (df_sw['density'] == 0.2) & (df_sw['condition'] == 1)
y =  df_sw[mask].small_world


data = np.stack((x, y), axis=1)

# Boxplot parameters: 
widths=0.5
labels = ['FT', 'PT']
boxprops = dict(linestyle='--', linewidth=1, alpha=0.5)

bp = ax.boxplot(x=data, widths=widths, patch_artist=True, labels=labels,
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

sns.stripplot(y=data[:,0], x=1, ax=ax, legend=False, native_scale=True, color='b', alpha=0.7)
sns.stripplot(y=data[:,1], x=2, ax=ax, legend=False, native_scale=True, color='r')

# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)

# ylabels and xlabel 

csfont = {'fontname':'serif'}

fontsize = 13

# Add title and labels :
#ax.set_xlabel(fontsize = fontsize, labelpad = 10, **csfont)
ax.set_ylabel(r'Small-world',fontsize = fontsize, labelpad = 6, **csfont)
ax.set_xticklabels(labels = labels, fontsize= 10, **csfont)
labels = ax.get_yticklabels()
ax.set_yticklabels(labels = labels, fontsize= 10, **csfont)

#
# Statistical Significance 
X = data


x1, x2 = 1, 1.95
p_value = ttest_ind(data[:, 0], data[:, 1], alternative='less')[1]
# if tukey.reject[0]:
text = stsg.stat_significance_text(p_value)
stsg.stat_significance_plot(X, x1, x2, text, ax=ax, pos=-0.5)


# Get y-label x-position in axes coordinates
y_label_x = ax.yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax.text(y_label_x - 0.18 , 1, " ", transform=ax.transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


fig.show()

#%%

# p_vals = []

mask_FT = df_auc['condition'] == 0.0
mask_PT = df_auc['condition'] == 1.0

for rng in range(3):

 
    mask_rng = df_auc['rng'] == rng
    
    x = df_auc[mask_FT & mask_rng].small_world
    y = df_auc[mask_PT & mask_rng].small_world
    
    p_vals.append(ttest_ind(x,y)[1])


# %% 

# FDR correction

reject, pvals_corrected, _, _ = multipletests(p_vals, alpha=0.05, method='fdr_bh')

# %% 

# 2 - compute small-world for k 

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

columns = ['seed', 'k', 'density', 'small-world']
df_sw = pd.DataFrame(columns = columns)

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

        for desired_den in np.arange(0.15, 0.3, 0.01): 
            print(f"desired_den: {desired_den}")

        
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
        
            small_world = nx.omega(G2, niter=10, nrand=5, seed=None)

        
        # add results to the dataframe         
            new_row = [seed, k, density,small_world]
            df_sw.loc[len(df_sw)] = new_row


# %% 


# df_sw.to_csv(directory+'df_sw_KK.csv')

# %% 

directory = '/home/mahdi/PhD/whole-brain-modeling/simulation_results'
df_sw = pd.read_csv(directory + '/k-linspace-69plusdf_sw_KK.csv')
# %% 

# data preprocessing 
df_sw['density'] = df_sw['density'].round(2)
densities = df_sw.density.unique()
df_sw = df_sw.rename(columns={'small-world': 'small_world'})
# %% 


# Try AUC 
# 15-20%, 20-25%, 25%-30% 

columns = ['seed', 'k','rng', 'small_world']
df_auc = pd.DataFrame(columns = columns)

for rng in range(3):

    mask_denRange = df_sw['density'].isin(densities[rng*5:(rng+1)*5])
    
    A = df_sw[mask_denRange]
    
    for seed in [903]: 
        for k in k_parameters:
        
            mask = (A['seed'] == seed) & (A['k'] == k)
            x = A[mask].density
            y = A[mask].small_world
            
            small_world = np.trapz(y, x)/0.05
    
            new_row = [seed, k, rng, small_world]
            df_auc.loc[len(df_auc)] = new_row



# %% 

fig, ax= plt.subplots(1,1,figsize=(4.5,5))


mask =df_sw['density']==0.2

x = df_sw[mask].k
y = df_sw[mask].small_world


a, b,c = np.polyfit(x, y, 2)

# 

# 
x = np.array(x)

ax.scatter(x, y, color='black', s=15)

idx = np.argsort(x)
ax.plot(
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
ax.text(0.95, 0.95, textstr, transform=ax.transAxes,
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
    ax=ax
)



# a, b = np.polyfit(x, y, 1)



csfont = {'fontname':'serif'}

ax.set_xlabel('Global Coupling', fontsize = fontsize, labelpad = 10, **csfont)
ax.set_ylabel('Small-worldness (ω) ', fontsize = fontsize, labelpad = 10, **csfont)




# Get y-label x-position in axes coordinates
y_label_x = ax.yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax.text(y_label_x - 0.18 , 1, " ", transform=ax.transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')



ax.axvline(x=4, linestyle='--', color='red')
ax.axvline(x=6, linestyle='--', color='blue')


# Get y-label x-position in axes coordinates
y_label_x = ax.yaxis.get_label().get_position()[0]


# Add panel label "A" above title, aligned with y-label
ax.text(y_label_x - 0.2 , 1, "F", transform=ax.transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

# %% 

# new plot 
# HEHE
fig, ax= plt.subplots(1,1,figsize=(5.5,4))


mask = df_sw['density'] == 0.2

x = df_sw[mask].k
y = df_sw[mask].small_world

a, b, c = np.polyfit(x, y, 2)

x = np.array(x)

sns.regplot(
    x=x,
    y=y,
    ci=95,
    ax=ax,
    order=2,
    color=col_ci,
    scatter_kws={"s": 25}
)

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(x.reshape(-1, 1))

model = LinearRegression().fit(X_poly, y)

coeffs = model.coef_
intercept = model.intercept_
r2 = model.score(X_poly, y)

# Box of information
textstr = f"b = {coeffs[1]:.4f}\nR² = {r2:.2f}"

ax.text(
    0.95, 0.95, textstr,
    transform=ax.transAxes,
    fontsize=12,
    verticalalignment='top',
    horizontalalignment='right',
    bbox=dict(
        boxstyle='round',
        facecolor='white',
        alpha=0.8
    )
)

# Style
fontsize = 13
csfont = {'fontname': 'Helvetica'}

ax.set_xlabel(
    'Global Coupling',
    fontsize=15,
    labelpad=10,
    **csfont
)

ax.set_ylabel(
    r'Small-worldness (ω)',
    fontsize=15,
    labelpad=10,
    **csfont
)

# Annotation
ax.axvline(x=4, linestyle="-.", linewidth=2.5, color=col_PT)
ax.axvline(x=6, linestyle="-.", linewidth=2.5, color=col_FT)


ax.text(
     0.42, 0.95, 'FT',
    transform=ax.transAxes,
    ha='left', va='top',
    color=col_FT,
    fontsize=13, 
    fontweight='bold'
    
)


ax.text(
    0.26, 0.95, 'PT',
    transform=ax.transAxes,
    ha='left', va='top',
    color=col_PT,
    fontsize=14, 
    fontweight='bold'
    
)


# Grid
ax.grid(True, color='white', alpha=0.9)
ax.set_facecolor("#EAF4FA")



# xticks & yticks 
labels = ax.get_xticklabels()
ax.set_xticklabels(labels = labels, fontsize= 12, **csfont)

labels = ax.get_yticklabels()
ax.set_yticklabels(labels = labels, fontsize= 12, **csfont)


# Panel annotation
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

bbox = ax.yaxis.get_label().get_window_extent(renderer)

ylabel_x = ax.transAxes.inverted().transform(
    [(bbox.x0 + bbox.x1) / 2, 0]
)[0]

print(ylabel_x)

ax.text(
    ylabel_x, 0.95, "f",
    transform=ax.transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    "/home/mahdi/Desktop/figs/CM6/imgF.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)


# %% 

fig, ax= plt.subplots(1,3,figsize=(3*5.5,5))

for i in range(3):

    mask = df_auc['rng'] == 0+i
    
    x = df_auc[mask].k
    y = df_auc[mask].small_world
    
    a, b,c = np.polyfit(x, y, 2)
    
    
    
    
    x = np.array(x)
    
    ax[i].scatter(x, y, color='black', s=20)
    
    
    
    # style 
    fontsize = 13
    
    csfont = {'fontname':'serif'}
    
    ax[i].set_xlabel('Global Coupling', fontsize = fontsize, labelpad = 10, **csfont)
    ax[0].set_ylabel('Small-world (ω) ', fontsize = fontsize, labelpad = 10, **csfont)
    
    
    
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

for i in range(3):
    mask = df_auc['rng'] == i
    
    x = df_auc[mask].k
    y = df_auc[mask].small_world
    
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
    
    # print(
    #     f"F({df_model}, {df_resid}) = {F:.1f}, p < 0.001, R² = {R2:.3f}; "
    #     f"ΔF({df_diff}, {df_resid}) = {delta_F:.2f}, p < 0.001; "
    #     f"β₂ = {beta2:.4f}, p = {p_beta2:.3g}; "
    #     f"β₁ = {beta1:.4f}, p = {p_beta1:.3g}")


# %% 

reject, pvals_corrected, _, _ = multipletests(p_vals, alpha=0.05, method='fdr_bh')


# %% 
# Compute small-world for gg 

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
    

columns = ['seed', 'ratio', 'density', 'small_world']

df_sw = pd.DataFrame(columns = columns)

densities = np.arange(0.1,0.5, 0.05)

# for condition in range(2): 
#     for sub in range(30): 
    
for seed in seed_values[:1]:
    for ratio in ratio_values:
        print(f"seed:{seed}, ratio: {ratio}")
        filename = directory +'/simulated_signals' + '/simulated_bold_seed_' + str(seed) + '_ratio_' + str(ratio) + '.npy'
        signal = np.load(filename)

        
#        FC = FC_FT[sub]
     #   FC = FCs[condition, sub]
    #    np.fill_diagonal(FC, 0)
    
        FC = func.fc(signal)
        
        G = nx.from_numpy_array(FC)
        np.fill_diagonal(FC, 0)
        z_fc = fisher_z(FC)
        G = nx.from_numpy_array(z_fc)

      #  for desired_den in np.arange(0.05, 0.3, 0.01): 
        for desired_den in np.arange(0.15, 0.3, 0.01): 

            print(f"desired_den: {desired_den}")
        #for desired_den in np.arange(0.05, 0.25, 0.01): 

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
        
         #   global_efficiency = nx.global_efficiency(G2)
          #  average_clustering = nx.average_clustering(G2)
           # aspl = nx.average_shortest_path_length(G2)
        
            small_world = nx.omega(G2, niter=10, nrand=5, seed=None)

        
        # add results to the dataframe         
            new_row = [seed, ratio, density,small_world]
            df_sw.loc[len(df_sw)] = new_row

# %% 

# df_sw.to_csv(directory+'df_swGGratio.csv')

# %% 
directory = '/home/mahdi/PhD/whole-brain-modeling/simulation_results'
df_sw = pd.read_csv(directory+'/gg-linspace-69plus+df_swGGratio.csv')

# %% 

# data preprocessing 
df_sw['density'] = df_sw['density'].round(2)
densities = df_sw.density.unique()
df_sw['ratio'] = df_sw['ratio'].round(2)
ratio_values = ratio_values.round(2)


# %% 


# Try AUC 
# 15-20%, 20-25%, 25%-30% 

columns = ['seed', 'ratio','rng', 'small_world']
df_auc = pd.DataFrame(columns = columns)

for rng in range(3):

    mask_denRange = df_sw['density'].isin(densities[rng*5:(rng+1)*5])
    
    A = df_sw[mask_denRange]
    
    for seed in [287]: 
        for ratio in ratio_values:
        
            mask = (A['seed'] == seed) & (A['ratio'] == ratio)
            x = A[mask].density
            y = A[mask].small_world
            
            small_world = np.trapz(y, x)
    
            new_row = [seed, ratio, rng, small_world]
            df_auc.loc[len(df_auc)] = new_row

# %% 

fig, ax= plt.subplots(1,1,figsize=(4.5,5))


mask =df_auc['rng'] == 1

x = df_auc[mask].ratio
y = df_auc[mask].small_world

a, b,c = np.polyfit(x, y, 2)




x = np.array(x)

ax.scatter(x, y, color='black', s=15)
# 
# mask2  =(x >= 1.5) & (x <= 10)
# x = x[mask2]
# y = y[mask2]


a, b = np.polyfit(x, y, 1)


x = np.array(x)




idx = np.argsort(x)
ax.plot(
    x[idx],
    (a*x + b)[idx],
    'r-', 
    linewidth=3)





X = np.array(x).reshape(-1, 1) 
Y = np.array(y).reshape(-1, 1)
model = LinearRegression().fit(X, Y)




slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
textstr = f" slope = {slope:.5f}\nr = {r_value:.3f}\np = {p_value:.3f}"
ax.text(0.95, 0.05, textstr, transform=ax.transAxes,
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
    ax=ax
)



# Get y-label x-position in axes coordinates
y_label_x = ax.yaxis.get_label().get_position()[0]

# Add panel label "A" above title, aligned with y-label
ax.text(y_label_x - 0.18 , 1, " ", transform=ax.transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')



# style 
fontsize = 13

csfont = {'fontname':'serif'}

ax.set_xlabel('Gyri-to-gyri Coupling', fontsize = fontsize, labelpad = 10, **csfont)
ax.set_ylabel('Small-worldness (ω) ', fontsize = fontsize, labelpad = 10, **csfont)



ax.axvline(x=1.1, linestyle='--', color='red')
ax.axvline(x=2.6, linestyle='--', color='blue')

ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))


# Get y-label x-position in axes coordinates
y_label_x = ax.yaxis.get_label().get_position()[0]


# Add panel label "A" above title, aligned with y-label
ax.text(y_label_x -0.2 , 1, "I", transform=ax.transAxes,
        fontsize=20, fontweight='bold', va='bottom', ha='center')


# %% 


# HHHH
# new plot 

# new plot 

fig, ax= plt.subplots(1,1,figsize=(5.7,4))


mask =df_auc['rng'] == 1

x = df_auc[mask].ratio
y = df_auc[mask].small_world

a, b, c = np.polyfit(x, y, 2)

x = np.array(x)

sns.regplot(
    x=x,
    y=y,
    ci=95,
    ax=ax,
    order=1,
    color=col_ci,
    scatter_kws={"s": 25}
)

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(x.reshape(-1, 1))

model = LinearRegression().fit(X_poly, y)

coeffs = model.coef_
intercept = model.intercept_
r2 = model.score(X_poly, y)

# box of info 
textstr = f" slope = {slope:.5f}\nr = {r_value:.3f}\np = {p_value:.3f}"
ax.text(0.95, 0.05, textstr, transform=ax.transAxes,
           fontsize=12, verticalalignment='bottom',  # align to bottom
           horizontalalignment='right',             # align to left
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# ax.text(
#     0.95, 0.95, textstr,
#     transform=ax.transAxes,
#     fontsize=12,
#     verticalalignment='top',
#     horizontalalignment='right',
#     bbox=dict(
#         boxstyle='round',
#         facecolor='white',
#         alpha=0.8
#     )
# )

# Style
fontsize = 13
csfont = {'fontname': 'Helvetica'}

ax.set_xlabel(
    'Gyri-to-gyri Coupling',
    fontsize=15,
    labelpad=10,
    **csfont
)

ax.set_ylabel(
    r'Small-worldness (ω)',
    fontsize=15,
    labelpad=10,
    **csfont
)



# Annotation
ax.axvline(x=1.1, linestyle="-.", linewidth=2.5, color=col_PT)
ax.axvline(x=2.6, linestyle="-.", linewidth=2.5, color=col_FT)


ax.text(
     0.61, 0.95, 'FT',
    transform=ax.transAxes,
    ha='left', va='top',
    color=col_FT,
    fontsize=13, 
    fontweight='bold'
    
)


ax.text(
    0.22, 0.95, 'PT',
    transform=ax.transAxes,
    ha='left', va='top',
    color=col_PT,
    fontsize=14, 
    fontweight='bold'
    
)

# xticks & yticks 
labels = ax.get_xticklabels()
ax.set_xticklabels(labels = labels, fontsize= 12, **csfont)

ax.yaxis.set_major_formatter(ScalarFormatter())
ax.ticklabel_format(axis='y', style='sci', scilimits=(-3, -3))
labels = ax.get_yticklabels()
ax.set_yticklabels(labels = labels, fontsize= 12, **csfont)

ax.text(0.04, 0.0095, r'$ 10^{-3}$',
        fontsize=8, **csfont)


# Grid
ax.grid(True, color='white', alpha=0.9)
ax.set_facecolor("#EAF4FA")

# Panel annotation
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

bbox = ax.yaxis.get_label().get_window_extent(renderer)

ylabel_x = ax.transAxes.inverted().transform(
    [(bbox.x0 + bbox.x1) / 2, 0]
)[0]

print(ylabel_x)

ax.text(
    ylabel_x, 0.95, "i",
    transform=ax.transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    "/home/mahdi/Desktop/figs/CM6/imgG.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)



# %% 
fig, ax= plt.subplots(1,3,figsize=(3*5.5,5))

for i in range(3):

    mask = df_auc['rng'] == 0+i
    
    x = df_auc[mask].ratio
    y = df_auc[mask].small_world
    
    a, b,c = np.polyfit(x, y, 2)
    
    
    
    
    x = np.array(x)
    
    ax[i].scatter(x, y, color='black', s=20)
    
    
    
    # style 
    fontsize = 13
    
    csfont = {'fontname':'serif'}
    
    ax[i].set_xlabel('Gyri-to-gyri Coupling', fontsize = fontsize, labelpad = 10, **csfont)
    ax[0].set_ylabel('Small-world (ω) ', fontsize = fontsize, labelpad = 10, **csfont)
    
    
    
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


for rng in range(3):

 
    mask_rng = df_auc['rng'] == rng
    
    x = df_auc[mask_rng].ratio
    y = df_auc[mask_rng].small_world
    
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    
    # print(p_value)
    p_vals.append(p_value)

# %% 

reject, pvals_corrected, _, _ = multipletests(p_vals, alpha=0.05, method='fdr_bh')


# %% 

os.chdir('/home/mahdi/Desktop/figs/fig-graph/')

from PIL import Image

# Open saved images
img1 = Image.open("img1-sw.png")
img2 = Image.open("img2-sw.png")
img3 = Image.open("img3-sw.png")

# Stack vertically
# 
height =img1.height+img2.height+img3.height
width = max(img1.width , img2.width , img3.width)


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (0,img1.height))
new_img.paste(img3, (0, img1.height + img2.height))


new_img.save("stacked_image-02.png")
new_img.show()

# %% 

os.chdir('/home/mahdi/Desktop/figs/fig-graph/')

from PIL import Image

# Open saved images
img1 = Image.open("stacked_image-01.png")
img2 = Image.open("stacked_image-02.png")

# Stack vertically
# 
height = max(img1.height , img2.height)
width = img1.width+ img2.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))


new_img.save("STA.png")
new_img.show()


# %% 

os.chdir('/home/mahdi/Desktop/figs/suppl-fig1/')

from PIL import Image

# Open saved images
img1 = Image.open("fig0s.png")
img2 = Image.open("fig1s.png")
img3 = Image.open("fig2s.png")

# resize

img1 = img1.resize((int(img1.width * 1.9), int(img1.height * 1.9)))


# Stack vertically
# 
height = img1.height 
width = img1.width + img2.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (img1.width,img2.height))


new_img.save("STA.png")
new_img.show()


# %% 

os.chdir('/home/mahdi/Desktop/figs/suppl-fig1/')

from PIL import Image

# Open saved images
img1 = Image.open("hhh.png")
img2 = Image.open("STA.png")

# Stack vertically
# 
height = img1.height+ img2.height
width = max(img1.width, img2.width)


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (0,img1.height))


new_img.save("ok.png")
new_img.show()



# %% 


# new plot : 

os.chdir('/home/mahdi/Desktop/figs/test6/')

from PIL import Image

# Open saved images
img1 = Image.open("imgE.png")
img2 = Image.open("imgF.png")
img3 = Image.open("imgG.png")

# resize

# img1 = img1.resize((int(img1.width * 1.9), int(img1.height * 1.9)))


# Stack vertically
# 
height =img1.height+img2.height+img3.height
width = max(img1.width , img2.width , img3.width)


new_img = Image.new('RGB', (width, height), color=(255,255,255))


x = int((img2.width - img1.width)/2)

new_img.paste(img1, (x,0))
new_img.paste(img2, (0,img1.height))
new_img.paste(img3, (0, img1.height + img2.height))


new_img.save("stacked_image-02.png")

new_img.show()

# %% 

os.chdir('/home/mahdi/Desktop/figs/test6')

from PIL import Image

# Open saved images
img1 = Image.open("stacked_image-01.png")
img2 = Image.open("stacked_image-02.png")

# Stack vertically
# 
height = max(img1.height , img2.height)
width = img1.width+ img2.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))


new_img.save("STA.png")
new_img.show()


# %% 

# new plot : 

os.chdir('/home/mahdi/Desktop/figs/CM6/')

from PIL import Image

# Open saved images
img1 = Image.open("imgE.tiff")
img2 = Image.open("imgF.tiff")
img3 = Image.open("imgG.tiff")

# resize

# img1 = img1.resize((int(img1.width * 1.9), int(img1.height * 1.9)))


# Stack vertically
# 
height =img1.height+img2.height+img3.height
width = max(img1.width , img2.width , img3.width)


new_img = Image.new('RGB', (width, height), color=(255,255,255))


x = int((img2.width - img1.width)/2)

new_img.paste(img1, (x,0))
new_img.paste(img2, (0,img1.height))
new_img.paste(img3, (0, img1.height + img2.height))


# new_img.save("stacked_image-02.png")

new_img.save(
    "stacked_image-02.tiff",
    format="TIFF",
    compression="tiff_lzw",
    dpi=(600, 600)
)


new_img.show()

# %% 

os.chdir('/home/mahdi/Desktop/figs/CM6')

from PIL import Image

# Open saved images
img1 = Image.open("stacked_image-01.tiff")
img2 = Image.open("stacked_image-02.tiff")

# Stack vertically
# 
height = max(img1.height , img2.height)
width = img1.width+ img2.width


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))


# new_img.save("STA.png")

new_img.save(
    "STA.tiff",
    format="TIFF",
    compression="tiff_lzw",
    dpi=(600, 600)
)



new_img.show()

