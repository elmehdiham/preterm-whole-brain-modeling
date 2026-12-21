#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Folder locations: set as environment variables, or edit here
import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.abspath("data"))
PROJECT_DIR = os.environ.get("PROJECT_DIR", os.path.abspath("."))
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(PROJECT_DIR, "figures"))
"""
Created on Mon Nov 10 23:09:47 2025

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
from scipy.stats import ks_2samp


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

SC = np.zeros((69,64,64))

for index, row in df_preterm.iloc[0:69].iterrows():
    
    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load SC
    directory =DATA_DIR + '/sc/preterm-born-term-scan'
    filename = directory + '/' + sub + '_sc.mat'
    # SC[index] = loadmat(filename)['sc']
    
    # For PT you have to change the order of gyri vs sucli 
     
    matrix = loadmat(filename)['sc']
    matrix = np.vstack([matrix[32:], matrix[:32]])
    SC[index] = np.hstack([matrix[:, 32:], matrix[:, :32]])

# Averging and Normalization of SCs : 
SC_avg = np.mean(SC, 0)
SC_norm = SC_avg*0.2 / SC_avg.max()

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

FCD_simulated = []

# Calculate FCD for each subject
FCD_subjects = [
    func.fcd(BOLD_signal_FT[sub, :, :])
    for sub in range(0,69)
]

# Extract upper triangular elements and pool
fcd_pooled_FT = np.concatenate([
    fcd[np.triu_indices_from(fcd, k=1)]
    for fcd in FCD_subjects
])


FCD_simulated = []

# Calculate FCD for each subject
FCD_subjects = [
    func.fcd(BOLD_signal_PT[sub, :, :])
    for sub in range(0,69)
]

# Extract upper triangular elements and pool
fcd_pooled_PT = np.concatenate([
    fcd[np.triu_indices_from(fcd, k=1)]
    for fcd in FCD_subjects
])



# %% 

# bifurcation parameters : 
    

slope = 1
bias = -0.02

a_values = bias + slope * GFC

plt.bar(range(64), a_values)
plt.xlabel("ROIs")
plt.ylabel("a ")


# %% 

# New simulation : 

k_parameters = np.arange(0,2,0.1)
seed_values = np.random.randint(100, 999, size=15)

#%% 

GFC_PT = np.zeros(64)
GFC_FT = np.zeros(64)

for i in range(64): 
    GFC_PT[i] = FC_avg_PT[i, :].sum()/64
    
for i in range(64): 
    GFC_FT[i] = FC_avg_FT[i, :].sum()/64

m = np.cov(GFC_PT, GFC_FT)[0][1]/np.var(GFC_PT)

# %% 

seed_values = np.random.randint(100, 999, size=30)

k_parameters = np.arange(0.5,5.5,0.25)

k_parameters = np.arange(0,12,1)

a_coeff_values = np.arange(0.75,7,0.25)

# 
#seed_values = np.array([123])


GFC = np.zeros(64)

for i in range(64): 
    GFC[i] = FC_avg_PT[i, :].sum()/64
    
# scale and bias f
scale_values = np.linspace(0, 10, 10)
bias_values = np.linspace(0, -0.03, 10)

ratio_values = np.arange(0.5,2,0.075)
ratio_values = np.arange(0.5,2,0.15)
ratio_values = np.arange(0.5,4,0.3)
# print("ok")

#
# Create folders for simulation : 
simulation_name = "GG(k=4)-random-nonGG"
simulation_dir = "simulation_results/" + simulation_name 
os.mkdir(simulation_dir)
os.mkdir(simulation_dir + "/simulated_signals")

# 
# 
# a value minimum errorSynch for k = 0.3
bias = -0.18
scale = 26


a_values = bias + scale * GFC
#a_values = a_values - a_values.mean() 
#a_values = [-0.01]*64
#a_values_shifted = np.zeros(64)
#a_values_shifted[:32] = a_values[32:]
#a_values_shifted[32:] = a_values[:32]

# 

seed = 123

# scale_values = np.arange(0,5,0.5)
# scale_values = np.arange(0,20,2)
# scale_values = np.arange(0,50,2)

# bias_values = np.arange(0,-0.1,-0.01)
# bias_values = np.arange(0,-0.2,-0.02)
# bias_values = np.arange(0,-0.5,-0.02)
# 

blocked = np.zeros_like(SC_norm, dtype=bool)
blocked[:32, :32] = True

# valid positions outside the block
valid_positions = np.where(~blocked)

# choose 9 random allowed entries
idx = np.random.choice(len(valid_positions[0]), size=32*32, replace=False)
r = valid_positions[0][idx]
c = valid_positions[1][idx]

# 

for seed in seed_values[:5]:
    print("seed :", seed)

# for scale in scale_values:
#     print("scale :", scale)

# for k in k_parameters:
#     print(f" k = {k}")

    
    # for bias in bias_values:
    #     print("  bias :", bias)
        
    #     a_values  = bias + scale * GFC


    for ratio in ratio_values:
        print(f" - ratio = {ratio}")

    # for k in k_parameters:
    #     print(f" - k = {k}")

    # for a_coeff in a_coeff_values:
    #     print("a_coeff :", a_coeff)

        # # update the ratio : 
        SC_new = np.copy(SC_norm)
        # SC_new[:32, :32] = ratio * SC_new[:32, :32]
        # SC_new[32:, 32:] = ratio * SC_new[32:, 32:] 
        SC_new[r,c] = ratio * SC_new[r, c]


        SC_new = SC_new * 0.2 / SC_new.max()
          
        model = HopfModel(Cmat = SC_new, Dmat= Delay)
        # model = HopfModel(Cmat=SC_norm, Dmat=Delay)
        
        model.params['K_gl'] = 4
        model.params['duration'] = 15*60*1000
        model.params['dt'] = 0.1

    
        model.params['a'] =  a_values
        model.params['w'] = 0.05 * 2 * np.pi
    
        #model.params['signalV'] = 5
        model.params['sigma_ou'] = 0.01
       # model.params['seed'] = 123
        model.params['seed'] = seed

        model.run()
    
        signal = model.outputs.x[:, ::3920]
        signal = signal[:, 30:]
        
        
        # filename = "/simulated_bold_scale_" + str(scale) + "bias" + str(bias) +'.npy'

        
        # filename = "/simulated_bold_k_" + str(k) + "_ratio_" + str(ratio) +'.npy'

        
        filename = "/simulated_bold_seed_" + str(seed) + "_ratio_" + str(ratio) +'.npy'
        # filename = "/simulated_bold_seed_" + str(seed) + "_k_" + str(k) +'.npy'
    
   #     filename = "/simulated_bold_seed_" + str(seed) + "_acoeff_" + str(a_coeff) +'.npy'

        # filename = "/simulated_bold_k_" + str(k) + "_acoeff_" + str(a_coeff) +'.npy'

        directory = simulation_dir + '/simulated_signals' + filename
        np.save(directory, signal) 
    
        
        del signal  

# %% 

seed_values = np.array([316, 562, 431, 871, 375])

# %% 


simulation_name = "kxGG(supplem)"
simulation_dir = "simulation_results/" + simulation_name 

directory = simulation_dir


# filename = "/seed_values.npy"
# directory = simulation_dir + filename
# np.save(directory, seed_values) 


# 
# # 

filename = "/k_parameters.npy"
directory = simulation_dir + filename
np.save(directory, k_parameters) 


# # # # 
filename = "/ratio_values.npy"
directory = simulation_dir + filename
np.save(directory, ratio_values) 

# filename = "/a_coeff_values.npy"
# directory = simulation_dir + filename
# np.save(directory, ratio_values) 

# filename = "/scale_values.npy"
# directory = simulation_dir + filename
# np.save(directory, k_parameters) 


# # # # # 
# filename = "/bias_values.npy"
# directory = simulation_dir + filename
# np.save(directory, ratio_values) 



# %% 

# Fit FC and KS distance 

# columns = ['seed', 'a_coeff', 'fit_fc_ft', 'ks_fcd_ft','fit_fc_pt', 'ks_fcd_pt']
# columns = ['k', 'a_coeff', 'fit_fc_ft', 'ks_fcd_ft','fit_fc_pt', 'ks_fcd_pt']



# columns = ['seed', 'ratio', 'fit_fc_pt', 'ks_fcd_pt']
# columns = ['seed', 'ratio', 'fit_fc_ft', 'ks_fcd_ft']

# columns = ['seed', 'ratio', 'fit_fc_ft', 'ks_fcd_ft','fit_fc_pt', 'ks_fcd_pt']

# columns = ['seed', 'k', 'fit_fc_ft', 'ks_fcd_ft','fit_fc_pt', 'ks_fcd_pt']
columns = ['k', 'ratio', 'fit_fc_ft', 'ks_fcd_ft','fit_fc_pt', 'ks_fcd_pt']


# columns = ['scale', 'bias','ks_fcd_pt']
# columns = ['scale', 'bias','fit_fc_pt','ks_fcd_pt']


dg = pd.DataFrame(columns=columns)

# %% 

# Compute FC fit and FCD distance from the simulated signals 


# simulation_name = "GG(k=6)-+"
simulation_dir = "simulation_results/" + simulation_name 

directory = simulation_dir


# directory = 'simulation_results/seedxratio(k=4)'

# filename = directory + '/seed_values.npy'
# seed_values = np.load(filename)

# filename = directory + '/k_parameters.npy'
# k_parameters = np.load(filename)


filename = directory + '/ratio_values.npy'
ratio_values = np.load(filename)

# filename = directory + '/a_coeff_values.npy'
# a_coeff_values = np.load(filename)


# filename = directory + '/scale_values.npy'
# scale_values = np.load(filename)

# filename = directory + '/bias_values.npy'
# bias_values = np.load(filename)




# %% 

# Compute Fit and Distance KS 

# simulation_name = "test-a-coeff-5"
# simulation_dir = "simulation_results/" + simulation_name 

#simulation_dir = 'simulation_results//SeedXGCoupling'
directory = simulation_dir + '/simulated_signals'

# for scale in scale_values[18:]: 

for k in k_parameters: 

# for seed in seed_values[:5]:
    for ratio in ratio_values: 
    # for bias in bias_values:
        # for k in k_parameters: 
  #  for a_coeff in a_coeff_values: 

            print(len(dg))
            # filename = directory + '/simulated_bold_seed_' + str(seed) + '_k_' + str(k) + '.npy'
    
            #filename = directory + '/simulated_bold_seed_' + str(seed) + '_acoeff_' + str(a_coeff) + '.npy'
         #   filename = directory + '/simulated_bold_k_' + str(k) + '_acoeff_' + str(a_coeff) + '.npy'
    
            # filename = directory + '/simulated_bold_seed_' + str(seed) + '_ratio_' + str(ratio) + '.npy'
            filename = directory + '/simulated_bold_k_' + str(k) + '_ratio_' + str(ratio) + '.npy'
    
            # filename = directory + "/simulated_bold_scale_" + str(scale) + "bias" + str(bias) +'.npy'

    
            signal = np.load(filename)
            fit_fc_ft = func.matrix_correlation(func.fc(signal), FC_avg_FT)   
            fit_fc_pt = func.matrix_correlation(func.fc(signal), FC_avg_PT)   

            FCD_simulated.append(func.fcd(signal))
           
            fcd_sim_pooled = np.concatenate([
                 fcd[np.triu_indices_from(fcd, k=1)]
                 for fcd in FCD_simulated
                  ])

            ks_fcd_ft, p = ks_2samp(fcd_pooled_FT, fcd_sim_pooled)
            ks_fcd_pt, p = ks_2samp(fcd_pooled_PT, fcd_sim_pooled)

            
            del signal
          #  new_row = [seed, a_coeff, fit_fc_ft, ks_fcd_ft, fit_fc_pt, ks_fcd_pt]    
            # new_row = [k, ratio, fit_fc_ft, ks_fcd_ft, fit_fc_pt, ks_fcd_pt]    
            # new_row = [scale, bias,ks_fcd_pt]
            # new_row = [scale, bias,fit_fc_pt, ks_fcd_pt]

    
            # new_row = [seed, ratio, fit_fc_pt, ks_fcd_pt]
            # new_row = [seed, ratio, fit_fc_ft, ks_fcd_ft]
    
            # new_row = [seed, k, fit_fc_ft, ks_fcd_ft,fit_fc_pt, ks_fcd_pt]    
            new_row = [k, ratio, fit_fc_ft, ks_fcd_ft,fit_fc_pt, ks_fcd_pt]    
    
    
            dg.loc[len(dg)] = new_row

# %% 

# Save the dataframe    

filename = simulation_dir + '/hh.csv'
dg.to_csv(filename,index=False)

# %% 

# Load    

simulation_dir = 'simulation_results/GG(k=6)-+'
directory = simulation_dir 

# filename = directory + '/seed_values.npy'
# seed_values = np.load(filename)

# filename = directory + '/ratio_values.npy'
# ratio_values = np.load(filename)


filename = simulation_dir + '/hh.csv'
dg = pd.read_csv(filename)


# %% 

from matplotlib.colors import LinearSegmentedColormap

dg['scale'] = dg['scale'].round(4) 
dg['bias'] = dg['bias'].round(4) 

pivot_dg = dg.pivot_table(index='scale', columns='bias', values='ks_fcd_pt')

pivot_dg = pivot_dg.iloc[::1]
pivot_dg = pivot_dg.iloc[:, ::1]

plt.figure(figsize=(6, 5))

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


im = plt.imshow(pivot_dg.values,
                cmap=cmap,
                aspect='auto',
                vmin=pivot_dg.values.min(),
                vmax=pivot_dg.values.max())



fontsize = 13

csfont = {'fontname':'serif'}

# Add labels and colorbar
plt.colorbar(im, label='')
plt.xlabel('bias', fontsize = fontsize, c= 8, **csfont)
plt.ylabel('scale', fontsize = fontsize, labelpad = 8, **csfont)
plt.title('KS distance DFC (PT)')


step = 5  # or 3, 4 depending on density

plt.xticks(
    ticks=range(0, len(pivot_dg.columns), step),
    labels=pivot_dg.columns[::step],
    rotation=90,
    ha='center'
)

plt.yticks(
    ticks=range(0, len(pivot_dg.index), step),
    labels=pivot_dg.index[::step]
)

plt.tight_layout()
plt.show()



# %% 

from matplotlib.colors import LinearSegmentedColormap

fig, ax= plt.subplots(figsize=(6, 5))
dg['ratio'] = dg['ratio'].round(4)
dg['k'] = dg['k'].round(4)

pivot_dg = dg.pivot_table(index='ratio', columns='k', values='ks_fcd_pt').T


vals = pivot_dg.values.flatten()
quantiles = np.quantile(vals, [0, 0.05, 0.15, 0.15, 0.2, 0.8, 1.0])

colors = [
    "#ffffff",
    "#fcfdbf",
    "#f9973c",
    "#de4968",
    "#8c2981",
    "#3b0f70",
    "#0b0620"
]

colors = [
    "#fde725",
    "#a0da39",
    "#4ac16d",
    "#1fa187",
    "#277f8e",
    "#365c8d",
    "#46327e",
    "#440154"
]


q_norm = (quantiles - quantiles.min()) / (quantiles.max() - quantiles.min())

cmap = LinearSegmentedColormap.from_list(
    "quantile_cmap",
    list(zip(q_norm, colors)),
    N=256
)

im = ax.imshow(
    pivot_dg.values,
                cmap=cmap,

    aspect='auto',
    vmin=pivot_dg.values.min(),
    vmax=pivot_dg.values.max()
)


fontsize = 13

csfont = {'fontname':'serif'}

fig.colorbar(im)
ax.set_xlabel('Gyri-to-gyri coupling', fontsize=13, labelpad=10, **csfont)
ax.set_ylabel('Global coupling', fontsize=13, labelpad = 5, **csfont)
ax.set_title('KS distance DFC (PT)', fontsize= 13, pad = 10, **csfont)

# Show only every other tick
x_ticks = range(0, len(pivot_dg.columns), 2)  # Every 2nd tick
x_labels = [pivot_dg.columns[i] for i in x_ticks]
plt.xticks(x_ticks, x_labels, rotation=90)

y_ticks = range(0, len(pivot_dg.index), 2)  # Every 2nd tick
y_labels = [pivot_dg.index[i] for i in y_ticks]
ax.set_yticks(y_ticks, y_labels)


# -----------------------------
# ⭐ ADD THE SIGN IN ONE CELL
# -----------------------------
target_ratio = 1.1
target_k = 4.0

# because pivot is (k x ratio)
x_idx = list(pivot_dg.columns).index(target_ratio)
y_idx = list(pivot_dg.index).index(target_k)

ax.text(
    x_idx, y_idx,
    "*",
    ha='center',
    va='center',
    color='black',
    fontsize=16,
    fontweight='bold'
)

# -----------------------------
# ⭐ ADD THE SIGN IN ONE CELL
# -----------------------------
target_ratio = 2.0
target_k = 3.0

# because pivot is (k x ratio)
x_idx = list(pivot_dg.columns).index(target_ratio)
y_idx = list(pivot_dg.index).index(target_k)

ax.text(
    x_idx, y_idx,
    "+",
    ha='center',
    va='center',
    color='black',
    fontsize=16,
    fontweight='bold'
)

# Get y-label x-position in axes coordinates
y_label_x = ax.yaxis.get_label().get_position()[0]

# # Add panel label "A" above title, aligned with y-label
# ax.text(y_label_x - 0.18 , 1, "E", transform=ax.transAxes,
#         fontsize=20, fontweight='bold', va='bottom', ha='center')

fig.tight_layout()


# %% 

from matplotlib.colors import LinearSegmentedColormap


fig, ax= plt.subplots(figsize=(6, 5))

dg['ratio'] = dg['ratio'].round(4)
dg['k'] = dg['k'].round(4)

pivot_dg = dg.pivot_table(index='ratio', columns='k', values='ks_fcd_ft').T


vals = pivot_dg.values.flatten()
quantiles = np.quantile(vals, [0, 0.05, 0.15, 0.15, 0.2, 0.8, 1.0])

colors = [
    "#ffffff",
    "#fcfdbf",
    "#f9973c",
    "#de4968",
    "#8c2981",
    "#3b0f70",
    "#0b0620"
]

colors = [
    "#ffffff",
    "#e0f3f8",
    "#abd9e9",
    "#74add1",
    "#4575b4",
    "#313695",
    "#0b1f3a"
]

colors = [
    "#ffffff",
    "#edf8fb",
    "#ccece6",
    "#99d8c9",
    "#66c2a4",
    "#2ca25f",
    "#00441b"
]

colors = [
    "#ffffff",
    "#fff7bc",
    "#fec44f",
    "#fe9929",
    "#ec7014",
    "#cc4c02",
    "#662506"
]

colors = [
    "#440154",
    "#482878",
    "#3e4989",
    "#31688e",
    "#26828e",
    "#1f9e89",
    "#35b779",
    "#6ece58",
    "#b5de2b",
    "#fde725"
]

colors = [
    "#fde725",
    "#a0da39",
    "#4ac16d",
    "#1fa187",
    "#277f8e",
    "#365c8d",
    "#46327e",
    "#440154"
]
q_norm = (quantiles - quantiles.min()) / (quantiles.max() - quantiles.min())

cmap = LinearSegmentedColormap.from_list(
    "quantile_cmap",
    list(zip(q_norm, colors)),
    N=256
)

im = ax.imshow(
    pivot_dg.values,
                cmap=cmap,

    aspect='auto',
    vmin=pivot_dg.values.min(),
    vmax=pivot_dg.values.max()
)

fontsize = 13

csfont = {'fontname':'serif'}

fig.colorbar(im)
ax.set_xlabel('Gyri-to-gyri coupling', fontsize=13, labelpad=10, **csfont)
ax.set_ylabel('Global coupling', fontsize=13, labelpad = 5, **csfont)
ax.set_title('KS distance DFC (FT)', fontsize= 13, pad = 10, **csfont)

# Show only every other tick
x_ticks = range(0, len(pivot_dg.columns), 2)  # Every 2nd tick
x_labels = [pivot_dg.columns[i] for i in x_ticks]
ax.set_xticks(x_ticks, x_labels, rotation=90)

y_ticks = range(0, len(pivot_dg.index), 2)  # Every 2nd tick
y_labels = [pivot_dg.index[i] for i in y_ticks]
ax.set_yticks(y_ticks, y_labels)


# -----------------------------
# ⭐ ADD THE SIGN IN ONE CELL
# -----------------------------
target_ratio = 2.3
target_k = 6.0

# because pivot is (k x ratio)
x_idx = list(pivot_dg.columns).index(target_ratio)
y_idx = list(pivot_dg.index).index(target_k)

ax.text(
    x_idx, y_idx,
    "*",
    ha='center',
    va='center',
    color='black',
    fontsize=16,
    fontweight='bold'
)


# -----------------------------
# ⭐ ADD THE SIGN IN ONE CELL
# -----------------------------
target_ratio = 3.2
target_k = 5.0

# because pivot is (k x ratio)
x_idx = list(pivot_dg.columns).index(target_ratio)
y_idx = list(pivot_dg.index).index(target_k)

ax.text(
    x_idx, y_idx,
    "+",
    ha='center',
    va='center',
    color='black',
    fontsize=16,
    fontweight='bold'
)


fig.tight_layout()
fig.show()

# %% 


# Save the images 

os.chdir(FIG_DIR + '/suppl-fig00')

from PIL import Image

# Open saved images
img1 = Image.open("figPT.png")
img2 = Image.open("figFT.png")


# Stack vertically

height = max(img1.height, img2.height)
width = img1.width + img2.width 


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width +10,0))




new_img.save("stacked_image.png")
new_img.show()

# %% 

os.chdir(PROJECT_DIR)

# %% 

simulation_name = "kxGG(supplem)"
simulation_dir = "simulation_results/" + simulation_name 

directory = simulation_dir + '/simulated_signals'

# Load parameters 
filename = simulation_dir + '/k_parameters.npy'
k_parameters = np.load(filename)

# filename = simulation_dir + '/seed_values.npy'
# seed_values = np.load(filename)

filename = simulation_dir + '/ratio_values.npy'
ratio_values = np.load(filename)

# %% 


# Compute global synch and metastability
columns = ['k', 'ratio', 'mean_synch', 'metastability']

dg = pd.DataFrame(columns=columns)


# %% 

dg['mean_synch'] = 0
dg['metastability'] = 0

# %% 

#for index, row in dg.iterrows():
for k in k_parameters: 
# for seed in seed_values:
    # for k in k_parameters:
    for ratio in ratio_values:


        print(len(dg))
    
        
        #seed = int(dg.iloc[index].seed)
        #k = dg.iloc[index].k
        
        # filename = directory + '/simulated_bold_seed_' + str(seed) + '_k_' + str(k) + '.npy'
        # filename = directory + '/simulated_bold_seed_' + str(seed) + '_ratio_' + str(ratio) + '.npy'
        filename = directory + '/simulated_bold_k_' + str(k) + '_ratio_' + str(ratio) + '.npy'

        signal = np.load(filename)
    
        signal = signal[:, 50:-50]
        a = Phase_new(signal, [0.04, 0.07])
        b = phase_coherence(a)
        kop=b[50:-50]
        mean_synch = kop.mean()
        metastability = kop.std()
        
        
        # new_row = [seed,k, mean_synch, metastability]    
        # new_row = [seed,ratio, mean_synch, metastability]    
        new_row = [k,ratio, mean_synch, metastability]    


        dg.loc[len(dg)] = new_row
        
        

        
        #dg.loc[index, 'mean_synch'] = mean_synch
        #dg.loc[index, 'metastability'] = metastability

# %% 

from matplotlib.colors import LinearSegmentedColormap

fig, ax= plt.subplots(figsize=(6, 5))
dg['ratio'] = dg['ratio'].round(4)
dg['k'] = dg['k'].round(4)

pivot_dg = dg.pivot_table(index='ratio', columns='k', values='mean_synch').T


vals = pivot_dg.values.flatten()
quantiles = np.quantile(vals, [0, 0.15, 0.3, 0.45, 0.6, 0.75, 1.0])

colors = [
    "#ffffff",
    "#fcfdbf",
    "#f9973c",
    "#de4968",
    "#8c2981",
    "#3b0f70",
    "#0b0620"
]

colors = [
    "#ffffff",
    "#d1f7ff",
    "#7ad3f5",
    "#2a9df4",
    "#6a4c93",
    "#3b1c5c",
    "#120018"
]





q_norm = (quantiles - quantiles.min()) / (quantiles.max() - quantiles.min())

cmap = LinearSegmentedColormap.from_list(
    "quantile_cmap",
    list(zip(q_norm, colors)),
    N=256
)

im = ax.imshow(
    pivot_dg.values,
                cmap=cmap,

    aspect='auto',
    vmin=pivot_dg.values.min(),
    vmax=pivot_dg.values.max()
)


fontsize = 13

csfont = {'fontname':'Helvetica'}

fig.colorbar(im)
ax.set_xlabel('Gyri-to-gyri coupling', fontsize=13, labelpad=10, **csfont)
ax.set_ylabel('Global coupling', fontsize=13, labelpad = 5, **csfont)
ax.set_title('Mean Synchronization', fontsize= 13, pad = 10, **csfont)

# Show only every other tick
x_ticks = range(0, len(pivot_dg.columns), 2)  # Every 2nd tick
x_labels = [pivot_dg.columns[i] for i in x_ticks]
plt.xticks(x_ticks, x_labels, rotation=90)

y_ticks = range(0, len(pivot_dg.index), 2)  # Every 2nd tick
y_labels = [pivot_dg.index[i] for i in y_ticks]
ax.set_yticks(y_ticks, y_labels)


# -----------------------------
# ⭐ ADD THE SIGN IN ONE CELL
# -----------------------------
target_ratio = 1.1
target_k = 4.0

# because pivot is (k x ratio)
x_idx = list(pivot_dg.columns).index(target_ratio)
y_idx = list(pivot_dg.index).index(target_k)

ax.text(
    x_idx, y_idx,
    "PT*",
    ha='center',
    va='center',
    color='black',
    fontsize=12,
    fontweight='bold'
)

# -----------------------------
# ⭐ ADD THE SIGN IN ONE CELL
# -----------------------------
target_ratio = 2.0
target_k = 3.0

# because pivot is (k x ratio)
x_idx = list(pivot_dg.columns).index(target_ratio)
y_idx = list(pivot_dg.index).index(target_k)

ax.text(
    x_idx, y_idx,
    "PT+",
    ha='center',
    va='center',
    color='black',
    fontsize=12,
    fontweight='bold'
)

# -----------------------------
# ⭐ ADD THE SIGN IN ONE CELL
# -----------------------------
target_ratio = 2.3
target_k = 6.0

# because pivot is (k x ratio)
x_idx = list(pivot_dg.columns).index(target_ratio)
y_idx = list(pivot_dg.index).index(target_k)

ax.text(
    x_idx, y_idx,
    "FT*",
    ha='center',
    va='center',
    color='white',
    fontsize=12,
    fontweight='bold'
)


# -----------------------------
# ⭐ ADD THE SIGN IN ONE CELL
# -----------------------------
target_ratio = 3.2
target_k = 5.0

# because pivot is (k x ratio)
x_idx = list(pivot_dg.columns).index(target_ratio)
y_idx = list(pivot_dg.index).index(target_k)

ax.text(
    x_idx, y_idx,
    "FT+",
    ha='center',
    va='center',
    color='white',
    fontsize=12,
    fontweight='bold'
)



# # Get y-label x-position in axes coordinates
# y_label_x = ax.yaxis.get_label().get_position()[0]

# # Add panel label "A" above title, aligned with y-label
# ax.text(y_label_x - 0.18 , 1, "D", transform=ax.transAxes,
#         fontsize=20, fontweight='bold', va='bottom', ha='center')

# fig.tight_layout()



# Get ylabel position in display coordinates
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

bbox = ax.yaxis.get_label().get_window_extent(renderer)

ylabel_x = ax.transAxes.inverted().transform(
    [(bbox.x0 + bbox.x1) / 2, 0]
)[0]

print(ylabel_x)


ax.text(
    ylabel_x, 1, "d",
    transform=ax.transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)

fig.savefig(
    FIG_DIR + '/CM5/fig-synch.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)




# %% 

from matplotlib.colors import LinearSegmentedColormap


fig, ax= plt.subplots(figsize=(6, 5))

dg['ratio'] = dg['ratio'].round(4)
dg['k'] = dg['k'].round(4)

pivot_dg = dg.pivot_table(index='ratio', columns='k', values='metastability').T


vals = pivot_dg.values.flatten()
quantiles = np.quantile(vals, [0, 0.15, 0.3, 0.45, 0.6, 0.75, 1.0])

colors = [
    "#ffffff",
    "#fcfdbf",
    "#f9973c",
    "#de4968",
    "#8c2981",
    "#3b0f70",
    "#0b0620"
]

colors = [
    "#ffffff",
    "#e0f3f8",
    "#abd9e9",
    "#74add1",
    "#4575b4",
    "#313695",
    "#0b1f3a"
]

colors = [
    "#ffffff",
    "#edf8fb",
    "#ccece6",
    "#99d8c9",
    "#66c2a4",
    "#2ca25f",
    "#00441b"
]


q_norm = (quantiles - quantiles.min()) / (quantiles.max() - quantiles.min())

cmap = LinearSegmentedColormap.from_list(
    "quantile_cmap",
    list(zip(q_norm, colors)),
    N=256
)

im = ax.imshow(
    pivot_dg.values,
                cmap=cmap,

    aspect='auto',
    vmin=pivot_dg.values.min(),
    vmax=pivot_dg.values.max()
)

fontsize = 13

csfont = {'fontname':'Helvetica'}

fig.colorbar(im)
ax.set_xlabel('Gyri-to-gyri coupling', fontsize=13, labelpad=10, **csfont)
ax.set_ylabel('Global coupling', fontsize=13, labelpad = 5, **csfont)
ax.set_title('Metastability', fontsize= 13, pad = 10, **csfont)

# Show only every other tick
x_ticks = range(0, len(pivot_dg.columns), 2)  # Every 2nd tick
x_labels = [pivot_dg.columns[i] for i in x_ticks]
ax.set_xticks(x_ticks, x_labels, rotation=90)

y_ticks = range(0, len(pivot_dg.index), 2)  # Every 2nd tick
y_labels = [pivot_dg.index[i] for i in y_ticks]
ax.set_yticks(y_ticks, y_labels)


# -----------------------------
# ⭐ ADD THE SIGN IN ONE CELL
# -----------------------------
target_ratio = 2.3
target_k = 6.0

# because pivot is (k x ratio)
x_idx = list(pivot_dg.columns).index(target_ratio)
y_idx = list(pivot_dg.index).index(target_k)

ax.text(
    x_idx, y_idx,
    "FT*",
    ha='center',
    va='center',
    color='black',
    fontsize=12,
    fontweight='bold'
)


# -----------------------------
# ⭐ ADD THE SIGN IN ONE CELL
# -----------------------------
target_ratio = 3.2
target_k = 5.0

# because pivot is (k x ratio)
x_idx = list(pivot_dg.columns).index(target_ratio)
y_idx = list(pivot_dg.index).index(target_k)

ax.text(
    x_idx, y_idx,
    "FT+",
    ha='center',
    va='center',
    color='black',
    fontsize=12,
    fontweight='bold'
)

# -----------------------------
# ⭐ ADD THE SIGN IN ONE CELL
# -----------------------------
target_ratio = 1.1
target_k = 4.0

# because pivot is (k x ratio)
x_idx = list(pivot_dg.columns).index(target_ratio)
y_idx = list(pivot_dg.index).index(target_k)

ax.text(
    x_idx, y_idx,
    "PT*",
    ha='center',
    va='center',
    color='black',
    fontsize=12,
    fontweight='bold'
)

# -----------------------------
# ⭐ ADD THE SIGN IN ONE CELL
# -----------------------------
target_ratio = 2.0
target_k = 3.0

# because pivot is (k x ratio)
x_idx = list(pivot_dg.columns).index(target_ratio)
y_idx = list(pivot_dg.index).index(target_k)

ax.text(
    x_idx, y_idx,
    "PT+",
    ha='center',
    va='center',
    color='black',
    fontsize=12,
    fontweight='bold'
)


fig.tight_layout()
fig.show()

fig.savefig(
    FIG_DIR + '/CM5/fig-meta.tiff',
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

# %% 

os.chdir(FIG_DIR + '/suppl-fig01')

from PIL import Image

# Open saved images
img1 = Image.open("fig-synch.png")
img2 = Image.open("fig-meta.png")


# Stack vertically

height = max(img1.height, img2.height)
width = img1.width + img2.width 


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))


new_img.save("KxGG(synch).png")
new_img.show()


# %% 

os.chdir(FIG_DIR + '/test5')

from PIL import Image

# Open saved images
img1 = Image.open("fig-synch.png")
img2 = Image.open("fig-meta.png")


# Stack vertically

height = max(img1.height, img2.height)
width = img1.width + img2.width 


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))




new_img.save("KxGG(synch).png")
new_img.show()


# %% 

os.chdir(FIG_DIR + '/CM5')

from PIL import Image

# Open saved images
img1 = Image.open("fig-synch.tiff")
img2 = Image.open("fig-meta.tiff")


# Stack vertically

height = max(img1.height, img2.height)
width = img1.width + img2.width 


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))




new_img.save(
    "KxGG(synch).tiff",
    format="TIFF",
    compression="tiff_lzw",
    dpi=(600, 600)
)
new_img.show()