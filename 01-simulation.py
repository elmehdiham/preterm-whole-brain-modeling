#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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

os.chdir('/home/mahdi/PhD/whole-brain-modeling')

# %% 

from Utilities.synchfunc import Phase_new, phase_coherence

# %% 

#current_directory = os.getcwd()

# %% 

# Import metadata of subjects  

df_term = pd.read_csv('/home/mahdi/PhD/preterm_gyri_sucli/matched-term-subjects.csv')
df_preterm = pd.read_csv('/home/mahdi/PhD/preterm_gyri_sucli/matched-preterm-subjects.csv')

# %% 

# Import SC matrices 

SC = np.zeros((69,64,64))

for index, row in df_preterm.iloc[0:69].iterrows():
    
    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load SC
    directory ='/home/mahdi/PhD/Data/1/sc/preterm-born-term-scan'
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

(a_values[:32] > a_values[32:]).sum()

# %% 



# %% 

# New simulation : 

k_parameters = np.arange(0,2,0.1)
seed_values = np.random.randint(100, 999, size=15)

# %% 

#%% 

GFC_PT = np.zeros(64)
GFC_FT = np.zeros(64)

for i in range(64): 
    GFC_PT[i] = FC_avg_PT[i, :].sum()/64
    
for i in range(64): 
    GFC_FT[i] = FC_avg_FT[i, :].sum()/64

m = np.cov(GFC_PT, GFC_FT)[0][1]/np.var(GFC_PT)

# %% 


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


#dg['k']= np.tile(k_parameters, 30)
# %% 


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

os.chdir('/home/mahdi/Desktop/figs/suppl-fig00')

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



# %% 

os.chdir('/home/mahdi/PhD/whole-brain-modeling')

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
    "/home/mahdi/Desktop/figs/CM5/fig-synch.tiff",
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
    "/home/mahdi/Desktop/figs/CM5/fig-meta.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

# %% 

os.chdir('/home/mahdi/Desktop/figs/suppl-fig01')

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

os.chdir('/home/mahdi/Desktop/figs/test5')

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

os.chdir('/home/mahdi/Desktop/figs/CM5')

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





# %% 

min_index = dg['ks_fcd_pt'].idxmin()

# Get the entire row
min_row = dg.loc[min_index]
print(min_row)


# %% 

df_sorted = dg.sort_values('ks_fcd_pt')
print(df_sorted)

# %% 

plt.plot(26 * GFC -0.18)

# %% 

y = 26 * GFC -0.18
x = np.arange(64)
# %% 

fig, ax = plt.subplots(figsize=(9,5))

ax.stem(x, y, linefmt='b-', markerfmt='bx', basefmt='r-')
plt.axhline(y=0, color='red', linestyle='-', linewidth=1)

ax.set_xlabel("regions")
ax.set_ylabel("a values")


# %% 


ttest_ind(y[:32], y[32:], alternative='greater')

# %% 

plt.boxplot([y[:32], y[32:]])

# %% 

import matplotlib.pyplot as plt
import numpy as np

# Sample data
x = np.array([1, 2, 3, 4, 5, 6, 7])
y = np.array([3, -2, 4, -1, 2, -3, 5])

# Create stem plot (vertical lines from zero to points)
plt.stem(x, y, linefmt='b-', markerfmt='bo', basefmt='r-')

# %% 

from matplotlib.colors import LinearSegmentedColormap

# Temporary (Coupling x Ratio)

dg['k'] = dg['k'].round(4) 
dg['ratio'] = dg['ratio'].round(4) 

pivot_dg = dg.pivot_table(index='k', columns='ratio', values='ks_fcd_ft')

pivot_dg = pivot_dg.iloc[::1]
pivot_dg = pivot_dg.iloc[:, ::1]

plt.figure(figsize=(6, 5))


vals = pivot_dg.values.flatten()
quantiles = np.quantile(vals, [0, 0.05, 0.25, 0.5, 0.7, 0.9, 1.0])


# --- 1) Define your non-linear color anchors ---
values = np.array([0.10,0.115, 0.12, 0.2, 0.6,  0.8])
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
plt.xlabel('Gyri-to-gyri coupling', fontsize = fontsize, labelpad = 8, **csfont)
plt.ylabel('Global Coupling', fontsize = fontsize, labelpad = 8, **csfont)
plt.title('KS distance DFC (PT)')





# Set tick labels
plt.xticks(ticks=range(len(pivot_dg.columns)),
           labels=pivot_dg.columns,
           rotation=90,
           ha='center')
plt.yticks(ticks=range(len(pivot_dg.index)), labels=pivot_dg.index)

plt.tight_layout()
plt.show()


# %% 
min_ks_ft = dg['ks_fcd_ft'].min()
dg.loc[dg['ks_fcd_ft'] == min_ks_ft, ['k', 'ratio']]

# %% 

min_ks_pt = dg['ks_fcd_pt'].min()
dg.loc[dg['ks_fcd_pt'] == min_ks_pt, ['k', 'ratio']]

# %% 

dg.loc[dg['k'] == 1.5]

# %% 

x = dg.loc[dg['k'] == 1.9].ks_fcd_pt
y = dg.loc[dg['k'] == 1.7].ks_fcd_pt
z = dg.loc[dg['k'] == 1.8].ks_fcd_pt

a = dg.loc[dg['k'] == 1.8].ratio 
plt.plot(a, x)
plt.plot(a, y)
plt.plot(a, z)


# %% 

simulation_dir
ax[0].set_ylabel("FC correlation", fontsize = fontsize, labelpad = 6, **csfont)
ax[1].set_ylabel("KS Distance DFC", fontsize = fontsize, labelpad = 6, **csfont)

ax[1].set_xlabel("Global Coupling", fontsize = fontsize, labelpad = 6, **csfont)

labels = ax[0].get_xticklabels()
ax[0].set_xticklabels(labels = labels, fontsize= 10, **csfont)



# %% 

#k_list = [1.1, 1.2, 1.3, 1.4]

fig, ax = plt.subplots(2)

dg_copy = dg[dg.k == 0.7]
ax[0].plot(dg_copy.ratio, dg_copy.ks_fcd_pt, 'r*-')

dg_copy = dg[dg.k == 1.2]
ax[1].plot(dg_copy.ratio, dg_copy.ks_fcd_ft, 'b*-')

ax[1].set_xlabel("gyri-to-gyri coupling")
ax[0].set_ylabel("KS distance PT")
ax[1].set_ylabel("KS distance FT")

# %% 
# print heatmap (Fit - FC)

fig, ax = plt.subplots(2, figsize = (5,7))

#ax[0].plot(dg.ratio, dg.fit_fc_ft, 'b-*')
#ax[0].plot(dg.ratio, dg.fit_fc_pt, 'r-*')

ax[0].plot(dg.ratio, dg.fit_fc_ft, 'b-*')
ax[0].plot(dg.ratio, dg.fit_fc_pt, 'r-*')


ax[0].set_ylabel('Fit FC')



#ax[1].plot(dg.ratio, dg.ks_fcd_ft, 'b-*')
#ax[1].plot(dg.ratio, dg.ks_fcd_pt, 'r-*')

ax[1].plot(dg.k, dg.ks_fcd_ft, 'b-*')
ax[1].plot(dg.k, dg.ks_fcd_pt, 'r-*')


ax[1].set_ylabel('KS distance')
ax[1].set_xlabel('Global Coupling')


fig.legend(["FT", "PT"])

# %% 

simulation_name = "SEEDxratio(k=6)(fNEW)"
simulation_dir = "simulation_results/" + simulation_name 

dg = pd.read_csv(simulation_dir + "/SEEDxratio(k=6)(fNEW).csv")


# %% 



result = dg.groupby('ratio').agg({
    'fit_fc_ft': ['mean', 'std'],
    'ks_fcd_ft': ['mean', 'std'],
    'fit_fc_pt': ['mean', 'std'],
    'ks_fcd_pt': ['mean', 'std']
}).round(4)

print(result)


# %%
 

#%% 
fig, ax = plt.subplots(2,1, figsize=(5,8))


ax[0].plot(ratio_values, result.fit_fc_pt['mean'], '--*', color='red', linewidth=1, label='Mean signal')
ax[0].plot(ratio_values, result.fit_fc_ft['mean'],  '--*', color='blue', linewidth=1, label='Mean signal')

ax[1].plot(ratio_values, result.ks_fcd_pt['mean'],  '--*', color='red', linewidth=1, label='Mean signal')

ax[1].plot(ratio_values, result.ks_fcd_ft['mean'], '--*', color='blue', linewidth=1, label='Mean signal')


#
# resul

ax[0].fill_between(
    ratio_values, 
    result.fit_fc_pt['mean'] - 0.5 * result.fit_fc_pt['std'], 
    result.fit_fc_pt['mean'] + 0.5 * result.fit_fc_pt['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)


ax[0].fill_between(
    ratio_values, 
    result.fit_fc_ft['mean'] - 0.5 * result.fit_fc_pt['std'], 
    result.fit_fc_ft['mean'] + 0.5 * result.fit_fc_pt['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)





# Shade the region for mean ± standard error
ax[1].fill_between(
    ratio_values, 
    result.ks_fcd_pt['mean'] - 1.5* result.ks_fcd_pt['std'], 
    result.ks_fcd_pt['mean'] + 1.5 * result.ks_fcd_pt['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)

ax[1].fill_between(
    ratio_values, 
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
ax[0].legend(["PT", "FT"], loc="upper right")
ax[1].legend(["PT", "FT"], loc="upper right")

# %% 
# %% 
i = 4

x = k_parameters
y = dg[dg.seed == seed_values[i]].ks_fcd_pt

plt.plot(x, y)

# %% 

# Compute FC fit and FCD distance from the simulated signals 


simulation_name = "seedxratio(k=2)"
simulation_dir = "simulation_results/" + simulation_name 

directory = simulation_dir

# filename = directory + '/k_parameters.npy'
# k_parameters = np.load(filename)


filename = directory + '/seed_values.npy'
seed_values = np.load(filename)

filename = directory + '/ratio_values.npy'
ratio_values = np.load(filename)



# %% 


columns = ['seed', 'ratio','fit_fc_pt', 'ks_fcd_pt']
#columns = ['k', 'ratio', 'fit_fc_ft', 'ks_fcd_ft','fit_fc_pt', 'ks_fcd_pt']

dg = pd.DataFrame(columns=columns)


# %% 

# Compute Fit and Distance KS 

directory = simulation_dir + '/simulated_signals'

#for k in k_parameters: 

for seed in seed_values:
    for ratio in ratio_values: 
    #for k in k_parameters: 

        print(len(dg))
        
        filename = directory + '/simulated_bold_seed_' + str(seed) + '_ratio_' + str(ratio) + '.npy'
      #  filename = directory + '/simulated_bold_seed_' + str(seed) + '_k_' + str(k) + '.npy'
     #   filename = directory + '/simulated_bold_k_' + str(k) + '_ratio_' + str(ratio) + '.npy'

        signal = np.load(filename)
      #  fit_fc_ft = func.matrix_correlation(func.fc(signal), FC_avg_FT)   
        fit_fc_pt = func.matrix_correlation(func.fc(signal), FC_avg_PT)
        
        FCD_simulated.append(func.fcd(signal))
       
        fcd_sim_pooled = np.concatenate([
             fcd[np.triu_indices_from(fcd, k=1)]
             for fcd in FCD_simulated
              ])

        # ks_fcd_ft, p = ks_2samp(fcd_pooled_FT, fcd_sim_pooled)
        ks_fcd_pt, p = ks_2samp(fcd_pooled_PT, fcd_sim_pooled)

        
        del signal
        
#        new_row = [seed, ratio, fit_fc_ft, ks_fcd_ft,fit_fc_pt, ks_fcd_pt]    
        new_row = [seed, ratio, fit_fc_pt, ks_fcd_pt]    
     #   new_row = [k, ratio, fit_fc_ft, ks_fcd_ft,fit_fc_pt, ks_fcd_pt]    


        dg.loc[len(dg)] = new_row





# %% 
simulation_name = "seedxratio(k=2)"
simulation_dir = "simulation_results/" + simulation_name 

dg = pd.read_csv(simulation_dir + "/seed30xK.csv")


# %% 
result = dg.groupby('ratio').agg({
    'fit_fc_pt': ['mean', 'std'],
    'ks_fcd_pt': ['mean', 'std']
}).round(4)

print(result)


#%% 
fig, ax = plt.subplots(figsize=(5,4))


ax.plot(ratio_values, result.ks_fcd_pt['mean'],  '--*', color='blue', linewidth=1, label='Mean signal')


# Shade the region for mean ± standard error
ax.fill_between(
    ratio_values, 
    result.ks_fcd_pt['mean'] - 0.5 * result.ks_fcd_pt['std'], 
    result.ks_fcd_pt['mean'] + 0.5* result.ks_fcd_pt['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)

fontsize = 13

csfont = {'fontname':'serif'}

ax.set_ylabel("FC correlation", fontsize = fontsize, labelpad = 6, **csfont)
ax.set_ylabel("KS Distance DFC (PT)", fontsize = fontsize, labelpad = 6, **csfont)

ax.set_xlabel("Gyri-to-gyri Coupling", fontsize = fontsize, labelpad = 6, **csfont)

# %% 

fig, ax = plt.subplots(figsize=(5,4))


ax.plot(ratio_values, result.ks_fcd_ft['mean'],  '--*', color='red', linewidth=1, label='Mean signal')


# Shade the region for mean ± standard error
ax.fill_between(
    ratio_values, 
    result.ks_fcd_ft['mean'] - 0.5 * result.ks_fcd_ft['std'], 
    result.ks_fcd_ft['mean'] + 0.5* result.ks_fcd_ft['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)

fontsize = 13

csfont = {'fontname':'serif'}

ax.set_ylabel("FC correlation", fontsize = fontsize, labelpad = 6, **csfont)
ax.set_ylabel("KS Distance DFC (FT)", fontsize = fontsize, labelpad = 6, **csfont)

ax.set_xlabel("Gyri-to-gyri Coupling", fontsize = fontsize, labelpad = 6, **csfont)


# %% 
ax.fill_between(
    k_parameters, 
    result.fit_fc_pt['mean'] - 1 * result.fit_fc_pt['std'], 
    result.fit_fc_pt['mean'] + 1 * result.fit_fc_pt['std'], 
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
fig.legend(["FT", "PT"])












# %% 
# Calculate synchronization and metastability

# %% 

# %% 

# Global Coupling : 

# Compute global synch and metastability
columns = ['seed','k', 'mean_synch', 'metastability']
# columns = ['seed', 'ratio', 'mean_synch', 'metastability']

dg = pd.DataFrame(columns=columns)
# %% 

dg['mean_synch'] = 0
dg['metastability'] = 0

# %%
simulation_name = "SEEDxK(fNEW)"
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

#for index, row in dg.iterrows():
#for k in k_parameters: 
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
        
        kop = b[50:-50]
        mean_synch = kop.mean()
        metastability = kop.std()
        
        
        new_row = [seed,k, mean_synch, metastability]    
        # new_row = [seed,ratio, mean_synch, metastability]    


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

#k_parameters = ratio_values
fig, ax = plt.subplots(2,1, figsize=(5,9))
fig.subplots_adjust(hspace=0.25)


ax[0].plot(k_parameters, result.mean_synch['mean'] , color='red', linewidth=1, label='Mean signal')

x = dg.k.to_numpy()
y = dg.mean_synch.to_numpy()

ax[0].scatter(x, y, s=2, color='black')


# Shade the region for mean ± standard error
ax[0].fill_between(
    k_parameters, 
    result.mean_synch['mean'] - result.mean_synch['std'], 
    result.mean_synch['mean'] + result.mean_synch['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)

a, b = np.polyfit(x, y, 1)


x = np.array(x)




idx = np.argsort(x)
ax[0].plot(
    x[idx],
    (a*x + b)[idx],
    'r-', 
    linewidth=3)

slope, intercept, r_value, p_value, std_err = linregress(x, y)

ax[0].text(
    0.5, 1.05,
    f"y = {slope:.4f} * x + {intercept:.3f} (***)",
    transform=ax[0].transAxes,
    ha="center",
    va="bottom",
    fontsize=10,
    **csfont)



#ax[0].plot(k_parameters, len(k_parameters)*[mean_synch_FT.mean()-0.01], 'red')
#ax[0].plot(k_parameters, len(k_parameters)*[mean_synch_PT.mean() -0.01], 'blue')


# %



ax[1].plot(k_parameters, result.metastability['mean'], color='blue', linewidth=1, label='Mean signal')
#ax[1].plot(k_parameters, result.metastability['mean'] - metastability_PT.mean()), color='red', linewidth=1, label='Mean signal')

x = dg.k.to_numpy()
y = dg.metastability.to_numpy()

ax[1].scatter(x, y, s=2, color='black')



# Shade the region for mean ± standard error
ax[1].fill_between(
    k_parameters, 
    result.metastability['mean'] - result.metastability['std'], 
    result.metastability['mean'] + result.metastability['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)

#ax[1].plot(k_parameters, len(k_parameters)*[metastability_FT.mean()], 'red')
#ax[1].plot(k_parameters, len(k_parameters)*[metastability_PT.mean()], 'blue')

a, b = np.polyfit(x, y, 1)
x = np.array(x)


idx = np.argsort(x)
ax[1].plot(
    x[idx],
    (a*x + b)[idx],
    'b-', 
    linewidth=3)

slope, intercept, r_value, p_value, std_err = linregress(x, y)

ax[1].text(
    0.5, 1.05,
    f"y = {slope:.3f} * x + {intercept:.3f} (***)",
    transform=ax[1].transAxes,
    ha="center",
    va="bottom",
    fontsize=10,
    **csfont)


#ax[1].plot(k_parameters, len(k_parameters)*[metastability_FT.mean()], 'red')
#ax[1].plot(k_parameters, len(k_parameters)*[metastability_PT.mean()], 'blue')

# style 
fontsize = 10

csfont = {'fontname':'serif'}


ax[0].set_ylabel("Mean Synchronization", fontsize=fontsize,labelpad = 10, **csfont)
ax[1].set_ylabel("Metastability", fontsize=fontsize, labelpad = 10, **csfont)

ax[1].set_xlabel("Global Coupling", fontsize=fontsize, labelpad = 10, **csfont)


#ax[0].set_ylim([0,0.6])
#ax[1].set_ylim([0,1])

# %% 

# Gyri-to-gyri coupling 

# %% 

# Compute global synch and metastability
# columns = ['seed','k', 'mean_synch', 'metastability']
columns = ['seed', 'ratio', 'mean_synch', 'metastability']

dg = pd.DataFrame(columns=columns)
# %% 

dg['mean_synch'] = 0
dg['metastability'] = 0

# %%
simulation_name = "SEEDxratio(k=6)(fNEW)"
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

#for index, row in dg.iterrows():
#for k in k_parameters: 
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
        
        kop = b[50:-50]
        mean_synch = kop.mean()
        metastability = kop.std()
        
        
        # new_row = [seed,k, mean_synch, metastability]    
        new_row = [seed,ratio, mean_synch, metastability]    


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

#k_parameters = ratio_values
fig, ax = plt.subplots(2,1, figsize=(5,9))
fig.subplots_adjust(hspace=0.25)


ax[0].plot(ratio_values, result.mean_synch['mean'] , color='red', linewidth=1, label='Mean signal')

x = dg.ratio.to_numpy()
y = dg.mean_synch.to_numpy()

ax[0].scatter(x, y, s=2, color='black')


# Shade the region for mean ± standard error
ax[0].fill_between(
    ratio_values, 
    result.mean_synch['mean'] - result.mean_synch['std'], 
    result.mean_synch['mean'] + result.mean_synch['std'], 
    color='red', 
    alpha=0.15,
    label='Mean ± Std Error'
)


a, b = np.polyfit(x, y, 1)

x = np.array(x)


idx = np.argsort(x)
ax[0].plot(
    x[idx],
    (a*x + b)[idx],
    'r-', 
    linewidth=3)

slope, intercept, r_value, p_value, std_err = linregress(x, y)

ax[0].text(
    0.5, 1.05,
    f"y = {slope:.3f} * x + {intercept:.3f} (***)",
    transform=ax[0].transAxes,
    ha="center",
    va="bottom",
    fontsize=10,
    **csfont)

# %



ax[1].plot(ratio_values, result.metastability['mean'], color='blue', linewidth=1, label='Mean signal')
#ax[1].plot(k_parameters, result.metastability['mean'] - metastability_PT.mean()), color='red', linewidth=1, label='Mean signal')

x = dg.ratio.to_numpy()
y = dg.metastability.to_numpy()

ax[1].scatter(x, y, s=2, color='black')



# Shade the region for mean ± standard error
ax[1].fill_between(
    ratio_values, 
    result.metastability['mean'] - result.metastability['std'], 
    result.metastability['mean'] + result.metastability['std'], 
    color='blue', 
    alpha=0.15,
    label='Mean ± Std Error'
)

a, b = np.polyfit(x, y, 1)
x = np.array(x)


idx = np.argsort(x)
ax[1].plot(
    x[idx],
    (a*x + b)[idx],
    'b-', 
    linewidth=3)

slope, intercept, r_value, p_value, std_err = linregress(x, y)

ax[1].text(
    0.5, 1.05,
    f"y = {slope:.3f} * x + {intercept:.3f} (***)",
    transform=ax[1].transAxes,
    ha="center",
    va="bottom",
    fontsize=10,
    **csfont)


#ax[1].plot(k_parameters, len(k_parameters)*[metastability_FT.mean()], 'red')
#ax[1].plot(k_parameters, len(k_parameters)*[metastability_PT.mean()], 'blue')

# style 
fontsize = 10

csfont = {'fontname':'serif'}


ax[0].set_ylabel("Mean Synchronization", fontsize=fontsize,labelpad = 10, **csfont)
ax[1].set_ylabel("Metastability", fontsize=fontsize, labelpad = 10, **csfont)

ax[1].set_xlabel("Gyri-to-gyri Coupling", fontsize=fontsize, labelpad = 10, **csfont)

#ax[0].set_ylim([0,0.6])
#ax[1].set_ylim([0,1])


# %% 
# Compute global synch and metastability
columns = ['k','ratio', 'mean_synch', 'metastability']
# columns = ['seed', 'ratio', 'mean_synch', 'metastability']

dg = pd.DataFrame(columns=columns)
# %% 

dg['mean_synch'] = 0
dg['metastability'] = 0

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

dg['k'] = dg['k'].round(4) 
dg['ratio'] = dg['ratio'].round(4) 

# Temporary (Coupling x Ratio)
mask = dg['k'] > 0
dg_masked = dg[mask]


pivot_dg = dg_masked.pivot_table(index='k', columns='ratio', values='mean_synch')

pivot_dg = pivot_dg.iloc[::1]
pivot_dg = pivot_dg.iloc[:, ::1]

plt.figure(figsize=(6, 5))


vals = pivot_dg.values.flatten()
quantiles = np.quantile(vals, [0, 0.05, 0.25, 0.5, 0.75, 0.9, 1.0])


# --- 1) Define your non-linear color anchors ---
values = np.array([0.10,0.115, 0.12, 0.2, 0.6,  0.8])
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


# im = plt.imshow(pivot_dg.values,
#                 cmap=cmap,
#                 aspect='auto',
#                 vmin=pivot_dg.values.min(),
#                 vmax=pivot_dg.values.max())

im = plt.imshow(pivot_dg.values, cmap='Reds')



fontsize = 13

csfont = {'fontname':'serif'}


# Add labels and colorbar
plt.colorbar(im, label='')
plt.xlabel('Gyri-to-gyri coupling', fontsize = fontsize, labelpad = 8, **csfont)
plt.ylabel('Global Coupling', fontsize = fontsize, labelpad = 8, **csfont)
plt.title('Mean Synchronization')





# Set tick labels
plt.xticks(ticks=range(len(pivot_dg.columns)),
           labels=pivot_dg.columns,
           rotation=90,
           ha='center')
plt.yticks(ticks=range(len(pivot_dg.index)), labels=pivot_dg.index)

plt.tight_layout()
plt.show()


# %% 

dg['k'] = dg['k'].round(4) 
dg['ratio'] = dg['ratio'].round(4) 

# Temporary (Coupling x Ratio)
mask = dg['k'] > 0
dg_masked = dg[mask]


pivot_dg = dg_masked.pivot_table(index='k', columns='ratio', values='metastability')

pivot_dg = pivot_dg.iloc[::1]
pivot_dg = pivot_dg.iloc[:, ::1]

plt.figure(figsize=(6, 5))


vals = pivot_dg.values.flatten()
quantiles = np.quantile(vals, [0, 0.05, 0.25, 0.5, 0.75, 0.9, 1.0])


# --- 1) Define your non-linear color anchors ---
values = np.array([0.10,0.115, 0.12, 0.2, 0.6,  0.8])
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

colors = [
    "#ffffff",
    "#edf8fb",
    "#ccece6",
    "#99d8c9",
    "#66c2a4",
    "#2ca25f",
    "#00441b"
]

# Normalize quantiles to 0–1
q_norm = (quantiles - quantiles.min()) / (quantiles.max() - quantiles.min())

# Build cmap
cmap = LinearSegmentedColormap.from_list(
    "quantile_cmap",
    list(zip(q_norm, colors)),
    N=256
)


# im = plt.imshow(pivot_dg.values,
#                 cmap=cmap,
#                 aspect='auto',
#                 vmin=pivot_dg.values.min(),
#                 vmax=pivot_dg.values.max())

im = plt.imshow(pivot_dg.values, cmap='Blues')



fontsize = 13

csfont = {'fontname':'serif'}


# Add labels and colorbar
plt.colorbar(im, label='')
plt.xlabel('Gyri-to-gyri coupling', fontsize = fontsize, labelpad = 8, **csfont)
plt.ylabel('Global Coupling', fontsize = fontsize, labelpad = 8, **csfont)
plt.title('Metastability')





# Set tick labels
plt.xticks(ticks=range(len(pivot_dg.columns)),
           labels=pivot_dg.columns,
           rotation=90,
           ha='center')
plt.yticks(ticks=range(len(pivot_dg.index)), labels=pivot_dg.index)

plt.tight_layout()
plt.show()













 # %% 
plt.plot(mean_synch_a)
plt.plot(dg.mean_synch)

# %% 

plt.plot(meta_a)
plt.plot(dg.metastability)

# %% 

# Compute from data

mean_synch_FT = np.zeros(30)
metastability_FT = np.zeros(30)

mean_synch_PT = np.zeros(30)
metastability_PT = np.zeros(30)

for i in range(30):
    
    signal = BOLD_signal_FT[i]
    signal = signal[:, 50:-50]
    a = Phase_new(signal, [0.02, 0.1])
    b = phase_coherence(a)
    mean_synch_FT[i] = b.mean()
    metastability_FT[i] = b.std()
    
for i in range(30):
    
    signal = BOLD_signal_PT[i]
    a = Phase_new(signal, [0.02, 0.1])
    signal = signal[:, 50:-50]
    b = phase_coherence(a)
    mean_synch_PT[i] = b.mean()
    metastability_PT[i] = b.std()
    

# %% 



# %% 


# New simulation : 

k_parameters = np.arange(0,1,0.1)
seed_values = np.random.randint(100, 999, size=30)
seed_values = np.array([123])


# scale and bias 
scale_values = np.linspace(0, 20, 10)
bias_values = np.linspace(0, -0.1, 10)


# Create folders for simulation : 
simulation_name = "FT-test-a-new+synch+++++++"
simulation_dir = "simulation_results/" + simulation_name 
os.mkdir(simulation_dir)
os.mkdir(simulation_dir + "/simulated_signals")


#for seed in seed_values:
for scale in scale_values: 
    print(f" Scale = {scale}")
    
    #print("seed :", seed)
    for bias in bias_values:
        print(f" - Bias = {bias}")
        
        
        # update bifurcation parameters : 
        a_values = bias + scale * GFC

    #    model = HopfModel(Cmat = SC_avg, Dmat= Delay_FT_avg)
        model = HopfModel(Cmat = SC_norm, Dmat= Delay)
        model.params['K_gl'] = 3.7
        model.params['dt'] = 0.1
        model.params['duration'] = 10*60*1000
    
        model.params['a'] = a_values
        model.params['w'] = 0.05 * 2 * np.pi
    
        #model.params['signalV'] = 5
        model.params['sigma_ou'] = 0.01
        model.params['seed'] = 123
    
        model.run()
    
        signal = model.outputs.x[:, ::3920]
        signal = signal[:, 30:]
        
        
        #fit_fc.append(func.matrix_correlation(func.fc(signal), FC_avg))
        #print(func.matrix_correlation(func.fc(signal), FC_FT_avg))
        #fit_fcd.append(func.ts_kolmogorov(signal, BOLD_signals_avg_ad))
        #print("k :", k)
        
        filename = "/simulated_bold_scale_" + str(scale) + "_bias_" + str(bias) +'.npy'
    
        directory = simulation_dir + '/simulated_signals' + filename
        np.save(directory, signal) 
    
        
        del signal 



# %% 
#columns = ['scale', 'bias', 'errorSynch','fit_fc_ft', 'ks_fcd_ft']
columns = ['scale', 'bias', 'errorSynch','errorMeta']

dg = pd.DataFrame(columns=columns)

# %% 


#simulation_dir = 'simulation_results/FT-test-a-for-minimumErrorSynch2'

directory = simulation_dir + '/simulated_signals'

for scale in scale_values:
    for bias in bias_values: 
        print(len(dg))
        
        filename = directory + '/simulated_bold_scale_' + str(scale) + '_bias_' + str(bias) + '.npy'
        signal = np.load(filename)
        
        signal = signal[:, 50:-50]
        a = Phase_new(signal, [0.02, 0.1])
        b = phase_coherence(a)
        mean_synch = b.mean()
        metastability = b.std()
        
        errSynch = np.abs(mean_synch - mean_synch_PT.mean())
        errMeta = np.abs(metastability - metastability_PT.mean())

    
        
        new_row = [scale, bias, errSynch, errMeta]    
        dg.loc[len(dg)] = new_row



# %% 

dg['combined_PT'] = ( np.abs(dg['mean_synch'] - mean_synch_PT.mean()) \
    + np.abs(dg['metastability'] - metastability_PT.mean()) ) / 2

dg['combined_FT'] = ( np.abs(dg['mean_synch'] - mean_synch_FT.mean()) \
    + np.abs(dg['metastability'] - metastability_FT.mean()) ) / 2

dg['errorSynch_PT'] = np.abs(dg['mean_synch'] - mean_synch_PT.mean())
dg['errorSynch_FT'] = np.abs(dg['mean_synch'] - mean_synch_FT.mean())

    
# %% 
from matplotlib.colors import LogNorm
# %% 


dg['k'] = dg['k'].round(4) 
dg['ratio'] = dg['ratio'].round(4) 

pivot_dg = dg.pivot_table(index='k', columns='ratio', values='errorSynch_PT')

plt.figure(figsize=(10, 8))


vmin = dg.combined_PT.min()
vmax = dg.combined_PT.max()

im = plt.imshow(pivot_dg.values, cmap='Greens', norm=LogNorm(), aspect='auto')


# Add labels and colorbar
plt.colorbar(im, label='Error Synch')
plt.xlabel('Bias')
plt.ylabel('Scale')
plt.title('Error Synch Heatmap')

# Set tick labels
plt.xticks(ticks=range(len(pivot_dg.columns)), labels=pivot_dg.columns)
plt.yticks(ticks=range(len(pivot_dg.index)), labels=pivot_dg.index)

plt.tight_layout()
plt.show()
# %% 

row_min = dg['combined_FT'].idxmin()
print(f"scale for min : {dg.iloc[row_min].k}")
print(f"bias for min : {dg.iloc[row_min].ratio}")



# %% 

bias = -0.0444
scale = 8.8889

a_values = bias + scale * GFC


plt.bar(range(64), a_values)

# %% 


dg['bias'] = dg['bias'].round(4) 
pivot_dg = dg.pivot_table(index='scale', columns='bias', values='ks_fcd_ft')

plt.figure(figsize=(10, 8))



im = plt.imshow(pivot_dg.values, cmap='Blues', aspect='auto', vmin=0.2, vmax=1)

# Add labels and colorbar
plt.colorbar(im, label='Error Synch')
plt.xlabel('Bias')
plt.ylabel('Scale')
plt.title('Error Synch Heatmap')

# Set tick labels
plt.xticks(ticks=range(len(pivot_dg.columns)), labels=pivot_dg.columns)
plt.yticks(ticks=range(len(pivot_dg.index)), labels=pivot_dg.index)

plt.tight_layout()
plt.show()



# %% 


SC_new = SC_norm
SC_new[:32, :32] = 15 * SC_new[:32, :32]

SC_new = SC_new * 0.2 / SC_new.max()


# %% 

# Code testing the ratio 

#%% 


GFC_FT = np.zeros((30,64))
GFC_PT = np.zeros((30,64))



for sub in range(30): 
    for i in range(64): 
        GFC_FT[sub, i] = FC_FT[sub, i, :].sum()/64
    

for sub in range(30): 
    for i in range(64): 
        GFC_PT[sub, i] = FC_PT[sub, i, :].sum()/64
        
        
# %% 

plt.bar(range(64), GFC_FT.mean(axis=0))
plt.bar(range(64), GFC_PT.mean(axis=0))

# %% 
GFC_FT.mean(axis=0)[:32].mean()

# %% 

GFC_FT.mean(axis=0)[32:].mean()

# %% 

GFC_PT.mean(axis=0)[:32].mean()

# %% 
GFC_PT.mean(axis=0)[32:].mean()

# %% 


GFC_FT.mean(axis=0)[:32].mean() / GFC_FT.mean(axis=0)[32:].mean()

# %% 

GFC_PT.mean(axis=0)[:32].mean() / GFC_PT.mean(axis=0)[32:].mean()

# %% 

ratioFT = GFC_FT[:, :32].mean(axis=1)/GFC_FT[:, 32:].mean(axis=1)

ratioPT = GFC_PT[:, :32].mean(axis=1)/GFC_PT[:, 32:].mean(axis=1)


# %% 

from scipy.stats import ttest_ind

ttest_ind(ratioFT, ratioPT, alternative='greater')
#%% 





# %% 
fig, ax = plt.subplots(figsize=(10,3))

X = BOLD_signal_FT[0,59]


threshold = np.mean(X) + 1*np.std(X)

events = (X > threshold).astype(int)
event_times = np.where(events == 1)[0]

ax.plot(X)

ax.scatter(event_times, X[event_times], color='red', s=30, label='Events')


# %% 
EVENTS = {}
event_times = np.zeros(64)
for region in range(64): 
    

    X = BOLD_signal_FT[1,region]
    
    
    threshold = np.mean(X) + 1*np.std(X)
    
    events = (X > threshold).astype(int)
    event_times = np.where(events == 1)[0]

    
    EVENTS[str(region)] = event_times

# %% 

period = 5

region = 0 

plt.plot([])    

# %% 

FC = func.fc(BOLD_signal_FT[0, :, :50])


# %% 

FC_thr = np.copy(FC)

FC_thr[FC >= 0.5] = 1
FC_thr[FC<0.5] = 0



plt.imshow(FC_thr)

G = nx.from_numpy_array(FC_thr)

components = list(nx.connected_components(G))
largest_component = max(components, key=len)

# %% 

ignition_mean = np.zeros(64)
ignition_std = np.zeros(64)

for region in range(64): 
    
    
    ignition = []
    
    
    for event in EVENTS[str(region)]:
        
        
        FC = func.fc(BOLD_signal_FT[1, :, event:event+50])
        
        FC_thr = np.copy(FC)
    
        FC_thr[FC >= 0.5] = 1
        FC_thr[FC<0.5] = 0
    
    
        G = nx.from_numpy_array(FC_thr)
    
        components = list(nx.connected_components(G))
        largest_component = max(components, key=len)
    
        ignition.append(len(largest_component)/64)
    
    ignition = np.array(ignition)
    
 
    ignition_mean[region] = ignition.mean()
    ignition_std[region] = ignition.std()



print(f"Ignition mean {ignition.mean()}")
print(f"Ignition var {ignition.std()}")


# %% 

plt.bar(range(64), ignition_mean)


# %% 

ignition_mean_FT = np.zeros((30, 64))
ignition_std_FT = np.zeros((30, 64))

for sub in range(30):
    
    print(f"Subject n: {sub}")
    
    EVENTS = {}
    event_times = np.zeros(64)
    
    for region in range(64): 
        
        X = BOLD_signal_FT[sub,region]
        
        threshold = np.mean(X) + 2*np.std(X)
        
        events = (X > threshold).astype(int)
        event_times = np.where(events == 1)[0]


        EVENTS[str(region)] = event_times

    
    for region in range(64): 
        
        ignition = []
        
        for event in EVENTS[str(region)]:
            
            
            FC = func.fc(BOLD_signal_FT[sub, :, event:event+20])
            
            FC_thr = np.copy(FC)
        
            FC_thr[FC >= 0.5] = 1
            FC_thr[FC<0.5] = 0
        
        
            G = nx.from_numpy_array(FC_thr)
        
            components = list(nx.connected_components(G))
            largest_component = max(components, key=len)
        
            ignition.append(len(largest_component)/64)
        
        ignition = np.array(ignition)
        
        ignition_mean_FT[sub, region] = ignition.mean()
        ignition_std_FT[sub, region] = ignition.std()
   


# %% 


plt.plot(ignition_mean.mean(axis=0)[:32] - ignition_mean.mean(axis=0)[32:] )

# %% 


ignition_mean_PT = np.zeros((30, 64))
ignition_std_PT = np.zeros((30, 64))

for sub in range(30):
    
    print(f"Subject n: {sub}")
    
    EVENTS = {}
    event_times = np.zeros(64)
    
    for region in range(64): 
        
        X = BOLD_signal_PT[sub,region]
        
        threshold = np.mean(X) + 2*np.std(X)
        
        events = (X > threshold).astype(int)
        event_times = np.where(events == 1)[0]


        EVENTS[str(region)] = event_times

    
    for region in range(64): 
        
        ignition = []
        
        for event in EVENTS[str(region)]:
            
            
            FC = func.fc(BOLD_signal_PT[sub, :, event:event+20])
            
            FC_thr = np.copy(FC)
        
            FC_thr[FC >= 0.5] = 1
            FC_thr[FC<0.5] = 0
        
        
            G = nx.from_numpy_array(FC_thr)
        
            components = list(nx.connected_components(G))
            largest_component = max(components, key=len)
        
            ignition.append(len(largest_component)/64)
        
        ignition = np.array(ignition)
        
        ignition_mean_PT[sub, region] = ignition.mean()
        ignition_std_PT[sub, region] = ignition.std()
   

# %% 

plt.plot(ignition_mean_FT.mean(axis=0))
plt.plot(ignition_mean_PT.mean(axis=0))

plt.legend(['FT', 'PT'])
# %% 

plt.plot(ignition_std_FT.mean(axis=0))
plt.plot(ignition_std_PT.mean(axis=0))

#plt.legend(['FT', 'PT'])



# %% 
# %% 

ranked_FT_idx = np.argsort(ignition_mean_FT.mean(axis=0))[::-1]

ranked_FT = ignition_mean_FT.mean(axis=0)[ranked_FT_idx]

ranked_PT_idx = np.argsort(ignition_mean_PT.mean(axis=0))[::-1]

ranked_PT = ignition_mean_PT.mean(axis=0)[ranked_PT_idx]



# %% 

fig, ax = plt.subplots(figsize=(5,6))

plt.plot(range(64), ranked_FT)

plt.plot(range(64), ranked_PT)


#plt.plot(range(64), 1.73*ranked_PT)

# %% 


import numpy as np

def gini(x):
    """
    Compute the Gini coefficient of a numpy array.
    Works for non-negative values (e.g., ignition), any shape.
    """
    x = np.asarray(x).flatten().astype(float)

    # If there are negative values, shift them to be non-negative
    if np.min(x) < 0:
        x = x - np.min(x)

    # Avoid division by zero
    if np.all(x == 0):
        return 0.0

    n = len(x)
    mean_x = np.mean(x)

    # Compute sum of absolute differences
    diffs = np.abs(x[:, None] - x[None, :]).sum()
    
    return diffs / (2 * n**2 * mean_x)


# %% 

gini_FT = np.zeros(30)
gini_PT = np.zeros(30)



for i in range(30):
    gini_FT[i] = gini(ignition_mean_FT[i])
    gini_PT[i] = gini(ignition_mean_PT[i])


# %% 

gini_FT.mean()




# %% 
from scipy.stats import ttest_ind

ttest_ind(gini_FT, gini_PT, alternative='less')

# %% 

from scipy.stats import spearmanr

spearmanr(ranked_PT, np.array(range(64))).correlation




# %% 
order_FT = []
order_PT = []

for k in range(64):    
    
    order_FT.append((ranked_FT_idx[:k] < 32).sum()/k)
    order_PT.append((ranked_PT_idx[:k] < 32).sum()/k)

    
# %% 

plt.plot(order_FT)
plt.plot(order_PT)

plt.legend(['FT', 'PT'])

# %% 

plt.bar(range(64), ignition_mean_FT.mean(axis=0))
plt.bar(range(64), ignition_mean_PT.mean(axis=0))

# %% 

plt.plot(ignition_mean.mean(axis=0) - ignition_mean_PT.mean(axis=0))


# %% 

import numpy as np
from sklearn.linear_model import LinearRegression

x = np.array(range(64)).reshape(-1, 1)
y = ignition_std_FT.mean(axis=0) 

model = LinearRegression().fit(x, y)
r2 = model.score(x, y)
#slope = model.coef_[0]

print("R² =", r2)
print("Slope =", slope)

# %% 
fig, ax = plt.subplots(figsize=(5,6))
x = np.array(range(64))
y = ranked_FT

# line between endpoints
y_line_FT = y[0] + (y[-1] - y[0]) * (x - x[0]) / (x[-1] - x[0])

x = np.array(range(64))
y = ranked_PT

# line between endpoints
y_line_PT = y[0] + (y[-1] - y[0]) * (x - x[0]) / (x[-1] - x[0])

# how far the curve deviates from that straight line
deviation = np.max(np.abs(y - y_line_PT))

print("Deviation:", deviation)



plt.plot(ranked_FT)
plt.plot(y_line_FT, '--k')

plt.plot(ranked_PT)
plt.plot(y_line_PT, '--k')

# %% 

ignition_mean_FT[:, 1]

for region in range(32): 
    
    a = ignition_mean_FT[:, region]

    b = ignition_mean_FT[:, region+32]

    c = ttest_ind(a, b, alternative='greater')[1]
    print(c)
# %% 

def curvature(x, y):
    # first derivatives
    dx = np.gradient(x)
    dy = np.gradient(y)

    # second derivatives
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)

    # curvature formula
    k = np.abs(dx * ddy - dy * ddx) / (dx**2 + dy**2)**1.5
    return k


x = np.array(range(64))
y = ranked_PT


k = curvature(x, y)
straightness = 1 / (1 + np.max(k))

print(straightness)


# %% 

import numpy as np
from sklearn.linear_model import LinearRegression

x = np.array(range(64)).reshape(-1, 1)
y = ranked_PT

model = LinearRegression().fit(x, y)
r2 = model.score(x, y)
slope = model.coef_[0]
intercept = model.intercept_
print("R² =", r2)
print("Slope =", slope)

y_pred = model.predict(x)

# Plot
plt.figure(figsize=(8,5))
plt.scatter(x, y, color='blue', label='Data points')
plt.plot(x, y_pred, color='red', label=f'Linear fit (R²={r2:.3f})')
plt.xlabel("x")
plt.ylabel("y")
plt.title("Linear Regression with Scatter Points")
plt.legend()
plt.show()

# %% 

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt

# Example data
x = np.arange(64).reshape(-1, 1)
y = ranked_FT

# Transform x to include x^2
poly = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly.fit_transform(x)  # columns: [x, x^2]

# Fit regression
model = LinearRegression().fit(X_poly, y)
y_pred = model.predict(X_poly)

# Coefficients
print("Coefficients:", model.coef_)  # [a, b]
print("Intercept:", model.intercept_)

# R²
r2 = model.score(X_poly, y)
print("R² =", r2)

# Plot
plt.scatter(x, y, color='blue', label='Data')
plt.plot(x, y_pred, color='red', label='Quadratic fit')
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()


# %% 

# What to do now ? 

# Simulate model with global coupling K 
# Simulate model with ratio 
# today 


# %% 

simulated_bold = np.zeros((10, 64, 1501))

directory = simulation_dir + '/simulated_signals'
for seed in seed_values:
    s = 0
    for k in k_parameters: 


            
        filename = directory + '/simulated_bold_seed_' + str(seed) + '_k_' + str(k) + '.npy'
    
        signal = np.load(filename)
        
        simulated_bold[s] = signal
        s = s+1
        
# %% 

ignition_mean = np.zeros((10, 64))
ignition_std = np.zeros((10, 64))

for sub in range(10):
    
    print(f"Subject n: {sub}")
    
    EVENTS = {}
    event_times = np.zeros(64)
    
    for region in range(64): 
        
        X = simulated_bold[sub,region]
        
        threshold = np.mean(X) + 2*np.std(X)
        
        events = (X > threshold).astype(int)
        event_times = np.where(events == 1)[0]


        EVENTS[str(region)] = event_times

    
    for region in range(64): 
        
        ignition = []
        
        for event in EVENTS[str(region)]:
            
            
            FC = func.fc(simulated_bold[sub, :, event:event+50])
            
            FC_thr = np.copy(FC)
        
            FC_thr[FC >= 0.5] = 1
            FC_thr[FC<0.5] = 0
        
        
            G = nx.from_numpy_array(FC_thr)
        
            components = list(nx.connected_components(G))
            largest_component = max(components, key=len)
        
            ignition.append(len(largest_component)/64)
        
        ignition = np.array(ignition)
        
        ignition_mean[sub, region] = ignition.mean()
        ignition_std[sub, region] = ignition.std()
   

# %% 

for i in range(10):
    plt.plot(ignition_mean[i])
    
    
# %% 

for i in range(0,10,2):
    ranked_FT_idx = np.argsort(ignition_mean[i])[::-1]

    ranked_FT = ignition_mean[i][ranked_FT_idx]

    plt.plot(ranked_FT)
    
# %% 

fig, ax = plt.subplots(figsize=(5,5))

#for i in range(10): 
for i in [2,4 ]:
    ranked_FT_idx = np.argsort(ignition_mean[i])[::-1]

    ranked_FT = ignition_mean[i][ranked_FT_idx]

    plt.plot(ranked_FT, "*-")
    

# %% 

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt

i = 6

ranked_FT_idx = np.argsort(ignition_mean[i])[::-1]

ranked_FT = ignition_mean[i][ranked_FT_idx]


# Example data
x = np.arange(64).reshape(-1, 1)
y = ranked_FT

# Transform x to include x^2
poly = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly.fit_transform(x)  # columns: [x, x^2]

# Fit regression
model = LinearRegression().fit(X_poly, y)
y_pred = model.predict(X_poly)

# Coefficients
print("Coefficients:", model.coef_)  # [a, b]
print("Intercept:", model.intercept_)

# R²
r2 = model.score(X_poly, y)
print("R² =", r2)

# Plot
plt.scatter(x, y, color='blue', label='Data')
plt.plot(x, y_pred, color='red', label='Quadratic fit')
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()


# %% 

# ratio : 
    
# %% 

    
simulated_bold = np.zeros((10, 64, 1501))

directory = simulation_dir + '/simulated_signals'
for seed in seed_values:
    s = 0
    for ratio in ratio_values: 


            
        filename = directory + '/simulated_bold_seed_' + str(seed) + '_ratio_' + str(ratio) + '.npy'
    
        signal = np.load(filename)
        
        simulated_bold[s] = signal
        s = s+1
    # %% 
    
ignition_mean = np.zeros((10, 64))
ignition_std = np.zeros((10, 64))

for sub in range(10):
    
    print(f"Subject n: {sub}")
    
    EVENTS = {}
    event_times = np.zeros(64)
    
    for region in range(64): 
        
        X = simulated_bold[sub,region]
        
        threshold = np.mean(X) + 2*np.std(X)
        
        events = (X > threshold).astype(int)
        event_times = np.where(events == 1)[0]


        EVENTS[str(region)] = event_times

    
    for region in range(64): 
        
        ignition = []
        
        for event in EVENTS[str(region)]:
            
            
            FC = func.fc(simulated_bold[sub, :, event:event+50])
            
            FC_thr = np.copy(FC)
        
            FC_thr[FC >= 0.5] = 1
            FC_thr[FC<0.5] = 0
        
        
            G = nx.from_numpy_array(FC_thr)
        
            components = list(nx.connected_components(G))
            largest_component = max(components, key=len)
        
            ignition.append(len(largest_component)/64)
        
        ignition = np.array(ignition)
        
        ignition_mean[sub, region] = ignition.mean()
        ignition_std[sub, region] = ignition.std()

# %% 

for i in range(10):
    plt.plot(ignition_mean[i])


# %% 

for i in range(0,10,1):
    ranked_FT_idx = np.argsort(ignition_mean[i])[::-1]

    ranked_FT = ignition_mean[i][ranked_FT_idx]

    plt.plot(ranked_FT)

# %% 


import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt

coeff = []

for i in range(10):
#i = 8

    ranked_FT_idx = np.argsort(ignition_mean[i])[::-1]
    
    ranked_FT = ignition_mean[i][ranked_FT_idx]
    
    
    # Example data
    x = np.arange(64).reshape(-1, 1)
    y = ranked_FT
    
    # Transform x to include x^2
    poly = PolynomialFeatures(degree=3, include_bias=False)
    

    X_poly = poly.fit_transform(x)  # columns: [x, x^2]

    # Fit regression
    model = LinearRegression().fit(X_poly, y)
    y_pred = model.predict(X_poly)

    #print(model.coef_[0])
    coeff.append(model.coef_[0])

# %% 

plt.plot(ratio_values, coeff)


# %% 

i = 1

ranked_FT_idx = np.argsort(ignition_std[i])[::-1]
    
ranked_FT = ignition_std[i][ranked_FT_idx]


i = 8

ranked_FT_idx = np.argsort(ignition_std[i])[::-1]
    
ranked_FT_ = ignition_std[i][ranked_FT_idx]

plt.plot(ranked_FT, label=str(round(ratio_values[1], 2)))
plt.plot(ranked_FT_, label=str(round(ratio_values[8], 2)))

plt.legend()

# %% 



#%% 

a = model.coef_[0]
b = model.coef_[1]
c =  model.coef_[2]

x = np.array(range(64))
y = a*x*x + b *x + c 
y2 = 0.1*a*x*x + b*x +c 

plt.plot(x,y)
plt.plot(x,y2)

# %% 



for i in range(10):

    ranked_FT_idx = np.argsort(ignition_mean[i])[::-1]
    
    ranked_FT = ignition_mean[i][ranked_FT_idx]
    
    
    # Example data
    x = np.arange(10).reshape(-1, 1)
    y = ranked_FT[:10]
    
    # Transform x to include x^2
    poly = PolynomialFeatures(degree=2, include_bias=False)
    
    
    X_poly = poly.fit_transform(x)  # columns: [x, x^2]
    
    # Fit regression
    model = LinearRegression().fit(X_poly, y)
    y_pred = model.predict(X_poly)
    
    
    
    # Coefficients
    print("Coefficients:", model.coef_)  # [a, b]
    print("Intercept:", model.intercept_)
    
    # R²
    r2 = model.score(X_poly, y)
    print("R² =", r2)
    
    # Plot
    plt.scatter(x, y, color='blue' )
    plt.plot(x, y_pred, color='red' )
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    #plt.show()


# %% 

for i in range(64): 
    GFC[i] = FC_avg_PT[i, :].sum()/64



# %% 

GFC_FT = np.zeros(64)

for i in range(64): 
    GFC_FT[i] = FC_avg_FT[i, :].sum()/64

# %% 

GFC_FT.shape

# %% 

np.corrcoef(GFC, GFC_FT)

# %% 

X = GFC
Y= GFC_FT
a, b = np.polyfit(X, Y, 1)


# %% 

SC[:, :32, :32].mean()

# %% 
SC[:, :32, 32:].mean()

# %%% 


plt.imshow(SC[0]**0.3)

# %% 

# Testing new stuff 
# 



# %% 


# Import SC matrices 

SCs = np.zeros((2,30,64,64))

for index, row in df_term.iloc[0:30].iterrows():
    
    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load SC
    directory ='/home/mahdi/PhD/Data/1/sc/term-born-term-scan'
    filename = directory + '/' + sub + '_sc.mat'
    SCs[0,index] = loadmat(filename)['sc']

# %% 
for index, row in df_preterm.iloc[:30].iterrows():
    
    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # For PT you have to change the order of gyri vs sucli 
    directory ='/home/mahdi/PhD/Data/1/sc_new/preterm_birth_term_scan'
    filename = directory + '/' + sub + '_sc.mat'

    matrix = loadmat(filename)['sc']
    matrix = np.vstack([matrix[32:], matrix[:32]])
    SCs[1,index] = np.hstack([matrix[:, 32:], matrix[:, :32]])

# %%
# Averging and Normalization of SCs : 
SC_avg = np.mean(SC, 0)
SC_norm = SC_avg*0.2 / SC_avg.max()

# %% 

sub = 0

GG = SCs[1,sub, :32, :32].mean()
GS = SCs[1, sub, 32:, :32].mean()
SS = SCs[1, sub, 32:, 32:].mean()


print(f"GG: {GG}")
print(f"GS: {GS}")
print(f"SS: {SS}")

# %% 

SCs[0].max()

#%% 

plt.bar([n for n in range(64)] ,a_values)


# %% 

slope = 0.3
bias = -0.01

a_values = slope * GFC + bias

np.median(a_values)

# %% 

region = 28
x = [1,2]
y = [GFC[region], GFC[region+32]]
plt.bar(x,y)

#%% 

# Scale and Bias Analysis : 

    
plt.bar(range(64), a_values)

# %% 


# %% TRY mew STUFF 


# %% 

A = np.arange(1, 64*64 + 1).reshape(64, 64)

print(A)

# %% 

# define forbidden region (top-left 3x3)
blocked = np.zeros_like(A, dtype=bool)
blocked[:32, :32] = True

# valid positions outside the block
valid_positions = np.where(~blocked)

# choose 9 random allowed entries
idx = np.random.choice(len(valid_positions[0]), size=32*32, replace=False)
r = valid_positions[0][idx]
c = valid_positions[1][idx]
# multiply selected entries by 100 (instead of setting to 0)
A[r, c] = A[r, c] * 100

# %% 

## average 


# %% 

from scipy.stats import pearsonr

SC = SC_avg[32:, 32:]
FC = FC_avg_FT[32:, 32:]

sc_edges = SC[np.triu_indices_from(SC, k=1)]
fc_edges = FC[np.triu_indices_from(FC, k=1)]

r, p = pearsonr(sc_edges, fc_edges)

print(r)