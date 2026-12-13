#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 09:39:46 2026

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

SC_PT = np.zeros((69,64,64))
SC_FT = np.zeros((69,64,64))


for index, row in df_preterm.iloc[0:69].iterrows():
    
    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load SC
    directory ='/home/mahdi/PhD/Data/1/sc/preterm-born-term-scan'
    filename = directory + '/' + sub + '_sc.mat'
    # SC[index] = loadmat(filename)['sc']
    
    # For PT you have to change the order of gyri vs sucli 
     
    matrix = loadmat(filename)['sc']
    matrix = np.vstack([matrix[32:], matrix[:32]])
    SC_PT[index] = np.hstack([matrix[:, 32:], matrix[:, :32]])
    
for index, row in df_term.iloc[0:69].iterrows():
    
    sub = 'sub-' + row.participant_id + '_ses-' + str(row.session_id)

    # Load SC
    directory ='/home/mahdi/PhD/Data/1/sc/term-born-term-scan'
    filename = directory + '/' + sub + '_sc.mat'
    # SC[index] = loadmat(filename)['sc']
    
    # For PT you have to change the order of gyri vs sucli 
     
    matrix = loadmat(filename)['sc']
    # matrix = np.vstack([matrix[32:], matrix[:32]])
    # SC_PT[index] = np.hstack([matrix[:, 32:], matrix[:, :32]])
    SC_FT[index] = matrix


# Averging and Normalization of SCs : 
SC_avg_PT = np.mean(SC_PT, 0)
# SC_norm = SC_avg_PT*0.2 / SC_avg_PT.max()

SC_avg_FT = np.mean(SC_FT, 0)
# SC_norm = SC_avg_FT*0.2 / SC_avg_PT.max()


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
BOLD_avg_FT = np.mean(BOLD_signal_FT, axis=0)
BOLD_avg_PT = np.mean(BOLD_signal_PT, axis=0)


# %% 


# %% 

columns = ['sub', 'k_ind', 'ks_fcd_pt']


df = pd.DataFrame(columns=columns)


    
# %% 

# Normalization of SC 


# %% 

for sub in range(5,69): 

    print(f" - SUBJECT #{sub}")


    SC = SC_FT[sub]
    
    SC_norm = SC*0.2 / SC.max()




    seed_values = np.random.randint(100, 999, size=30)
    
    # k_parameters = np.arange(0.5,5.5,0.25)
    
    # k_parameters = np.arange(0,12,1)
    
    k_parameters = np.arange(0,5,0.25)
    
    a_coeff_values = np.arange(0.75,7,0.25)
    
    # 
    #seed_values = np.array([123])
    
    
    GFC = np.zeros(64)
    
    for i in range(64): 
        GFC[i] = FC_avg_PT[i,:].sum()/64
        
    # scale and bias f
    scale_values = np.linspace(0, 10, 10)
    bias_values = np.linspace(0, -0.03, 10)
    
    ratio_values = np.arange(0.5,2,0.075)
    ratio_values = np.arange(0.5,2,0.15)
    ratio_values = np.arange(0.5,4,0.3)
    # print("ok")
    
    #
    # Create folders for simulation : 
    simulation_name = "FT-sub-"+ str(sub)
    simulation_dir = "simulation_results/indiv-models-avg/" + simulation_name 
    os.mkdir(simulation_dir)
    os.mkdir(simulation_dir + "/simulated_signals")
    
    # 
    # 
    # a value minimum errorSynch for k = 0.3
    bias = -0.18
    scale = 26
    
    bias = 0
    scale = 1
    
    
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
    
    # blocked = np.zeros_like(SC_norm, dtype=bool)
    # blocked[:32, :32] = True
    
    # # valid positions outside the block
    # valid_positions = np.where(~blocked)
    
    # # choose 9 random allowed entries
    # idx = np.random.choice(len(valid_positions[0]), size=32*32, replace=False)
    # r = valid_positions[0][idx]
    # c = valid_positions[1][idx]
    
    # 
    
    for seed in seed_values[:1]:
        print("seed :", seed)
    
    # for scale in scale_values:
    #     print("scale :", scale)
    
    # for k in k_parameters:
    #     print(f" k = {k}")
    
        
        # for bias in bias_values:
        #     print("  bias :", bias)
            
        #     a_values  = bias + scale * GFC
    
    
        # for ratio in ratio_values:
        #     print(f" - ratio = {ratio}")
    
        for k in k_parameters:
            print(f" - k = {k}")
    
        # for a_coeff in a_coeff_values:
        #     print("a_coeff :", a_coeff)
    
            # # update the ratio : 
            # SC_new = np.copy(SC_norm)
            # SC_new[:32, :32] = ratio * SC_new[:32, :32]
            # SC_new[32:, 32:] = ratio * SC_new[32:, 32:] 
            # SC_new[r,c] = ratio * SC_new[r, c]
    
    
            # SC_new = SC_new * 0.2 / SC_new.max()
              
            # model = HopfModel(Cmat = SC_new, Dmat= Delay)
            model = HopfModel(Cmat=SC_norm, Dmat=Delay)
            
            model.params['K_gl'] = k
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
    
    
            # filename = "/simulated_bold_seed_" + str(seed) + "_ratio_" + str(ratio) +'.npy'
            filename = "/simulated_bold_seed_" + str(seed) + "_k_" + str(k) +'.npy'
        
       #     filename = "/simulated_bold_seed_" + str(seed) + "_acoeff_" + str(a_coeff) +'.npy'
    
            # filename = "/simulated_bold_k_" + str(k) + "_acoeff_" + str(a_coeff) +'.npy'
    
            directory = simulation_dir + '/simulated_signals' + filename
            np.save(directory, signal) 
        
            
            del signal  
 


# 

    # simulation_name = "kxGG(supplem)"
    simulation_dir = "simulation_results/indiv-models-avg/" + simulation_name 
    
    # 
    # directory = simulation_dir
    
    
    filename = "/seed_values.npy"
    directory = simulation_dir + filename
    np.save(directory, seed_values) 
    
    
    
    filename = "/k_parameters.npy"
    directory = simulation_dir + filename
    np.save(directory, k_parameters) 

# 


# %% 
# columns = ['sub', 'k_ind', 'ks_fcd_pt']


# df = pd.DataFrame(columns=columns)



for sub in range(5,69): 
    
    print(f'subject #{sub}')
    simulation_name = "FT-sub-"+ str(sub)
    simulation_dir = "simulation_results/indiv-models-avg/" + simulation_name 


# Fit FC and KS distance 

    filename = simulation_dir + '/seed_values.npy'
    seed_values = np.load(filename)
    
    
    directory = simulation_dir + '/simulated_signals'
    
    
    columns = ['seed', 'k', 'fit_fc_pt', 'ks_fcd_pt']


    dg = pd.DataFrame(columns=columns)

    # for scale in scale_values[18:]: 
    
    # for k in k_parameters: 
    
    for seed in seed_values[:1]:
        # for ratio in ratio_values: 
        # for bias in bias_values:
        for k in k_parameters: 
      #  for a_coeff in a_coeff_values: 
    
                print(len(dg))
                filename = directory + '/simulated_bold_seed_' + str(seed) + '_k_' + str(k) + '.npy'
        
                #filename = directory + '/simulated_bold_seed_' + str(seed) + '_acoeff_' + str(a_coeff) + '.npy'
             #   filename = directory + '/simulated_bold_k_' + str(k) + '_acoeff_' + str(a_coeff) + '.npy'
        
                # filename = directory + '/simulated_bold_seed_' + str(seed) + '_ratio_' + str(ratio) + '.npy'
                # filename = directory + '/simulated_bold_k_' + str(k) + '_ratio_' + str(ratio) + '.npy'
        
                # filename = directory + "/simulated_bold_scale_" + str(scale) + "bias" + str(bias) +'.npy'
    
        
                signal = np.load(filename)
                # fit_fc_ft = func.matrix_correlation(func.fc(signal), FC_avg_FT)   
                # ks_fcd_ft = func.ts_kolmogorov(signal, BOLD_avg_FT[:, :1501])
                fit_fc_pt = func.matrix_correlation(func.fc(signal), FC_FT[sub])   
                ks_fcd_pt = func.ts_kolmogorov(signal, BOLD_signal_FT[sub][:, :1501])
            
                del signal
              #  new_row = [seed, a_coeff, fit_fc_ft, ks_fcd_ft, fit_fc_pt, ks_fcd_pt]    
                # new_row = [k, ratio, fit_fc_ft, ks_fcd_ft, fit_fc_pt, ks_fcd_pt]    
                # new_row = [scale, bias,ks_fcd_pt]
                # new_row = [scale, bias,fit_fc_pt, ks_fcd_pt]
    
        
                # new_row = [seed, ratio, fit_fc_pt, ks_fcd_pt]
                # new_row = [seed, ratio, fit_fc_ft, ks_fcd_ft]
        
                # new_row = [seed, k, fit_fc_ft, ks_fcd_ft,fit_fc_pt, ks_fcd_pt]    
                new_row = [seed, k,fit_fc_pt, ks_fcd_pt]    
        
        
                dg.loc[len(dg)] = new_row
            
    
    filename = simulation_dir + "/subject-data_" + str(sub) +".csv"
    
    dg.to_csv(filename, index=False)
    
    # Index of the minimum KS value
    idx = dg['ks_fcd_pt'].idxmin()
    
    # Entire row corresponding to the minimum
    
    k_ind = dg.loc[idx].k
    ks_ind = dg.loc[idx].ks_fcd_pt
    
    
    new_row = [sub, k_ind, ks_ind]
    df.loc[len(df)] = new_row



# %% 

filename = '/home/mahdi/PhD/whole-brain-modeling/simulation_results/indiv-models/df_sum.csv'
df_old= pd.read_csv(filename)

# %% 


x = df_old.k_ind 
y = df_old.ks_fcd_pt

plt.plot(x,y)


# %% 

x = dg.k_ind 
y = dg.fit_fc_pt

plt.plot(x,y)

# %% 

x = df_term[:69].birth_age
y = df.k_ind

plt.scatter(x,y)

# %% 

mask = df_old['k_ind'] != 0
y = df_old[mask].k_ind
x = df_term[:69][mask].birth_age

plt.scatter(x,y)


# %% 

from scipy.stats import linregress

result = linregress(x, y)

print("Slope:", result.slope)
print("Intercept:", result.intercept)
print("R:", result.rvalue)
print("R²:", result.rvalue**2)
print("p-value:", result.pvalue)
print("Std error:", result.stderr)

# %% 

slope, intercept = np.polyfit(x, y, 1)

print(slope, intercept)


# %% 

df = df_old

# %% 

df_new = df_old.copy()

# %% 

df_new

# %% 

df_new[['birth_weight', 'birth_weight', 'sex', 'scan_age']] = df_preterm[['birth_age', 'birth_weight', 'sex', 'scan_age']]


# %% 

df_new = df_new[df_new['k_ind'] != 0].reset_index(drop=True)
# %% 

import pingouin as pg

result = pg.partial_corr(
    data=df_new,
    x='birth_weight',
    y='k_ind',
    covar=['scan_age', 'sex'],
    method='pearson'
)

print(result)




# %% 


filename = 'simulation_results/indiv-models/df_sum.csv'

df.to_csv(filename, index=False)



# %% 


# Now do GG 

# %% 

filename = '/home/mahdi/PhD/whole-brain-modeling/simulation_results/indiv-models-GG/df_sum.csv'
df = pd.read_csv(filename)

# %% 


for sub in range(69): 

    print(f" - SUBJECT #{sub}")


    SC = SC_PT[sub]
    
    SC_norm = SC*0.2 / SC.max()




    seed_values = np.random.randint(100, 999, size=30)
    
    # k_parameters = np.arange(0.5,5.5,0.25)
    
    # k_parameters = np.arange(0,12,1)
    
    k_parameters = np.arange(0,5,0.25)
    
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
    simulation_name = "PT-sub-"+ str(sub)
    simulation_dir = "simulation_results/indiv-models-GG-1.4-avg/" + simulation_name 
    os.mkdir(simulation_dir)
    os.mkdir(simulation_dir + "/simulated_signals")
    
    # 
    # 
    # a value minimum errorSynch for k = 0.3
    bias = -0.18
    scale = 26
    
    bias = 0
    scale = 1
    
    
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
    
    # blocked = np.zeros_like(SC_norm, dtype=bool)
    # blocked[:32, :32] = True
    
    # # valid positions outside the block
    # valid_positions = np.where(~blocked)
    
    # # choose 9 random allowed entries
    # idx = np.random.choice(len(valid_positions[0]), size=32*32, replace=False)
    # r = valid_positions[0][idx]
    # c = valid_positions[1][idx]
    
    # 
    
    for seed in seed_values[:1]:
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
            SC_new[:32, :32] = ratio * SC_new[:32, :32]
            # SC_new[32:, 32:] = ratio * SC_new[32:, 32:] 
            # SC_new[r,c] = ratio * SC_new[r, c]
    
    
            SC_new = SC_new * 0.2 / SC_new.max()
              
            model = HopfModel(Cmat = SC_new, Dmat= Delay)
            # model = HopfModel(Cmat=SC_norm, Dmat=Delay)
            
            # model.params['K_gl'] = k
            # model.params['K_gl'] = df.loc[df.iloc[:, 0] == 0, 'k_ind'].iloc[0]
            model.params['K_gl'] = 1.4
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
 


# 

    # simulation_name = "kxGG(supplem)"
    simulation_dir = "simulation_results/indiv-models-GG-1.4-avg/" + simulation_name 
    
    # 
    # directory = simulation_dir
    
    
    filename = "/seed_values.npy"
    directory = simulation_dir + filename
    np.save(directory, seed_values) 
    
    
    
    filename = "/ratio_values.npy"
    directory = simulation_dir + filename
    np.save(directory, ratio_values) 

# 


# %% 
columns = ['sub', 'gg_ind', 'ks_fcd_pt']


df_GG = pd.DataFrame(columns=columns)


    
for sub in range(69): 
    
    print(f'subject #{sub}')
    simulation_name = "PT-sub-"+ str(sub)
    simulation_dir = "simulation_results/indiv-models-GG-1.4-avg/" + simulation_name 


# Fit FC and KS distance 

    filename = simulation_dir + '/seed_values.npy'
    seed_values = np.load(filename)
    
    filename = simulation_dir + '/ratio_values.npy'
    ratio_values = np.load(filename)
    

    
    directory = simulation_dir + '/simulated_signals'
    
    
    columns = ['seed', 'ratio', 'fit_fc_pt', 'ks_fcd_pt']


    dg = pd.DataFrame(columns=columns)

    # for scale in scale_values[18:]: 
    
    # for k in k_parameters: 
    
    for seed in seed_values[:1]:
        for ratio in ratio_values: 
        # for bias in bias_values:
        # for k in k_parameters: 
      #  for a_coeff in a_coeff_values: 
    
                print(len(dg))
                # filename = directory + '/simulated_bold_seed_' + str(seed) + '_k_' + str(k) + '.npy'
        
                #filename = directory + '/simulated_bold_seed_' + str(seed) + '_acoeff_' + str(a_coeff) + '.npy'
             #   filename = directory + '/simulated_bold_k_' + str(k) + '_acoeff_' + str(a_coeff) + '.npy'
        
                filename = directory + '/simulated_bold_seed_' + str(seed) + '_ratio_' + str(ratio) + '.npy'
                # filename = directory + '/simulated_bold_k_' + str(k) + '_ratio_' + str(ratio) + '.npy'
        
                # filename = directory + "/simulated_bold_scale_" + str(scale) + "bias" + str(bias) +'.npy'
    
        
                signal = np.load(filename)
                # fit_fc_ft = func.matrix_correlation(func.fc(signal), FC_avg_FT)   
                # ks_fcd_ft = func.ts_kolmogorov(signal, BOLD_avg_FT[:, :1501])
                fit_fc_pt = func.matrix_correlation(func.fc(signal), FC_PT[sub])   
                ks_fcd_pt = func.ts_kolmogorov(signal, BOLD_signal_PT[sub][:, :1501])
            
                del signal
              #  new_row = [seed, a_coeff, fit_fc_ft, ks_fcd_ft, fit_fc_pt, ks_fcd_pt]    
                # new_row = [k, ratio, fit_fc_ft, ks_fcd_ft, fit_fc_pt, ks_fcd_pt]    
                # new_row = [scale, bias,ks_fcd_pt]
                # new_row = [scale, bias,fit_fc_pt, ks_fcd_pt]
    
        
                # new_row = [seed, ratio, fit_fc_pt, ks_fcd_pt]
                # new_row = [seed, ratio, fit_fc_ft, ks_fcd_ft]
        
                # new_row = [seed, k, fit_fc_ft, ks_fcd_ft,fit_fc_pt, ks_fcd_pt]    
                new_row = [seed, ratio,fit_fc_pt, ks_fcd_pt]    
        
        
                dg.loc[len(dg)] = new_row
            
    
    filename = simulation_dir + "/subject-data_" + str(sub) +".csv"
    
    dg.to_csv(filename, index=False)
    
    # Index of the minimum KS value
    idx = dg['ks_fcd_pt'].idxmin()
    
    # Entire row corresponding to the minimum
    
    gg_ind = dg.loc[idx].ratio
    ks_ind = dg.loc[idx].ks_fcd_pt
    
    
    new_row = [sub, gg_ind, ks_ind]
    df_GG.loc[len(df_GG)] = new_row



# %% 

filename = 'simulation_results/indiv-models-GG/df_sum.csv'

df_GG.to_csv(filename, index=False)

# %% 




# %% 



# %% 


#########################
## NEW1 : K_ind
#######################


# %%%
df_preterm = pd.read_csv('/home/mahdi/PhD/preterm_gyri_sucli/matched-preterm-subjects.csv')

# %% 

filename = 'simulation_results/indiv-models/df_sum.csv'

df_GG = pd.read_csv(filename)


# %% 

mask = df.k_ind !=0

# %% 
df_new = df_GG.copy()


# %% 

df_new[['birth_age', 'birth_weight', 'sex', 'scan_age']] = df_preterm[['birth_age', 'birth_weight', 'sex', 'scan_age']]
df_new[['k_ind']] = df_new[['k_ind']]


# %% 

df_new = df_new[df_new['k_ind'] != 0].reset_index(drop=True)
# %% 

import pingouin as pg

result = pg.partial_corr(
    data=df_new,
    x='birth_age',
    y='k_ind',
    covar=['scan_age', 'sex'],
    method='pearson'
)

print(result)

# %% 


# Plotting GG_ind x (Birth Age + Birth Weight)

fig, ax = plt.subplots(1,2, figsize=(10,5))

x = df_new.birth_age
y = df_new.k_ind

# ax[0].scatter(x,y,color='k',  s=10)


# slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
# textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\nP = {p_value:.1e}"
# ax[0].text(0.95, 0.05, textstr, transform=ax[0].transAxes,
#            fontsize=12, verticalalignment='bottom',  # align to bottom
#            horizontalalignment='right',             # align to left
#            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# sns.regplot(
#     x=x,
#     y=y,
#     order=1,
#     ci=95,
#     scatter_kws={"s":15,fontsize = 13
#                  "alpha": 0.9,
#                  "color":'black'
#                  },
    
#     line_kws={
#         "color": "green",     # regression line
#         "linewidth":3},
#     ax=ax[0])



csfont = {'fontname':'Helvetica'}
fontsize = 13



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





# birth weight

x = df_new.birth_weight
y = df_new.k_ind

# ax[1].scatter(x,y, color='k',  s=10)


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
#     ax=ax[1])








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

# 

fontsize = 13


ax[0].set_xlabel("Birth Age (BA)", fontsize=fontsize, labelpad=10)
ax[1].set_xlabel("Birth Weight (BW)", fontsize=fontsize, labelpad=10)
ax[0].set_ylabel(r"$K_{\mathrm{ind}}$", fontsize=18)

ax[1].set_ylabel(r"$K_{\mathrm{ind}}$", fontsize=18)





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
    ylabel_x, 0.95, "a",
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
    ylabel_x, 0.95, "b",
    transform=ax[1].transAxes,
    fontsize=20,
    # fontweight='bold',
    va='bottom',
    ha='center',
    **csfont
)



fig.show()

fig.savefig(
    "/home/mahdi/Desktop/figs/CM4/imgA.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)


# %% 




# %% 


filename = "/home/mahdi/Documents/data r3 dhcp behavior/bsid_iii01.txt"

data = pd.read_csv(filename, sep="\t")

# data[['collection_id', 'bsid_cog_composite']]

# %% 

cognitive_data = data[['src_subject_id', 'bsid_cog_composite']]
cognitive_data = cognitive_data.iloc[1:].reset_index(drop=True)
# %% 

cognitive_data['participant_id'] = (
    cognitive_data['src_subject_id']
    .str.replace('sub-', '', regex=False)
)


# %% 

df_preterm = df_preterm.merge(
    cognitive_data[['participant_id', 'bsid_cog_composite']],
    on='participant_id',
    how='left'
)
df_preterm

# %% 

df_preterm['k_ind'] = df_new['k_ind'] 

# %% 

df_preterm = df_preterm.dropna(subset=['bsid_cog_composite']).reset_index(drop=True)

# %% 

df_preterm['bsid_cog_composite'] = pd.to_numeric(
    df_preterm['bsid_cog_composite'],
    errors='coerce'
)

df_preterm['k_ind'] = pd.to_numeric(
    df_preterm['k_ind'],
    errors='coerce'
)
# %% 

df_preterm = df_preterm[df_preterm['k_ind'] != 0].reset_index(drop=True)


# %% 

import pingouin as pg

result = pg.partial_corr(
    data=df_preterm,
    x='bsid_cog_composite',
    y='k_ind',
    covar=['scan_age', 'sex'],
    method='pearson'
)

print(result)


# %% 




# %% 


fig, ax = plt.subplots(1,1, figsize=(5,5))

x = df_preterm.bsid_cog_composite
y = df_preterm.k_ind

ax.scatter(x,y,color='k',  s=10)


# slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
# textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\nP = {p_value:.1e}"
# ax[0].text(0.95, 0.05, textstr, transform=ax[0].transAxes,
#            fontsize=12, verticalalignment='bottom',  # align to bottom
#            horizontalalignment='right',             # align to left
#            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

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
#     ax=ax)



csfont = {'fontname':'Helvetica'}
fontsize = 13






ax.set_ylabel(' ',fontsize = 13, labelpad = 6, **csfont)
labels = ax.get_yticklabels()
ax.set_yticklabels(labels = labels, fontsize= 10, **csfont)
ax.set_xlabel("bsid_cog_composite", fontsize = 13, labelpad = 6, **csfont)
ax.set_ylabel("K_ind", fontsize = 13, labelpad = 6, **csfont)


labels = ax.get_xticklabels()
ax.set_xticklabels(labels = labels, fontsize= 10, **csfont)






# grid 
ax.grid(True, color='white', alpha=0.9)
ax.set_facecolor("#EAEAEA")
ax.set_facecolor("#EAF4FA")


sns.regplot(
    x=x,
    y=y,
    ci=95,
    ax=ax,
    color=col_ci,
    scatter_kws={"s": 25} 

)

# 

fontsize = 13


ax.set_xlabel("Bayley-III cognitive scores", fontsize=fontsize, labelpad=10)
ax.set_ylabel(r"$K_{\mathrm{ind}}$", fontsize=18)






# Panel Annotation 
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
    "/home/mahdi/Desktop/figs/CM4/imgB.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)

# %% 

##############
# NEW : 
##############

# %% 

df_preterm = pd.read_csv('/home/mahdi/PhD/preterm_gyri_sucli/matched-preterm-subjects.csv')

# %%

filename = '/home/mahdi/PhD/whole-brain-modeling/simulation_results/indiv-models-GG-1.4-avg'

df = pd.read_csv(filename +'/df_sum.csv')

# %% 


df_new = df.copy()


# %% 

# df_new.loc[df_new['k_ind'] == 0, 'k_ind'] = 0.25
# df_new.loc[df_new['k_ind'] == 0.25, 'k_ind'] = 0.5
# %% 

df_new[['birth_age', 'birth_weight', 'sex', 'scan_age']] = df_preterm[['birth_age', 'birth_weight', 'sex', 'scan_age']]
# df_new[['k_ind']] = df_new[['k_ind']]


# %% 

df_new = df_new[df_new['gg_ind'] != 0].reset_index(drop=True)
# %% 

import pingouin as pg

result = pg.partial_corr(
    data=df_new,
    x='birth_age',
    y='gg_ind',
    covar=['scan_age', 'sex'],
    method='pearson'
)

print(result)


# %% 

# Plotting GG_ind x (Birth Age + Birth Weight)

fig, ax = plt.subplots(1,2, figsize=(10,5))

fig.subplots_adjust(wspace=0.225)


x = df_new.birth_age
y = df_new.gg_ind

# ax[0].scatter(x,y,color='k',  s=10)


# slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
# textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\nP = {p_value:.1e}"
# ax[0].text(0.95, 0.05, textstr, transform=ax[0].transAxes,
#            fontsize=12, verticalalignment='bottom',  # align to bottom
#            horizontalalignment='right',             # align to left
#            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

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


sns.regplot(
    x=x,
    y=y,
    ci=95,
    ax=ax[0],
    color=col_ci,
    scatter_kws={"s": 25} 

)
# grid 



csfont = {'fontname':'Helvetica'}
fontsize = 13


x = df_new.birth_weight
y = df_new.gg_ind

# ax[1].scatter(x,y, color='k',  s=10)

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
#     ax=ax[1])



# ax[0].set_ylabel('GG_ind',fontsize = 13, labelpad = 6, **csfont)
# labels = ax[0].get_yticklabels()
# ax[0].set_yticklabels(labels = labels, fontsize= 10, **csfont)
# ax[0].set_xlabel("Birth Age (BA)", fontsize = 13, labelpad = 6, **csfont)

# labels = ax[0].get_xticklabels()
# ax[0].set_xticklabels(labels = labels, fontsize= 10, **csfont)




# grid 
ax[1].grid(True, color='white', alpha=0.9)
ax[1].set_facecolor("#EAEAEA")
ax[1].set_facecolor("#EAF4FA")


# sns.regplot(
#     x=x,
#     y=y,
#     ci=95,
#     ax=ax[1],
#     color=col_ci,
#     scatter_kws={"s": 25} 

# )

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

# 

fontsize = 13


ax[0].set_xlabel("Birth Age (BA)", fontsize=fontsize, labelpad=10)
ax[1].set_xlabel("Birth Weight (BW)", fontsize=fontsize, labelpad=10)
ax[1].set_ylabel(r"$GG_{\mathrm{ind}}$", fontsize=18)

ax[0].set_ylabel(r"$GG_{\mathrm{ind}}$", fontsize=18)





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
    "/home/mahdi/Desktop/figs/CM4/imgC.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)




# %% 


filename = "/home/mahdi/Documents/data r3 dhcp behavior/bsid_iii01.txt"

data = pd.read_csv(filename, sep="\t")

# data[['collection_id', 'bsid_cog_composite']]

# %% 

cognitive_data = data[['src_subject_id', 'bsid_cog_composite']]
cognitive_data = cognitive_data.iloc[1:].reset_index(drop=True)
# %% 

cognitive_data['participant_id'] = (
    cognitive_data['src_subject_id']
    .str.replace('sub-', '', regex=False)
)


# %% 

df_preterm = df_preterm.merge(
    cognitive_data[['participant_id', 'bsid_cog_composite']],
    on='participant_id',
    how='left'
)
df_preterm

# %% 

df_preterm['gg_ind'] = df_new['gg_ind'] 

# %% 

df_preterm = df_preterm.dropna(subset=['bsid_cog_composite']).reset_index(drop=True)

# %% 

df_preterm['bsid_cog_composite'] = pd.to_numeric(
    df_preterm['bsid_cog_composite'],
    errors='coerce'
)

df_preterm['gg_ind'] = pd.to_numeric(
    df_preterm['gg_ind'],
    errors='coerce'
)
# %% 

import pingouin as pg

result = pg.partial_corr(
    data=df_preterm,
    x='bsid_cog_composite',
    y='gg_ind',
    covar=['scan_age', 'sex'],
    method='pearson'
)

print(result)


# %% 

fig, ax = plt.subplots(1,1, figsize=(5,5))

x = df_preterm.bsid_cog_composite
y = df_preterm.gg_ind

# ax.scatter(x,y,color='k',  s=10)


# slope, intercept, r_value, p_value, std_err = linregress(x, y)

# box of info 
# textstr = f" slope = {slope:.4f}\nr = {r_value:.2f}\nP = {p_value:.1e}"
# ax[0].text(0.95, 0.05, textstr, transform=ax[0].transAxes,
#            fontsize=12, verticalalignment='bottom',  # align to bottom
#            horizontalalignment='right',             # align to left
#            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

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
#     ax=ax)



csfont = {'fontname':'Helvetica'}
fontsize = 13






# # ax.set_ylabel(' ',fontsize = 13, labelpad = 6, **csfont)
# labels = ax.get_yticklabels()
# ax.set_yticklabels(labels = labels, fontsize= 10, **csfont)
# labels = ax.get_xticklabels()
# ax.set_xticklabels(labels = labels, fontsize= 10, **csfont)


# ax.set_xlabel("bsid_cog_composite", fontsize = 13, labelpad = 6, **csfont)
# ax.set_ylabel("GG_ind", fontsize = 13, labelpad = 6, **csfont)



# # Get y-label x-position in axes coordinates
# y_label_x = ax.yaxis.get_label().get_position()[0]

# # Add panel label "A" above title, aligned with y-label
# ax.text(y_label_x - 0.12 , 1, "F", transform=ax.transAxes,
#         fontsize=20, fontweight='bold', va='bottom', ha='center')


# grid 
ax.grid(True, color='white', alpha=0.9)
ax.set_facecolor("#EAEAEA")
ax.set_facecolor("#EAF4FA")


sns.regplot(
    x=x,
    y=y,
    ci=95,
    ax=ax,
    color=col_ci,
    scatter_kws={"s": 25} 

)


csfont = {'fontname':'Helvetica'}
fontsize = 13



ax.set_xlabel("Bayley-III cognitive scores", fontsize=fontsize, labelpad=10)
ax.set_ylabel(r"$GG_{\mathrm{ind}}$", fontsize=18, **csfont)





# Panel Annotation 
# Get ylabel position in display coordinates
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
    "/home/mahdi/Desktop/figs/CM4/imgD.tiff",
    format="tiff",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"}
)



# %% 

from statsmodels.stats.multitest import multipletests

p_values = [
    0.019596,
    0.024498,
    0.058032,
    0.009938,
    0.056155,
    0.030015
]
 A pencil of light from the sun enters the e
reject, p_fdr, _, _ = multipletests(
    p_values,
    alpha=0.05,
    method='fdr_bh'
)

# %% 

import os 
# 2 - save


os.chdir('/home/mahdi/Desktop/figs/fig4-behavioral')

from PIL import Image

# Open saved images
img1 = Image.open("img1.png")
img2 = Image.open("img2.png")
img3 = Image.open("img3.png")
img4 = Image.open("img4.png")


# Stack vertically

height = img1.height+ img3.height
width = img1.width + img2.width 


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (0,img1.height))
new_img.paste(img4, (img3.width ,img1.height))

# new_img.paste(img3, (img1.width + img2.width,0))


# new_img.paste(img4, (img2.width+20,img3.height-10))


new_img.save("stacked_image.png")
new_img.show()



# %% 

import os 
# 2 - save


os.chdir('/home/mahdi/Desktop/figs/test4')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.png")
img2 = Image.open("imgB.png")
img3 = Image.open("imgC.png")
img4 = Image.open("imgD.png")


# Stack vertically

height = img1.height+ img3.height
# height = img1.height

width = img1.width + img2.width 


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (0,img1.height))
new_img.paste(img4, (img3.width ,img1.height))

# new_img.paste(img3, (img1.width + img2.width,0))


# new_img.paste(img4, (img2.width+20,img3.height-10))


new_img.save("stacked_image.png")
new_img.show()


# %% 

# 2 - save


os.chdir('/home/mahdi/Desktop/figs/CM4')

from PIL import Image

# Open saved images
img1 = Image.open("imgA.tiff")
img2 = Image.open("imgB.tiff")
img3 = Image.open("imgC.tiff")
img4 = Image.open("imgD.tiff")


# Stack vertically

height = img1.height+ img3.height
# height = img1.height

width = img1.width + img2.width 


new_img = Image.new('RGB', (width, height), color=(255,255,255))

new_img.paste(img1, (0,0))
new_img.paste(img2, (img1.width,0))
new_img.paste(img3, (0,img1.height))
new_img.paste(img4, (img3.width ,img1.height))

# new_img.paste(img3, (img1.width + img2.width,0))


# new_img.paste(img4, (img2.width+20,img3.height-10))


# new_img.save("stacked_image.png")


new_img.save(
    "stacked_image.tiff",
    format="TIFF",
    compression="tiff_lzw",
    dpi=(600, 600)
)


new_img.show()
