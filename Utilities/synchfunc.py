#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# %% Import packages 

import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt
import pandas as pd
import os
from scipy import signal
from scipy.io import loadmat
from scipy.stats import ttest_ind
from scipy import stats
from sklearn.linear_model import LinearRegression

def Phase0(X, freq):

    sos = signal.butter(2, freq, 'bandpass', output='sos', fs=2.55)
    filteredX = signal.sosfilt(sos, X)[20:]
#    filteredX = signal.sosfilt(sos, X)[250:-250]
    HofX = signal.hilbert(filteredX).imag
 #   ResX = HofX/filteredX
    PhiX = np.arctan(HofX/filteredX)

    return PhiX

def Phase(X, freq):

    sos = signal.butter(2, freq, 'bandpass', output='sos', fs=2.55)
    filteredX = signal.sosfilt(sos, X)
#    filteredX = signal.sosfilt(sos, X)[250:-250]
    HofX = signal.hilbert(filteredX).imag
 #   ResX = HofX/filteredX
    PhiX = np.arctan(HofX/filteredX)

    return PhiX

def Phase1(X, freq):

    sos = signal.butter(2, freq, 'bandpass', output='sos', fs=2.55)
    filteredX = signal.sosfilt(sos, X)
#    filteredX = signal.sosfilt(sos, X)[250:-250]
    HofX = signal.hilbert(filteredX).imag
 #   ResX = HofX/filteredX
    PhiX = np.arctan(HofX/filteredX)

    return PhiX[250:-250]

def Phase2(X, freq):

    sos = signal.butter(2, freq, 'bandpass', output='sos', fs=2.55)
#    filteredX = signal.sosfilt(sos, X)
    filteredX = signal.sosfilt(sos, X)[250:-250]
    HofX = signal.hilbert(filteredX).imag
 #   ResX = HofX/filteredX
    PhiX = np.arctan(HofX/filteredX)

    return PhiX

def Phase_new(X, freq):

    sos = signal.butter(4, freq, 'bandpass', output='sos', fs=2.55)
#    filteredX = signal.sosfilt(sos, X)
    filteredX = signal.sosfiltfilt(sos, X)
    HofX = signal.hilbert(filteredX).imag
 #   ResX = HofX/filteredX
    PhiX = np.arctan(HofX/filteredX)

    return PhiX

def phase_coherence(angles_vec):
    '''
    Compute global order parameter R_t - mean length of resultant vector
    '''
    suma = sum([(np.e ** (1j * i)) for i in angles_vec])
    return abs(suma / len(angles_vec))



def mean_synch(kop):
    return kop.mean()
    
def metastability(kop):
    return kop.std()

def metastability(kop):
    return kop.std()

def chimera_index(cluster1_kop, cluster2_kop):

    sigma = (cluster1_kop - cluster1_kop.mean())**2 
    + (cluster2_kop - cluster2_kop.mean())**2

    return sigma.mean()
