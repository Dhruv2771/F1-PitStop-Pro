import pandas as pd
import os

print('Current dir:', os.getcwd())
try:
    circuits = pd.read_csv('../f1_dataset/circuits.csv')
    print('Circuits loaded successfully, shape:', circuits.shape)
except Exception as e:
    print('Error loading circuits:', e)
