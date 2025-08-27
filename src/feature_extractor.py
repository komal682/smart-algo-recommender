import pandas as pd
import numpy as np

def extract_features(file):
    data = pd.read_csv(file, header=None).values.flatten()
    size = len(data)
    unique_ratio = len(set(data)) / size
    sortedness = np.mean([1 if data[i] <= data[i+1] else 0 for i in range(size-1)])
    return [size, unique_ratio, sortedness]
