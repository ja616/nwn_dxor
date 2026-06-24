import numpy as np
import networkx as nx
from sklearn.feature_selection import mutual_info_regression

def calc_mi(x, y):
    """Calculates Mutual Information between x and y."""
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    return mutual_info_regression(x, y, discrete_features=False)[0]

def calc_te_proxy(source, target, lags=(1, 5, 10, 15, 20)):
    """
    Calculates a proxy for Transfer Entropy (TE) from source to target.
    Data-driven: takes the max MI over a set of lags to capture relevant time scales without hardcoding.
    """
    if isinstance(lags, int):
        lags = [lags]
        
    best_te = -np.inf
    for lag in lags:
        if lag >= len(source): continue
        s = source[:-lag]
        t = target[lag:]
        te_val = calc_mi(s.reshape(-1, 1), t)
        if te_val > best_te:
            best_te = te_val
            
    return max(0, best_te) if best_te != -np.inf else 0

def calc_ais(series, lags=(1, 5, 10, 15, 20)):
    """
    Calculates proxy for Active Information Storage (AIS).
    Data-driven: takes the max MI over a set of lags.
    """
    if isinstance(lags, int):
        lags = [lags]
        
    best_ais = -np.inf
    for lag in lags:
        if lag >= len(series): continue
        s_past = series[:-lag]
        s_future = series[lag:]
        ais_val = calc_mi(s_past.reshape(-1, 1), s_future)
        if ais_val > best_ais:
            best_ais = ais_val
            
    return max(0, best_ais) if best_ais != -np.inf else 0

def compute_graph_metrics(G: nx.Graph):
    """Computes basic graph centrality metrics."""
    degree_cent = nx.degree_centrality(G)
    # Betweenness is expensive, use k for approximation if graph is large
    betweenness_cent = nx.betweenness_centrality(G, k=min(100, len(G))) 
    return degree_cent, betweenness_cent

def enrich_signals(raw_data):
    """
    Generates enriched features for each electrode.
    Features: Raw, Deriv, EMA, Energy (V^2)
    Input: (T, N)
    Output: (T, N * 4)
    """
    import pandas as pd
    T, N = raw_data.shape
    
    # 1. Raw
    f_raw = raw_data
    
    # 2. Deriv
    f_deriv = np.gradient(raw_data, axis=0)
    
    # 3. EMA
    df = pd.DataFrame(raw_data)
    f_ema = df.ewm(span=10, adjust=False).mean().values
    
    # 4. Energy (V^2)
    f_energy = raw_data ** 2
    
    # Stack: (T, N, 4)
    stacked = np.stack([f_raw, f_deriv, f_ema, f_energy], axis=2)
    
    # Reshape: (T, N*4) -> [N1_R, N1_D, N1_E, N1_En, N2_R...]
    enriched = stacked.reshape(T, N * 4)
    
    return enriched
