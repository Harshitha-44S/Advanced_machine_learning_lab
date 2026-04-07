import pandas as pd
import numpy as np

def candidate_elimination(file):
    df = pd.read_csv(file)
    attrs = df.columns[:-1].tolist()
    X, y = df.iloc[:, :-1].values, df.iloc[:, -1].values
    
    # Initialize
    S = X[y == 1][0].copy()
    G = [['?' for _ in attrs]]
    
    print("-"*70)
    
    for i, (x, t) in enumerate(zip(X, y)):
        print(f"\nTraining Example {i+1}: {x} -> {'Yes' if t==1 else 'No'}")
        
        if t == 1:  # Positive example
            # Update Specific hypothesis
            for j in range(len(S)):
                if S[j] != x[j]:
                    S[j] = '?'
            
            # Update General hypothesis (remove inconsistent)
            G = [g for g in G if all(g[k] in ('?', x[k]) for k in range(len(g)))]
            
            print(f"Updated S: {S}")
            print(f"Updated G: {G}")
            
        else:  # Negative example
            # Update General hypothesis (specialize)
            new_G = []
            for g in G:
                if all(g[k] in ('?', x[k]) for k in range(len(g))):
                    for j in range(len(S)):
                        if S[j] != x[j]:
                            new_h = g.copy()
                            new_h[j] = S[j]
                            if new_h not in new_G:
                                new_G.append(new_h)
                else:
                    if g not in new_G:
                        new_G.append(g)
            G = new_G
            # Remove the most general hypothesis
            G = [g for g in G if g != ['?']*len(attrs)]
            
            print(f"S (unchanged): {S}")
            print(f"Updated G: {G}")
        
        print("-"*70)
    
    # Remove duplicates
    G = [list(g) for g in set(tuple(g) for g in G)]
    
    print("\n" + "="*70)
    print("FINAL VERSION SPACE")
    print("="*70)
    print(f"\nS (Most Specific): {dict(zip(attrs, S))}")
    print(f"\nG (Most General):")
    for i, g in enumerate(G, 1):
        print(f"  G{i}: {dict(zip(attrs, g))}")
    
    return S, G

# Run
S, G = candidate_elimination('enjoy_sports.csv')