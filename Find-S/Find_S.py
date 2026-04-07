import csv
import numpy as np

def find_s_with_format(file):
    # Load data
    data = list(csv.reader(open(file)))
    headers = data[0][:-1]
    rows = data[1:]
    
    print("="*70)
    print(" FIND-S ALGORITHM EXECUTION ".center(70, "="))
    print("="*70)
    
    # Find first positive example and initialize hypothesis
    hypothesis = None
    for row in rows:
        if row[-1] == '1' or row[-1].lower() == 'yes':
            hypothesis = row[:-1].copy()
            print(f"\nInitial Hypothesis (from first positive): {hypothesis}\n")
            break
    
    if hypothesis is None:
        print("No positive examples found!")
        return
    
    print("-"*70)
    
    # Process each training example
    for idx, row in enumerate(rows, 1):
        instance = row[:-1]
        target = row[-1]
        
        # Check if positive (1, Yes, true, etc.)
        is_positive = target == '1' or target.lower() == 'yes'
        
        print(f"\nTraining Example {idx}: {instance} -> {'Yes' if is_positive else 'No'}")
        
        if is_positive:
            # Update hypothesis for positive examples
            old_hypothesis = hypothesis.copy()
            
            for i in range(len(hypothesis)):
                if hypothesis[i] != instance[i]:
                    hypothesis[i] = '?'
            
            print(f"Updated Hypothesis: {hypothesis}")
        else:
            # Negative example - ignore in Find-S
            print(f"Negative example → Ignored")
        
        print("-"*70)
    
    print("\n" + "="*70)
    print(f"FINAL HYPOTHESIS: {dict(zip(headers, hypothesis))}")
    print("="*70)

# Run the algorithm
find_s_with_format('tennis.csv')