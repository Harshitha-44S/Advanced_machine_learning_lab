import numpy as np
import math
import csv

def read_data(filename):
    with open(filename, 'r') as csvfile:
        datareader = csv.reader(csvfile, delimiter=',')
        headers = next(datareader)
        traindata = [row for row in datareader]
    return (headers, np.array(traindata))

class Node:
    def __init__(self, attribute):
        self.attribute = attribute
        self.children = []
        self.answer = ""
    
    def __str__(self):
        return self.attribute

def subtables(data, col, delete):
    dict_data = {}
    items = np.unique(data[:, col])
    for item in items:
        dict_data[item] = np.array([row for row in data if row[col] == item])
        if delete:
            dict_data[item] = np.delete(dict_data[item], col, 1)
    return items, dict_data

def entropy(S):
    items, counts = np.unique(S, return_counts=True)
    if len(items) == 1:
        return 0
    probs = counts / len(S)
    return -np.sum(probs * np.log2(probs))

def gain_ratio(data, col):
    items, dict_data = subtables(data, col, delete=False)
    total_size = data.shape[0]
    print(f"\n{'='*60}\nCalculating Gain Ratio for column {col}\n{'='*60}")
    weighted_entropy = intrinsic_val = 0
    for item in items:
        subset = dict_data[item]
        ratio = subset.shape[0] / total_size
        subset_entropy = entropy(subset[:, -1])
        weighted_entropy += ratio * subset_entropy
        intrinsic_val += ratio * math.log2(ratio)
        print(f"  {item}: {subset.shape[0]} samples, ratio={ratio:.3f}, entropy={subset_entropy:.4f}")
    total_entropy = entropy(data[:, -1])
    info_gain = total_entropy - weighted_entropy
    iv = -intrinsic_val
    gain_ratio_val = info_gain / iv if iv != 0 else 0
    print(f"\n  Total Entropy: {total_entropy:.4f}\n  Weighted Entropy: {weighted_entropy:.4f}\n  Information Gain: {info_gain:.4f}\n  Intrinsic Value: {iv:.4f}\n  Gain Ratio: {gain_ratio_val:.4f}")
    return gain_ratio_val

def create_node(data, metadata, depth=0):
    if len(np.unique(data[:, -1])) == 1:
        node = Node("")
        node.answer = np.unique(data[:, -1])[0]
        print(f"{'  '*depth}→ Leaf node: {node.answer}")
        return node
    if data.shape[1] == 1:
        node = Node("")
        node.answer = np.bincount(data[:, -1].astype(int)).argmax()
        print(f"{'  '*depth}→ Leaf node (majority): {node.answer}")
        return node
    print(f"\n{'  '*depth}Creating node at depth {depth}\n{'  '*depth}Available attributes: {metadata}")
    gains = np.zeros(data.shape[1] - 1)
    for col in range(data.shape[1] - 1):
        gains[col] = gain_ratio(data, col)
    split = np.argmax(gains)
    print(f"\n{'  '*depth}Best attribute: {metadata[split]} (Gain Ratio: {gains[split]:.4f})")
    node = Node(metadata[split])
    metadata = np.delete(metadata, split, 0)
    items, dict_data = subtables(data, split, delete=True)
    print(f"{'  '*depth}Splitting on {node.attribute} into {len(items)} branches:")
    for item in items:
        print(f"{'  '*depth}  Branch: {item} ({dict_data[item].shape[0]} samples)")
    for item in items:
        child = create_node(dict_data[item], metadata, depth + 1)
        node.children.append((item, child))
    return node

def print_tree(node, level=0, prefix=""):
    if node.answer != "":
        print(f"{prefix}└── {node.answer}")
        return
    print(f"{prefix}├── {node.attribute}")
    for i, (value, child) in enumerate(node.children):
        if i == len(node.children) - 1:
            print(f"{prefix}│   └── {value}")
            print_tree(child, level + 1, prefix + "│       ")
        else:
            print(f"{prefix}│   ├── {value}")
            print_tree(child, level + 1, prefix + "│   │   ")

print("Loading data...")
metadata, traindata = read_data("tennis.csv")
print(f"Dataset shape: {traindata.shape}\nAttributes: {metadata}\nTarget column: {metadata[-1]}")
print("\n" + "="*80 + "\nBUILDING DECISION TREE\n" + "="*80)
node = create_node(traindata, metadata[:-1])
print("\n" + "="*80 + "\nFINAL DECISION TREE STRUCTURE\n" + "="*80)
print_tree(node)