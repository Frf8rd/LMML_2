import pandas as pd
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("test-input.csv")

target = "slab_released"
X = df.drop(columns=[target])
y = df[target]

clf = DecisionTreeClassifier(random_state=0)
clf.fit(X, y)
t = clf.tree_

word = ""
node = 0
while t.children_left[node] != -1:
    word += X.columns[t.feature[node]][0].upper()
    left = t.children_left[node]
    right = t.children_right[node]
    left_is_leaf = t.children_left[left] == -1
    right_is_leaf = t.children_left[right] == -1
    if left_is_leaf and not right_is_leaf:
        node = right
    elif right_is_leaf and not left_is_leaf:
        node = left
    else:
        node = left if t.n_node_samples[left] >= t.n_node_samples[right] else right

with open("test-output.txt", "w") as f:
    f.write("SIGMOID_" + word + "\n")
