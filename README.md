So this one is easy.
I split the data into features(X) and target (y)
Then trained DecisionTreeClassifier and showed its structure via export_tree.
The word DEMO can be observed if you read the first letter of each node which is not a leaf.
I created a function which works while you are not in leaf. It goes to the next node which is not a leaf, reads its first letter and appends it to the word and writes it to test-output.txt