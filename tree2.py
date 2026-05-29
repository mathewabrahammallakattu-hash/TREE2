

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree

data = pd.read_csv('treedata.csv')
X = data[["tempMode","AQ","USS","CS","VOC","RP","IP","Temperature"]]
Y = data["fail"]

model = DecisionTreeClassifier(criterion="entropy")
model.fit(X, Y)
INPUT =[[4, 5, 3, 6, 1, 45, 5, 1]]

prediction = model.predict(INPUT)
print("Prediction:", prediction[0])
if prediction[0] == 1:
  print("Failure ,Machine will fail")
else:
  print("No Failure ,Machine will not fail")

# Visualize the decision tree
plt.figure(figsize=(8,6))
tree.plot_tree(model, feature_names=["tempMode","AQ","USS","CS","VOC","RP","IP","Temperature"], 
               class_names=["No Failure", "Failure"], 
               filled=True)
plt.show()