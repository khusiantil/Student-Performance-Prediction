import pandas as pd
import pickle
import os

print("Start")

# check file exists
print("Files in folder:", os.listdir())

# load csv
df = pd.read_csv("StudentPerformance.csv")

print("CSV Loaded Successfully")
print(df.head())

# features and target
X = df.drop("Performance Index", axis=1)
y = df["Performance Index"]

# train model
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor()

model.fit(X,y)

print("Model trained")

# save model
pickle.dump(model, open("student_model.pkl","wb"))

print("student_model.pkl created successfully")