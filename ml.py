import pandas as pd 
from sklearn.linear_model import LinearRegression 

# ...create small dataset...
data = {
    "hours_studied": [1, 2, 3, 4, 5],
    "attendance": [60, 70, 80, 90, 95],
    "test_score": [50, 55, 65, 80, 90]
} 

df = pd.DataFrame(data)

# ...train model...
x = df[["hours_studied", "attendance"]]
y = df["test_score"]

model = LinearRegression()
model.fit(x, y)

# ... Predict new student ...
new_student = pd.DataFrame({
    "hours_studied": [3],
    "attendance": [85]

})

prediction = model.predict(new_student)

print("Predicted score:", round(prediction[0], 1))