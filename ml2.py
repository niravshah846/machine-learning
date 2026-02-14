import pandas as pd
from sklearn.linear_model import LinearRegression

# Define gender values as strings
data = {
    "age": [18, 22, 25, 30, 35],
    "gender": ["male", "female", "male", "female", "male"],
    "ticket number": [123, 456, 789, 101, 112],
    "survived": [0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

# Encode gender as numeric (0 = male, 1 = female)
df["gender_encoded"] = df["gender"].map({"male": 0, "female": 1})

# I am using arbitrary data from titanic i want to find out if a person will survive or not based on gender,age and ticket numbers
#...train model...
x = df[["age", "gender_encoded", "ticket number"]]
y = df["survived"]

model = LinearRegression()
model.fit(x, y)

#... Predict new passenger ...
new_passenger = pd.DataFrame({
    "age": [28],
    "gender": ["female"],
    "ticket number": [131]      
})

# Encode the new passenger's gender
new_passenger["gender_encoded"] = new_passenger["gender"].map({"male": 0, "female": 1})

prediction = model.predict(new_passenger[["age", "gender_encoded", "ticket number"]])
print("Predicted survival:", round(prediction[0], 1))
