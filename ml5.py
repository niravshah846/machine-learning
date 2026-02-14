import numpy as np
from sklearn.linear_model import LinearRegression

#...create synthetic data...
np.random.seed(42)
x= np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]).reshape(-1, 1)
y= 3000 + (x.flatten() * 5000) + np.random.normal(0, 2000, len(x))

#initialize the model
model = LinearRegression()
model.fit(x,y)

#predict salary for 5th year
years_5 = np.array([[5]])
prediction = model.predict(years_5)

print(f"Predicted Salary for 5 years of experience: ${prediction[0]:,.2f}")

