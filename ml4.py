import pandas as pd
from sklearn.linear_model import LinearRegression

#...create new dataset...
data = {
    "distance travelled": [100, 200, 300, 400, 500],
    "price paid": [100, 200, 300, 400, 500],
}

df = pd.DataFrame(data)

#...train data...
x = df[["distance travelled"]]
y = df["price paid"]

model = LinearRegression()
model.fit(x,y)

#...Predict new price...
new_price = pd.DataFrame({
    "distance travelled" : [600]
})

prediction = model.predict(new_price)

print("Predicted price:", round(prediction[0], 1))


