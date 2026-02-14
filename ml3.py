import pandas as pd 
from sklearn.linear_model import LogisticRegression

# ...create small dataset...
data = {
    "weekly frequency": [1, 2, 3, 4, 5],
    "Years subscribed": [1, 2, 3, 4, 5],
    "renew": ["no", "no", "no", "yes", "yes"]
}

df= pd.DataFrame(data)

# encode renewal no=0 and yes=1
df["renew_encoded"] = df["renew"].map({"no": 0, "yes": 1})

# ...train model...
x = df[["weekly frequency", "Years subscribed"]]
y = df["renew_encoded"]

model = LogisticRegression()
model.fit(x, y)

# ... Predict new subscriber ...
new_subscriber = pd.DataFrame({
    "weekly frequency": [7],
    "Years subscribed": [10]
})

prediction = model.predict(new_subscriber[["weekly frequency", "Years subscribed"]])[0]
probability = model.predict_proba(new_subscriber[["weekly frequency", "Years subscribed"]])[0]
print("Predicted renewal:", "yes" if prediction == 1 else "no")
print(f"Probability of renewal: {probability[1]*100:.1f}%")

