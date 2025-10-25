import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib


data = []

for _ in range(500):  
    age = random.randint(15, 60)
    gender = random.choice(['Male', 'Female'])
    product_views = random.randint(0, 10)
    discount = random.choice(['Yes', 'No'])


    if (discount == 'Yes') or (product_views > 5) or (age > 25 and product_views > 3):
        purchased = 1
    else:
        purchased = 0

    data.append([age, gender, product_views, discount, purchased])

df = pd.DataFrame(data, columns=['age', 'gender', 'product_views', 'discount', 'purchased'])
df.to_csv('customer_data.csv', index=False)
print("✅ Logical customer_data.csv created successfully!")


df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
df['discount'] = df['discount'].map({'Yes': 1, 'No': 0})

X = df[['age', 'gender', 'product_views', 'discount']]
y = df['purchased']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestClassifier(
    n_estimators=100, random_state=42, max_depth=6
)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"✅ Model trained successfully! Accuracy: {accuracy*100:.2f}%")


joblib.dump(model, "purchase_model.pkl")
print("✅ Model saved as purchase_model.pkl")





