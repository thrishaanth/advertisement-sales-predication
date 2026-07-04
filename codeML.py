import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

df = pd.read_csv('C:\\Users\\THRISHAANTH\\OneDrive\\Desktop\\ML class\\advertising (2).csv')

X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)


with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model trained successfully!")
print("Model saved as model.pkl")    