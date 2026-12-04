import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

import joblib


def prepare_data(data_path='Churn_Modelling.csv'):
    encoder = LabelEncoder()

    data = pd.read_csv(data_path)
    data = data.drop(['Surname', 'Geography'], axis=1)
    data['Gender'] = encoder.fit_transform(data['Gender'])
    data = data.dropna()

    X = data.drop(['Exited', 'RowNumber', 'CustomerId'], axis=1)
    y = data['Exited']

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    joblib.dump(scaler, 'scaler.joblib')

    return x_train_scaled, x_test_scaled, y_train, y_test

def train_model(x_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model
def evaluate_model(model, x_test, y_test):
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    print("Accuracy:", accuracy)


def save_model(model):
    joblib.dump(model, 'model.joblib')


def load_model():
    return joblib.load('model.joblib')
def load_scaler():
    return joblib.load('scaler.joblib')


def predict(model, scaler, features):
    features_scaled = scaler.transform(
        np.array(features).reshape(1, -1)
    )

    prediction = model.predict(features_scaled)

    return int(prediction[0])
