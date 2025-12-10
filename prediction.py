import joblib


def predict(data):b
    loaded_model = joblib.load('Sleep_health_and_lifestyle')
    return loaded_model.predict(data)
