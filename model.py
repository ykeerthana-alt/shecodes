import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import holidays
def train_model():

    data = pd.read_csv("data.csv")

    data["date"] = pd.to_datetime(data["date"])

    data["day"] = data["date"].dt.day
    data["month"] = data["date"].dt.month
    data["weekday"] = data["date"].dt.weekday

   
    india_holidays = holidays.India()

    data["holiday"] = data["date"].apply(lambda x: 1 if x in india_holidays else 0)

    X = data[["product_id","promotion","holiday","day","month","weekday"]]
 

    y = data["sales"]

    model = RandomForestRegressor(n_estimators=200)

    model.fit(X,y)

    return model