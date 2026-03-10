from flask import Flask,render_template,request
import pandas as pd
import matplotlib.pyplot as plt
from model import train_model

app = Flask(__name__)

model=train_model()

data=pd.read_csv("data.csv")

products=data[["product_id","product_name"]].drop_duplicates()

@app.route("/",methods=["GET","POST"])
def index():

    prediction=None

    if request.method=="POST":

        product=int(request.form["product"])
        promotion=int(request.form["promotion"])
        holiday=int(request.form["holiday"])
        day=int(request.form["day"])
        month=int(request.form["month"])
        weekday=int(request.form["weekday"])

        input_data=[[product,promotion,holiday,day,month,weekday]]

        prediction=model.predict(input_data)[0]

        future_days=[]
        future_sales=[]

        for i in range(1,8):

            future_input=[[product,promotion,holiday,day+i,month,weekday]]

            pred=model.predict(future_input)[0]

            future_days.append(i)
            future_sales.append(pred)

        plt.figure()

        plt.plot(future_days,future_sales,marker="o")

        plt.title("Future Demand Forecast")

        plt.xlabel("Next Days")

        plt.ylabel("Predicted Sales")

        plt.savefig("static/forecast.png")

    return render_template("index.html",
                           products=products.values,
                           prediction=prediction)

if __name__=="__main__":
    app.run(debug=True)