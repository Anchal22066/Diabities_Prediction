
import os
import gradio as gr
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

# Load trained model
model = joblib.load("diabities_prediction1.pkl")
scaler=joblib.load("scaler1.pkl")


def predict_diabities(
     Pregnancies  ,
     Glucose,
     BloodPressure ,
     SkinThickness ,
     Insulin ,
     BMI  ,
     DiabetesPedigreeFunction    ,
     Age
):


    input_data = np.array([[
         float(Pregnancies)   ,
        float(Glucose),
        float(BloodPressure) ,
        float(SkinThickness) ,
        float(Insulin) ,
        float(BMI)  ,
        float(DiabetesPedigreeFunction)    ,
        float(Age)
    ]])
    input_data=scaler.transform(input_data)
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        return "Result Positive: \nThe person has diabities"
    else:
        return "Result Negative: \nThe person does not have diabities"


diabities_prediction_app = gr.Interface(
    fn=predict_diabities,
    inputs=[
        gr.Number(label="Pregnancy"),
        gr.Number(label="Glucose"),
        gr.Number(label="Blood Pressure"),
        gr.Number(label="Skin Thickness"),
        gr.Number(label="Insulin"),
        gr.Number(label="BMI"),
        gr.Number(label="Daibities Pedigree Function"),
        gr.Number(label="Age")
     
    ],
    outputs=gr.Textbox(label="Prediction on "),
    title="diabities Prediction System ",
    description="Enter Patient details and click submit"
)
port=int(os.environ.get("PORT", 7850))
diabities_prediction_app.launch(server_name="0.0.0.0", server_port=port, share = False)