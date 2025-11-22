# Import Libraries
from utils import process_new
import joblib
import os
import numpy as np
from fastapi import FastAPI,Form


# Load the Model
MODEL_PATH = os.path.join(os.getcwd(),'Model_XGBoost.pkl')
model =joblib.load(MODEL_PATH)

# Initialize an app
app = FastAPI()

@app.post('/root')

async def root(gender: str=Form(..., description='gender',enum=['Male','Female']),
               customer_type: str=Form(...,description='customer_type',enum=['Loyal Customer','disloyal Customer']),
               age: int=Form(...),type_of_travel: str=Form(...,description='type_of_travel',enum=['Personal Travel','Business travel']),
               travel_class: str=Form(...,description='travel_class',enum=['Eco Plus','Business','Eco']),
               flight_distance:int=Form(...),inflight_wifi_service:int=Form(...),departure_arrival_time_convenient:int=Form(...),
               ease_of_online_booking:int=Form(...),gate_location:int=Form(...),food_and_drink:int=Form(...),
               online_boarding:int=Form(...),seat_comfort:int=Form(...),
               inflight_entertainment:int=Form(...),onboard_service:int=Form(...),leg_room_service:int=Form(...),
               baggage_handling:int=Form(...),checkin_service:int=Form(...),inflight_service:int=Form(...),cleanliness:int=Form(...),
               departure_delay_in_minutes:int=Form(...),arrival_delay_in_minutes:float=Form(...)):
    
    # Concatenate
    new_data= np.array([gender,customer_type,age,type_of_travel,travel_class,
         flight_distance,inflight_wifi_service,departure_arrival_time_convenient,ease_of_online_booking,gate_location,food_and_drink,
         online_boarding,seat_comfort,inflight_entertainment,onboard_service,leg_room_service,baggage_handling,checkin_service,
         inflight_service,cleanliness,departure_delay_in_minutes,
         arrival_delay_in_minutes])
    
    # Call the function from utils.py
    X_processed= process_new(X_new=new_data)

    # Model Prediction
    y_pred = model.predict(X_processed)[0]
    if y_pred == 0:
          y_pred = 'Not_Satisfied'
    else: 
        y_pred = 'Satisfied'

    return {f'AirLine Classifacation` is {y_pred}'}
