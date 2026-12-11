import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error
 
from pathlib import Path
# LOAD THE DATA
df=pd.read_csv(Path(__file__).resolve().parent / 'datasets' / 'england_mcdonalds_delivery_20k_v4_clean.csv')
print(df.info())
 
 
# TURN THE TEXT COLUMNS INTO NUMBERS (ONE ENCODER PER COLUMN SO WE CAN USE THEM AGAIN LATER)
text_cols=['day_of_week','branch_type','menu_item','vehicle_type','weather','city']
raw=df.copy()   # the original words
encoders={}
names={}
for col in text_cols:
    encoders[col]=LabelEncoder().fit(raw[col])
    df[col]=encoders[col].transform(raw[col])
    names[col]={v.lower():v for v in raw[col].unique()}   # typed word -> real spelling
names['day_of_week']={v.lower()[:3]:v for v in raw['day_of_week'].unique()}   # day: first 3 letters ('wed')
 
 
# DROP THE COLUMNS WE DONT USE, THEN SPLIT INTO X (INPUTS) AND Y (ANSWER)
df=df.drop(columns=['order_id','order_date','driver_id','store_id','order_value_gbp'])
x=df.drop('delivery_time_min',axis=1)
y=df['delivery_time_min']
 
# TRAIN (80%) AND TEST (20%)
x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=42,test_size=0.2)
 
 
# THE MODELS
model_dt=DecisionTreeRegressor(max_depth=10,min_samples_leaf=15)
model_rf=RandomForestRegressor(n_estimators=300,max_depth=15,min_samples_leaf=8,max_features=1.0,n_jobs=-1,random_state=42)
model_linear=LinearRegression()
model_hgb=HistGradientBoostingRegressor(random_state=42)
 
# TRAIN THEM
model_dt.fit(x_train,y_train)
model_rf.fit(x_train,y_train)
model_hgb.fit(x_train,y_train)
model_linear.fit(x_train,y_train)
 
# PREDICT THE TEST DATA
y_pred_rf=model_rf.predict(x_test)
y_pred_dt=model_dt.predict(x_test)
y_pred_linear=model_linear.predict(x_test)
y_pred_hgb=model_hgb.predict(x_test)
 
# SCORES (R2 HIGHER IS BETTER, MAE = AVERAGE MISTAKE IN MINUTES)
print("DT  R2:", r2_score(y_test, y_pred_dt), "MAE:", mean_absolute_error(y_test, y_pred_dt))
print("RF  R2:", r2_score(y_test, y_pred_rf), "MAE:", mean_absolute_error(y_test, y_pred_rf))
print("LIN R2:", r2_score(y_test, y_pred_linear), "MAE:", mean_absolute_error(y_test, y_pred_linear))
print("HGB R2:", r2_score(y_test, y_pred_hgb), "MAE:", mean_absolute_error(y_test, y_pred_hgb))
 
 
# ASK FOR A NEW DELIVERY (ONLY WHAT THE CUSTOMER WOULD KNOW)
order_hour=float(input('what time are you ordering (0-23): '))
day_of_week=input('what day is it: ').strip().lower()[:3]
city=input('what city are you in: ').strip().lower()
branch_type=input('what type of restaurant: ').strip().lower()
menu_item=input('what are you ordering: ').strip().lower()
items_in_order=int(input('how many items: '))
distance_km=float(input('distance in km: '))
weather=input('how is the weather: ').strip().lower()
 
# TURN THE WORDS INTO NUMBERS THE SAME WAY THE MODELS WERE TRAINED (THE DATA IS IN MILES)
new_delivery={
    'order_hour':order_hour,
    'day_of_week':encoders['day_of_week'].transform([names['day_of_week'][day_of_week]])[0],
    'city':encoders['city'].transform([names['city'][city]])[0],
    'branch_type':encoders['branch_type'].transform([names['branch_type'][branch_type]])[0],
    'menu_item':encoders['menu_item'].transform([names['menu_item'][menu_item]])[0],
    'items_in_order':items_in_order,
    'distance_miles':distance_km*0.621371,
    'weather':encoders['weather'].transform([names['weather'][weather]])[0],
}
 
 
# THE CUSTOMER DOESNT KNOW THE REST (VEHICLE, PREP TIME, DRIVER EXPERIENCE) SO PICK 200 REAL EXAMPLES
hidden_cols=[c for c in x.columns if c not in new_delivery]
print('filled automatically:',hidden_cols)
 
hidden=x[hidden_cols].sample(200,replace=True,random_state=1).reset_index(drop=True)
rows=pd.DataFrame([new_delivery]*200)
for c in hidden_cols:
    rows[c]=hidden[c].values
rows=rows[x.columns]   # same column order as training
 
 
# PREDICT THE NEW DELIVERY (AVERAGE OF THE 200 TRIES)
pred_dt=model_dt.predict(rows)
pred_rf=model_rf.predict(rows)
pred_linear=model_linear.predict(rows)
pred_hgb=model_hgb.predict(rows)
 
print('Decision Tree:', round(pred_dt.mean()), 'minutes')
print('Random Forest:', round(pred_rf.mean()), 'minutes')
print('Linear Regression:', round(pred_linear.mean()), 'minutes')
print('HistGradientBoost:', round(pred_hgb.mean()), 'minutes')
