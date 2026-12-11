import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Input

from pathlib import Path
# LOAD THE DATA
df=pd.read_csv(Path(__file__).resolve().parent / 'datasets' / 'england_mcdonalds_delivery_20k_v4_clean.csv')
print(df.info())


# TURN THE TEXT COLUMNS INTO NUMBERS (ONE ENCODER PER COLUMN)
for col in ['day_of_week','branch_type','menu_item','vehicle_type','weather','city']:
    df[col]=LabelEncoder().fit_transform(df[col])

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


# EXAMPLE ORDER TO TEST WITH (ALREADY IN NUMBERS, SAME ORDER AS THE COLUMNS OF X)
new_delivery=pd.DataFrame([[12,2,10,2,1,2,16,2,5,2,10]],columns=x.columns)

# THE NEURAL NETWORK NEEDS SCALED DATA (FIT ON TRAIN ONLY)
scale=StandardScaler()
x_train_scaled=scale.fit_transform(x_train)
x_test_scaled=scale.transform(x_test)

# SAVED NETWORK FILE
MODEL_FILE=str(Path(__file__).resolve().parent / 'models' / 'model_Iwise.h5')

DATA_FILE=str(Path(__file__).resolve().parent / 'datasets' / 'england_mcdonalds_delivery_20k_v4_clean.csv')
# a saved model is only used if it is NEWER than the data it was trained on; otherwise retrain
if os.path.exists(MODEL_FILE) and os.path.getmtime(MODEL_FILE)>=os.path.getmtime(DATA_FILE):
    # FILE FOUND: LOAD IT, NO TRAINING
    model=load_model(MODEL_FILE,compile=False)
    print('Loaded saved model, skipping training.')
else:
    # NO FILE YET: BUILD, TRAIN ONCE AND SAVE
    model=Sequential()
    model.add(Input(shape=(x_train_scaled.shape[1],)))
    model.add(Dense(units=62,activation='relu'))
    model.add(Dense(units=32,activation='relu'))
    model.add(Dense(units=1,activation='linear'))   # 1 OUTPUT = THE DELIVERY TIME
    model.compile(optimizer='adam',loss='mae')
    model.fit(x_train_scaled,y_train,epochs=50,batch_size=32,validation_split=0.2,verbose=1)
    model.save(MODEL_FILE)
    print('Trained and saved a new model.')

model.summary()


# SCORE THE NETWORK ON THE TEST DATA
y_pred_nn=model.predict(x_test_scaled).ravel()
print("NN R2:", r2_score(y_test, y_pred_nn), "MAE:", mean_absolute_error(y_test, y_pred_nn))

# PREDICT THE EXAMPLE ORDER (SCALED FIRST)
delivery_nn=model.predict(scale.transform(new_delivery))
print('delivery_nn:', delivery_nn[0][0], 'minutes')
