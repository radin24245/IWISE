import os
import pandas as pd
import numpy as np
from flask import Flask, jsonify, request, send_file
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_absolute_error
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Input

from pathlib import Path
# LOAD THE DATA
df=pd.read_csv(Path(__file__).resolve().parent / 'datasets' / 'england_mcdonalds_delivery_20k_v4_clean.csv')

# TOP 3 MOST ORDERED FOODS (FOR THE PODIUM ON THE WEBSITE)
top=df.groupby('menu_item').agg(orders=('delivery_time_min','size'),avg_time=('delivery_time_min','mean')).sort_values('orders',ascending=False).head(3)
podium=[dict(name=n,orders=int(r.orders),avg_time=round(float(r.avg_time))) for n,r in top.iterrows()]

# ONE ENCODER PER TEXT COLUMN, FITTED ON THE ORIGINAL WORDS (SAME NUMBERS AS YOUR MODEL FILE!)
text_cols=['day_of_week','branch_type','menu_item','vehicle_type','weather','city']
encoders={}
for col in text_cols:
    encoders[col]=LabelEncoder().fit(df[col])
    df[col]=encoders[col].transform(df[col])

# NOT USED DATA THAT WE DROPED/ PUT IN X/Y!
df=df.drop(columns=['order_id','order_date','driver_id','store_id','order_value_gbp'])
x=df.drop('delivery_time_min',axis=1)
y=df['delivery_time_min']
# TRAIN (80%) AND TEST (20%)
x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=42,test_size=0.2)

# THE OTHER MODELS (SHOWN NEXT TO THE NEURAL NETWORK ON THE WEBSITE)
models={
    'Decision Tree':DecisionTreeRegressor(max_depth=10,min_samples_leaf=15),
    'Random Forest':RandomForestRegressor(n_estimators=300,max_depth=15,min_samples_leaf=8,max_features=1.0,n_jobs=-1,random_state=42),
    'Linear Regression':LinearRegression(),
    'HistGradientBoost':HistGradientBoostingRegressor(random_state=42),
}
# TRAIN THE OTHER MODELS
for m in models.values():
    m.fit(x_train,y_train)

# THE NEURAL NETWORK NEEDS SCALED DATA
scale=StandardScaler()
x_train_sclaed=scale.fit_transform(x_train)
x_test_scaled=scale.transform(x_test)

MODEL_FILE=str(Path(__file__).resolve().parent / 'models' / 'model_Iwise.h5')

DATA_FILE=str(Path(__file__).resolve().parent / 'datasets' / 'england_mcdonalds_delivery_20k_v4_clean.csv')
# a saved model is only used if it is NEWER than the data it was trained on; otherwise retrain
if os.path.exists(MODEL_FILE) and os.path.getmtime(MODEL_FILE)>=os.path.getmtime(DATA_FILE):
    # saved model found: load it, no training
    model=load_model(MODEL_FILE,compile=False)
    print('Loaded saved model, skipping training.')
else:
    # no saved model yet: train once and save it
    model=Sequential()
    model.add(Input(shape=(x_train_sclaed.shape[1],)))
    model.add(Dense(units=62,activation='relu'))
    model.add(Dense(units=32,activation='relu'))
    model.add(Dense(units=1,activation='linear'))
    model.compile(optimizer='adam',loss='mae')
    model.fit(x_train_sclaed,y_train,epochs=50,batch_size=32,validation_split=0.2,verbose=1)
    model.save(MODEL_FILE)
    print('Trained and saved a new model.')

# SCORE THE NETWORK ON THE TEST DATA
y_pred_nn=model.predict(x_test_scaled,verbose=0).ravel()
print('NN R2:',r2_score(y_test,y_pred_nn),'MAE:',mean_absolute_error(y_test,y_pred_nn))

# TURNS ONE MODEL'S TEST PREDICTIONS INTO ACCURACY NUMBERS
def score(name,p):
    return dict(name=name,r2=round(r2_score(y_test,p),3),mae=round(mean_absolute_error(y_test,p),2),
                within5=round(float((np.abs(y_test.values-p)<=5).mean()*100),1))

# ACCURACY OF EVERY MODEL ON THE TEST DATA (SHOWN IN THE BADGE ON THE WEBSITE)
scores=[score(n,m.predict(x_test)) for n,m in models.items()]
scores.append(dict(score('Neural Network',y_pred_nn),main=True))   # THE NETWORK TOO

# THE WEBSITE SENDS THESE 8 THINGS, THE REST (VEHICLE, PREP TIME, DRIVER EXPERIENCE...) IS PICKED FROM REAL DATA
asked=['order_hour','day_of_week','city','branch_type','menu_item','items_in_order','distance_miles','weather']
missing=[c for c in asked if c not in x.columns]
if missing:
    raise SystemExit(f'These names are not in your columns, fix the list "asked": {missing}\nYour columns: {x.columns.tolist()}')
hidden_cols=[c for c in x.columns if c not in asked]
print('filled automatically:',hidden_cols)

# START THE WEBSITE SERVER
app=Flask(__name__)

# SHOWS THE WEBSITE PAGE
@app.route('/')
def home():
    return send_file(Path(__file__).resolve().parent / 'templates' / 'index.html')

# THE PROJECT REPORT PAGE
@app.route('/report')
def report():
    return send_file(Path(__file__).resolve().parent / 'templates' / 'report.html')

# THE LOGO VIDEO FILES
@app.route('/logo.webm')
def logo_webm():
    return send_file(Path(__file__).resolve().parent / 'videos' / 'logo_site.webm')

@app.route('/logo.mp4')
def logo():
    return send_file(Path(__file__).resolve().parent / 'videos' / 'logo_site.mp4')

# SENDS EACH MODEL'S ACCURACY TO THE PAGE
@app.route('/scores')
def get_scores():
    return jsonify(scores)

# SENDS THE TOP 3 FOODS TO THE PAGE
@app.route('/podium')
def get_podium():
    return jsonify(podium)

# SENDS THE DROPDOWN CHOICES (CITIES, FOODS...) TO THE PAGE
@app.route('/options')
def options():
    return jsonify({c:[str(v) for v in encoders[c].classes_] for c in ['day_of_week','city','branch_type','menu_item','weather']})

# TURNS THE PAGE ANSWERS INTO ONE ORDER OF NUMBERS (KM TO MILES TOO)
def read_order(d):
    km=float(d['distance_km'])
    if not 0<km<=16: raise ValueError
    return {
        'order_hour':float(d['order_hour']),
        'day_of_week':encoders['day_of_week'].transform([d['day_of_week']])[0],
        'city':encoders['city'].transform([d['city']])[0],
        'branch_type':encoders['branch_type'].transform([d['branch_type']])[0],
        'menu_item':encoders['menu_item'].transform([d['menu_item']])[0],
        'items_in_order':int(d['items_in_order']),
        'distance_miles':km*0.621371,   # MODEL WAS TRAINED ON MILES, SO KM IS CONVERTED
        'weather':encoders['weather'].transform([d['weather']])[0],
    }

# MAKES N COPIES OF THE ORDER AND FILLS THE UNKNOWN COLUMNS WITH REAL EXAMPLES
def make_rows(order,n=200):
    hidden=x[hidden_cols].sample(n,replace=True,random_state=1).reset_index(drop=True)
    rows=pd.DataFrame([order]*n)
    for c in hidden_cols:
        rows[c]=hidden[c].values
    return rows[x.columns]   # SAME COLUMN ORDER AS TRAINING

# THE BIG NUMBER = THE NEURAL NETWORK
def big_number(preds):
    return preds['Neural Network']

BAD_ANSWERS='Check your answers, one of them is missing or not valid. Distance must be up to 16 km.'

# TAKES THE ANSWERS FROM THE PAGE AND SENDS BACK THE DELIVERY TIME
@app.route('/predict',methods=['POST'])
def predict():
    try:
        order=read_order(request.get_json())
    except (ValueError,KeyError,TypeError):
        return jsonify(error=BAD_ANSWERS),400
    rows=make_rows(order)
    # EVERY MODEL PREDICTS ALL 200 ROWS
    preds={name:m.predict(rows) for name,m in models.items()}
    # THE NETWORK GETS THE SCALED ROWS, THE OTHERS GET THE NORMAL ROWS
    preds['Neural Network']=model.predict(scale.transform(rows),verbose=0).ravel()
    best=big_number(preds)
    return jsonify(
        minutes=round(float(best.mean())),
        low=round(float(np.percentile(best,10))),
        high=round(float(np.percentile(best,90))),
        models={n:round(float(p.mean())) for n,p in preds.items()},
    )

# RUN IT WITH: python <this file name>
if __name__=='__main__':
    # PORT 5001 SO IT CAN RUN AT THE SAME TIME AS server.py (WHICH USES 5000)
    app.run(port=5001,threaded=False)
