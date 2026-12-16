"""House price regression - Elliot Cassem
Synthetic housing data generated in code (seeded).
Models: Linear Regression vs Random Forest Regressor. R2 / RMSE / MAE.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
rng=np.random.default_rng(7); n=4000
sqft=rng.normal(1800,600,n).clip(600,4500); beds=rng.integers(1,6,n); baths=rng.integers(1,5,n)
age=rng.integers(0,60,n); dist=rng.uniform(1,30,n); garage=rng.integers(0,3,n)
price=50000+140*sqft+12000*beds+18000*baths-1200*age-2500*dist+15000*garage+rng.normal(0,30000,n)
df=pd.DataFrame({"sqft":sqft,"bedrooms":beds,"bathrooms":baths,"age_years":age,"distance_to_city_mi":dist,"garage_spaces":garage,"price":price.clip(80000)})
df.to_csv("data.csv",index=False)
X,y=df.drop(columns="price"),df["price"]
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
results={}
for name,model in [("linear_regression",LinearRegression()),("random_forest",RandomForestRegressor(n_estimators=300,random_state=42,n_jobs=-1))]:
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    results[name]={"r2":round(float(r2_score(yte,pred)),4),"rmse":round(float(mean_squared_error(yte,pred)**.5),2),"mae":round(float(mean_absolute_error(yte,pred)),2)}
    print(name,results[name])
best=RandomForestRegressor(n_estimators=300,random_state=42,n_jobs=-1).fit(Xtr,ytr); pred=best.predict(Xte)
fig,ax=plt.subplots(1,2,figsize=(10,4))
ax[0].scatter(yte,pred,alpha=.3,s=8); ax[0].plot([yte.min(),yte.max()],[yte.min(),yte.max()],"r--")
ax[0].set_xlabel("Actual $"); ax[0].set_ylabel("Predicted $"); ax[0].set_title("Actual vs Predicted")
pd.Series(best.feature_importances_,index=X.columns).sort_values().plot.barh(ax=ax[1]); ax[1].set_title("Feature Importance")
plt.tight_layout(); plt.savefig("charts.png",dpi=150)
json.dump(results,open("metrics.json","w"),indent=2); print(results)
