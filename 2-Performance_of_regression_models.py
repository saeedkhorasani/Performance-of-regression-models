import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from scipy.stats import skew
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

df=pd.read_csv('used_cars.csv')
# print(df.head())
# print(df.shape)
# print(df.dtypes)
# print(df.columns)
# print(df.duplicated().sum())        # Duplicate records exist.
# print(df.isnull().sum())            # Empty records exist.
# print(df.info())
# print(df.describe())
# print(df.describe(exclude=[np.number]))
# print(df.nunique())
# print(df['seats'].value_counts())

# Preprocessing data =======================================================================
# 1-Remove the column
df=df.drop(['name','year','torque','seller_type','mileage','seats'],axis=1)
# print(df.head())

# 2-Remove non_numeric_letter in nomeric_column by re
df['engine'] = df['engine'].str.replace(r'[^0-9]','', regex=True)
df['max_power'] = df['max_power'].str.replace(r'[^0-9,"."]','', regex=True)

# 3-Handeling Missing Values
# 3-1-Select Features By "select dtypes" method
df_numeric_features=df.select_dtypes(include=['number'])
df_category_features=df.select_dtypes(include=['object']).astype('category')
# 3-2-Fill Missing Values
# 3-2-1 By SimpleImputer Class for numeric_features
imputer1=SimpleImputer(strategy='mean')
df_numeric_features=pd.DataFrame(imputer1.fit_transform(df_numeric_features),columns=df_numeric_features.columns)
# 3-2-2 By mode Value for category_features
most_frequent_data=df_category_features['engine'].mode()[0]
df_category_features['engine']=df_category_features['engine'].fillna(most_frequent_data)
most_frequent_data=df_category_features['max_power'].mode()[0]
df_category_features['max_power']=df_category_features['max_power'].fillna(most_frequent_data)
# 3-3-Concatenation of All Dataframes
df_numeric_features.reset_index(drop=True,inplace=True)
df_category_features.reset_index(drop=True,inplace=True)
df=pd.concat([df_numeric_features,df_category_features],axis=1)

# 4-Drop Duplicate records
df=df.drop_duplicates(keep='first')
# print(df.duplicated().sum())
# print(df.shape)

# 5-Convert Data Types
df['engine']=df['engine'].astype('int')
df['max_power']=pd.to_numeric(df['max_power'])
df=df.dropna(how='any',axis=0)

# 6-Handeling Outlier values By Z-Score
# 6-1-Show Record Containing Outliers
df['zscore_selling_price']=stats.zscore(df['selling_price'])
df['zscore_km_driven']=stats.zscore(df['km_driven'])
df['zscore_max_power']=stats.zscore(df['max_power'])
df['zscore_engine']=stats.zscore(df['engine'])
outliers=df[(df['zscore_selling_price']<-3) | (df['zscore_selling_price']>3) | (df['zscore_km_driven']<-3) | (df['zscore_km_driven']>3) | (df['zscore_max_power']<-3) | (df['zscore_max_power']>3) | (df['zscore_engine']<-3) | (df['zscore_engine']>3)]
# print(outliers)

# 6-2-Drop Record Containing Outliers
df=df[(df['zscore_selling_price']>-3) & (df['zscore_selling_price']<3) & (df['zscore_km_driven']>-3) & (df['zscore_km_driven']<3) & (df['zscore_max_power']>-3) & (df['zscore_max_power']<3) & (df['zscore_engine']>-3) & (df['zscore_engine']<3)]
df=df.drop(['zscore_selling_price','zscore_km_driven','zscore_max_power','zscore_engine'],axis=1)
# print(df.shape)

# 7-Transformation and Column Distributions and Skew
# 7-1- for "selling_price" column
df['log_selling_price']=np.log(df['selling_price'])
df['sqrt_selling_price']=np.sqrt(df['selling_price'])
# print(f"selling_price Skewness = {skew(df['selling_price'])}")
# print(f"Log selling_price Skewness = {skew(df['log_selling_price'])}")
# print(f"Sqrt selling_price Skewness = {skew(df['sqrt_selling_price'])}")

# fig,axes=plt.subplots(1,3,figsize=(15,5))
# sns.histplot(x=df['selling_price'],ax=axes[0])
# sns.histplot(x=df['log_selling_price'],ax=axes[1])
# sns.histplot(x=df['sqrt_selling_price'],ax=axes[2])
# axes[0].set_title('selling_price')
# axes[1].set_title("log_selling_price")
# axes[2].set_title("sqrt_selling_price")
# plt.tight_layout()
# plt.show()

df=df.drop(['selling_price','log_selling_price'],axis=1)
df=df.rename(columns={'sqrt_selling_price':'selling_price'})
# print(df.head())

# 7-2- for "km_driven" column
df['log_km_driven']=np.log(df['km_driven'])
df['sqrt_km_driven']=np.sqrt(df['km_driven'])
# print(f"km_driven Skewness = {skew(df['km_driven'])}")
# print(f"Log km_driven Skewness = {skew(df['log_km_driven'])}")
# print(f"Sqrt km_driven Skewness = {skew(df['sqrt_km_driven'])}")

# fig,axes=plt.subplots(1,3,figsize=(15,5))
# sns.histplot(x=df['km_driven'],ax=axes[0])
# sns.histplot(x=df['log_km_driven'],ax=axes[1])
# sns.histplot(x=df['sqrt_km_driven'],ax=axes[2])
# axes[0].set_title('km_driven')
# axes[1].set_title("log_km_driven")
# axes[2].set_title("sqrt_km_driven")
# plt.tight_layout()
# plt.show()

df=df.drop(['km_driven','log_km_driven'],axis=1)
df=df.rename(columns={'sqrt_km_driven':'km_driven'})
# print(df.head())

# 7-3- for "engine" column
df['log_engine']=np.log(df['engine'])
df['sqrt_engine']=np.sqrt(df['engine'])
# print(f"engine Skewness = {skew(df['engine'])}")
# print(f"Log engine Skewness = {skew(df['log_engine'])}")
# print(f"Sqrt engine Skewness = {skew(df['sqrt_engine'])}")

# fig,axes=plt.subplots(1,3,figsize=(15,5))
# sns.histplot(x=df['engine'],ax=axes[0])
# sns.histplot(x=df['log_engine'],ax=axes[1])
# sns.histplot(x=df['sqrt_engine'],ax=axes[2])
# axes[0].set_title('engine')
# axes[1].set_title("log_engine")
# axes[2].set_title("sqrt_engine")
# plt.tight_layout()
# plt.show()

df=df.drop(['engine','sqrt_engine'],axis=1)
df=df.rename(columns={'log_engine':'engine'})

# 8-Encoding Categorical Feature
# 8-1-Use OneHotEncoder on "transmission" Column
df=pd.get_dummies(df,columns=['transmission'],dtype='int')
# print(df.head())
# 8-2-Use OneHotEncoder on "fuel" Column
df=pd.get_dummies(df,columns=['fuel'],dtype='int')
# print(df.head())
# 8-3-Use LableEncoder on "owner" Column
label_encoder=LabelEncoder()
encoded_series=pd.Series(label_encoder.fit_transform(df['owner']),name="owner")
encoded_series=encoded_series.reset_index(drop=True)
df=df.reset_index(drop=True)
df=pd.concat([df.drop('owner',axis=1),encoded_series],axis=1)

# 9-Scaling the Numerical Features With Standardization
scaler=StandardScaler()
numeric_columns=df.select_dtypes(include=['number']).columns
df[numeric_columns]=scaler.fit_transform(df[numeric_columns])
# print(df.head())

# Single Linear Regression ============================================================
# 1-Deviding data
X=df[['max_power']]
y=df['selling_price']
X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=42)
# 2-Create Model
SLR=LinearRegression()
# 3-Training Model
SLR.fit(X_train,y_train)
# 4-Show result By Cross Validation
y_pred=SLR.predict(X_test)
kf=KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores_slr=cross_val_score(SLR,X_train,y_train,cv=kf,scoring='r2')
mse_slr=-cross_val_score(SLR,X_train,y_train,cv=kf,scoring='neg_mean_squared_error')
print("Show Result in the Single Linear Regression Model :")
print("R2-Score :")
print(f"R-square in each Fold SLR = {cv_scores_slr}")
r_score_SLR=cv_scores_slr.mean()
print(f"Average of R-square in the SLR Model = {r_score_SLR}")
print("MSE :")
print(f"MSE in each Fold SLR = {mse_slr}")
mse_SLR=mse_slr.mean()
print(f"Average MSE in the SLR Model = {mse_SLR}")
print(100*"=")

# Multivariate Linear Regression ============================================================
# 1-Deviding data
X=df.drop('selling_price',axis=1)
y=df['selling_price']
X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=42)
# 2-Create Model
MLR=LinearRegression()
# 3-Training Model
MLR.fit(X_train,y_train)
# 4-Show result By Cross Validation
y_pred=MLR.predict(X_test)
kf=KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores_mlr=cross_val_score(MLR,X_train,y_train,cv=kf,scoring='r2')
mse_mlr=-cross_val_score(MLR,X_train,y_train,cv=kf,scoring='neg_mean_squared_error')
print("Show Result in the Multivariate Linear Regression Model :")
print("R2-Score :")
print(f"R-square in each Fold MLR = {cv_scores_mlr}")
r_score_MLR=cv_scores_mlr.mean()
print(f"Average of R-square in the MLR Model = {r_score_MLR}")
print("MSE :")
print(f"MSE in each Fold MLR = {mse_mlr}")
mse_MLR=mse_mlr.mean()
print(f"Average MSE in the MLR Model = {mse_MLR}")
print(100*"=")

# Polynomial Regression ================================================================
# 1-Deviding data
X=df.drop('selling_price',axis=1)
y=df['selling_price']
X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=42)
# 2-Create Model
PNR=make_pipeline(PolynomialFeatures(degree=3),LinearRegression())
# 3-Training Model
PNR.fit(X_train,y_train)
# 4-Show result By Cross Validation
kf=KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores_pnr=cross_val_score(PNR,X_train,y_train,cv=kf,scoring='r2')
mse_pnr=-cross_val_score(PNR,X_train,y_train,cv=kf,scoring='neg_mean_squared_error')
print("Show Result in the Polynomial Regression Model :")
print("R2-Score :")
print(f"R-square in each Fold PNR = {cv_scores_pnr}")
r_score_PNR=cv_scores_pnr.mean()
print(f"Average of R-square in the PNR Model = {r_score_PNR}")
print("MSE :")
print(f"MSE in each Fold PNR = {mse_pnr}")
mse_PNR=mse_pnr.mean()
print(f"Average MSE in the PNR Model = {mse_PNR}")
print(100*"=")

# Ridge Regression ================================================================
# 1-Deviding data
X=df.drop('selling_price',axis=1)
y=df['selling_price']
X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=42)
# 2 Finding the Best alpha & Create Model
alphas=[0.0001, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,1]
params_dict=[{'alpha':alpha} for alpha in alphas]
kf=KFold(n_splits=5, shuffle=True, random_state=42)
R_models=[Ridge(alpha=params['alpha']) for params in params_dict]
cv_r2_scores=[cross_val_score(estimator=model,X=X_train,y=y_train,scoring='r2',cv=kf).mean() for model in R_models]
# 3-Show result By Cross Validation
print("Show Result in the Ridge Regression Model by Cross Validation:")
print("R2-Score :")
best_model_index=np.argmax(cv_r2_scores)
best_model_params=params_dict[best_model_index]
print(f"Best Alpha : {best_model_params}")
r_score_Ridge=cv_r2_scores[best_model_index]
print(f"Best R2 Score : " , r_score_Ridge)
print("MSE :")
cv_mse_scores=-cross_val_score(estimator=Ridge(alpha=best_model_params['alpha']),X=X_train,y=y_train,scoring='neg_mean_squared_error',cv=kf)
print(f"MSE in each Fold Ridge Model with alpha:{best_model_params['alpha']} = {cv_mse_scores}")
mse_Ridge=cv_mse_scores.mean()
print(f"Average MSE in the Ridge Model with alpha:{best_model_params['alpha']} = {mse_Ridge}")
print(100*"=")

# Lasso Regression ================================================================
# 1-Deviding data
X=df.drop('selling_price',axis=1)
y=df['selling_price']
X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=42)
# 2 Finding the Best alpha & Create Model
alphas=[0.0001, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,1]
params_dict=[{'alpha':alpha} for alpha in alphas]
kf=KFold(n_splits=5, shuffle=True, random_state=42)
L_models=[Lasso(alpha=params['alpha']) for params in params_dict]
cv_r2_scores=[cross_val_score(estimator=model,X=X_train,y=y_train,scoring='r2',cv=kf).mean() for model in L_models]
# 3-Show result By Cross Validation
print("Show Result in the Lasso Regression Model by Cross Validation:")
print("R2-Score :")
best_model_index=np.argmax(cv_r2_scores)
best_model_params=params_dict[best_model_index]
print(f"Best Alpha : {best_model_params}")
r_score_Lasso=cv_r2_scores[best_model_index]
print(f"Best R2 Score : " , r_score_Lasso)
print("MSE :")
cv_mse_scores=-cross_val_score(estimator=Ridge(alpha=best_model_params['alpha']),X=X_train,y=y_train,scoring='neg_mean_squared_error',cv=kf)
print(f"MSE in each Fold Lasso Model with alpha:{best_model_params['alpha']} = {cv_mse_scores}")
mse_Lasso=cv_mse_scores.mean()
print(f"Average MSE in the Lasso Model with alpha:{best_model_params['alpha']} = {mse_Lasso}")
print(100*"=")

# ElasticNet Regression ================================================================
# 1-Deviding data
X=df.drop('selling_price',axis=1)
y=df['selling_price']
X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=42)
# 2 Finding the Best alpha & Create Model
alphas=[0.0001, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,1]
l1_ratios=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8]
params_dict=[{'alpha':alpha,'l1_ratio':l1_ratio} for alpha in alphas for l1_ratio in l1_ratios]
kf=KFold(n_splits=5, shuffle=True, random_state=42)
EN_models=[ElasticNet(alpha=params['alpha'],l1_ratio=params['l1_ratio'],max_iter=15000,) for params in params_dict]
cv_r2_scores=[cross_val_score(estimator=model,X=X_train,y=y_train,scoring='r2',cv=kf).mean() for model in EN_models]
# 3-Show result By Cross Validation
print("Show Result in the ElasticNet Regression Model by Cross Validation:")
print("R2-Score :")
best_model_index=np.argmax(cv_r2_scores)
best_model_params=params_dict[best_model_index]
print(f"Best Parameters :" , best_model_params)
r_score_ElasticNet=cv_r2_scores[best_model_index]
print(f"Best R2 Score : " , r_score_ElasticNet)
print("MSE :")
cv_mse_scores=-cross_val_score(estimator=ElasticNet(alpha=best_model_params['alpha'],l1_ratio=best_model_params['l1_ratio']),X=X_train,y=y_train,scoring='neg_mean_squared_error',cv=kf)
print(f"MSE in each Fold Lasso Model with alpha:{best_model_params['alpha']} , l1_ratio={best_model_params['l1_ratio']}  = {cv_mse_scores}")
mse_ElasticNet=cv_mse_scores.mean()
print(f"Average MSE in the Lasso Model with alpha:{best_model_params['alpha']} , l1_ratio={best_model_params['l1_ratio']} = {mse_ElasticNet}")
print(100*"=")

# Data Visualization ================================================================
models=['SLR','MLR','PNR','R_models','L_models','EN_models']
r_score=[r_score_SLR,r_score_MLR,r_score_PNR,r_score_Ridge,r_score_Lasso,r_score_ElasticNet]
mse=[mse_SLR,mse_MLR,mse_PNR,mse_Ridge,mse_Lasso,mse_ElasticNet]
fig, (ax1,ax2) = plt.subplots(1, 2)
fig.suptitle('Comparing the performance of regression models with Cross-Validation')
ax1.bar(models, r_score,color='skyblue',label='R2 Score')
ax2.bar(models, mse,color='red',label='MSE')
ax1.grid(axis='y', linestyle='--', alpha=0.7)
ax2.grid(axis='y', linestyle='--', alpha=0.7)
ax1.legend()
ax2.legend()
fig.tight_layout()
plt.show()






# print(X.columns)
# X1=[[67.1,90000,1364,0,1,0,1,0,0,1],[75,11500,1395,1,0,0,0,0,1,2],[63,87500,1320,1,0,1,0,0,0,2]]
# X_new=pd.DataFrame(X1,columns=X.columns)
# print(f"X_new = \n{X_new}")
# numeric_columns=X_new.select_dtypes(include=['number']).columns
# X_new[numeric_columns]=scaler.fit_transform(X_new[numeric_columns])
# print(f"X_new_scaled = \n{X_new}")
# y1_scaled=PNR.predict(X_new)
# print(f"y1 scaled = {y1_scaled}")
# y1_real=scaler.inverse_transform(y1_scaled.reshape(-1, 1))
# # print(y1_real)


