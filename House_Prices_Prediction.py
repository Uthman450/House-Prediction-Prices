# Price forecasting with Linear Regression 
## The Data

#We will be using data from a Kaggle data set:

# https://www.kaggle.com/harlfoxem/housesalesprediction

#### Feature Columns
    
#* id - Unique ID for each home sold
#* date - Date of the home sale
#* price - Price of each home sold
#* bedrooms - Number of bedrooms
#* bathrooms - Number of bathrooms, where .5 accounts for a room with a toilet but no shower
#* sqft_living - Square footage of the apartments interior living space
#* sqft_lot - Square footage of the land space
#* floors - Number of floors
#* waterfront - A dummy variable for whether the apartment was overlooking the waterfront or not
#* view - An index from 0 to 4 of how good the view of the property was
#* condition - An index from 1 to 5 on the condition of the apartment,
#* grade - An index from 1 to 13, where 1-3 falls short of building construction and design, 7 has an average level of construction and design, and 11-13 have a high quality level of construction and design.
#* sqft_above - The square footage of the interior housing space that is above ground level
#* sqft_basement - The square footage of the interior housing space that is below ground level
#* yr_built - The year the house was initially built
#* yr_renovated - The year of the house’s last renovation
#* zipcode - What zipcode area the house is in
#* lat - Lattitude
#* long - Longitude
#* sqft_living15 - The square footage of interior housing living space for the nearest 15 neighbors
#* sqft_lot15 - The square footage of the land lots of the nearest 15 neighbors

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('uthman\kc_house_data.csv')

df.info()

# Exploratory Data Analysis
df.isnull().sum()

plt.figure(figsize=(12,8))
sns.distplot(df['price'])

sns.countplot(df['bedrooms'])

plt.figure(figsize=(8,6))
sns.scatterplot(x='price',y='sqft_living',data=df)

sns.boxplot(x='bedrooms',y='price',data=df)

### Geographical Properties
plt.figure(figsize=(12,8))
sns.scatterplot(x='long',y='lat',data=df,hue='price')

df.sort_values('price',ascending=False).head(20)

len(df)*(0.01)

non_top_1_perc = df.sort_values('price',ascending=False).iloc[216:]

plt.figure(figsize=(12,8))
sns.scatterplot(x='long',y='lat',
                data=non_top_1_perc,hue='price',
                palette='RdYlGn',edgecolor=None,alpha=0.2)

### Other Features
sns.boxplot(x='waterfront',y='price',data=df)

## Working with Feature Data
df.head()

df.info()

df = df.drop('id',axis=1)

df.head()

### Feature Engineering from Date

df['date'] = pd.to_datetime(df['date'])

df['month'] = df['date'].apply(lambda date:date.month)

df['year'] = df['date'].apply(lambda date:date.year)

sns.boxplot(x='month',y='price',data=df)

df.groupby('month').mean()['price'].plot()

df = df.drop('date',axis=1)

df.columns

# https://i.pinimg.com/originals/4a/ab/31/4aab31ce95d5b8474fd2cc063f334178.jpg
# May be worth considering to remove this or feature engineer categories from it
df['zipcode'].value_counts()

df = df.drop('zipcode',axis=1)

df.head()

# could make sense due to scaling, higher should correlate to more value
df['yr_renovated'].value_counts()

df['sqft_basement'].value_counts()

non_top_1_perc.columns

## Train Test Split

X = non_top_1_perc.drop(['price','date','zipcode','id'],axis=1)
y = non_top_1_perc['price']

from sklearn.model_selection import train_test_split

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error,explained_variance_score

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=101)

from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train,y_train)

predictions = model.predict(X_test)

## Evaluating Model

from sklearn.metrics import mean_squared_error,mean_absolute_error,explained_variance_score

mean_absolute_error(y_test,predictions)

np.sqrt(mean_squared_error(y_test,predictions))

explained_variance_score(y_test,predictions)

df['price'].mean()

df['price'].median()

plt.scatter(y_test,predictions)

# Our predictions
plt.scatter(y_test,predictions)

# Perfect predictions
plt.plot(y_test,y_test,'r')

print(model.coef_)
print(model.intercept_)

#Putting coefficeints in a dataframe
coeffecients = pd.DataFrame(model.coef_,X.columns)
coeffecients.columns = ['Coeffecient']
coeffecients.sort_values(by='Coeffecient',ascending=False)

import joblib

joblib.dump(model, "linear_model.pkl")
joblib.dump(list(X.columns), "model_columns.pkl")

