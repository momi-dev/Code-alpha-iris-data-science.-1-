import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import seaborn as sns
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score,classification_report

df=pd.read_csv("__pycache__/codealpha/Iris.csv")
print(df.head())

null_value=[f for f in df.columns if df[f].isnull().sum()>1]
print(null_value)

numerical_features=df.select_dtypes(include=np.number).columns
print(f"numerical features:{ list(numerical_features)}") 

discrete_col=[f for f in numerical_features if len(df[f].unique())<25]
print(f"disccrete features:{discrete_col}")

continous_col=[f for f  in  numerical_features if f not in discrete_col]
print(f"continous col:{continous_col}")

catorical_col=[f for f in df.columns if df[f].dtype=="O" ]
print(f"catgorical feature:{catorical_col}")

#visulaization

plt.figure(figsize=(10,6))
sns.histplot(data=df, x='Species',color='pink',bins=None,discrete=True)
plt.title("clases shows")
plt.xlabel("Speices")
plt.ylabel("count")
plt.show()

for i in numerical_features:
    plt.figure(figsize=(10,6))
    sns.histplot(df[i],bins=15,color="green")
    plt.title("continous columns")
    plt.xlabel(i)
    plt.show()
    
for i in numerical_features:
    plt.figure(figsize=(10,6))
    sns.boxenplot(y=df[i],color="green")
    plt.title("continous columns")
    plt.xlabel(i)
    plt.show()
    

for i in numerical_features:
    q1=np.percentile(df[i],25)
    q3=np.percentile(df[i],75)
    iqr=q3-q1
    lower_bound=q1-iqr*1.5
    upper_bound=q3+iqr*1.5
    of_df=df[(df[i]>lower_bound) & (df[i]<upper_bound)]
    print(f"{i}: Removed {len(df) - len(of_df)} outliers")
    

#feature engineering:

le=LabelEncoder()
of_df['Species']=le.fit_transform(of_df[['Species']])
print(of_df['Species'].head())

x=of_df.drop("Species",axis=1)
y=of_df['Species']

X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.33, random_state=42)


knn=KNeighborsClassifier()

param_grid = {
    'n_neighbors': list(range(1, 31)),   # number of neighbors
    'weights': ['uniform', 'distance'],  # weighting method
    'metric': ['euclidean', 'manhattan', 'minkowski']  # distance metric
}

# GridSearchCV
grid_search = GridSearchCV(
    estimator=knn,
    param_grid=param_grid,
    cv=5,              # 5-fold cross-validation
    scoring='accuracy',
    verbose=2,
    n_jobs=-1
)

# Fit model
grid_search.fit(X_train, y_train)

# Best parameters
print("Best Parameters:", grid_search.best_params_)

# Best estimator
best_knn = grid_search.best_estimator_

# Predict
y_pred = best_knn.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

# Detailed classification report
print("\nClassification Report:\n", classification_report(y_test, y_pred))