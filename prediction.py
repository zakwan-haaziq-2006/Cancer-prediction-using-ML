import numpy as np
import pandas as pd

df = pd.read_csv("The_Cancer_data_1500_V2.csv")
print(df)

# print(df.isnull().sum())
# print(df.info())

x = df.drop(columns='CancerHistory')
y = df['CancerHistory']
# print(x)
# print(y)


from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=0)

# print("Xtrain :",x_train.shape)
# print("Xtest :",x_test.shape)
# print("Ytrain :",y_train.shape)
# print("Ytest :",y_test.shape)


from sklearn.naive_bayes import GaussianNB
Nb = GaussianNB()
Nb.fit(x_train,y_train)
y_prediction = Nb.predict(x_test)

from sklearn.metrics import accuracy_score
print("Accuracy :",accuracy_score(y_pred=y_prediction,y_true=y_test)*100)


prediction = Nb.predict([[66,0,33.26626275598115,0,1,6.720595026617354,2.190168283488234,1]])
print(prediction)
if prediction == 1 :
    print("You have the cancer..... Please consult doctor")
else:
    print("You don't have a cancer... Normal...")