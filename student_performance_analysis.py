# #inputs
students = ["A", "B", "C", "D", "E"]
hours = [2, 4, 1, 3, 5]
marks = [45, 70, 30, 60, 85]
# #Average marks
total=0
for i in marks:
    total+=i
average=total/len(marks)
print("average marks: ",average)    
# #Highest & lowest marks
highest=marks[0]
lowest=marks[0]
for j in marks:
    if j > highest:
        highest=j
    if j < lowest:
        lowest=j
print("highest mark: ",highest ,"lowesr mark: ",lowest)            
# #Pass/Fail (>=50)
for k in range(len(students)):
    if marks[k] >= 50:
        result = "pass"
    else:
        result = "fail" 
    print(students[k], ":", marks[k], "-", result)  

import pandas as pd

df = pd.DataFrame({
    "Student": students,
    "Study_Hours": hours,
    "Marks": marks
})
print(df)
# #Add Result column (Pass/Fail)
df["result"]=df["Marks"].apply(lambda x: "pass" if x>=50 else "fail")
print(df)
# #Average marks
averagemark=df["Marks"].mean()
print(averagemark)
# #Sort students by marks
df_sort=df.sort_values(by="Marks",ascending=False)
print(df_sort)
# #Top performer
top_student=df.loc[df["Marks"].idxmax()]
print(top_student)


import numpy as np
marks_np = np.array(marks)
print(marks_np)
# #Mean, std deviation
mean=marks_np.mean()
print(mean)
std=marks_np.std()
print(std)
#Generate random marks
np.random.seed(42)
random=np.random.randint(35,90,size=len(marks_np))
print(random)
# #Compare real vs random marks

for a in range(len(marks_np)):
    if random[a] > marks_np[a]:
        
        print(f"Student {students[a]}: Random is higher")
    else:
        print(f"Student {students[a]}: Real marks are higher")  

## VISUVALIZATION
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
df1=pd.DataFrame({
    "student":students,
    "hour":hours,
    "mark":marks
})
print(df1)

# #Scatter plot → Study hours vs marks

plt.scatter(df1["hour"],df1["mark"])
plt.xlabel("hours")
plt.ylabel("mark")
plt.title("hour vs mark")
plt.figure()

# # #Bar chart → Student vs marks

plt.bar(df1["student"],df1["mark"])
plt.xlabel("student")
plt.ylabel("mark")
plt.title("student vs mark")
plt.figure()

# #Histogram → Marks distribution

plt.hist(df1["mark"],bins=5)
plt.xlabel("Marks")
plt.ylabel("Frequency")
plt.title("Marks Distribution")
plt.figure()


# #Box plot → Outliers
sns.boxplot(x="student",y="mark",data=df1)
plt.title("Marks Outlier Detection")
plt.figure()

plt.show()

##REGRESSION
x=df1[["hour"]]
y=df1["mark"]
from sklearn.linear_model import LinearRegression
lm=LinearRegression()
lm.fit(x,y)
mark_prediction=lm.predict([[6]])
print("predicted mark: ",mark_prediction)
# #Plot regression line
import matplotlib.pyplot as plt
plt.scatter(x,y)
ypre=lm.predict(x)

plt.plot(x,ypre)
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks (Linear Regression)")
plt.show()
# #explain slope & intercept (interview question!)
m=lm.coef_
c=lm.intercept_
print(m)
print(c)

##polynomial
from sklearn.preprocessing import PolynomialFeatures
poly=PolynomialFeatures(degree=5)
x=df1[["hour"]]
y=df1["mark"]
x_poly=poly.fit_transform(x)
from sklearn.linear_model import LinearRegression
lr=LinearRegression()
lr.fit(x_poly,y)
trans=poly.fit_transform([[6]])
poly_pre=lr.predict(trans)
print("poly_predicted mark: ",poly_pre)
# #Compare linear vs polynomial
#Show underfitting vs overfitting
import numpy as np
x4=df[["Study_Hours"]]
y4=df["Marks"]
x_range=np.linspace(x4.min(),x4.max(),100).reshape(-1,1)
from sklearn.linear_model import LinearRegression
lr6=LinearRegression()
lr6.fit(x4,y4)
lr6_pre=lr6.predict(x_range)

from sklearn.preprocessing import PolynomialFeatures
poly6=PolynomialFeatures(degree=5)
poly_6=poly6.fit_transform(x4)
poly_6range=poly6.transform(x_range)
poly6_reg=LinearRegression()
poly6_reg.fit(poly_6,y4)
poly6_reg_pre=poly6_reg.predict(poly_6range)
import matplotlib.pyplot as plt
plt.scatter(x4,y4,label="actual prediction")
plt.figure()

plt.plot(x_range,lr6_pre,label="Linear Regression (Underfitting)",linewidth=2)
plt.plot(x_range,poly6_reg_pre,label="Polynomial Regression (Overfitting)",linewidth=2)

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Linear vs Polynomial Regression")
plt.legend()

plt.show()
#Logistic Regression
df2=pd.DataFrame({
    "student":students,
    "hourr":hours,
    "markk":marks
})
print(df2)
df2["result"]=df2["markk"].apply(lambda x: 1 if x>=50 else 0)
print(df2)
x=df2[["hourr"]]
y=df2["result"]
from sklearn.linear_model import LogisticRegression
lrg=LogisticRegression(solver="liblinear")
lrg.fit(x,y)
lrg.predict([[3]])
from sklearn.model_selection import train_test_split
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.3)
print(xtrain)
print(ytrain)
print(xtest)
print(ytest)
print(len(xtrain))
print(len(ytrain))
print(len(xtest))
print(len(ytest))
lrg2=LogisticRegression()
lrg2.fit(xtrain,ytrain)
tpre=lrg2.predict(xtest)
print(tpre)
# #Confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(ytest,tpre)
print(cm)
import seaborn as sns
sns.heatmap(cm,annot=True)
import matplotlib.pyplot as plt
plt.xlabel("predicted")
plt.ylabel("actual")
plt.show()
# #Accuracy score
from sklearn.metrics import accuracy_score
print("accuracy: ",accuracy_score(ytest,tpre))

##phase 8
salary = [15000, 30000, 10000, 25000, 40000]
df["Salary"] = salary
print(df)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
km=KMeans(n_clusters=2)
df["cluster"]=km.fit_predict(df[["Marks","Salary"]])
print(df)
# #Predict salary based on marks
plt.scatter(df["Marks"], df["Salary"],c=df["cluster"])
plt.xlabel("Marks")
plt.ylabel("Salary")
plt.title("Student Clustering (Marks vs Salary)")
plt.figure()
plt.show()

# #Correlation heatmap

import seaborn as sns

corr = df[["Marks", "Study_Hours", "Salary"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.figure()
plt.show()
