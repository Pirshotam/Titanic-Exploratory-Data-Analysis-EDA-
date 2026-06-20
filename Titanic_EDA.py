import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)

titanic = pd.read_csv("titanic/train.csv")

print(titanic.head())
print()
print(titanic.info())
print()
print(titanic.isnull().sum())
print()
print(titanic.describe())
print()

titanic.fillna({"Age":titanic["Age"].median()}, inplace=True)
titanic = titanic.drop(columns=["Cabin"])
titanic["Embarked"] = titanic["Embarked"].fillna(titanic["Embarked"].mode()[0])

survived = titanic["Survived"].sum()
total_passengers = titanic["Survived"].count()
total_died = total_passengers - survived

survival_rate= round((survived/total_passengers)*100 , 2)
print(f"The overall survival rate is {survival_rate}%")
print(f"The total people survived: {survived}.  And died are: {total_died}")
print()

sns.countplot(x="Sex", hue="Survived", data=titanic, palette="magma")
plt.title("Surval by Gender")
plt.legend(labels=["Died", "Survived"])
plt.show()
print("Females survived more than males, showing that women first.\n")

sns.countplot(x="Pclass", hue="Survived", data=titanic, palette="magma")
plt.title("Survival by Pclass")
plt.legend(labels=["Died", "Survived"])
plt.show()
print("1st class passengers survived more than 2nd and 3rd class passengers.\n")

sns.kdeplot(x="Age", hue="Survived", data=titanic)
plt.title("Age Distribution")
plt.legend(labels=["Died", "Survived"])
plt.show()
print("Most people on-board were around 15-40 years old.\n")

plt.figure(figsize=(4,5))
sns.boxplot(x="Survived", y="Age", data=titanic)
plt.title("Age vs Survival")
plt.xticks(ticks=[0, 1], labels=["Died", "Survived"])
plt.show()
print("The median age of survivors and non-survivors is similar (around 28-30). However, children under 10 had a noticeably higher survival rate, suggesting younger children were prioritized during evacuation.\n")

sns.boxplot(x="Survived", y="Fare", data=titanic)
plt.title("Fare vs Survival")
plt.xticks(ticks=[0, 1], labels=["Died", "Survived"])
plt.show()
print("Yes, passengers who paid a higher fare were more likely to survive.\n")

sns.countplot(x="Embarked", hue="Survived", data=titanic, palette="magma")
plt.title("Survival by Embarkation")
plt.legend(labels=["Died", "Survived"])
plt.show()
print("People who embarked from port C had a higher survival rate than port S or Q.\n")

plt.figure(figsize=(8,6))
sns.set_context("paper", font_scale=1.4)
titanic_mx = titanic.corr(numeric_only=True)
sns.heatmap(titanic_mx, annot=True, cmap="Blues")
plt.title("Feature Correlation Heatmap")
plt.show()

print(titanic.isnull().sum())





