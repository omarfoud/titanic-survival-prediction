import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv('Titanic-Dataset.csv')
#print(df.head())
print(df.info())
print(df.isnull().sum())

df.drop(['Cabin'], axis=1, inplace=True)
df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})


# Set the style for seaborn
sns.set(style="whitegrid")
plt.figure(figsize=(18, 12))

# Plot 1: Survival Count
plt.subplot(2, 2, 1)
sns.countplot(x='Survived', data=df, palette='viridis')
plt.title('Survival Count')
plt.xticks([0, 1], ['Did Not Survive', 'Survived'])

# Plot 2: Survival by Sex
plt.subplot(2, 2, 2)
sns.countplot(x='Sex', hue='Survived', data=df, palette='viridis')
plt.title('Survival by Sex')
plt.xticks([0, 1], ['Male', 'Female'])
plt.legend(title='Survived', labels=['No', 'Yes'])

# Plot 3: Survival by Passenger Class
plt.subplot(2, 2, 3)
sns.countplot(x='Pclass', hue='Survived', data=df, palette='viridis')
plt.title('Survival by Passenger Class')
plt.xticks([0, 1, 2], ['1st Class', '2nd Class', '3rd Class'])
plt.legend(title='Survived', labels=['No', 'Yes'])

# Plot 4: Age Distribution by Survival
plt.subplot(2, 2, 4)
sns.histplot(data=df, x='Age', hue='Survived', element='step', kde=True, palette='viridis')
plt.title('Age Distribution by Survival')
plt.legend(title='Survived', labels=['No', 'Yes'])

plt.tight_layout()
plt.show()

# Additional Visualizations
plt.figure(figsize=(15, 5))

# Plot 5: Fare Distribution by Class
plt.subplot(1, 2, 1)
sns.boxplot(x='Pclass', y='Fare', data=df, palette='viridis')
plt.title('Fare Distribution by Class')
plt.xticks([0, 1, 2], ['1st Class', '2nd Class', '3rd Class'])

# Plot 6: Family Size vs Survival
plt.subplot(1, 2, 2)
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
sns.countplot(x='FamilySize', hue='Survived', data=df, palette='viridis')
plt.title('Family Size vs Survival')
plt.legend(title='Survived', labels=['No', 'Yes'])

plt.tight_layout()
plt.show()
X = df.drop(['Survived', 'Name','Ticket','PassengerId'], axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(accuracy_score(y_test, y_pred)) 
