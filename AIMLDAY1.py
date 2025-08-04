pip install pandas numpy matplotlib seaborn scikit-learn

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_csv('data.csv')  # Put your file in the same folder

# Explore data
print(df.info())

# Fill missing values
df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Salary'].fillna(df['Salary'].median(), inplace=True)
df['Gender'].fillna(df['Gender'].mode()[0], inplace=True)

# Encoding
df = pd.get_dummies(df, columns=['Gender', 'Department'], drop_first=True)

# Normalize
scaler = StandardScaler()
df[['Age', 'Salary']] = scaler.fit_transform(df[['Age', 'Salary']])

# Boxplot
sns.boxplot(x=df['Age'])
plt.show()
