# 🚢 Titanic Survival Prediction with Logistic Regression

This project uses **Logistic Regression** to predict passenger survival on the Titanic based on demographic and ticket information.  
It also includes **data cleaning**, **feature engineering**, and **exploratory data analysis (EDA)** with insightful visualizations.

---

## 📂 Project Structure

├── titanic_predtion.py # Main script (EDA, preprocessing, training, evaluation)
├── Titanic-Dataset.csv # Dataset (Titanic passenger information)
├── requirements.txt # Dependencies
└── README.md # Project documentation
---

## ⚙️ Requirements

Install dependencies using:

```bash

pip install -r requirements.txt

🚀 How to Run

Clone the repository:

git clone https://github.com/omarfoud/titanic-survival-prediction.git

cd titanic-survival-prediction

Run the script:

python titanic_predtion.py

Outputs:

Console prints:

Dataset info and missing value counts

Model accuracy on test data

Visualization windows:

Survival count distribution

Survival by sex

Survival by passenger class

Age distribution by survival

Fare distribution by class

Family size vs survival

🔬 Approach

Data Cleaning:

Dropped Cabin column (too many missing values)

Imputed missing Age with mean

Imputed missing Embarked with most frequent value

Feature Engineering:

Mapped Sex → 0/1 and Embarked → numeric codes

Created new feature FamilySize = SibSp + Parch + 1

EDA:

Countplots for survival distribution by various features

Boxplots for fare distribution across classes

Histograms for age distribution by survival

Model:

Logistic Regression

Evaluation:

Accuracy score on test set

📊 Example Output

Accuracy: 0.79

(Score may vary depending on train-test split.)

📌 Dataset

The dataset (Titanic-Dataset.csv) contains passenger-level information including:

PassengerId, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked

Target: Survived (0 → Did not survive, 1 → Survived)

🤝 Contribution

Contributions are welcome! Open an issue or submit a pull request to improve the project.