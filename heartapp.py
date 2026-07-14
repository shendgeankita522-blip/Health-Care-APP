import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
import io

warnings.filterwarnings('ignore')

# ------------------ LOAD DATA ------------------
df = pd.read_csv(r"C:\Users\Dell\VS_CODE_PROJECT\HEALTHAPP\heart.csv")

st.title("❤️ Health Care Data App")

st.subheader("Dataset Preview")
st.dataframe(df.head())

st.subheader("Basic Statistics")
st.write(df.describe())

st.write("Dataset Shape:", df.shape)

# Info
buffer = io.StringIO()
df.info(buf=buffer)
st.text(buffer.getvalue())

# ------------------ TARGET INFO ------------------
st.subheader("Target Information")
st.write("Unique Values:", df['target'].unique())
st.write("Value Counts:")
st.write(df['target'].value_counts())

# ------------------ DISEASE DISTRIBUTION ------------------
st.subheader("Disease Distribution")
fig, ax = plt.subplots(figsize=(6,4))
sns.countplot(x="target", data=df, ax=ax)
st.pyplot(fig)

# ------------------ GENDER VS DISEASE ------------------
st.subheader("Gender vs Disease")
fig, ax = plt.subplots(figsize=(6,4))
sns.countplot(x="sex", hue="target", data=df, ax=ax)
st.pyplot(fig)

# ------------------ CHEST PAIN ------------------
st.subheader("Chest Pain Distribution")
fig, ax = plt.subplots(figsize=(6,4))
sns.countplot(x="cp", data=df, ax=ax)
st.pyplot(fig)

st.subheader("Chest Pain vs Disease")
fig, ax = plt.subplots(figsize=(6,4))
sns.countplot(x="cp", hue="target", data=df, ax=ax)
st.pyplot(fig)

# ------------------ CORRELATION ------------------
st.subheader("Correlation Heatmap")
fig, ax = plt.subplots(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)

# ------------------ HEART RATE ------------------
st.subheader("Heart Rate Distribution")
fig, ax = plt.subplots()
sns.histplot(df['thalach'], kde=True, ax=ax)
st.pyplot(fig)

st.subheader("Heart Rate vs Disease")
fig, ax = plt.subplots()
sns.boxplot(x="target", y="thalach", data=df, ax=ax)
st.pyplot(fig)

# ------------------ AGE ------------------
st.subheader("Age Analysis")
st.write(df['age'].describe())

fig, ax = plt.subplots()
sns.histplot(df['age'], kde=True, ax=ax)
st.pyplot(fig)

fig, ax = plt.subplots()
sns.boxplot(x="target", y="age", data=df, ax=ax)
st.pyplot(fig)

# ------------------ BP ------------------
st.subheader("Blood Pressure Analysis")
st.write(df['trestbps'].describe())

fig, ax = plt.subplots()
sns.boxplot(x=df["trestbps"], ax=ax)
st.pyplot(fig)

# ------------------ CHOLESTEROL ------------------
st.subheader("Cholesterol Analysis")
st.write(df['chol'].describe())

fig, ax = plt.subplots()
sns.boxplot(x=df["chol"], ax=ax)
st.pyplot(fig)

# ------------------ OLDPEAK ------------------
st.subheader("Oldpeak Analysis")
st.write(df['oldpeak'].describe())

fig, ax = plt.subplots()
sns.boxplot(x=df["oldpeak"], ax=ax)
st.pyplot(fig)

# ------------------ SCATTER RELATIONSHIPS ------------------
st.subheader("Age vs Blood Pressure")
fig, ax = plt.subplots()
sns.scatterplot(x="age", y="trestbps", hue="target", data=df, ax=ax)
st.pyplot(fig)

st.subheader("Age vs Cholesterol")
fig, ax = plt.subplots()
sns.scatterplot(x="age", y="chol", hue="target", data=df, ax=ax)
st.pyplot(fig)

st.subheader("Cholesterol vs Heart Rate")
fig, ax = plt.subplots()
sns.scatterplot(x="chol", y="thalach", hue="target", data=df, ax=ax)
st.pyplot(fig)

# ------------------ DATA VALIDATION ------------------
st.subheader("Data Validation")

if df.isnull().sum().sum() == 0:
    st.success("No missing values found")
else:
    st.warning("Missing values exist")

# ------------------ PREDICTION UI ------------------
st.header("🧠 Heart Disease Prediction (Demo UI)")

age = st.slider("Age", 20, 80, 50)
trestbps = st.slider("Blood Pressure", 80, 200, 120)
chol = st.slider("Cholesterol", 100, 400, 200)
thalach = st.slider("Max Heart Rate", 70, 210, 150)
oldpeak = st.slider("Oldpeak", -2.0, 6.0, 1.0)

if st.button("Predict"):
    st.success("Model prediction will be added here")