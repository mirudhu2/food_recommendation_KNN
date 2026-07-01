import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder

# ------------------------------------
# Page Configuration
# ------------------------------------
st.set_page_config(
    page_title="Food Recommendation System",
    page_icon="🍔",
    layout="centered"
)

# ------------------------------------
# Title
# ------------------------------------
st.title("🍔 Food Recommendation System")
st.write("Find food recommendations using the K-Nearest Neighbors (KNN) algorithm.")

try:

    # ------------------------------------
    # Load Dataset
    # ------------------------------------
    df = pd.read_excel("Food_Recommendation_Sample_Dataset.xlsx")

    # ------------------------------------
    # Label Encoding
    # ------------------------------------
    le_cuisine = LabelEncoder()
    le_diet = LabelEncoder()
    le_spice = LabelEncoder()

    df["Cuisine"] = le_cuisine.fit_transform(df["Cuisine"])
    df["Diet"] = le_diet.fit_transform(df["Diet"])
    df["Spice_Level"] = le_spice.fit_transform(df["Spice_Level"])

    # ------------------------------------
    # Load Model
    # ------------------------------------
    with open("food_knn_model.pkl", "rb") as file:
        knn = pickle.load(file)

    # ------------------------------------
    # User Input
    # ------------------------------------
    cuisine = st.selectbox(
        "Cuisine",
        le_cuisine.classes_
    )

    diet = st.selectbox(
        "Diet",
        le_diet.classes_
    )

    calories = st.slider(
        "Calories",
        100,
        1000,
        350
    )

    budget = st.slider(
        "Budget (₹)",
        50,
        1000,
        250
    )

    spice = st.selectbox(
        "Spice Level",
        le_spice.classes_
    )

    # ------------------------------------
    # Recommendation
    # ------------------------------------
    if st.button("Recommend Food"):

        user = [[
            le_cuisine.transform([cuisine])[0],
            le_diet.transform([diet])[0],
            calories,
            budget,
            le_spice.transform([spice])[0]
        ]]

        distance, index = knn.kneighbors(user)

        st.success("Recommended Foods")

        original_df = pd.read_excel("Food_Recommendation_Sample_Dataset.xlsx")

        for i in index[0]:

            st.markdown("---")
            st.subheader(original_df.iloc[i]["Food_Name"])
            st.write("Cuisine :", original_df.iloc[i]["Cuisine"])
            st.write("Diet :", original_df.iloc[i]["Diet"])
            st.write("Calories :", original_df.iloc[i]["Calories"])
            st.write("Budget :", original_df.iloc[i]["Budget_INR"])
            st.write("Spice Level :", original_df.iloc[i]["Spice_Level"])

except Exception as e:
    st.error(f"Error: {e}")