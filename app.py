import joblib
import streamlit as st
import numpy as np

model = joblib.load('Othello_model.pkl')

st.title('US Total Bills Prediction App')
st.write('The App predicts Total Bills for easy calculation of the United State Residents')

st.subheader('Tips and Size for Prediction')
tip = st.number_input('Enter value for tip')
size = st.number_input('Enter value for size')

inputs = np.array([tip,size]).reshape(1, -1)

result = model.predict(inputs)

if st.button('Predict'):
    st.write(f"Your Result is:  {result[0]} ")