
import streamlit as st

st.set_page_config(page_title="Streamlit Test")

st.title("Streamlit is working!")
st.write("If you can see this, basic Streamlit rendering works.")

name = st.text_input("Enter your name")

if name:
    st.success(f"Hello, {name}!")
