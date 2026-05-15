import streamlit as st
from src.predict import predict

st.set_page_config(page_title="SentimentSense", page_icon="🧠", layout="centered")

st.title("🧠 SentimentSense")
st.markdown("### ML-Powered Movie Review Sentiment Analyzer")
st.write("Enter a movie review below and find out whether it's **Positive** or **Negative**.")

review = st.text_area("🎬 Your Review:", height=150, placeholder="Type your movie review here...")

if st.button("🔍 Analyze Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a review first.")
    else:
        with st.spinner("Analyzing..."):
            result = predict(review)
        if "POSITIVE" in result['sentiment']:
            st.success(f"Sentiment: {result['sentiment']}   (Confidence: {result['confidence']})")
            st.balloons()
        else:
            st.error(f"Sentiment: {result['sentiment']}   (Confidence: {result['confidence']})")

st.markdown("---")
st.caption("Built with ❤️ by [SyedMinhal570](https://github.com/SyedMinhal570) | ML model: Logistic Regression + TF-IDF")