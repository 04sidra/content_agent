import streamlit as st
import os
from dotenv import load_dotenv
import pandas as pd

# ======================
# LangChain imports (LANGCHAIN 1.x – CORRECT)
# ======================
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


# ======================
# CONFIG
# ======================
load_dotenv()

st.set_page_config(
    page_title="📱 AI Social Media Agent",
    page_icon="🚀",
    layout="wide"
)

st.title("📱 AI Social Media Content Agent")
st.caption("LangChain + Gemini + ChromaDB + Multi-language + Analytics")

# ======================
# LLM SETUP (GEMINI)
# ======================
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.7
)

# ======================
# VECTOR DB (CHROMADB)
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = Chroma(
    collection_name="social_media_memory",
    persist_directory="chroma_db",
    embedding_function=embedding
)

# ======================
# SIDEBAR MENU
# ======================
menu = st.sidebar.radio(
    "📌 Select Module",
    [
        "📝 Text Content Generator",
        "🖼️ Image Caption & Reel Ideas",
        "📊 Content Analytics Dashboard"
    ]
)

platform = st.sidebar.selectbox("Platform", ["LinkedIn", "Instagram"])
language = st.sidebar.selectbox(
    "Language",
    ["English", "Hindi", "Malayalam", "Tamil", "Telugu", "Kannada", "Arabic", "Spanish", "French"]
)
tone = st.sidebar.selectbox(
    "Tone",
    ["Professional", "Casual", "Motivational", "Creative"]
)

# ======================
# PROMPTS
# ======================
text_prompt = PromptTemplate(
    input_variables=["platform", "language", "tone", "topic", "past"],
    template="""
Create social media content.

Platform: {platform}
Language: {language}
Tone: {tone}
Topic: {topic}

Past posts (avoid repetition):
{past}

Provide:
1. Caption
2. Hashtags
3. Emojis
4. 3 Post ideas
"""
)

image_prompt = PromptTemplate(
    input_variables=["platform", "language", "tone", "image_desc"],
    template="""
You are a social media content creator.

Platform: {platform}
Language: {language}
Tone: {tone}

Image Description:
{image_desc}

Provide:
1. Catchy image caption
2. Emojis
3. Hashtags
4. 5 Instagram Reel ideas
"""
)

# ======================================================
# 📝 TEXT CONTENT GENERATOR
# ======================================================
if menu == "📝 Text Content Generator":

    topic = st.text_input("📝 Topic")

    if st.button("✨ Generate Content") and topic:
        with st.spinner("Generating content using LangChain..."):

            docs = vector_db.similarity_search(topic, k=3)
            past = "\n".join(d.page_content for d in docs) if docs else "None"

            # ✅ LCEL chain (LangChain 1.x)
            chain = text_prompt | llm

            response = chain.invoke({
                "platform": platform,
                "language": language,
                "tone": tone,
                "topic": topic,
                "past": past
            })

            output = response.content

            vector_db.add_texts(
                texts=[output],
                metadatas=[{
                    "topic": topic,
                    "platform": platform,
                    "language": language,
                    "tone": tone,
                    "type": "text"
                }]
            )

            st.success("✅ Content Generated & Stored")
            st.markdown(output)

# ======================================================
# 🖼️ IMAGE CAPTION + REEL IDEAS
# ======================================================
elif menu == "🖼️ Image Caption & Reel Ideas":

    image_desc = st.text_area(
        "🖼️ Describe the Image",
        placeholder="A developer working late night with laptop and coffee"
    )

    if st.button("🎬 Generate Image Content") and image_desc:
        with st.spinner("Creating image captions & reels..."):

            # ✅ LCEL chain
            chain = image_prompt | llm

            response = chain.invoke({
                "platform": platform,
                "language": language,
                "tone": tone,
                "image_desc": image_desc
            })

            output = response.content

            vector_db.add_texts(
                texts=[output],
                metadatas=[{
                    "platform": platform,
                    "language": language,
                    "tone": tone,
                    "type": "image"
                }]
            )

            st.success("✅ Image Content Generated")
            st.markdown(output)

# ======================================================
# 📊 CONTENT ANALYTICS DASHBOARD
# ======================================================
elif menu == "📊 Content Analytics Dashboard":

    data = vector_db.get(include=["metadatas"])

    if not data["metadatas"]:
        st.warning("No content generated yet.")
    else:
        df = pd.DataFrame(data["metadatas"])

        st.subheader("📊 Content Usage Overview")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Posts", len(df))
        col2.metric("Platforms Used", df["platform"].nunique())
        col3.metric("Languages Used", df["language"].nunique())

        st.markdown("---")

        st.subheader("📌 Platform Distribution")
        st.bar_chart(df["platform"].value_counts())

        st.subheader("🌍 Language Distribution")
        st.bar_chart(df["language"].value_counts())

        st.subheader("🧠 Content Type")
        st.bar_chart(df["type"].value_counts())

        st.subheader("📄 Stored Metadata")
        st.dataframe(df)
