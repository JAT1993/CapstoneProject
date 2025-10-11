import pandas as pd
from langchain_openai import AzureChatOpenAI
from dotenv import load_dotenv
import os
import streamlit as st


llm = AzureChatOpenAI(
    api_key=st.secrets.get("AZURE_API_KEY"),
    api_version=st.secrets.get("AZURE_API_VERSION"),
    azure_endpoint=st.secrets.get("AZURE_ENDPOINT"),
    deployment_name=st.secrets.get("AZURE_DEPLOYMENT_NAME")
)