from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
load_dotenv()
import os

def get_llm(model_name:str,temperature:float = 0.7) -> BaseChatModel:
    if model_name =='llama-3.3-70b-versatile':
        return ChatGroq(
            model='llama-3.3-70b-versatile',
            temperature = temperature,
            api_key=os.getenv('GROQ_API_KEY')
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")