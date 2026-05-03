import os
import json
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Must be set BEFORE importing google.generativeai
os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["GLOG_minloglevel"] = "3"

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI


# ==========================================
# Setup
# ==========================================
load_dotenv()

# Load config
with open("config.json", "r") as f:
    config = json.load(f)

provider = config["provider"]
model_cfg = config[provider]

# Initialize model
if provider == "openai":
    base_llm = ChatOpenAI(
        model=model_cfg.get("model"),
        temperature=model_cfg.get("temperature", 0.7),
        max_tokens=model_cfg.get("max_tokens", 300),
        api_key=os.getenv("OPENAI_API_KEY"),
    )
elif provider == "gemini":
    base_llm = ChatGoogleGenerativeAI(
        model=model_cfg.get("model"),
        temperature=model_cfg.get("temperature", 0.7),
        max_output_tokens=model_cfg.get("max_output_tokens", 300),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )
else:
    raise ValueError("Invalid provider in config.json — must be 'openai' or 'gemini'.")

class BookInfo(BaseModel):
    title: str = Field(..., description="The title of the book")
    author: str = Field(..., description="The author of the book")
    genre: str = Field(..., description="The genre of the book")
    key_theme: list[str] = Field(..., description="List of key themes in the book")    



llm = base_llm.with_structured_output(BookInfo)

prompt = (
    "Extract the following structured details from this book description:\n\n"
    "'In The Silent Forest, renowned author Anna Grey crafts a moving tale of survival "
    "and human resilience, set against the backdrop of a mysterious post-apocalyptic world. "
    "Themes of hope, fear, and companionship drive the narrative.'"
)


print("🎯 Structured Output with Pydantic Demonstration")
print("-----------------------------------------------")
print("🔹 Prompt:\n")
print(prompt)


structured_response = llm.invoke(prompt)

print("\n🔹 Structured Output:\n")
print(structured_response)  

print("\n🔹 Accessing Individual Fields:\n")
print(f"Title: {structured_response.title}")
print(f"Author: {structured_response.author}")
print(f"Genre: {structured_response.genre}")
print(f"Key Themes: {', '.join(structured_response.key_theme)}")