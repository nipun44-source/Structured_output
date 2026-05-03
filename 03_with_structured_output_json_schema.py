
import os
import json
from dotenv import load_dotenv

# Must be set BEFORE importing google.generativeai
os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["GLOG_minloglevel"] = "3"

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI


# ==========================================
# Setup
# ==========================================
load_dotenv()

with open("config.json", "r") as f:
    config = json.load(f)

provider = config["provider"]
model_cfg = config[provider]

# Initialize base LLM
if provider == "openai":
    base_llm = ChatOpenAI(
        model=model_cfg.get("model"),
        temperature=model_cfg.get("temperature", 0.7),
        max_tokens=model_cfg.get("max_tokens", 400),
        api_key=os.getenv("OPENAI_API_KEY"),
    )
elif provider == "gemini":
    base_llm = ChatGoogleGenerativeAI(
        model=model_cfg.get("model"),
        temperature=model_cfg.get("temperature", 0.7),
        max_output_tokens=model_cfg.get("max_output_tokens", 400),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )
else:
    raise ValueError("Invalid provider in config.json — must be 'openai' or 'gemini'.")

# load jsoon schema
schema_path = "book_schema.json"

with open(schema_path, "r") as f:
    raw_schema = json.load(f)  

print(raw_schema)

schema={
    'name': raw_schema.get('name', 'book_info'),
    'description': raw_schema.get('description','book_info schema'),
    'parameters': raw_schema
    }


llm = base_llm.with_structured_output(schema)

prompt = (
    "Extract structured book information from this description:\n\n"
    "'In 1984, George Orwell depicts a dystopian future where government surveillance "
    "and censorship dominate society. The novel explores themes of freedom, control, "
    "and resistance against totalitarianism.'"
)

print("📘 Structured Output with External JSON Schema")
print("---------------------------------------------")
print("🔹 Loaded Schema:", schema_path)
print("\n🔹 Prompt:\n")
print(prompt)
print("\n🔹 Model Structured Response:\n")

response = llm.invoke(prompt)

print(json.dumps(response, indent=2))