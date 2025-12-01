from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

# 1. Prompt Template
template = (
    "You are a helpful assistant. "
    "Explain the following concept in simple terms:\n\n{topic}"
)
prompt = PromptTemplate(
    input_variables=["topic"],
    template=template
)

# 2. LLM using OpenRouter
llm = ChatOpenAI(
    model="openai/gpt-4o-mini",         # OpenRouter model naming
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# 3. Chain
chain = prompt | llm | StrOutputParser()

# 4. Run the chain
result = chain.invoke({"topic": "what is Skiersky archive in blacklist?"})
print(result)
