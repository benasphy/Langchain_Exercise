from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a professional AI tutor."),
    ("human", "Teach me about {topic} in a clear, simple way.")
])

llm = ChatOpenAI(model="gpt-4o-mini",
                 api_key=os.getenv("OPENROUTER_API_KEY"),
                 base_url="https://openrouter.ai/api/v1")
chain = prompt | llm | StrOutputParser()

print(chain.invoke({"topic": "Neural Networks"}))
