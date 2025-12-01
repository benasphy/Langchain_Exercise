from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

# 1. LLM
llm = ChatOpenAI(model="gpt-4o-mini",
                 api_key=os.getenv("OPENROUTER_API_KEY"),
                 base_url="https://openrouter.ai/api/v1")

# 2. Prompt Templates
facts_prompt = PromptTemplate(
    input_variables=["topic"],
    template="Give me 3 interesting facts about {topic}."
)

tweet_prompt = PromptTemplate(
    input_variables=["facts"],
    template="Turn these facts into a short engaging tweet:\n{facts}"
)

# 3. Create chain using | operator (Sequential style)
facts_chain = facts_prompt | llm | StrOutputParser()          # facts
tweet_chain = tweet_prompt | llm | StrOutputParser()          # tweet

# 4. Sequential invocation manually
inputs = {"topic": "Machine Learning"}

facts = facts_chain.invoke(inputs)                           # Step 1
tweet = tweet_chain.invoke({"facts": facts})                 # Step 2

# 5. Combine results
result = {
    "facts": facts,
    "tweet": tweet
}

print(result["tweet"])
print(result["facts"])
