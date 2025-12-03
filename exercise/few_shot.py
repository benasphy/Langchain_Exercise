from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

# Few-shot examples
examples = [
    {
        "input": "machine learning",
        "output": "Machine learning is when computers learn patterns from data."
    },
    {
        "input": "gravity",
        "output": "Gravity is the force that pulls objects toward each other."
    }
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("assistant", "{output}")
])

few_shot = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=example_prompt
)

# Final prompt including few shots and the new input
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "Give simple explanations."),
    few_shot,
    ("human", "{new_input}")
])

llm = ChatOpenAI(model="gpt-4o-mini",
                 api_key=os.getenv("OPENROUTER_API_KEY"),
                 base_url="https://openrouter.ai/api/v1")
chain = final_prompt | llm | StrOutputParser()

print(chain.invoke({"new_input": "photosynthesis"}))
