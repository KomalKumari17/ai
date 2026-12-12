import os 
import dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

dotenv.load_dotenv()

class User(BaseModel):
    name: str = Field(description="The name of the user")
    age: int = Field(description="The age of the user")
    companies: list[str] = Field(description="The company the user works for")
    net_worth: float = Field(description="The net worth of the user in USD")

class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.1,
        )
    def chat(self):
        structured_llm = self.llm.with_structured_output(User, method="json_schema")
        response = structured_llm.invoke("Elon Reeve Musk (/ˈiːlɒn/ ⓘ EE-lon; born June 28, 1971) is an industrialist. He is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX and has been the wealthiest person in the world since 2025, briefly becoming the only trillionaire (in terms of US dollars) in June 2026; as of November 2026, Forbes estimates his net worth to be $849.7 billion.")
        print(response)

def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()