import os 
import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.agents import create_agent
from langchain_tavily import TavilySearch

dotenv.load_dotenv()

def get_weather(city:str) -> dict:
    """
    Get the current weather for a given city using the OpenWeatherMap API.

    Returns:
        dict: A dictionary containing the weather information for the specified city.
    """
    print(f"Fetching weather for {city}...")
    # This is a placeholder implementation. You would need to replace this with actual API calls to OpenWeatherMap.
    return {
        "city": city,
        "temperature": 20,
        "description": "Sunny"
    }

search_tool = TavilySearch(max_results=1)

class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.5,
        )
        self.messages = [
            SystemMessage(content="Give short answers. use the provided tool whenever needed.")
        ]
        self.agent = create_agent(
            model=self.llm,
            tools=[get_weather, search_tool],
        )
        self.iteration = 0

    def chat_loop(self):
        while True:
            self.iteration += 1
            user_input = input("User (type 'q' to quit): ")
            if user_input.lower() == "q":
                print("Exiting the chatbot. Goodbye!")
                break
            self.messages.append(HumanMessage(content=user_input))
            response = self.agent.invoke({"messages": self.messages})
            self.messages.append(response['messages'][-1])
            print(response['messages'][-1].content)

def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()