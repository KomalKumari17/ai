import os 
import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
dotenv.load_dotenv()

class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.5,
        )


        self.agent = create_agent(
            model=self.llm,
            tools=[],
            system_prompt="Give short answers.",
            checkpointer=InMemorySaver()
        )
        self.iteration = 0


    def chat_loop(self):
        active_session = 'session_1'
        while True:
            self.iteration += 1
            user_input = input(f"{active_session} User (type 'q' to quit) type 'new' for a new session: ")


            if user_input.lower() == "q":
                print("Exiting the chatbot. Goodbye!")
                break

            if user_input.lower() == "new":
                active_session = 'session_2' if active_session == 'session_1' else 'session_1'
                print(f"Switched to {active_session}.")

            config = {
                'configurable': {
                    'thread_id': 'session_1',
                }
            }
            response = self.agent.invoke({"messages": HumanMessage(content=user_input)}, config=config)

            print(response['messages'][-1].content)

def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()