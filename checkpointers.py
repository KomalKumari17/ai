import os 
import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.agents import create_agent
from langgraph.checkpoint.postgres import PostgresSaver
from langchain.agents.middleware import SummarizationMiddleware
dotenv.load_dotenv()

class Agent:
    def __init__(self, checkpointer):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.5,
        )


        self.agent = create_agent(
            model=self.llm,
            tools=[],
            system_prompt="Give short answers.",
            checkpointer=checkpointer,
            middleware=[
                SummarizationMiddleware(
                model=self.llm,
                trigger=("tokens", 100),
                keep=("messages", 5),
            )]
        )
        self.iteration = 0


    def chat_loop(self):
        active_session = 'session_4'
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
                    'thread_id': active_session,
                }
            }
            response = self.agent.invoke({"messages": HumanMessage(content=user_input)}, config=config)

            print(response['messages'][-1].content)

        config_history = {
                        'configurable': {
                            'thread_id': active_session,
                        }
                    }
        state =self.agent.get_state(config=config_history)
        print(state.values['messages'])


def main():
    db_url = os.getenv("Database_URL")
    if not db_url:
        print("Database_URL not found in environment variables. Please set it in the .env file.")
        return

    with PostgresSaver.from_conn_string(db_url) as checkpointer:
        checkpointer.setup()
        agent = Agent(checkpointer)
        agent.chat_loop()


if __name__ == "__main__":
    main()