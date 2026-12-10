import os 
import dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

dotenv.load_dotenv()



class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.5,
        )
    def chat(self):
        template = """
        Dear {name}, We are pleased to inform you that your application for the position of {position} has been accepted. We were impressed with your qualifications and experience, and we believe that you will be a valuable addition to our team.
        regards,
        {sender}
        """
        prompt = PromptTemplate(input_variables=["name", "position", "sender"], template=template)
        result = prompt.format(name="John Doe", position="Software Engineer", sender="Jane Smith")
        print(result)      

def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()