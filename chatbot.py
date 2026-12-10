from openai import OpenAI
import os
import dotenv
import time
# import tiktoken
from transformers import AutoTokenizer 

dotenv.load_dotenv()
hf_token = os.getenv("HF_TOKEN")

class Chatbot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")


        self.messages = [{"role": "system", "content": "You are Neon bot. Introduce yourself only in your first reply. Keep answers short and concise."}]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

        self.iteration = 0

    def trim_messages(self, max_messages=4):
        if len(self.messages) < max_messages:
            return
        system_message = [m for m in self.messages if m['role'] == 'system']
        other_messages = [m for m in self.messages if m['role'] != 'system']
        trimmed_messages = other_messages[-max_messages:]
        self.messages = [*system_message, *trimmed_messages]

    def summarize_messages(self):
        if self.iteration % 5  != 0:
            return
        system_message = [m for m in self.messages if m['role'] == 'system']
        other_messages = [m for m in self.messages if m['role'] != 'system']
        early_messages, last_messages = (other_messages[0:5], other_messages[5:])
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    'role': 'system',
                    'content': 'You are a helpful assistant that summarizes conversations. Summarize the following conversation between a user and an assistant into a concise summary. Keep it short and to the point.'
                },*early_messages
            ],
        )
        summarized_content = {'role': 'system', 'content': 'this is a summary of the conversation so far: ' + response.choices[0].message.content}
        self.messages = [*system_message, summarized_content, *last_messages]
        print("Summarization successfully completed.")

    def bot(self, message):
        self.messages.append({"role": "user", "content": message})
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.messages,
            stream=True
        )
        response_msg = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end="", flush=True)
                    response_msg += delta
                    time.sleep(0.05)  # Simulate a delay

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens
        print()  # Print a newline after the response is complete
        # response_msg = response.choices[0].message.content
        self.messages.append({"role": "assistant", "content": response_msg})
        self.summarize_messages()
        self.trim_messages()
        return response_msg

    def chat(self):
        while True:
            self.iteration += 1
            # tokenizer = tiktoken.get_encoding("cl100k_base")
            user_input = input("You: type your message (or 'q' to quit): ")
            if user_input.lower() == "q":
                print("Exiting the chatbot. Goodbye!")
                break
            token_count = len(self.tokenizer.encode(user_input, add_special_tokens=False))
            print(f"Token count for your message: {token_count}")
            if token_count > 10:
                print(f"Your message has {token_count} tokens, which exceeds the limit of 10 tokens. Please enter a shorter message.")
                continue
            if self.total_tokens > 2000:
                print("Token limit exceeded. Please start a new session.")
                break
            self.bot(user_input)

    def report(self):
        for message in self.messages:
            print(message)
        print(f"Total tokens used: {self.total_tokens}")
        print(f"Total cost: ${(self.input_tokens*0.05+self.output_tokens*0.08)/1_000_000}")

def main():
    bot = Chatbot()
    bot.chat()
    bot.report()

if __name__ == "__main__":
    main()