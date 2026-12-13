import dotenv
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from typing import TypedDict

dotenv.load_dotenv()

llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.5,
        )

class ContentState(TypedDict):
    topic: str
    draft: bool
    revision_count: int
    score: float
    feedback: str

def write_draft(state:ContentState):
    prompt = f"""Write a paragraph on the topic: {state['topic']}.
    if state.get('feedback'):
        prompt = "\n\nPrevious feedback to address: " + state['feedback']"""
    response = llm.invoke(prompt)
    return {
        'draft': response.content,
        'revision_count': state['revision_count'] + 1,
        'score': 0.0,
        'feedback': ""
    }

def review_draft(state:ContentState):
    prompt = f"""Rate this paragraph on a scale of 1-10 and provide feedback for improvement.
    paragraph: {state['draft']}
    Respond in the following format:
    Score: <number between 1-10>
    Feedback: <text>
    """
    response = llm.invoke(prompt)
    text = response.content
    score_line = [line for line in text.split('\n') if line.startswith('Score:')]
    feedback_line = [line for line in text.split('\n') if line.startswith('Feedback:')]
    score = int(score_line[0].replace('Score:', "").strip())
    feedback = feedback_line[0].replace('Feedback:', "").strip()
    return{
        'score': score,
        'feedback': feedback
    }

def should_revise(state:ContentState):
    if state['score'] >= 11:
        return END
    elif state['revision_count'] >= 3:
        return END
    return 'write_draft'

builder = StateGraph(ContentState)

builder.add_node(write_draft)
builder.add_node(review_draft)

builder.add_edge(START, 'write_draft')
builder.add_edge('write_draft', 'review_draft')

builder.add_conditional_edges('review_draft', should_revise)
graph = builder.compile()
result =graph.invoke({
    "topic": "why sleep matters for learning",
    "draft": '',
    "revision_count": 0,
    "score": 0.0,
    "feedback": ""
})

print(f"Final revision count: {result['revision_count']}\n, draft: {result['draft']}\n, score: {result['score']}\n, feedback: {result['feedback']}  ")