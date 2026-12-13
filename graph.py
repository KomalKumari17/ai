from typing import TypedDict
from langgraph.graph import START, StateGraph

class Essay(TypedDict):
    topic: str
    content: str
    score: float

def write_essay(essay:Essay):
    return {
        'content': f"The essay is about {essay['topic']}."
    }

def score_essay(essay:Essay):
    return {
        'score': 10
    }

#start -> write_essay -> score_essay
builder = StateGraph(Essay)
builder.add_node(write_essay)
builder.add_node(score_essay)


builder.add_edge(START, 'write_essay')
builder.add_edge('write_essay', 'score_essay')

graph = builder.compile()
state = graph.invoke({
    'topic': 'programming',
    'content': None,
    'score': None
    })

print(state)