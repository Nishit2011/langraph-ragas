from typing import TypedDict, List
from dotenv import load_dotenv

load_dotenv()

# === State Schema ===
class AgentState(TypedDict):
    query: str                      # User's question
    retrieved_books: List[dict]     # Books returned by retriever
    recommendation: str             # Final LLM-generated recommendation
    contexts: List[str]             # For RAGAS evaluation - the context used


# === Mock Book Database ===
BOOKS_DB = [
    {
        "title": "Designing Data-Intensive Applications",
        "author": "Martin Kleppmann",
        "topics": ["distributed systems", "databases", "data engineering", "system design"],
        "summary": "Covers the principles of building reliable, scalable, and maintainable data systems."
    },
    {
        "title": "Building Machine Learning Pipelines",
        "author": "Hannes Hapke",
        "topics": ["mlops", "machine learning", "pipelines", "tensorflow"],
        "summary": "Practical guide to automating model life cycles with TFX and other tools."
    },
    {
        "title": "The Staff Engineer's Path",
        "author": "Tanya Reilly",
        "topics": ["engineering leadership", "career", "staff engineer", "technical leadership"],
        "summary": "Guide for senior engineers on technical leadership without moving into management."
    },
    {
        "title": "AI Engineering",
        "author": "Chip Huyen",
        "topics": ["ai engineering", "llm", "machine learning", "production ai"],
        "summary": "Building applications with foundation models, covering the full stack of AI engineering."
    },
    {
        "title": "System Design Interview",
        "author": "Alex Xu",
        "topics": ["system design", "interviews", "distributed systems", "architecture"],
        "summary": "Step-by-step framework for system design interviews with real-world examples."
    },
]


# === Simple Retriever Function ===
def retrieve_books(query: str, top_k: int = 2) -> List[dict]:
    """
    Simple keyword-based retrieval.
    In production, you'd use embeddings and vector search.
    """
    query_lower = query.lower()
    scored_books = []
    
    for book in BOOKS_DB:
        score = 0
        # Check topic matches
        for topic in book["topics"]:
            if topic in query_lower or any(word in topic for word in query_lower.split()):
                score += 2
        # Check title matches
        if any(word in book["title"].lower() for word in query_lower.split()):
            score += 1
        
        if score > 0:
            scored_books.append((score, book))
    
    # Sort by score and return top_k
    scored_books.sort(key=lambda x: x[0], reverse=True)
    return [book for _, book in scored_books[:top_k]]


# === Quick Test ===
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

# === Initialize LLM ===
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)


# === Node 1: Retriever Node ===
def retriever_node(state: AgentState) -> AgentState:
    """
    Takes the user query and retrieves relevant books.
    """
    query = state["query"]
    books = retrieve_books(query, top_k=2)
    
    # Build context strings for RAGAS evaluation
    contexts = [
        f"Title: {book['title']}, Author: {book['author']}, "
        f"Topics: {', '.join(book['topics'])}, Summary: {book['summary']}"
        for book in books
    ]
    
    return {
        **state,
        "retrieved_books": books,
        "contexts": contexts
    }


# === Node 2: Recommender Node ===
def recommender_node(state: AgentState) -> AgentState:
    """
    Takes retrieved books and generates a recommendation.
    """
    query = state["query"]
    books = state["retrieved_books"]
    
    if not books:
        return {
            **state,
            "recommendation": "I couldn't find any books matching your interest. Could you try a different topic?"
        }
    
    # Build prompt with retrieved context
    books_context = "\n\n".join([
        f"**{book['title']}** by {book['author']}\n"
        f"Topics: {', '.join(book['topics'])}\n"
        f"Summary: {book['summary']}"
        for book in books
    ])
    
    prompt = f"""You are a helpful book recommendation assistant. Based on the user's query and the available books, provide a brief, personalized recommendation.

User Query: {query}

Available Books:
{books_context}

Provide a recommendation in 2-3 sentences. Explain why the book(s) would be helpful for their specific interest. Only recommend from the books provided above."""

    response = llm.invoke(prompt)
    
    return {
        **state,
        "recommendation": response.content
    }


# === Build the Graph ===
def build_graph():
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("recommender", recommender_node)
    
    # Define edges
    workflow.set_entry_point("retriever")
    workflow.add_edge("retriever", "recommender")
    workflow.add_edge("recommender", END)
    
    return workflow.compile()


# === Run the Agent ===
def run_agent(query: str) -> dict:
    graph = build_graph()
    
    initial_state: AgentState = {
        "query": query,
        "retrieved_books": [],
        "recommendation": "",
        "contexts": []
    }
    
    result = graph.invoke(initial_state)
    return result


# === Test ===
if __name__ == "__main__":
    test_queries = [
        "I want to learn about system design for interviews",
        "What should I read to become a better engineering leader?",
        "I need to understand MLOps and ML pipelines"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print('='*60)
        
        result = run_agent(query)
        
        print(f"\nRetrieved Books:")
        for book in result["retrieved_books"]:
            print(f"  - {book['title']}")
        
        print(f"\nRecommendation:")
        print(result["recommendation"])