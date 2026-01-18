from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

from agent import run_agent

# === Evaluation Dataset ===
# Each test case has a query and a ground truth answer
# Ground truth represents what an ideal answer should contain

EVAL_DATASET = [
    {
        "query": "I want to learn about system design for interviews",
        "ground_truth": "For system design interviews, I recommend 'System Design Interview' by Alex Xu which provides a step-by-step framework with real-world examples. 'Designing Data-Intensive Applications' by Martin Kleppmann is also excellent for understanding distributed systems fundamentals."
    },
    {
        "query": "What should I read to become a better engineering leader?",
        "ground_truth": "For engineering leadership, 'The Staff Engineer's Path' by Tanya Reilly is ideal as it guides senior engineers on technical leadership without moving into management."
    },
    {
        "query": "I need to understand MLOps and ML pipelines",
        "ground_truth": "For MLOps and ML pipelines, 'Building Machine Learning Pipelines' by Hannes Hapke covers automating model life cycles with TFX. 'AI Engineering' by Chip Huyen also covers production AI systems."
    },
    {
        "query": "How do I build production AI systems with LLMs?",
        "ground_truth": "'AI Engineering' by Chip Huyen covers building applications with foundation models and the full stack of AI engineering for production systems."
    },
]


def run_evaluation():
    """
    Run the agent on all test cases and evaluate with RAGAS.
    """
    # Collect results from agent
    questions = []
    answers = []
    contexts = []
    ground_truths = []
    
    print("Running agent on evaluation dataset...\n")
    
    for i, test_case in enumerate(EVAL_DATASET):
        query = test_case["query"]
        ground_truth = test_case["ground_truth"]
        
        print(f"[{i+1}/{len(EVAL_DATASET)}] Query: {query[:50]}...")
        
        # Run agent
        result = run_agent(query)
        
        # Collect for RAGAS
        questions.append(query)
        answers.append(result["recommendation"])
        contexts.append(result["contexts"])  # List of context strings
        ground_truths.append(ground_truth)
        
        print(f"    Retrieved {len(result['retrieved_books'])} books")
    
    # Build RAGAS dataset
    eval_data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    
    dataset = Dataset.from_dict(eval_data)
    
    print("\n" + "="*60)
    print("Running RAGAS Evaluation...")
    print("="*60 + "\n")
    
    # Run evaluation
    results = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ]
    )
    
    return results, eval_data


def print_detailed_results(results, eval_data):
    """
    Print evaluation results in a readable format.
    """
    print("\n" + "="*60)
    print("RAGAS EVALUATION RESULTS")
    print("="*60)
    
    # Overall scores
    print("\n📊 OVERALL SCORES:")
    print("-"*40)
    for metric, score in results.items():
        if isinstance(score, float):
            print(f"  {metric:25} : {score:.4f}")
    
    # Explain what each metric means
    print("\n📖 METRIC EXPLANATIONS:")
    print("-"*40)
    print("""
  Faithfulness (0-1):
    How well the answer is grounded in the retrieved context.
    High score = LLM didn't hallucinate, stuck to the books.
    
  Answer Relevancy (0-1):
    How relevant the answer is to the question asked.
    High score = Answer directly addresses what user asked.
    
  Context Precision (0-1):
    Whether relevant items appear early in retrieved results.
    High score = Retriever ranked useful books first.
    
  Context Recall (0-1):
    Whether retrieved context contains info needed for ground truth.
    High score = Retriever found all relevant books.
""")
    
    # Show individual test cases
    print("\n📝 INDIVIDUAL TEST CASES:")
    print("-"*40)
    
    for i in range(len(eval_data["question"])):
        print(f"\n[Test Case {i+1}]")
        print(f"  Question: {eval_data['question'][i][:60]}...")
        print(f"  Answer: {eval_data['answer'][i][:80]}...")
        print(f"  Contexts retrieved: {len(eval_data['contexts'][i])}")


if __name__ == "__main__":
    results, eval_data = run_evaluation()
    print_detailed_results(results, eval_data)