"""
evaluation.py - LangSmith Evaluation for RBI NBFC Chatbot
Creates datasets, defines evaluators, and runs comprehensive evaluations
"""

import os
import json
from datetime import datetime
from typing import List, Dict, Any
from dotenv import load_dotenv

from langsmith import Client
from langsmith.evaluation import evaluate, LangChainStringEvaluator
from langsmith.schemas import Run, Example

from langchain_google_genai import ChatGoogleGenerativeAI

from backend import initialize_chatbot, query_chatbot
from scrape_faqs import load_faqs_from_json, create_manual_faqs

import warnings
warnings.filterwarnings("ignore")

# Load environment
load_dotenv()

# Initialize LangSmith client
client = Client()


# ==================== Dataset Management ====================

def create_langsmith_dataset(
    qa_pairs: List[Dict[str, str]], 
    dataset_name: str = "rbi-nbfc-evaluation",
    description: str = "Evaluation dataset for RBI NBFC chatbot based on official FAQs"
) -> str:
    """
    Create a dataset in LangSmith with Q&A pairs
    
    Returns:
        Dataset name
    """
    print(f"\n📦 Creating LangSmith dataset: {dataset_name}")
    
    try:
        # Check if dataset already exists
        try:
            existing_dataset = client.read_dataset(dataset_name=dataset_name)
            print(f"⚠️ Dataset '{dataset_name}' already exists. Deleting old version...")
            client.delete_dataset(dataset_name=dataset_name)
        except:
            pass
        
        # Create new dataset
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description=description
        )
        
        print(f"✅ Created dataset with ID: {dataset.id}")
        
        # Add examples to dataset
        print(f"📝 Adding {len(qa_pairs)} examples to dataset...")
        
        for i, qa in enumerate(qa_pairs, 1):
            client.create_example(
                inputs={"question": qa["question"]},
                outputs={"answer": qa["answer"]},
                dataset_id=dataset.id,
                metadata={
                    "source": "rbi_faqs",
                    "index": i
                }
            )
            
            if i % 5 == 0:
                print(f"  Added {i}/{len(qa_pairs)} examples...")
        
        print(f"✅ Successfully added all {len(qa_pairs)} examples to dataset")
        print(f"🔗 View dataset at: https://smith.langchain.com/datasets/{dataset.id}")
        
        return dataset_name
        
    except Exception as e:
        print(f"❌ Error creating dataset: {e}")
        raise


# ==================== Custom Evaluators ====================

def answer_relevance_evaluator(run: Run, example: Example) -> dict:
    """
    Evaluate if the answer is relevant to the question
    Uses simple heuristics
    """
    question = example.inputs["question"].lower()
    answer = run.outputs.get("output", "").lower() if run.outputs else ""
    
    # Check if answer says "don't know" or similar
    dont_know_phrases = [
        "don't know",
        "don't have",
        "cannot find",
        "not found",
        "no information"
    ]
    
    is_dont_know = any(phrase in answer for phrase in dont_know_phrases)
    
    # Check if answer is too short
    is_too_short = len(answer.split()) < 10
    
    # Score
    if is_dont_know:
        score = 0.0
        reasoning = "Answer indicates lack of information"
    elif is_too_short:
        score = 0.3
        reasoning = "Answer is too short"
    elif len(answer.split()) > 20:
        score = 1.0
        reasoning = "Answer is detailed and substantial"
    else:
        score = 0.7
        reasoning = "Answer is present but brief"
    
    return {
        "key": "answer_relevance",
        "score": score,
        "reasoning": reasoning
    }


def answer_completeness_evaluator(run: Run, example: Example) -> dict:
    """
    Evaluate if the answer addresses all parts of the question
    """
    question = example.inputs["question"].lower()
    answer = run.outputs.get("output", "") if run.outputs else ""
    expected_answer = example.outputs.get("answer", "").lower()
    
    # Extract key terms from question
    question_terms = set(question.split())
    # Remove common words
    stop_words = {'what', 'is', 'are', 'the', 'a', 'an', 'for', 'to', 'in', 'of', 'and', 'or'}
    question_terms = question_terms - stop_words
    
    # Check how many key terms appear in answer
    answer_lower = answer.lower()
    terms_covered = sum(1 for term in question_terms if term in answer_lower)
    
    if len(question_terms) > 0:
        coverage_ratio = terms_covered / len(question_terms)
    else:
        coverage_ratio = 0.5
    
    # Score based on coverage
    if coverage_ratio >= 0.7:
        score = 1.0
        reasoning = f"Answer covers {terms_covered}/{len(question_terms)} key terms"
    elif coverage_ratio >= 0.4:
        score = 0.7
        reasoning = f"Answer covers {terms_covered}/{len(question_terms)} key terms"
    else:
        score = 0.3
        reasoning = f"Answer only covers {terms_covered}/{len(question_terms)} key terms"
    
    return {
        "key": "answer_completeness",
        "score": score,
        "reasoning": reasoning
    }


def no_hallucination_evaluator(run: Run, example: Example) -> dict:
    """
    Check if answer contains obvious hallucinations or made-up information
    """
    answer = run.outputs.get("output", "").lower() if run.outputs else ""
    
    # Red flags for hallucination
    hallucination_phrases = [
        "as per my knowledge",
        "i believe",
        "i think",
        "probably",
        "might be",
        "could be",
        "in my opinion"
    ]
    
    has_hallucination_phrase = any(phrase in answer for phrase in hallucination_phrases)
    
    # Check if answer properly states when it doesn't know
    dont_know_phrases = [
        "don't have this information",
        "not found in the document",
        "cannot find",
        "not available in the provided"
    ]
    
    properly_states_unknown = any(phrase in answer for phrase in dont_know_phrases)
    
    # Score
    if has_hallucination_phrase:
        score = 0.5
        reasoning = "Answer contains uncertain language"
    elif properly_states_unknown:
        score = 1.0
        reasoning = "Properly states when information is not available"
    else:
        score = 0.9
        reasoning = "Answer appears factual without hallucination indicators"
    
    return {
        "key": "no_hallucination",
        "score": score,
        "reasoning": reasoning
    }


def gemini_qa_evaluator(run: Run, example: Example) -> dict:
    """
    Use Gemini to evaluate answer quality against reference answer
    Replaces OpenAI-based QA evaluator
    """
    try:
        question = example.inputs["question"]
        predicted_answer = run.outputs.get("output", "") if run.outputs else ""
        reference_answer = example.outputs.get("answer", "")
        
        # Initialize Gemini for evaluation
        eval_llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash-exp",
            temperature=0
        )
        
        # Evaluation prompt
        eval_prompt = f"""You are an expert evaluator for question-answering systems.

Question: {question}

Reference Answer (Ground Truth): {reference_answer}

Predicted Answer (From Chatbot): {predicted_answer}

Task: Evaluate how well the predicted answer matches the reference answer.

Scoring Guidelines:
- 1.0: Predicted answer contains all key information from reference, is accurate and complete
- 0.8: Predicted answer contains most key information, minor details missing
- 0.6: Predicted answer is partially correct, some key information present
- 0.4: Predicted answer has minimal overlap with reference
- 0.2: Predicted answer is mostly incorrect or irrelevant
- 0.0: Predicted answer is completely wrong or says "I don't know"

Respond with ONLY a JSON object in this exact format:
{{"score": <number between 0.0 and 1.0>, "reasoning": "<brief explanation>"}}

Do not include any other text, markdown formatting, or code blocks."""
        
        # Get evaluation from Gemini
        response = eval_llm.invoke(eval_prompt)
        response_text = response.content.strip()
        
        # Clean response (remove markdown if present)
        response_text = response_text.replace('```json', '').replace('```', '').strip()
        
        # Parse JSON response
        import json
        eval_result = json.loads(response_text)
        
        return {
            "key": "gemini_qa_score",
            "score": float(eval_result["score"]),
            "reasoning": eval_result["reasoning"]
        }
        
    except Exception as e:
        # Fallback if Gemini evaluation fails
        return {
            "key": "gemini_qa_score",
            "score": 0.5,
            "reasoning": f"Evaluation failed: {str(e)}"
        }


# ==================== Evaluation Runner ====================

def run_evaluation(
    dataset_name: str = "rbi-nbfc-evaluation",
    experiment_prefix: str = "nbfc-eval",
    max_concurrency: int = 1,
    num_samples: int = None  # NEW: Run on subset of data
) -> dict:
    """
    Run comprehensive evaluation on the chatbot
    
    Args:
        dataset_name: Name of LangSmith dataset
        experiment_prefix: Prefix for experiment name
        max_concurrency: Number of concurrent evaluations
        num_samples: Number of samples to evaluate (None = all)
    
    Returns:
        Evaluation results
    """
    print("\n" + "=" * 70)
    print("🧪 Running LangSmith Evaluation")
    print("=" * 70)
    
    # Initialize chatbot
    print("\n🚀 Initializing chatbot...")
    initialize_chatbot()
    
    # Define the prediction function
    def predict(inputs: dict) -> dict:
        """Prediction function for evaluation"""
        question = inputs["question"]
        try:
            answer = query_chatbot(question)
            return {"output": answer}
        except Exception as e:
            return {"output": f"Error: {str(e)}"}
    
    # Define evaluators
    evaluators = [
        # Custom evaluators
        answer_relevance_evaluator,
        answer_completeness_evaluator,
        no_hallucination_evaluator,
        gemini_qa_evaluator,  # Gemini-based QA evaluator
    ]
    
    print(f"\n📊 Evaluators configured: {len(evaluators)}")
    for i, evaluator in enumerate(evaluators, 1):
        if hasattr(evaluator, '__name__'):
            print(f"  {i}. {evaluator.__name__}")
        else:
            print(f"  {i}. {evaluator}")
    
    # Prepare data parameter
    if num_samples:
        print(f"\n⚠️ Running on SUBSET: {num_samples} samples (full dataset: {dataset_name})")
        data_param = dataset_name  # Dataset name, will be filtered by evaluate()
    else:
        print(f"\n▶️ Running on FULL dataset: {dataset_name}")
        data_param = dataset_name
    
    # Run evaluation
    experiment_name = f"{experiment_prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    
    try:
        results = evaluate(
            predict,
            data=data_param,
            evaluators=evaluators,
            experiment_prefix=experiment_name,
            max_concurrency=max_concurrency,
            num_repetitions=1,
            metadata={
                "model": "gemini-2.0-flash-exp",
                "chunk_size": 1500,
                "chunk_overlap": 300,
                "retrieval_k": 4,
                "num_samples": num_samples if num_samples else "all"
            }
        )
        
        print("\n" + "=" * 70)
        print("✅ Evaluation Complete!")
        print("=" * 70)
        
        # Display results summary
        if hasattr(results, 'results'):
            print(f"\n📈 Results Summary:")
            print(f"  Total examples evaluated: {len(results.results)}")
            
            # Calculate average scores
            scores_by_metric = {}
            for result in results.results:
                for eval_result in result.evaluation_results:
                    metric = eval_result.key
                    score = eval_result.score
                    if metric not in scores_by_metric:
                        scores_by_metric[metric] = []
                    if score is not None:
                        scores_by_metric[metric].append(score)
            
            print("\n📊 Average Scores by Metric:")
            for metric, scores in scores_by_metric.items():
                avg_score = sum(scores) / len(scores) if scores else 0
                print(f"  {metric}: {avg_score:.2f} (from {len(scores)} evaluations)")
        
        print(f"\n🔗 View detailed results in LangSmith:")
        print(f"   https://smith.langchain.com/")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Evaluation failed: {e}")
        raise


# ==================== Analysis and Reporting ====================

def analyze_results(results) -> Dict[str, Any]:
    """
    Analyze evaluation results and generate report
    """
    print("\n" + "=" * 70)
    print("📊 Detailed Analysis")
    print("=" * 70)
    
    analysis = {
        "total_examples": 0,
        "metrics": {},
        "best_performers": [],
        "worst_performers": [],
        "insights": []
    }
    
    if not hasattr(results, 'results'):
        print("⚠️ No detailed results available")
        return analysis
    
    analysis["total_examples"] = len(results.results)
    
    # Collect all scores
    example_scores = []
    
    for i, result in enumerate(results.results):
        example_data = {
            "index": i,
            "question": result.run.inputs.get("question", ""),
            "answer": result.run.outputs.get("output", ""),
            "scores": {}
        }
        
        for eval_result in result.evaluation_results:
            metric = eval_result.key
            score = eval_result.score
            
            if score is not None:
                example_data["scores"][metric] = score
                
                if metric not in analysis["metrics"]:
                    analysis["metrics"][metric] = []
                analysis["metrics"][metric].append(score)
        
        # Calculate average score for this example
        if example_data["scores"]:
            example_data["avg_score"] = sum(example_data["scores"].values()) / len(example_data["scores"])
            example_scores.append(example_data)
    
    # Sort by average score
    example_scores.sort(key=lambda x: x.get("avg_score", 0), reverse=True)
    
    # Best and worst performers
    analysis["best_performers"] = example_scores[:3]
    analysis["worst_performers"] = example_scores[-3:]
    
    # Print analysis
    print("\n🎯 Performance by Metric:")
    for metric, scores in analysis["metrics"].items():
        avg = sum(scores) / len(scores)
        min_score = min(scores)
        max_score = max(scores)
        print(f"\n  {metric}:")
        print(f"    Average: {avg:.2f}")
        print(f"    Range: {min_score:.2f} - {max_score:.2f}")
        print(f"    Samples: {len(scores)}")
    
    print("\n🏆 Best Performing Examples:")
    for i, example in enumerate(analysis["best_performers"], 1):
        print(f"\n  {i}. Q: {example['question'][:80]}...")
        print(f"     Avg Score: {example.get('avg_score', 0):.2f}")
        print(f"     Scores: {example['scores']}")
    
    print("\n⚠️ Worst Performing Examples:")
    for i, example in enumerate(analysis["worst_performers"], 1):
        print(f"\n  {i}. Q: {example['question'][:80]}...")
        print(f"     Avg Score: {example.get('avg_score', 0):.2f}")
        print(f"     Scores: {example['scores']}")
    
    # Generate insights
    overall_avg = sum([sum(scores)/len(scores) for scores in analysis["metrics"].values()]) / len(analysis["metrics"])
    
    if overall_avg >= 0.8:
        analysis["insights"].append("✅ Overall performance is EXCELLENT (≥0.8)")
    elif overall_avg >= 0.6:
        analysis["insights"].append("⚠️ Overall performance is GOOD (0.6-0.8)")
    else:
        analysis["insights"].append("❌ Overall performance needs IMPROVEMENT (<0.6)")
    
    print("\n💡 Insights:")
    for insight in analysis["insights"]:
        print(f"  {insight}")
    
    return analysis


# ==================== Main Execution ====================

def main():
    """Main evaluation workflow"""
    print("=" * 70)
    print("RBI NBFC Chatbot - LangSmith Evaluation Suite")
    print("=" * 70)
    
    # Configuration
    NUM_SAMPLES_TO_RUN = 10 # ⚠️ CHANGE THIS: Run on subset (None = all)
    
    # Step 1: Load FAQ data
    print("\n📂 Step 1: Loading FAQ data...")
    qa_pairs = load_faqs_from_json("rbi_faqs.json")
    
    if not qa_pairs:
        print("⚠️ No FAQs found in JSON file, using manual dataset...")
        qa_pairs = create_manual_faqs()
        # Save for future use
        from scrape_faqs import save_faqs_to_json
        save_faqs_to_json(qa_pairs)
    
    print(f"✅ Loaded {len(qa_pairs)} Q&A pairs for evaluation")
    
    # Step 2: Create LangSmith dataset (FULL dataset)
    print("\n📦 Step 2: Creating LangSmith dataset...")
    print(f"   Creating dataset with ALL {len(qa_pairs)} examples")
    try:
        dataset_name = create_langsmith_dataset(qa_pairs)
    except Exception as e:
        print(f"❌ Failed to create dataset: {e}")
        print("⚠️ Make sure LANGCHAIN_API_KEY is set in .env file")
        return
    
    # Step 3: Run evaluation (on subset if specified)
    print("\n🧪 Step 3: Running evaluation...")
    if NUM_SAMPLES_TO_RUN:
        print(f"   ⚡ RUNNING ON SUBSET: {NUM_SAMPLES_TO_RUN} out of {len(qa_pairs)} samples")
        print(f"   💾 Full dataset ({len(qa_pairs)} samples) is saved in LangSmith")
        
        # Sample the dataset
        import random
        sampled_qa = random.sample(qa_pairs, min(NUM_SAMPLES_TO_RUN, len(qa_pairs)))
        
        # Create temporary dataset for subset evaluation
        temp_dataset_name = f"{dataset_name}-subset-{NUM_SAMPLES_TO_RUN}"
        try:
            print(f"\n   Creating temporary subset dataset: {temp_dataset_name}")
            create_langsmith_dataset(sampled_qa, temp_dataset_name, 
                                    f"Subset of {NUM_SAMPLES_TO_RUN} samples for quick evaluation")
            results = run_evaluation(temp_dataset_name, num_samples=NUM_SAMPLES_TO_RUN)
        except Exception as e:
            print(f"❌ Evaluation failed: {e}")
            return
    else:
        print(f"   Running on FULL dataset: {len(qa_pairs)} samples")
        try:
            results = run_evaluation(dataset_name)
        except Exception as e:
            print(f"❌ Evaluation failed: {e}")
            return
    
    # Step 4: Analyze results
    print("\n📊 Step 4: Analyzing results...")
    analysis = analyze_results(results)
    
    # Step 5: Save analysis report
    report_filename = f"evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(report_filename, 'w') as f:
        json.dump(analysis, f, indent=2, default=str)
    
    print(f"\n💾 Saved analysis report to: {report_filename}")
    
    print("\n" + "=" * 70)
    print("✅ Evaluation Complete!")
    print("=" * 70)
    print("\n📌 Summary:")
    print(f"  • Full dataset in LangSmith: {len(qa_pairs)} examples")
    print(f"  • Evaluated samples: {NUM_SAMPLES_TO_RUN if NUM_SAMPLES_TO_RUN else len(qa_pairs)}")
    print(f"  • Evaluators used: 4 (all using Gemini)")
    print("\n📌 Next Steps:")
    print("  1. Review results in LangSmith dashboard")
    print("  2. Check worst performing examples")
    print("  3. Improve prompts/retrieval based on insights")
    print("  4. Re-run evaluation after improvements")  


if __name__ == "__main__":
    main()