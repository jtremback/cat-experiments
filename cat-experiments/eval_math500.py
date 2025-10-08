#!/usr/bin/env python3
"""
CAT Experiments - MATH-500 Baseline Evaluation (Standalone)
Simple baseline evaluation for MATH-500 benchmark.

No OpenAI API needed. No complex dependencies. Just pure math evaluation.

Usage:
    python eval_math500.py                           # Run with defaults
    python eval_math500.py --model meta-llama/Llama-3.1-8B
    python eval_math500.py --n-samples 10            # Quick test
    python eval_math500.py --n-samples 500           # Full dataset
"""

import os
import json
import re
import random
import argparse
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

# Core imports
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset


# ============================================================================
# MODEL LOADING & INFERENCE
# ============================================================================

def load_model(model_name: str = "Qwen/Qwen3-4B", cache_dir: str = "models") -> Tuple:
    """Load model and tokenizer with device-aware dtype and eval mode."""
    print(f"Loading model: {model_name}")
    os.makedirs(cache_dir, exist_ok=True)

    # Choose dtype based on available device
    use_cuda = torch.cuda.is_available()
    use_mps = (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())
    if use_cuda:
        # Prefer bfloat16 on newer GPUs; float16 is broadly safe
        preferred_dtype = torch.bfloat16
    elif use_mps:
        preferred_dtype = torch.float16
    else:
        preferred_dtype = torch.float32
    
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=preferred_dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
            cache_dir=cache_dir,
            local_files_only=False,
            trust_remote_code=True
        )

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                local_files_only=False,
                trust_remote_code=True,
                use_fast=False
            )
        except TypeError:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                local_files_only=False,
                trust_remote_code=True
            )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model.eval()
        print(f"Model loaded successfully. Device: {model.device} | Dtype: {preferred_dtype}")
        return model, tokenizer

    except Exception as e:
        print(f"Error loading model: {e}")
        raise


def generate_response(model, tokenizer, prompt: str, max_tokens: int = 1024, 
                     temperature: float = 0.7) -> str:
    """Generate response from model."""
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=tokenizer.model_max_length if hasattr(tokenizer, 'model_max_length') else 2048
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    response = tokenizer.decode(
        outputs[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    )
    
    return response.strip()


def clear_gpu_cache():
    """Clear GPU cache to free memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


# ============================================================================
# MATH-500 DATA LOADING
# ============================================================================

def load_math500_dataset(split: str = "test", n_samples: Optional[int] = None, 
                         seed: int = 42) -> List[Dict]:
    """Load MATH-500 dataset."""
    print(f"Loading MATH-500 {split} split...")
    
    try:
        dataset = load_dataset("hendrycks/competition_math", split=split)
        
        if n_samples and n_samples < len(dataset):
            random.seed(seed)
            indices = random.sample(range(len(dataset)), n_samples)
            dataset = dataset.select(indices)
        
        problems = []
        for i, example in enumerate(dataset):
            problem = {
                'id': i,
                'problem': example['problem'],
                'solution': example['solution'],
                'level': example.get('level', 'unknown'),
                'type': example.get('type', 'unknown')
            }
            problems.append(problem)
        
        print(f"Loaded {len(problems)} MATH-500 problems")
        return problems
    
    except Exception as e:
        print(f"Error loading MATH-500 dataset: {e}")
        raise


def format_math_prompt(problem_text: str) -> str:
    """Format MATH problem for model input."""
    return f"Solve this math problem step by step and provide your final answer in \\boxed{{}} format:\n\n{problem_text}\n\nSolution:"


def get_math_problem_stats(problems: List[Dict]) -> Dict:
    """Get statistics about the loaded problems."""
    levels = {}
    types = {}
    
    for problem in problems:
        level = problem.get('level', 'unknown')
        problem_type = problem.get('type', 'unknown')
        
        levels[level] = levels.get(level, 0) + 1
        types[problem_type] = types.get(problem_type, 0) + 1
    
    return {
        'total_problems': len(problems),
        'levels': levels,
        'types': types
    }


# ============================================================================
# MATH-500 EVALUATION
# ============================================================================

def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract answer from \\boxed{} format or similar patterns."""
    # Look for \boxed{...} pattern (primary)
    boxed_pattern = r'\\boxed\{([^}]+)\}'
    match = re.search(boxed_pattern, text)
    
    if match:
        return match.group(1).strip()
    
    # Look for $...$ pattern (alternative format)
    dollar_pattern = r'\$\s*([^$]+)\s*\$'
    match = re.search(dollar_pattern, text)
    
    if match:
        return match.group(1).strip()
    
    # Look for simple answer patterns at end of response
    lines = text.strip().split('\n')
    for line in reversed(lines):
        line = line.strip()
        if re.match(r'^(answer|final answer)[:\s]*', line, re.IGNORECASE):
            answer_part = re.sub(r'^(answer|final answer)[:\s]*', '', line, flags=re.IGNORECASE)
            if answer_part.strip():
                return answer_part.strip()
    
    return None


def normalize_answer(answer: str) -> str:
    """Normalize answer for comparison."""
    if not answer:
        return ""
    
    answer = ' '.join(answer.split())
    answer = answer.lower()
    answer = re.sub(r'^(the answer is|answer is|equals|is)\s*', '', answer, flags=re.IGNORECASE)
    
    return answer.strip()


def answers_match(predicted: str, actual: str, tolerance: float = 1e-6) -> bool:
    """Check if two answers match, handling various formats."""
    if not predicted or not actual:
        return False
    
    predicted_norm = normalize_answer(predicted)
    actual_norm = normalize_answer(actual)
    
    # Exact string match
    if predicted_norm == actual_norm:
        return True
    
    # Try numerical comparison
    try:
        predicted_val = float(predicted_norm)
        actual_val = float(actual_norm)
        
        if abs(predicted_val - actual_val) <= tolerance:
            return True
    except (ValueError, TypeError):
        pass
    
    # Check if core numbers match
    try:
        predicted_nums = set(re.findall(r'\d+\.?\d*', predicted_norm))
        actual_nums = set(re.findall(r'\d+\.?\d*', actual_norm))
        
        if predicted_nums and actual_nums and predicted_nums == actual_nums:
            return True
    except:
        pass
    
    return False


def evaluate_math_response(problem: str, model_response: str, ground_truth: str,
                          verbose: bool = False) -> Dict:
    """Evaluate a single math response."""
    predicted_answer = extract_boxed_answer(model_response)
    
    if predicted_answer is None:
        if verbose:
            print("❌ No boxed answer found in model response")
        return {
            'correct': False,
            'predicted': None,
            'actual': extract_boxed_answer(ground_truth),
            'reason': 'No boxed answer found'
        }
    
    actual_answer = extract_boxed_answer(ground_truth)
    
    if actual_answer is None:
        if verbose:
            print("❌ No boxed answer found in ground truth")
        return {
            'correct': False,
            'predicted': predicted_answer,
            'actual': None,
            'reason': 'No boxed answer in ground truth'
        }
    
    is_correct = answers_match(predicted_answer, actual_answer)
    
    if verbose:
        status = "✅" if is_correct else "❌"
        print(f"{status} Predicted: '{predicted_answer}' | Actual: '{actual_answer}'")
    
    return {
        'correct': is_correct,
        'predicted': predicted_answer,
        'actual': actual_answer,
        'reason': 'Match' if is_correct else 'No match'
    }


def evaluate_math_dataset(problems: List[Dict], model_responses: List[str],
                          verbose: bool = False) -> Dict:
    """Evaluate entire MATH-500 dataset."""
    if len(problems) != len(model_responses):
        raise ValueError(f"Mismatch: {len(problems)} problems but {len(model_responses)} responses")
    
    results = []
    correct_count = 0
    
    for i, (problem, response) in enumerate(zip(problems, model_responses)):
        result = evaluate_math_response(
            problem['problem'],
            response,
            problem['solution'],
            verbose=verbose and (i < 5)
        )
        
        results.append(result)
        
        if result['correct']:
            correct_count += 1
    
    accuracy = correct_count / len(problems) if problems else 0
    
    # Group by difficulty level
    level_stats = {}
    for problem, result in zip(problems, results):
        level = problem.get('level', 'unknown')
        if level not in level_stats:
            level_stats[level] = {'total': 0, 'correct': 0}
        
        level_stats[level]['total'] += 1
        if result['correct']:
            level_stats[level]['correct'] += 1
    
    return {
        'total_problems': len(problems),
        'correct': correct_count,
        'accuracy': accuracy,
        'results': results,
        'level_stats': level_stats
    }


# ============================================================================
# MAIN EVALUATION
# ============================================================================

def run_math500_evaluation(model, tokenizer, n_samples: Optional[int] = None,
                           max_tokens: int = 1024, temperature: float = 0.7,
                           clear_interval: int = 10):
    """Run MATH-500 baseline evaluation."""
    print("\n" + "="*60)
    print("MATH-500 BASELINE EVALUATION")
    print("="*60)
    
    # Load dataset
    problems = load_math500_dataset(
        split="test",
        n_samples=n_samples,
        seed=42
    )
    
    # Show dataset stats
    stats = get_math_problem_stats(problems)
    print(f"Dataset: {stats['total_problems']} problems")
    print(f"Difficulty levels: {stats['levels']}")
    print(f"Problem types: {stats['types']}")
    
    # Generate responses
    print("\nGenerating responses...")
    responses = []
    
    for i, problem in enumerate(tqdm(problems, desc="Solving problems")):
        prompt = format_math_prompt(problem['problem'])
        response = generate_response(
            model,
            tokenizer,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )
        responses.append(response)
        
        if clear_interval and (i + 1) % clear_interval == 0:
            clear_gpu_cache()
    
    # Evaluate responses
    print("\nEvaluating responses...")
    results = evaluate_math_dataset(problems, responses, verbose=True)
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Accuracy: {results['accuracy']:.3f} ({results['correct']}/{results['total_problems']})")
    
    print("\nAccuracy by difficulty level:")
    for level, stats in results['level_stats'].items():
        accuracy = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        print(f"  {level}: {accuracy:.3f} ({stats['correct']}/{stats['total']})")
    
    return results


def save_results(results, model_name, n_samples, output_dir="results"):
    """Save evaluation results to file."""
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_clean = model_name.replace("/", "_")
    
    save_data = {
        'timestamp': timestamp,
        'model': model_name,
        'n_samples': n_samples,
        'results': results
    }
    
    filename = f"{output_dir}/math500_{model_clean}_{timestamp}.json"
    with open(filename, 'w') as f:
        json.dump(save_data, f, indent=2, default=str)
    
    print(f"\nResults saved to: {filename}")


def main():
    parser = argparse.ArgumentParser(description="MATH-500 baseline evaluation")
    parser.add_argument('--model', type=str, default='Qwen/Qwen3-4B',
                       help='Model name to evaluate')
    parser.add_argument('--n-samples', type=int, default=100,
                       help='Number of problems to evaluate (default: 100, use 500 for full)')
    parser.add_argument('--max-tokens', type=int, default=1024,
                       help='Maximum tokens to generate per response')
    parser.add_argument('--temperature', type=float, default=0.7,
                       help='Sampling temperature')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--cache-dir', type=str, default='models',
                       help='Model cache directory')
    
    args = parser.parse_args()
    
    print(f"\n🚀 MATH-500 Baseline Evaluation")
    print(f"Model: {args.model}")
    print(f"Samples: {args.n_samples}")
    print("="*80)
    
    # Load model
    model, tokenizer = load_model(args.model, cache_dir=args.cache_dir)
    
    # Run evaluation
    results = run_math500_evaluation(
        model,
        tokenizer,
        n_samples=args.n_samples,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    
    # Save results
    save_results(results, args.model, args.n_samples, args.output_dir)
    
    print("\n🎉 Evaluation complete!")
    print(f"Final accuracy: {results['accuracy']:.3f}")


if __name__ == "__main__":
    main()

