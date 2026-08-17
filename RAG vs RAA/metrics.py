"""
metrics.py

Performance, token usage, memory usage and cost monitoring.
"""

import functools
import os
import time

import psutil
import tiktoken


# Process


process = psutil.Process(os.getpid())

USD_TO_INR = 96.53


# GPT-5 Pricing (per 1M tokens)


INPUT_PRICE = 0.05
OUTPUT_PRICE = 0.40


# Tokenizer


try:
    encoding = tiktoken.encoding_for_model("gpt-5")
except Exception:
    encoding = tiktoken.get_encoding("cl100k_base")



# Token Counter


def count_tokens(text: str) -> int:
    return len(encoding.encode(str(text))) if text else 0



# Metrics Decorator


def monitor(mode="RAG"):

    def decorator(func):

        @functools.wraps(func)
        def wrapper(*args, **kwargs):

            start = time.perf_counter()

            mem_before = process.memory_info().rss / 1024 ** 2

            prompt = args[1] if len(args) > 1 else kwargs.get("query", "")

            input_tokens = count_tokens(prompt)

            result = func(*args, **kwargs)

            mem_after = process.memory_info().rss / 1024 ** 2

            end = time.perf_counter()

            output = result["answer"]

            output_tokens = count_tokens(output)

            total_tokens = input_tokens + output_tokens

            input_cost = input_tokens * INPUT_PRICE / 1_000_000

            output_cost = output_tokens * OUTPUT_PRICE / 1_000_000

            total_cost = input_cost + output_cost

            existing_metrics = result.get("metrics", {})

            metrics = {

                "mode": mode,

                "execution_time": round(end - start, 3),

                "memory_before": round(mem_before, 2),

                "memory_after": round(mem_after, 2),

                "memory_used": round(mem_after - mem_before, 2),

                "input_tokens": input_tokens,

                "output_tokens": output_tokens,

                "total_tokens": total_tokens,

                "input_cost": round(input_cost, 8),

                "output_cost": round(output_cost, 8),

                "total_cost": round(total_cost, 8),

                "tool_calls": existing_metrics.get("tool_calls", 0)

            }

            result["metrics"] = metrics

            return result

        return wrapper

    return decorator



# Pretty Print (Single Pipeline)


def print_metrics(metrics):

    print("\n" + "=" * 70)
    print(f"{metrics['mode']} PIPELINE METRICS")
    print("=" * 70)

    print(f"Execution Time : {metrics['execution_time']} sec")

    print("\nMemory")
    print("-" * 70)
    print(f"Before         : {metrics['memory_before']} MB")
    print(f"After          : {metrics['memory_after']} MB")
    print(f"Used           : {metrics['memory_used']:+.2f} MB")

    print("\nToken Usage")
    print("-" * 70)
    print(f"Input Tokens   : {metrics['input_tokens']:,}")
    print(f"Output Tokens  : {metrics['output_tokens']:,}")
    print(f"Total Tokens   : {metrics['total_tokens']:,}")

    print("\nCost")
    print("-" * 70)
    print(f"Input Cost     : ${metrics['input_cost']:.8f} (₹{metrics['input_cost'] * USD_TO_INR:.4f})")
    print(f"Output Cost    : ${metrics['output_cost']:.8f} (₹{metrics['output_cost'] * USD_TO_INR:.4f})")
    print(f"Total Cost     : ${metrics['total_cost']:.8f} (₹{metrics['total_cost'] * USD_TO_INR:.4f})")

    print(f"\nTool Calls     : {metrics['tool_calls']}")

    print("=" * 70)



# Comparison Table


def compare_metrics(rag_metrics, raa_metrics):

    from tabulate import tabulate

    USD_TO_INR = 96.53

    table = [

        ["Execution Time (s)",
         rag_metrics["execution_time"],
         raa_metrics["execution_time"]],

        ["Memory Used (MB)",
         rag_metrics["memory_used"],
         raa_metrics["memory_used"]],

        ["Input Tokens",
         rag_metrics["input_tokens"],
         raa_metrics["input_tokens"]],

        ["Output Tokens",
         rag_metrics["output_tokens"],
         raa_metrics["output_tokens"]],

        ["Total Tokens",
         rag_metrics["total_tokens"],
         raa_metrics["total_tokens"]],

        ["Cost (INR)",
         rag_metrics["total_cost"] * USD_TO_INR,
         raa_metrics["total_cost"] * USD_TO_INR],

        ["Tool Calls",
         rag_metrics["tool_calls"],
         raa_metrics["tool_calls"]]

    ]

    print("\n")
    print("=" * 80)
    print("               RAG vs RAA COMPARISON")
    print("=" * 80)

    print(
        tabulate(
            table,
            headers=["Metric", "RAG", "RAA"],
            tablefmt="grid"
        )
    )