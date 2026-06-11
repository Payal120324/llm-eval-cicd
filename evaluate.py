import json
import time

from llm_app import get_answer
from evaluator import similarity_score


# =========================
# LOAD DATASET
# =========================

with open(
    "data/golden_dataset_100.json",
    "r",
    encoding="utf-8"
) as file:
    dataset = json.load(file)

# Uncomment for testing only
# dataset = dataset[:5]


# =========================
# VARIABLES
# =========================

scores = []
latencies = []
correct_answers = 0

question_results = []


# =========================
# EVALUATION LOOP
# =========================

for index, item in enumerate(dataset, start=1):

    question = item["question"]
    expected = item["expected_answer"]

    print("\n" + "=" * 60)
    print(f"[{index}/{len(dataset)}]")
    print("=" * 60)

    print("Question:")
    print(question)

    print("\nExpected Answer:")
    print(expected)

    start_time = time.time()

    generated = get_answer(question)

    latency = time.time() - start_time

    print("\nGenerated Answer:")
    print(generated)

    score = similarity_score(
        expected,
        generated
    )

    # More forgiving threshold
    is_correct = score >= 0.55

    if is_correct:
        correct_answers += 1

    scores.append(score)
    latencies.append(latency)

    question_results.append(
        {
            "question": question,
            "expected_answer": expected,
            "generated_answer": generated,
            "similarity_score": round(score, 3),
            "latency": round(latency, 3),
            "correct": is_correct
        }
    )

    print("\nSimilarity Score:",
          round(score, 3))

    print("Latency:",
          round(latency, 2),
          "seconds")

    print("Correct:",
          is_correct)


# =========================
# METRICS
# =========================

average_similarity = (
    sum(scores) / len(scores)
)

average_latency = (
    sum(latencies) / len(latencies)
)

accuracy = (
    correct_answers / len(dataset)
) * 100


# =========================
# PASS / FAIL
# =========================

status = "PASS"

if accuracy < 50:
    status = "FAIL"


# =========================
# REPORT
# =========================

report = {
    "questions_tested": len(dataset),
    "accuracy": round(accuracy, 2),
    "average_similarity": round(
        average_similarity,
        3
    ),
    "average_latency": round(
        average_latency,
        3
    ),
    "status": status
}


# =========================
# SAVE SUMMARY REPORT
# =========================

with open(
    "reports/latest_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


# =========================
# SAVE QUESTION RESULTS
# =========================

with open(
    "reports/question_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        question_results,
        file,
        indent=4
    )


# =========================
# DISPLAY REPORT
# =========================

print("\n")
print("=" * 60)
print("FINAL REPORT")
print("=" * 60)

print(
    json.dumps(
        report,
        indent=4
    )
)



if status == "FAIL":
    raise Exception(
        f"Evaluation Failed. Accuracy: {accuracy:.2f}%"
    )