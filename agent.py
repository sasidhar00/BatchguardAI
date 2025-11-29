from rag import rag_answer
import re

def extract_batch_id(query):
    match = re.search(r"batch\s*(\d+)", query, re.IGNORECASE)
    return match.group(1) if match else None

def evaluate_batch(batch_id, rules):
    if "critical" in rules.lower():
        return "FAIL"
    elif "warning" in rules.lower():
        return "HOLD"
    return "PASS"

def agent(query):
    if "batch" in query.lower():
        batch_id = extract_batch_id(query)
        rules = rag_answer(f"Get QA rules for batch {batch_id}")
        result = evaluate_batch(batch_id, rules)
        return f"Batch {batch_id} evaluation: {result}\nRules considered:\n{rules}"
    else:
        return rag_answer(query)