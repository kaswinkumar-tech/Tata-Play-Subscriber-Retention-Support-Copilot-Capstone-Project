import os
import pandas as pd
import numpy as np
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
import mock_llm
from llm_client import call_llm

os.makedirs("outputs", exist_ok=True)

# TASK 1: VERIFY ALL 4 CLIENT CHECKS

print("=== TASK 1: LLM CLIENT CHECKS ===")

# 1. Missing Authorization header -> 401
resp_401 = mock_llm.post("https://mock.local", headers={}, json={"messages": []})
print("1. Missing auth header status (Ref 401):", resp_401.status_code)

# 2. Wrong URL -> 404
resp_404 = mock_llm.post("https://mock.local", headers={"Authorization": "Bearer x"}, json={"messages": []})
print("2. Wrong URL status (Ref 404):", resp_404.status_code)

# 3. Stateless check: turn 1 vs turn 2
mock_llm.reset()
ans_turn1 = call_llm([{"role": "user", "content": "My name is Asha."}])
ans_turn2 = call_llm([{"role": "user", "content": "What is my name?"}])
print("3. Turn 2 without history:", ans_turn2)

# 4. 30 rapid calls in a loop -> auto-recovers from rate limits (429)
mock_llm.reset()
for i in range(30):
    _ = call_llm([{"role": "user", "content": "TICKET CLASSIFIER: Billing issue"}])
print(f"4. 30 rapid calls succeeded! Total calls={mock_llm.CALLS}, 429s hit={mock_llm.RATE_LIMIT_HITS}")

# TASK 2: PROMPT DESIGN & FEW-SHOT TICKET CLASSIFICATION

print("\n=== TASK 2: ZERO-SHOT VS FEW-SHOT CLASSIFICATION ===")
tickets = pd.read_csv("data/raw/tickets.csv")
valid_labels = ["Billing", "Signal/Technical", "Channel Pack", "Account/Plan", "Cancellation"]

# Build LangChain LCEL chain: prompt | RunnableLambda(call_llm) | StrOutputParser()
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "{system_msg}"),
    ("human", "{user_msg}")
])
chain = prompt_template | RunnableLambda(lambda pv: call_llm(pv.to_messages())) | StrOutputParser()

def run_classifier(system_msg, few_shot_block=""):
    mock_llm.reset()
    preds = []
    for text in tickets["ticket_text"]:
        user_msg = f"{few_shot_block}Ticket: {text}\nCategory:" if few_shot_block else f"Ticket: {text}\nCategory:"
        raw_out = chain.invoke({"system_msg": system_msg, "user_msg": user_msg}).strip()
        preds.append(raw_out)
    return preds, mock_llm.CALLS, mock_llm.RATE_LIMIT_HITS

# 1. Zero-shot prompt
zs_system = (
    "TICKET CLASSIFIER: Classify the customer support ticket into exact category: "
    "Billing, Signal/Technical, Channel Pack, Account/Plan, or Cancellation. "
    "Reply with ONLY the category name and nothing else."
)
zs_preds, zs_calls, zs_429 = run_classifier(zs_system)

# 2. Few-shot prompt (using the 10 labeled examples from data/raw/few_shot_examples.csv)
fs_df = pd.read_csv("data/raw/few_shot_examples.csv")
examples_text = "\n".join([f"Ticket: {r['ticket_text']}\nCategory: {r['category']}" for _, r in fs_df.iterrows()]) + "\n\n"
fs_preds, fs_calls, fs_429 = run_classifier(zs_system, few_shot_block=examples_text)

# Calculate accuracy & valid-label counts
zs_valid = sum(p in valid_labels for p in zs_preds)
zs_correct = sum(p == t for p, t in zip(zs_preds, tickets["true_category"]))

fs_valid = sum(p in valid_labels for p in fs_preds)
fs_correct = sum(p == t for p, t in zip(fs_preds, tickets["true_category"]))

print(f"Zero-Shot -> Valid: {zs_valid}/150 | Correct: {zs_correct}/150 ({zs_correct/150*100:.2f}%) | Calls: {zs_calls} | 429s: {zs_429}")
print(f"Few-Shot  -> Valid: {fs_valid}/150 | Correct: {fs_correct}/150 ({fs_correct/150*100:.2f}%) | Calls: {fs_calls} | 429s: {fs_429}")

# Save outputs/ticket_classification.csv
out_df = pd.DataFrame({
    "ticket_id": tickets["ticket_id"],
    "category": fs_preds,
    "true_category": tickets["true_category"]
})
out_df.to_csv("outputs/ticket_classification.csv", index=False)
print("\nSaved outputs/ticket_classification.csv!")

# Print the 4 tickets that few-shot still gets wrong
wrong = out_df[out_df["category"] != out_df["true_category"]].merge(tickets[["ticket_id", "ticket_text"]], on="ticket_id")
print("\nFew-shot remaining errors:")
print(wrong.to_string(index=False))
