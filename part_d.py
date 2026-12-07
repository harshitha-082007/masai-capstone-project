
# ============================================================
# PART D - TASK 2: TICKET CLASSIFICATION
# ============================================================

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from llm_client import call_llm


LABELS = ["billing", "signal", "plan_change", "cancellation"]


def find_column(df, candidates):
    """Find a column using likely column names."""
    for candidate in candidates:
        for col in df.columns:
            if col.lower().strip() == candidate:
                return col

    for candidate in candidates:
        for col in df.columns:
            if candidate in col.lower():
                return col

    return None


def normalize_label(value):
    """Convert a category value into an allowed classification label."""
    value = str(value).strip().lower().replace(" ", "_")

    mapping = {
        "billing_issue": "billing",
        "signal_issue": "signal",
        "plan_change_request": "plan_change",
        "cancellation_request": "cancellation"
    }

    value = mapping.get(value, value)
    return value if value in LABELS else None


def llm_function(prompt_value):
    """Convert LangChain messages and send them to the LLM client."""
    messages = []

    for message in prompt_value.to_messages():
        role = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }[message.type]

        messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(messages, temperature=0.0, max_tokens=100)


def load_examples():
    """Load 13 labelled examples for few-shot classification."""
    examples = pd.read_csv("data/raw/few_shot_examples.csv")

    text_col = find_column(
        examples, ["ticket_text", "ticket", "text", "description"]
    )
    label_col = find_column(
        examples, ["label", "category", "true_category"]
    )

    if text_col is None or label_col is None:
        raise ValueError(
            "Could not identify ticket text and label columns "
            "in few_shot_examples.csv"
        )

    selected = []

    for _, row in examples.iterrows():
        label = normalize_label(row[label_col])
        text = str(row[text_col]).strip()

        if label and text and text.lower() != "nan":
            selected.append((text, label))

        if len(selected) == 13:
            break

    if len(selected) != 13:
        raise ValueError("Expected 13 valid few-shot examples.")

    return selected


def run_task2():
    """Run weak, zero-shot and few-shot ticket classification."""

    tickets = pd.read_csv("data/raw/tickets.csv")

    id_col = find_column(
        tickets, ["ticket_id", "id"]
    )
    text_col = find_column(
        tickets, ["ticket_text", "description", "message", "text", "ticket"]
    )
    label_col = find_column(
        tickets, ["true_category", "category", "label", "ticket_category"]
    )

    if text_col is None or label_col is None:
        raise ValueError(
            f"Could not identify ticket columns. Found: {tickets.columns.tolist()}"
        )

    if id_col is None:
        tickets["ticket_id"] = range(1, len(tickets) + 1)
        id_col = "ticket_id"

    tickets[text_col] = tickets[text_col].fillna("").astype(str)

    # Remove four unreadable tickets.
    tickets = tickets[
        tickets[text_col].str.strip() != "..."
    ].copy()

    tickets["true_category"] = tickets[label_col].apply(normalize_label)
    tickets = tickets[tickets["true_category"].notna()].copy()

    print("Readable tickets:", len(tickets))

    examples = load_examples()

    few_shot_text = "\n\n".join(
        f"Ticket: {text}\nLabel: {label}"
        for text, label in examples
    )

    weak_system = "TICKET CLASSIFIER. Classify the ticket."

    strong_system = """
TICKET CLASSIFIER

You are a customer support ticket classification assistant.
Classify the customer's ticket into exactly one of these labels:
billing, signal, plan_change, cancellation.

Return only the label.
Do not explain your answer.
Do not invent any other labels.
"""

    few_system = strong_system + "\n\nExamples:\n" + few_shot_text

    prompts = {
        "weak": weak_system,
        "zero_shot": strong_system,
        "few_shot": few_system
    }

    results = tickets[[id_col, "true_category"]].copy()
    summaries = {}

    for name, system_text in prompts.items():

        print(f"\nRunning {name} classification...")

        mock_llm.reset()

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_text),
            ("human", "{ticket}")
        ])

        chain = prompt | llm_function | StrOutputParser()

        predictions = []

        for ticket in tickets[text_col]:
            try:
                prediction = chain.invoke({"ticket": ticket})
                predictions.append(str(prediction).strip().lower())
            except Exception as error:
                print("Classification error:", error)
                predictions.append("error")

        results[name] = predictions

        valid = results[name].isin(LABELS).sum()
        correct = (
            results[name] == results["true_category"]
        ).sum()

        recovered = mock_llm._state["calls"] - len(tickets)

        accuracy = correct / len(tickets) * 100

        summaries[name] = {
            "valid": int(valid),
            "correct": int(correct),
            "accuracy": round(accuracy, 2),
            "recovered_429": recovered
        }

        print("Valid labels:", valid)
        print("Correct predictions:", correct)
        print("Accuracy:", round(accuracy, 2), "%")
        print("Recovered rate limits:", recovered)

    results = results.rename(columns={id_col: "ticket_id"})

    results.to_csv(
        "outputs/ticket_classification.csv",
        index=False
    )

    print("\nCLASSIFICATION SUMMARY")
    print(pd.DataFrame(summaries).T)

    wrong = results[
        results["few_shot"] != results["true_category"]
    ]

    print("\nFEW-SHOT INCORRECT PREDICTIONS")
    print(wrong.head(4).to_string(index=False))

    print("\nANALYSIS")
    print(
        "The incorrect predictions can occur when a ticket mentions "
        "two different customer intents, making classification ambiguous."
    )
    print(
        "A possible improvement is to use intent priority rules or "
        "a multi-label classification approach for tickets containing "
        "multiple issues."
    )

    print("\nCHAIN-OF-THOUGHT")
    print(
        "Chain-of-thought prompting is not necessary for this task "
        "because the required output is one classification label."
    )
    print(
        "A clear classification instruction and representative examples "
        "are sufficient for this relatively simple task."
    )

    print("\nSaved: outputs/ticket_classification.csv")


if __name__ == "__main__":
    run_task2()
# =========================
# TASK 3: PYDANTIC EXTRACTION
# =========================

import json
from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser


class TicketRecord(BaseModel):
    """Structured information extracted from a support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_task3():
    """Extract and validate structured information from all tickets."""
    print("\nTASK 3: PYDANTIC STRUCTURED EXTRACTION")

    # Demonstrate Pydantic validation
    sample = TicketRecord(
        subscriber_id="S001",
        category="billing",
        urgency="3",
        wants_refund=True
    )
    print("String urgency converted to:", sample.urgency)

    for bad_data in [
        {"category": "billing", "urgency": 9, "wants_refund": False},
        {"category": "refund", "urgency": 3, "wants_refund": False}
    ]:
        try:
            TicketRecord(**bad_data)
        except ValidationError as error:
            for item in error.errors():
                print("Validation error:", item["loc"], item["type"])

    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR. Extract the required fields from the ticket. "
            "Use category billing, signal, plan_change, cancellation, or other. "
            "{format_instructions}"
        ),
        ("human", "{ticket}")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | (lambda value: call_llm([
        {
            "role": {"system": "system", "human": "user", "ai": "assistant"}[m.type],
            "content": m.content
        }
        for m in value.to_messages()
    ])) | parser

    tickets = pd.read_csv("data/raw/tickets.csv")
    mock_llm.reset()

    output_path = "outputs/ticket_extractions.jsonl"
    results = []
    recovered_429 = 0

    for _, row in tickets.iterrows():
        ticket_id = str(row["ticket_id"])
        ticket_text = str(row["ticket_text"])

        status = "manual_review"
        record = None
        attempts = 0
        messages = None

        for attempt in range(3):
            attempts += 1
            try:
                if attempt == 0:
                    result = chain.invoke({"ticket": ticket_text})
                else:
                    # Retry with the validation error included
                    messages.extend([
                        {"role": "assistant", "content": bad_reply},
                        {
                            "role": "user",
                            "content": "VALIDATION ERROR: " + error_text
                        }
                    ])
                    reply = call_llm(messages)
                    record = TicketRecord.model_validate_json(reply)

                if attempt == 0:
                    # Recreate the conversation for retry if validation fails
                    pass

                status = "valid"
                break

            except Exception as error:
                bad_reply = locals().get("reply", "")
                error_text = str(error)

                if attempt == 0:
                    messages = [
                        {
                            "role": "system",
                            "content": "TICKET EXTRACTOR. Extract the required fields. "
                            + parser.get_format_instructions()
                        },
                        {"role": "user", "content": ticket_text}
                    ]
                    bad_reply = call_llm(messages)

                record = None

        results.append({
            "ticket_id": ticket_id,
            "status": status,
            "attempts": attempts,
            "record": record.model_dump() if record else None
        })

    with open(output_path, "w", encoding="utf-8") as file:
        for item in results:
            file.write(json.dumps(item) + "\n")

    valid = [item for item in results if item["status"] == "valid"]
    manual = [item for item in results if item["status"] == "manual_review"]

    print("\nEXTRACTION SUMMARY")
    print("Total tickets:", len(results))
    print("Valid:", len(valid))
    print("Manual review:", len(manual))
    print("Saved:", output_path)


if __name__ == "__main__":
    run_task3()