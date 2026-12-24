"""RQ2 method: classify every distinct skill by its name and description with Qwen2.5-32B-Instruct (Section 3.3.2).

The answers of the model are kept in extracted_data/qwen_answers.jsonl, and skills that have an answer are not asked again.
With the answers in this package, the script only rebuilds skill_categories.csv and needs no GPU. To classify from
scratch, delete qwen_answers.jsonl and run on a GPU with at least 70 GB of memory (the paper used an NVIDIA A100 80 GB with
torch 2.11.0 and transformers 5.22.1; also: pip install torch transformers accelerate). Decoding is greedy.

--sample asks for the 100 skills of the manual inspection with the prompt used at that point (four categories, no Other),
and writes sample_of_100_answers.jsonl and sample_of_100_categories.csv; these answers are not part of the package.
Run:  python RQ2/scripts/classify_skills.py [--sample]
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "scripts"))

import pandas as pd  # noqa: E402

from shared_tables import output_folder, read  # noqa: E402

MODEL, REVISION = "Qwen/Qwen2.5-32B-Instruct", "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"
BATCH_SIZE, MAX_NEW_TOKENS = 8, 300
CATEGORIES = {"1.1": "Code Generation", "1.2": "Debug & Analysis", "1.3": "Version Control", "1.4": "Infrastructure", "2.1": "Other"}


def ask_model(skills: pd.DataFrame, prompt: str, answers: Path) -> None:
    """Ask for the category of each skill and append the answers to the file after every batch."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="auto").eval()
    for start in range(0, len(skills), BATCH_SIZE):
        batch = skills.iloc[start:start + BATCH_SIZE]
        prompts = [prompt.replace("SKILL_NAME", str(s.name_)).replace("SKILL_DESCRIPTION", str(s.description)) for s in batch.itertuples()]
        chats = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
        inputs = tokenizer(chats, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None,
                                    repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        with answers.open("a") as file:
            file.writelines(json.dumps({"skill_id": i, "answer": a}, ensure_ascii=False) + "\n" for i, a in zip(batch.skill_id, texts))
        print(f"{start + len(batch)}/{len(skills)} skills")


def parse(answer: str) -> dict:
    """Category and reasoning of one answer; the answer must be JSON and name one category of the taxonomy."""
    label = json.loads(re.search(r"\{.*\}", answer, flags=re.S).group(0))
    category = str(label["sub_category_id"]).strip()
    return {"category_id": category, "category": CATEGORIES[category], "reasoning": label.get("reasoning")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sample", action="store_true", help="classify the 100 skills of the manual inspection with the earlier prompt")
    sample = parser.parse_args().sample
    folder, prompts = output_folder(__file__), Path(__file__).parent / "prompts"
    skills = pd.read_csv(folder / "sample_of_100_skills.csv") if sample else read("skills.csv")
    prompt = (prompts / ("classify_sample_of_100.txt" if sample else "classify_all_skills.txt")).read_text()
    answers = folder / ("sample_of_100_answers.jsonl" if sample else "qwen_answers.jsonl")
    result = folder / ("sample_of_100_categories.csv" if sample else "skill_categories.csv")

    done = set(pd.read_json(answers, lines=True).skill_id) if answers.exists() else set()
    todo = skills[~skills.skill_id.isin(done)].rename(columns={"name": "name_"})
    if len(todo):
        ask_model(todo, prompt, answers)
    given = pd.read_json(answers, lines=True).set_index("skill_id").answer
    labels = skills[["skill_id", "name"]].join(pd.DataFrame([parse(given[i]) for i in skills.skill_id], index=skills.index))
    labels.to_csv(result, index=False)
    print(f"{len(labels)} skills, {len(todo)} asked now -> {result.name}\n{labels.category.value_counts().to_string()}")


if __name__ == "__main__":
    main()
