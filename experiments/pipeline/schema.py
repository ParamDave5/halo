"""Row schema shared by every source (plan 4.2, Appendix A)."""
from datasets import Features, Image, Value

# Open decision (plan Section 9): one fixed level for sampling, training and evaluation. 0.9 is the template default.
REASONING_EFFORT = "0.9"

# Target categories from plan 4.5, step 2.
TASK_TYPES = {"depth", "multiview", "relative_position", "perspective", "motion", "counting",
              "block_counting", "facing", "replay"}

PART = {"type": Value("string"), "text": Value("string")}   # an image part is {"type": "image", "text": None}
FEATURES = Features({
    "id": Value("string"),               # "<source>:<source_row_id>:<question_index>"
    "messages": [{"role": Value("string"), "content": [PART], "reasoning_content": Value("string")}],
    "images": [Image()],                 # ordered; one per {"type": "image"} placeholder; [] for text replay
    "options": [Value("string")],        # option texts in display order; [] if not multiple choice
    "answer": Value("string"),           # normalized: "A", "7", "Yes", "toward the camera"
    "answer_type": Value("string"),      # letter | integer | bool | word
    "reward_fn": Value("string"),        # exact_match | count | relative_error | none (replay)
    "task_type": Value("string"),
    "source": Value("string"),
    "source_revision": Value("string"),
    "source_row_id": Value("string"),
    "license": Value("string"),
    "group_id": Value("string"),         # scene or image group, for splitting and dedup
    "split": Value("string"),            # train | dev | test | dpo_pool; "" until plan 4.5 assigns it
    "reasoning_effort": Value("string"),
})


def make_row(*, source, source_row_id, question_index, question, images, options, answer, answer_type,
             reward_fn, task_type, source_revision, license, group_id):
    """Build one converted row. The assistant turn holds only `Answer: <answer>` until plan 4.6 fills it."""
    if task_type not in TASK_TYPES:
        raise ValueError(f"unknown task_type {task_type!r}")
    user_parts = [{"type": "image", "text": None} for _ in images] + [{"type": "text", "text": question}]
    return {
        "id": f"{source}:{source_row_id}:{question_index}",
        "messages": [
            {"role": "user", "content": user_parts, "reasoning_content": None},
            # Replay rows are not scored, so their assistant turn stays empty until plan 4.6 fills it.
            {"role": "assistant", "content": [{"type": "text", "text": "" if reward_fn == "none" else f"Answer: {answer}"}],
             "reasoning_content": None},
        ],
        "images": [{"bytes": b, "path": None} for b in images],
        "options": options, "answer": answer, "answer_type": answer_type, "reward_fn": reward_fn,
        "task_type": task_type, "source": source, "source_revision": source_revision,
        "source_row_id": source_row_id, "license": license, "group_id": group_id, "split": "",
        "reasoning_effort": REASONING_EFFORT,
    }
