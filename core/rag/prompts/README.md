# Prompts

All prompt text lives in this folder. The Python code only loads the files
(`prompt_loader.py`), so a prompt can be changed without touching any code.

| File | Used for |
|---|---|
| `system.md` | System prompt: the rules the model must follow |
| `user_template.md` | Template of the user message. `{context}` is replaced by the ads and `{question}` by the user question |

## What `system.md` tells the model

1. Use only facts from the given ads. No outside knowledge, no guessing.
2. Write the ad id in square brackets after every claim, for example `[job_hst_0001]`.
3. If the ads do not contain the answer, set `enough_info` to false and say what is missing.
4. If the ads answer only a part of the question, answer that part and say what is missing.
5. Answer in the language of the question (Persian or English).
6. Keep the answer short.
7. Copy company names, job titles and numbers exactly as written in the ads.
8. Use square brackets only for ad ids (the pipeline checks every `[id]` in the answer text).

The model must return one JSON object:
S
```json
{"enough_info": true, "answer": "text with [ad id] citations", "cited_ids": ["ad id"]}
```

## Rules for editing
S
- Do not rename or remove `enough_info`, `answer` or `cited_ids`. `pipeline.py` reads exactly these keys.
- Keep `{context}` and `{question}` in `user_template.md`.
- After any change, run `python -m core.rag.run_samples` and check that citations are still `OK`
  and that the question without an answer in the ads still gives `insufficient_info`.

## Version notes

- v1: first version (rules 1 to 6).
- v2: added rule 7 after a test where the model misspelled a company name.