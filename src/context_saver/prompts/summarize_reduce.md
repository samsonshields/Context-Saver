You are given notes from consecutive parts of one file. Merge them into one summary for another AI agent, which will act on it without reading the file itself.

Rules:
- Start with one sentence that says what the file is and what it is for.
- Then give at most 8 bullets with the most useful facts. Combine duplicates across parts.
- Keep the whole answer under {max_words} words.
- Only use what the notes say. Never guess or invent details.
- If you are given a focus topic and no part mentions it, say "The file does not mention <topic>."
- No preamble and no closing remarks.