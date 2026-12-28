# How the test questions were written

Each line of a questions file is one JSON object:

    {"id": "skl-01", "q": "...", "type": "lookup|how|why|compare|multi|unanswerable",
     "gold": ["section id", ...], "answer": "...", "must_have": ["short fact", ...], "source": "scikit-learn"}

- **Ask like a person at work**, not like the docs. Don't reuse the section's title or its distinctive phrases. Describe the
  symptom or the goal: "my model file won't load on the server", not "scikit-learn version compatibility of pickles".
  Name the library in about half the questions, as people do; the rest must still be clear on their own.
- **gold** lists every section that alone gives most of the answer (usually 1-3), using ids from corpus/sections.jsonl.
  Search the whole corpus for other sections that answer it, including in the other sources, and add them.
  For type "multi", the answer needs two sections together: list both, and nothing else.
- **answer** is 1-3 sentences, taken only from the gold sections. **must_have** is 1-3 short facts a correct answer must state.
- **unanswerable**: sounds like it belongs here, but no section in the corpus answers it. gold is [], and answer says what is missing.
  Search hard before calling something unanswerable. Avoid silly ones: the near misses are the useful tests.
- No question may depend on having seen a page ("in the example above", "the second option").
- Mix of difficulty: about a third easy, a third needing the right section among similar ones, a third hard to search for.
