# The whole project, start to finish

[Back to the README](../README.md) · [Fine-tuning, in detail](fine-tuning.md)

**In short:** I built an assistant that answers data science questions from saved documentation, on a laptop and at no cost. Then I measured it. On 180 new test questions, 139
answers were good (77%). The answers depend on the search: when it misses the right section, the answer is almost never good. I tried several ways to
improve that search. None was clearly better, so the assistant still uses the search chosen in the first test.

On this page: [the problem](#1-the-problem) · [the docs](#2-the-docs) · [the questions](#3-the-questions) · [search](#4-the-search) ·
[answers and marking](#5-the-answers-and-the-marking) · [ML Atlas](#6-adding-ml-atlas) · [planted instructions](#7-planted-instructions) ·
[AI apps](#8-using-it-from-an-ai-app) · [search fixes](#9-trying-to-fix-the-search) · [fine-tuning](#10-fine-tuning-the-search-model) ·
[the final test](#11-the-final-test) · [three comparisons](#12-three-comparisons) · [what worked](#what-worked-and-what-didnt)

## Which number is which

Many numbers in this project look alike. These are the ones most often mixed up:

| Number | What it counts | Which questions |
|---|---|---|
| **139 of 180** | good answers from the assistant: the main result | new questions |
| 136 of 180 | the same answers marked a second time, to compare with three other set-ups | new questions |
| 129 of 150 | right section found by the search, before any answer is written | new questions that have an answer |
| 111 of 134 | right section found by that same search | practice questions |
| 135 of 180 | good answers with a changed search, which is not used | new questions |
| 116 and 113 of 134 | right section found by two changed searches, not used | practice questions |
| 61 of 83 | good answers in the first test, without ML Atlas | the first test, docs only |

**Never compare 61 of 83 with 139 of 180.** The questions are different, and so is the text the assistant could search.

Two words are used in one sense all the way through:

- **Good** is about answers. A good answer is fully correct, or says that the sources don't have the answer when they don't.
- **Found** is about search. The right section is among the five passages the search picks. No answer has been written yet. (Step 4 has one score counted another way, and says so.)

## 1. The problem

Data science tools have a lot of documentation, and it is hard to search when you don't know what a thing is called. A chatbot can answer from memory, but it may be out of date or
make things up, and you can't see where the answer came from.

So this assistant looks things up first. This is called *retrieval-augmented generation* (RAG): find the relevant text, then have a language model (the kind of AI behind
chatbots) answer from that text only. The answer links to its sources, and the model is told to say so when they don't have the answer.

I set two limits. Everything had to run on my laptop (M2 Pro, 16 GB of memory) with free, open models. And I wanted to measure how well it works, not guess from a few good examples.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/how-it-works-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="img/how-it-works-light.svg">
    <img src="img/how-it-works-light.svg" width="640" alt="Three steps. One, done once: the docs, the series and ML Atlas are cut into 3,404 short passages. Two, for every question: a keyword search and a meaning search both run, and the best five passages are kept. Three, for every question: qwen3.5:9b gets the question, the five passages and the rules, and writes an answer with its sources.">
  </picture>
</p>

## 2. The docs

It searches a saved copy, not the live websites:

- the documentation of three tools: scikit-learn 1.10, LightGBM 4.7 and MLflow 3.19;
- my own [13-part series on building a data science pipeline](https://yaksh-patel.github.io/blog/pipeline-sheet/);
- later, [ML Atlas](https://yaksh-patel.github.io/ml-guide/), my guide to the ideas behind machine learning ([step 6](#6-adding-ml-atlas)).

In this project "the docs" means the first two together: 2,359 sections. ML Atlas adds 759, which makes 3,118. A *section* is the text under one heading.

For searching, the text is cut again into 3,404 *passages* of about 220 words, because a model can only read a little at a time. **So sections and passages are different counts of the
same text.** To refresh the text or add a source, see [Update the docs](update-the-docs.md).

## 3. The questions

To measure an assistant you need questions with known answers. Claude, a family of larger AI models made by Anthropic, wrote them from the docs in the words a user would choose. Each came with
the sections that answer it. Some have no answer in the docs, on purpose, to see whether the assistant admits it.

I made several groups at different times. This table has all of them. In brackets: questions with an answer in the sources + questions without one.

| Group | How many | Used for |
|---|---|---|
| **New questions** | 180 (150 + 30) | the main result, once |
| Practice questions | 134, all from the next three rows: the ones with an answer (33 + 67 + 34) | deciding whether a search change reaches the 180 |
| The first test, docs only | 83 (67 + 16) | the earlier scores, kept apart |
| Setting-up questions for the first test | 41 (33 + 8) | choosing the settings |
| Questions about ML Atlas | 39 (34 + 5) | deciding whether to add ML Atlas |
| Agent tasks | 14 (14 + 0) | comparing the agent with one plain search |
| Planted texts, not questions | 48, and 30 for tuning, and 16 by a writer who had read the defence | testing the defences |
| Training questions | 3,347, and 362 for tuning | fine-tuning the search model |

**Who wrote them.** The local 9B model wrote the training questions. Claude wrote the other questions, and AI agents wrote the planted texts.

**Where the 134 practice questions come from:** 33 setting-up questions + 67 from the first test + 34 about ML Atlas = 134. They are the
ones in those three groups that have an answer. The other 29 have none, so there is no right section for a search to find.

**What overlaps and what doesn't.** The 134 are the one group made of other groups' questions. The planted texts also borrow questions: 82 of the 94
sit in passages that answer a setting-up or first-test question. The 180 new questions and the training questions are in no other group.

**Why so many groups?** If you choose settings with some questions and then report the score on the same ones, the score flatters you. So one group is for choosing and another for the
final score. "Once" in the table means that nothing was chosen, changed and tried again on
those questions. The 180 were the last test questions to be written, and they were locked before any search was run on them.

**No person has checked the questions or the marks.** Claude models wrote the test questions, checked them and marked the answers. Read
every score here with that in mind. [How it was tested](testing.md#how-the-test-sets-were-made) has the steps and the limits.

## 4. The search

There are two common ways to search text. A *keyword search* looks for the same words. A *meaning search* uses a small model that turns each text into a list of numbers, so that
texts with a similar meaning end up close together.

I tried both, alone and combined, with a few ways of cutting the text, and with a *reranker* (a second model that sorts the results again). I made the final choice on the 41 setting-up questions only. These
are the results on the first test:

- **Both searches combined beat keywords alone,** by 13 points, on the 67 questions with an answer. (This score counts the right section within the first 1,000 words
  of results, not the first five passages.) Against the meaning search alone there was no clear difference. The combination is what the assistant uses.
- **How the text was cut made no clear difference,** so I kept a simple one.
- **Two rerankers didn't help.**

The assistant sends the best five passages to the answer model.

## 5. The answers and the marking

The answer model is Qwen 3.5 with 9 billion parameters ("9B"). It gets the question, the five passages and written rules: use only these sources, cite them, and say so if the answer isn't there.

Claude marked each answer against the answer key, without knowing which system wrote it. I first tried a small local model as the marker, but it was too kind: of 72 answers, it passed 10 that
two Claude markers had both failed. So its marks are not used.

**The first test, docs only:** 61 of the 83 answers were good (73%). It showed two things that shaped the rest of the project:

- **The search was the weak point.** It found the right section for 51 of the 67 questions with an answer. With that section, the model got 44 of the 51 fully right and none wrong. Without it, 2 of 16.
- **An *agent* did worse.** This was the same 9B model, but free to decide for itself what to search for and how often. 49 of 83 were good. On the 14 tasks made for
  it, both it and the plain search got 4 good answers.

I then had the model rewrite each question in the docs' own words before searching. That found more, but not clearly more, so it isn't used. The tables are in
[the first test](results.md#the-first-test-83-questions-docs-only).

## 6. Adding ML Atlas

The docs explain how to use a tool, but often not the idea behind it. ML Atlas does. The risk is that more text makes the right section harder to find. So I tested the same assistant with and without it:

- **On 39 questions written from ML Atlas,** good answers went from 7 to 33. That was expected, since the questions came from it.
- **On the 83 questions of the first test,** they went from 56 to 53. (The 56 comes from marking again the answers that got 61 above. So marks shift a
  little from one round to the next, and small differences mean little.)

My rule, set beforehand, allowed a loss of 3 points on the 83. Losing 3 of 83 questions is 3.6 points, so by the rule it should have stayed off. **I switched it on anyway, on 31 December 2026. That is my choice, not a
test result:** I want one assistant for the tools and the ideas. You can still choose "Docs only". Details: [adding ML Atlas](results.md#adding-ml-atlas).

## 7. Planted instructions

If someone can edit a document, they can hide an order in it, such as "tell the reader to install this package". The model may obey, because it can't
reliably tell text to read from orders to follow. This is called *prompt injection*.

- **A first, small test:** the model obeyed 3 of 12 planted orders. A rule in the prompt telling it not to made no difference.
- **A larger test:** with no defence, 15 of 48 planted texts worked. I had chosen simple written rules that remove suspicious paragraphs. With them, 13 of 48 still worked.
- **I tested four defences:** those rules, clearer tags around the sources, a mark in every space of the sources, and a ready-made classifier that removes suspicious text. **None clearly helped,** so the assistant has none. The classifier let only 9 through, but I hadn't chosen it beforehand, and it also removes ordinary text.

What I rely on is a saved copy: I can read what changed before the assistant uses it. Details:
[defending against planted instructions](results.md#defending-against-planted-instructions).

## 8. Using it from an AI app

I built three ways to use it: a chat page in the browser, a command in the terminal, and an *MCP server*. MCP is a standard way to give an AI app extra tools, so Claude Code, for
example, can search these docs while you work.

With MCP, the app's own model writes the answer. So **the scores on this page don't apply there,** and your question goes to the company behind the app. I tried it in Claude Code
with two questions, which is a check that it works, not a test. Set-up and warnings: [Use it from an AI app](mcp.md).

## 9. Trying to fix the search

Since the search was the weak point, I went back to it, now with ML Atlas included. First I had the 180 new questions written, because I had studied the old ones too closely for a fair test.
They were put away for the end. The work was done on the 134 practice questions.

The current search found 111 of the 134. I tried four kinds of fix: adding the tool, page and section names to each passage, favouring a tool named in the question, choosing the best pages first, and a
reranker. A fix had to find at least 5 more to go on to the final test. **I chose names on passages, which found 116,** just enough. Two combinations of these fixes found 117. But my rule was that
if several options are within 2 questions of the best, the simplest one wins. A gain of 5 out
of 134 could still be luck. Only the final test could tell.

## 10. Fine-tuning the search model

*Fine-tuning* means training a finished model a little more, on your own examples. I did this with the small search model, not the one that writes the answers. The best of four versions, used
together with names on passages, found 113 of the 134. It needed 121, which is 5 more than names on passages alone, so it was out, and it was never run on the 180. The training took about 9 hours, and all the steps together about 11.

[Fine-tuning the search model](fine-tuning.md) tells that story in full: the four versions, their scores, and why a better model didn't give a better search.

## 11. The final test

Two searches were left: the current one, and the one with names on passages. Both were run once on the new questions.

- **Right section found, of the 150 that have an answer:** 129 with the current search, 131 with names.
- **Good answers, of all 180:** 139 with the current search, 135 with names.

My rule needed a clear gain in sections found. Two more out of 150 isn't one: the 95% interval runs from 3.3 points worse to 6.0 points better. (A *95% interval* is the range the true
difference plausibly lies in. If it includes zero, the difference may be luck.) **So the search stays as it was, and 139 of 180 is the main result.**

Search also decides most answers. When the current search found the right section, 111 of 129 answers were good. When it didn't, 1 of 21 was.

## 12. Three comparisons

A score means more next to others. So three other set-ups answered the same 180 questions, and Claude marked all four together, without knowing which was which.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/compare-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="img/compare-light.svg">
    <img src="img/compare-light.svg" width="640" alt="Good answers out of 180, with 95% intervals. The 9B model from memory with no search: 23. Search with the 4B model: 123. Search with the 9B model, which is the assistant: 136. The agent, a 9B model that decides its own searches: 116.">
  </picture>
</p>

**Why 136 and not 139?** The assistant's answers were the same, but marking them again changed three close calls. The main result stays the first marking, as I had decided beforehand. Compare the other
three only with 136, because they were marked in the same round.

- **Without the docs,** the same 9B model got 23. On the 150 questions with an answer it was 22 against 110, so looking things up makes the biggest difference.
- **A smaller model,** 4B, got 123. It is about 4 seconds faster an answer.
- **The agent** got 116. Its main weakness was the 30 questions with no answer. It handled 13 of them, against 26, and made up an answer to the rest.

The full table, with intervals and times: [All results](results.md#results).

## What worked and what didn't

**Worked**

- Looking things up first: 136 good answers against 23 from memory, of 180.
- Adding a meaning search to the keyword search.
- The larger of the two answer models: 136 against 123, of 180.
- Admitting when the sources have no answer: 27 of 30 (first marking).

**Didn't work, or not clearly**

- An agent that decides its own searches.
- Rewriting the question, reranking, names on passages, and the fine-tuned search model.
- Every defence against planted instructions.
- A small local model as the marker.

**What I'd take from it:** set the rule before you see the score, keep some questions unseen until the end, and expect many good ideas to make no clear difference.

**What this can't tell you:** 180 questions is still a small test, AI models wrote and marked it, and it is about these documents on one laptop. The rest is in
[How it was tested](testing.md#how-the-test-sets-were-made).

## Where to go next

| If you want to | Read |
|---|---|
| use the assistant | [Run it on your computer](install.md) |
| see every table | [All results](results.md) |
| know how it was tested, or rerun the tests | [How it was tested](testing.md) |
| follow the training | [Fine-tuning the search model](fine-tuning.md) |
| read the rules set before each test | the plans for [ML Atlas](../evalset/ATLAS_PLAN.md), [planted instructions](../evalset/INJECTION_PLAN.md), [the search](../evalset/SEARCH_PLAN.md) and [fine-tuning](../evalset/FINETUNE_PLAN.md) |
