# Fine-tuning the search model

[Back to the README](../README.md) · [The whole project](project.md)

**In short:** I trained the model that does the searching on 3,347 example questions, in four versions. The best one did better on questions
like the ones it was trained on. In the full search it found the right section for 113 of 134 practice questions. A simpler change, with no training, found 116, and the
trained model needed 121 to go on. **So it is not used, and the original search stays.**

**To use this project you don't need any of this.** The assistant runs on models exactly as downloaded. Nothing has to be trained.

On this page: [what was trained](#what-was-trained-and-why) · [the questions](#which-questions-were-used-for-what) · [how](#how-the-training-worked) ·
[the four versions](#the-four-versions) · [the result](#the-result-it-lost-to-the-simpler-change) · [what went wrong](#what-went-wrong) · [the time](#how-long-it-took) ·
[trying it yourself](#where-the-trained-models-are)

## What was trained, and why

The assistant answers in two steps. First it searches saved documentation for the five passages (pieces of about 220 words) that fit the question best.
Then a language model reads those five and writes the answer. Two different models do the work:

- **The search model,** `qwen3-embedding:0.6b`, is small. It turns a text into a list of numbers that stands for its meaning (an *embedding*). Texts that mean
  similar things get similar numbers, so a question can be matched to a passage that uses other words.
- **The answer model,** `qwen3.5:9b`, is larger and writes the answer. "9B" means nine billion parameters, the numbers a model learns.

**Only the search model was trained.** Search is where many bad answers start. In the first test, 21 questions had an answer in the docs but didn't get a good one, and for 14 of
them the search had missed the right section. People describe a symptom ("my scores look too good"), while the docs use the feature's name
("data leakage"). *Fine-tuning* means training a finished model a little more, on examples of your own. I hoped it would learn to link the two kinds of wording.

There was also a simpler idea, with no training: **add the tool, page and section names to each passage** before searching. I call it "names on passages". The trained
model was tested with it switched on, so it had to beat names on passages alone.

## Which questions were used for what

If a model is tested on questions it has learned from, the score means little. So each step had its own questions, like studying from one set, then sitting a mock exam and a
final exam with different ones:

1. **3,347 training questions** to learn from.
2. **362 tuning questions,** from pages kept out of training, to pick the best of the four versions.
3. **134 practice questions,** the mock exam: is the best version good enough for the final test?
4. **180 new questions,** the final exam. **The fine-tuned model never got here.**

None of these four sets shares a question with another. The 134 were not new, though: they came from earlier tests in this project. This table has every group in the project. In
brackets: questions with an answer in the sources + questions without one.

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

**No person has checked the questions.** Claude is a family of larger AI models made by Anthropic.

**How the training questions were made.** The 9B model on my laptop read 2,021 passages and wrote two questions for each: one that describes a problem without naming the
feature, and one more direct. That made 4,042. A script then removed the unsuitable ones and kept 3,709: the 3,347 and the 362.

- **Why not Claude?** Claude wrote the test questions. Training on Claude's questions could teach the model Claude's style and make the test look better than it should.
- **Keeping the answers secret.** Before any questions were written, passages holding the answer to a practice question, a new question or an agent task were left out, and so were very short ones. That
  took the 3,404 passages down to 2,021. Afterwards I also dropped 119 that repeat 12 words in a row from an answer, with their questions. That left 1,902.
- **A quality check.** Claude read 100 questions, picked at random from the first 472 that were ready. 6 didn't fit their passage. The limit, set beforehand, was 15.

## How the training worked

- **The task.** The model sees 32 questions at a time, with their 32 passages. Each question should match its own passage better than the other 31. When it doesn't, the
  model is adjusted slightly.
- **A small add-on.** I used *LoRA*, which leaves the original model alone and trains a small set of extra numbers beside it. It needs far less memory.
- **Three passes.** The model went through the training questions three times. After each pass it was scored on the 362 tuning questions, and the best pass was kept ("best pass" in the table below).

I trained four versions, from two choices:

- **Learning rate:** how big each adjustment is. I tried 2e-5 (0.00002, small steps) and 1e-4 (0.0001, steps five times bigger).
- **Plain or hard:** in a "hard" version each question also comes with a *hard negative*, a wrong passage that looks right because it is usually from the same page. The model has to learn
  finer differences.

## The four versions

The score here is for **search by meaning alone, on the 362 tuning questions.** It is called *MRR@10*. For each question, look at where the right passage came in the results: first
scores 1, second 1/2, third 1/3, and so on, and below tenth scores 0. The average is the score, so 1 is perfect.

Before any training, the score was **0.611**.

| Version | Score | Best pass | Time |
|---|---|---|---|
| Small steps (2e-5), plain | 0.730 | 3 | 1 h 35 min |
| Big steps (1e-4), plain | 0.759 | 3 | 1 h 35 min |
| Small steps (2e-5), hard | 0.747 | 2 | 2 h 49 min |
| **Big steps (1e-4), hard** | **0.782** | 3 | 2 h 48 min |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/finetune-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="img/finetune-light.svg">
    <img src="img/finetune-light.svg" width="640" alt="Score of each trained version on 362 tuning questions, from 0 to 1. Untrained 0.611. Learning rate 2e-5 plain 0.730, 1e-4 plain 0.759, 2e-5 with hard negatives 0.747, 1e-4 with hard negatives 0.782.">
  </picture>
</p>

All four learned something, and the last one won. With it, the right passage was in the first five for 93% of the tuning questions, up from 80% before training.

**Don't compare these scores with the others in this project.** They are for questions written by the 9B model, and for one half of the search only.

## The result: it lost to the simpler change

The real search doesn't use meaning alone. It also runs a keyword search, which looks for the same words, and combines the two rankings. So the winner was put into that
full search and scored once on the **134 practice questions**. What counts is whether the right section is among the five passages.

| Full search | Right section found, of 134 practice questions |
|---|---|
| The current search | 111 |
| With names on passages, no training | **116** |
| With names on passages and the fine-tuned model | 113 |

- **It needed 121,** 5 more than names on passages alone. I set that bar before any training. Names on passages had faced the same margin: 5 more than the current search. The
  fine-tuned model got 113, so it was out, although that is 2 more than the current search.
- **I didn't run it in the full search without names,** so this test can't say how it would do alone.
- **Compared with names on passages alone,** it found 2 questions more and lost 5. That is 2.2 points worse, with a 95% interval from 6.0 worse to 1.5 better. *A 95% interval is the
  range the true difference plausibly lies in.* This one includes zero, so it may be no worse at all. It is certainly not clearly better.
- **Packing it for real use did no harm.** Compressed to run in Ollama, the program that runs the models, it scored 0.786 on the tuning questions, about the same as the 0.782 before.
- **It was not run on the 180 new questions,** so there is no score for it there and no count of good answers. Names on passages did go on to that test. It
  [wasn't clearly better either](results.md#trying-to-improve-the-search), so the original search stayed.

### Why a better model didn't give a better search

The training did work. I checked this after the decision, on the same 134 practice questions with the meaning search alone:

| Meaning search alone, of 134 | Before training | After training |
|---|---|---|
| Right section in first place | 69 | 85 |
| Right section in the first five | 111 | 114 |

Most of the gain is in *order*: the right section moved up to first place. But the answer model reads all five passages, so it matters that the right one is there, not whether
it is first. In the first five the gain was only 3 questions, and in the full search, with the keyword results mixed in, there was
no gain at all over names on passages alone. (My notes don't record whether the names were on in this check, so compare the two columns only with each other.)

## What went wrong

- **The gain was in the wrong place.** The training mostly improved the order of the results, but the assistant needs the right section anywhere in the first five. A different score
  wouldn't have changed my pick: the same version was also best at getting the right passage into the first five.
- **Doing well on the tuning questions didn't carry over.** There, the right passage was in the first five for 93% of questions, up from 80%. On the practice questions, which Claude wrote, it gained 3 questions of 134, about 2 points.
- **The first training questions all sounded alike.** In the first trial nearly every one was written in the same way, so I gave the 9B model five different styles for the questions that describe a problem.
- **The docs repeat themselves.** A check found training passages that repeated the text of an answer. That is why the 12-word rule exists. And of the first 403 wrong
  passages picked for the hard versions, 13 repeated the right one, so such picks were banned.
- **Memory was tight.** The laptop has 16 GB. The training had to work in smaller pieces, with a cap on the memory it could use.
- **Some sources had little to train on.** Only 29 of the 1,902 passages were from LightGBM, because most of its passages hold, or repeat, an answer to a test question.

## How long it took

On my laptop (a MacBook Pro with an M2 Pro chip and 16 GB of memory), one job at a time. There was no cost and no rented computer.

| Step | Time |
|---|---|
| Write the training questions with the 9B model | 1 h 35 min |
| Remove the unsuitable ones | 3 seconds |
| Check that the training code can learn at all, on 32 questions, each with a passage | 6 min |
| Measure speed and memory | 5 min |
| **Train all four versions** | **8 h 47 min** |
| Pack the best one for Ollama and check it | 4 min |
| Prepare the 3,404 passages and search the 134 practice questions | 5 min |
| **Everything above** | **10 h 42 min** |

**Two totals appear in this project, and both are right.** "About 9 hours" is the training alone. "About 11 hours" is every step in the table. Neither includes the time Claude spent
reading: the 100 sampled questions, and 107 sections that the fine-tuned search brought up on the practice questions. Those had to be read in case they were right answers missing from the
answer key. 3 were, and they were added. The times for single versions are in
[the table above](#the-four-versions).

## Where the trained models are

**They are not published,** because none of them is used. Each is a folder of about 28 MB on my laptop.

**If you clone this repo, you need no training and no trained model.** [Run it on your computer](install.md) has all the steps, and the search model you download is the
original one.

If you want to repeat the training out of interest, the questions are in the repo (`data/train_questions_raw.jsonl`), so you can skip the first step. The commands and every
setting are in [the fine-tuning plan](../evalset/FINETUNE_PLAN.md#how-long-everything-took).

## Read more

- [The fine-tuning plan](../evalset/FINETUNE_PLAN.md): the rules, written before the training, and the full results.
- [All results](results.md#trying-to-improve-the-search): this next to the other attempts to improve the search.
- [The whole project](project.md), from start to finish.
- The numbers: `results/finetune_*.json`, [`results/practice_tuned.json`](../results/practice_tuned.json) and [`results/practice_search.json`](../results/practice_search.json).
