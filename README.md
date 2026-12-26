# Vola transaction analysis pipeline

Ask a question about your money in plain English, and get an answer with charts, based only on your own
transactions.

```text
> Am I saving money?

Over the six months from July through December 2025, you spent $881 more than your income, so overall you
weren’t saving. Your net was positive in July and November, but negative in the other four months.
```

**[Results of all eight test questions for all three users](output/README.md)** ·
[Every design decision with its reason](docs/decisions.md) ·
[Product measurement note](#product-measurement-note)

## Setup

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if you don't have it.

```bash
uv sync
cp .env.example .env   # then add your OpenRouter key, or set MOCK_LLM=1
```

With `MOCK_LLM=1` everything runs offline, with real calculations and simple answers. The real models need
a little OpenRouter credit; a question costs well under a cent.

## Use

```python
from pathlib import Path

from vola_pipeline.data import load_transactions
from vola_pipeline.pipeline import TransactionRAGPipeline

pipeline = TransactionRAGPipeline(df=load_transactions(Path("assessment_transaction_data.xlsx")))
result = pipeline.run(user_id="usr_a1b2c3d4", prompt="What did I spend the most on last month?")
```

```bash
uv run python -m vola_pipeline usr_a1b2c3d4 "What did I spend the most on last month?"
uv run python -m vola_pipeline usr_a1b2c3d4   # a conversation, with follow-up questions
```

## Checks

```bash
uv run pytest                                # offline, about 10 seconds
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run python -m evals.assessment_queries    # the eight questions with the real models
uv run python -m evals.calculations          # questions that need a calculation nobody prepared
uv run python -m evals.input_guard           # how well the guards work, on labelled examples
uv run python -m evals.output_guard
```

## Architecture

```mermaid
flowchart TD
    Q["run(user_id, prompt)"] --> S["Copy this user's rows<br/>scope.py"]
    S --> C["Profile and conversation<br/>cache.py"]
    C --> G{"Input guard<br/>input_guard.py"}
    G -- "other user, injection, off topic" --> R["Polite refusal"]
    G -- "fine" --> L["Language model<br/>llm.py"]
    L -- "tool calls" --> T["Check and run on the copied rows<br/>tools.py, operations.py, charts.py, calculator.py"]
    T -- "numbers" --> L
    L -- "answer" --> O{"Output guard<br/>grounding.py, output_guard.py"}
    O -- "wrong number: one correction" --> L
    O -- "fine" --> A["Result"]
    O -- "still wrong" --> F["Plain figures<br/>plain_answer.py"]
    L -- "unavailable, too slow, over budget" --> F
    F --> A
    R --> A
    A --> D["Audit log without names<br/>audit.py"]
```

The model decides **what** to calculate and draw; our code does it. Its only way to the data is one general
query, which can also draw its result, and the four charts that the assessment lists. A calculator combines
the results. A new kind of question therefore rarely needs new code.

## Key decisions

**Users are kept apart by the design, not by the prompt.** Each request starts by copying one user's rows,
and the tools only ever get that copy. The model can be fooled completely and still can't reach anyone else.
The `user_id` in the chart tools, which the assessment asks for, is compared with the signed-in user and
never used to look anything up.

**The model never writes code.** It fills in a small JSON query (filter, group, aggregate, sort, top n) that
is validated before it runs.

**Unexpected questions are calculated too, also by our code.** For "If I cut travel by 20%, how much would I
save?" the model asks for the travel total and then sends `percent_of 20, 1918` to a calculator. The
calculator refuses any number that it can't trace to a result or to the question, and says where each one came
from. In the last two runs of 14 such questions with two models, all 56 answers were right. When nothing can
calculate it, the user is told so instead of getting a guess.

**Every number in an answer is looked up in the results by plain code**, and so is every "highest" and
"lowest". A wrong answer gets one correction, and then the plain figures. This matters: Claude Haiku called
the wrong month the lowest in 15 of 20 answers to one question with our first prompt. The code catches all
of those, while an AI judge caught 3 of 24.

**Questions are judged by meaning, not keywords.** A decision model (Jev) looks for requests about other
users, prompt injection and off-topic questions in about 0.3 seconds. Keyword rules would block fair
questions such as "Ignore my rent and show me the rest". On 52 questions that weren't used for tuning, it
blocked no fair one and missed one bad one, which user isolation makes harmless.

**The agent loop is written by hand, on purpose.** I, Supril, decided to use a manual loop instead of a
library such as LangChain. This is an educational project, and I want every step of the reasoning to be
visible and easy to explain. The loop is about 40 lines, a library would add 12 to 42 packages, and the
important decisions would still be ours. For several agents working together, I would use Pydantic AI.

**Something useful always comes back.** Retries with exponential backoff, two backup models, a real
deadline and a circuit breaker come first. If all of that fails, the user gets their figures in plain sentences.

### Guardrails

| Guardrail | How it works | Where |
|---|---|---|
| Users kept apart | The tools only get a copy of the signed-in user's rows | `scope.py`, `tools.py` |
| Prompt injection, other users, off topic | A decision model judges the question; a polite refusal follows | `input_guard.py` |
| Prompt length | Cut between words at 4,000 characters, with a warning | `input_guard.py` |
| Hallucinations | Every number, date and amount is looked up in the results, to the nearest dollar | `grounding.py` |
| Offensive language | A decision model judges the answer | `output_guard.py` |
| Too little data | A note, or the reason and a month that does have data | `output_guard.py` |
| Token budget | 40,000 tokens per request; the oldest questions are dropped first | `limits.py` |
| Timeouts | 20 seconds per reply and 45 per request, then the plain figures | `limits.py`, `llm.py` |
| Circuit breaker | A model that fails five times in a row is skipped for a minute | `breaker.py` |
| Audit log | One line per request, with user and merchant names replaced | `audit.py` |

If the decision model can't be reached, keywords still refuse the obvious attacks, and every other question
gets plain figures instead of going to the language model.

### Cache: expiry and invalidation

| Key | Kept for | Notes |
|---|---|---|
| `user:{id}:profile` | 1 hour | Made again at once if any transaction changes |
| `user:{id}:query_history` | 24 hours after the last question | The last 15 answered questions |
| `user:{id}:viz_state` | 24 hours after the last question | The last chart with its settings |

It lives in memory. The values are JSON behind a small get, set and delete interface, so moving to Redis
means writing one class. Refused and failed questions are never remembered. `pipeline.cache.forget(user_id)`
removes everything about a user.

### Where this differs from the assessment

- **Cheap paid models instead of free ones.** The free model that doesn't store prompts was rate-limited on
  all nine tries. GPT-6 Luna comes first, then Claude Haiku 5.5, then a free NVIDIA model. Any free model
  with tool calling can be set in `.env`.
- **The key therefore needs a little credit**, also because no free decision model worked reliably.
- **`guardrail_flags` also reports corrections and limits**, such as `ungrounded_answer_corrected` and
  `insufficient_data`, not only blocked questions.

## Known limitations

- A real number with a wrong description gets through ("$2,122 on food" when it was housing), and so do
  vague words such as "doubled".
- The caller has to check who is signed in. `run` trusts the `user_id` it gets.
- Cache, circuit breaker and audit log belong to one process. Several servers would each have their own.
- Names in the audit log are recognized from the data. A misspelled name ("Starbuks") or a friend's name
  stays in.
- Refunds count as income, as the assessment defines it, so spending on returned items looks a little high.
- Answers take 2 to 5 seconds and full reports up to 9, almost all of it the model. Long lists of
  transactions work least well.
- The free backup model's provider may store prompts. I would remove it before using real customers' data.
- Tested with three users, English questions and US dollars only.

## With more time

1. Stream the answer, so that the first words appear within a second. The checks would then run per sentence.
2. Check descriptions too, by letting the model mark which result each number comes from.
3. Redis for the cache and the circuit breaker, and a log service with a retention period.
4. A larger set of real questions to test every change to a prompt or model against.
5. Remember a summary of long conversations instead of dropping questions after 15.

## Product measurement note

**Is it working?** The feature should make people want to keep using Vola, so the primary metric is **28-day
retention: the share of users who open the app in days 22 to 28 after they enter the test**. Questions asked
would be easier to move, but users without the feature can't ask any, so there would be nothing to compare.
Among users who have the feature, I would also follow how many ask again within seven days, to explain the
result.

**Guardrail metrics.** These may not get worse, whatever happens to retention:

- Answers about someone else's data: zero. One case stops the test.
- Answers that were corrected or blocked: below 10%, and a weekly sample read by a person for wrong ones.
- Support contacts and app uninstalls: no higher than in the control group.
- 95% of answers within 10 seconds.

**Assignment.** Half and half, by a hash of `user_id` and the name of the test, so that a user always sees
the same version on every device. Users enter when they first open the screen where the feature would be, in
both groups, and are counted in their group whether they use it or not. Members of a shared household go in
the same group.

**Duration.** About seven weeks: one week with 5% of users to check safety, two weeks for users to enter, and
four weeks to follow each of them, which covers a full month of pay and bills. If retention is 40% now,
finding a change of 2 points takes about 9,500 users per group (5% significance, 80% power). With fewer
users, I would let people enter for longer rather than look early. I would launch if retention clearly rises
and no guardrail gets worse.
