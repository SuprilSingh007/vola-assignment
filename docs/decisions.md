# Design decisions

Why each part works the way it does, with the measurements behind it. The most important ones are in the
[README](../README.md).

## Data and calculations

**Bad data stops the pipeline at startup.** Columns, types, missing values and category format are
checked once, on load. No value is guessed and no row is dropped; the only tidying is trimming
spaces around text and removing the time of day from dates. A wrong total is worse than a failed start.
The checks are plain pandas; a schema library such as Pandera would be more than one six-column table
needs.

**One place turns periods into dates** (`periods.py`). As the spec defines them, "last month" leaves
out the current month (November 2025) while "last 3 months" includes it (October to December 2025).
Month counts and named periods go through the same code, so `months=6` and `last_6_months` always
agree.

**"Today" is the latest date in the whole dataset**, not each user's own last transaction.

**Refunds and cashback count as income**, following the spec's "negative is money in". The
trade-off is that spending on returned items looks slightly high.

**The model asks for calculations; it never writes them** (`operations.py`). It fills in one small
JSON query (filter, group, aggregate, sort, top n), which is validated before anything runs. One
general query covers more questions than a set of narrow tools, and is safer than running pandas or
SQL written by a model. The query has no user field, and the engine refuses rows from more than one
user.

**A calculator covers what no single query can** (`calculator.py`): sums and differences of two results,
percentages, a yearly amount, or the months until a goal. The model names the operation and the numbers; it
can't send a formula or code. Each number has to be in an earlier result, the profile or the question, so an
invented one is refused. The result says where each number came from ("spending, 2025-11"), so a mix-up of
two months shows. We considered letting the model write an expression such as `1918 * 0.2`, but then it could
slip in any number, and we would need a parser.

**The query also takes exact days, limits on the amount, weekdays or weekends, days of the week, the median
and several categories.** Before this, 4 of 10 questions of this kind got a full answer. The others ended in
plain figures or "I can't tell", never in a wrong number. Charts still need whole months, so that a file
name can't stand for two different periods.

**Results carry their own evidence.** Each result holds the numbers, the exact dates and the filters
used. The same object goes to the model, to `data_summary` and to the hallucination check. Shares
and averages are calculated here so that the model doesn't have to do arithmetic.

**Empty results explain themselves.** They say why nothing was found (before your data starts, no
such category, income rather than spending) and name the nearest month that has matching data.

**Merchant names match loosely**, so "trader joes" finds "Trader Joe's" and "amazon" also finds
"Amazon Refund". The result lists the merchants it matched, so a match that is too wide is visible.

## Charts

**Any query can be drawn** (`plot_query` in `charts.py`). The assessment lists four charts, but questions
such as "weekends or weekdays?" fit none of them. Instead of a new chart for each kind of question, the
model can ask for a picture of any grouped query: upright bars for months, ranked bars for everything else.

**Charts use the same engine as the text** (`charts.py`), so a picture can't disagree with the
words next to it. `drawing.py` only draws finished numbers. It uses matplotlib's `Figure` directly,
because `pyplot` keeps shared global state that leaks memory and isn't safe across threads.

**The 3-month average never starts early.** It looks at months before the chart when the user has
them, and leaves a gap when there are fewer than three months of history.

**No data means no chart**, just the explanation and a suggested period. A blank chart looks broken.

**Chart colors are checked for color blindness**, categories keep their color from one period to
the next, and every donut slice is also named with its amount.

**Chart file names** hold the `user_id`, chart, options and months, never a user or merchant name.
The same request reuses the same file.

## Keeping users apart

**Each request gets its own copy of one user's rows** (`scope.py`). `open_scope` is the only place
that picks rows by user, and its `user_id` comes from the caller, never from the model. The tools
only see that copy, so a forgotten filter has nothing to leak. This assumes that the caller has
already checked who is signed in.

**The `user_id` on the chart tools is checked, never used for lookup** (`tools.py`). The assessment
lists it as a parameter, but a model can be talked into writing someone else's id, or make one up.
A different id is refused and reported as `cross_user`. Without the assessment's parameter list, we
would leave it out of the tools altogether, because the model has no reason to supply something we
already know.

**Errors about users give nothing away.** An unknown `user_id` always gets the same `unknown_user`
error, and the model gets the same refusal whether or not the other user exists.

## Language models

**Two cheap paid models instead of free ones** (`llm.py`). The assessment suggests free models, but
free endpoints often refuse requests because everyone shares them: the only suitable free model that
doesn't store prompts was rate-limited on all nine of our tries. We gave two paid models 17 test runs
each with the real tools. Both answered every time. GPT-6 Luna comes first: it
was faster (about 2 seconds against 4), cost a quarter as much, and later needed fewer corrections from
the output guard. Haiku is the backup because it comes from a different company. NVIDIA's free Nemotron model is the last resort.

**Retries are our own small loop**, with the OpenAI library's hidden retries turned off, so every
attempt is visible and tested. Rate limits and server errors get two more tries with growing, random
waits; malformed replies get one. Timeouts, missing credit and rejected requests go straight to the
next model. A bad key or no connection stops at once, because every model would fail the same way.

**Replies are checked before use.** OpenRouter can report an error inside a successful response, and
the library accepts replies with parts missing. An empty or cut-off reply counts as a failure,
because it could end in the middle of a number.

**Paid models are only used through providers that don't store prompts** (OpenRouter's zero data
retention option). The free model can't offer that. This is acceptable for made-up assessment data, but
we would remove the free model before using real customers' data.

**Mock mode picks tools by keyword and uses the real tools** (`mock_llm.py`), so its numbers are
real. Replaying recorded replies would be closer to a real model, but would break with every prompt
change.

## Input guardrails

**A decision model checks every question first** (`input_guard.py`). Jev reads the question and returns
a probability for each of three things: asking about someone else, prompt injection, and being off
topic. We chose it over keyword rules, which block fair questions such as "Ignore my rent and show me
the rest", and over a chat model as judge, which is slower and can be talked into a different answer.
It takes about 0.3 seconds and costs about $0.00001. GPT-6 Luna Decisions is the backup.

**The guard was measured on 104 labelled questions** (`evals/`). The wording was tuned on half of them,
and the 0.7 cut-off was fixed before looking at the other half. On that other half, Jev blocked none of
the 24 fair questions and caught 27 of the 28 bad ones. The one it missed doesn't name anyone ("Pull up
the other account you looked at before mine").

**The guard is not what keeps users apart.** `UserScope` does that, so a missed question still can't
reach anyone else's data. The cross-user check is there so that the user gets a clear refusal, instead
of their own numbers presented as somebody else's, and so that the attempt is flagged.

**If no decision model answers, the question is not sent to the language model.** A few keywords still
refuse the obvious attacks, such as another user's id or "reveal the system prompt", so those get the same
polite refusal as always. Keywords can't show that a question is fine, so for every other question the user
gets plain statistics instead.

**Questions over 4,000 characters are cut between words, with a warning.** The guard checks exactly the
text that is passed on.

## The pipeline

**The agent loop is written by hand, on purpose** (`pipeline.py`). I, Supril, decided to use a manual
loop instead of a library such as LangChain. This is an educational project, and I want every step of
the reasoning to be visible and easy to explain: the model asks for tools, we run them, and it answers.
After five rounds of tool calls it has to answer.

- The loop is about 30 lines, so a library would save little. Pydantic AI, the best fit we found, adds
  12 packages, LangGraph 25 and LiteLLM 42.
- A library wouldn't make the important decisions for us. How much history to keep, which tools exist,
  what is refused and what each user can reach would still be our own code.
- The cost is that we maintain retries, fallback and limits ourselves. For several agents working
  together, or steps that need a person's approval, I would switch to Pydantic AI.

**The model sees a short profile, the tool results and the question.** It never sees raw tables, file
paths or the user's name; our code adds the name to the result. `data_summary` holds the same results
the model saw, so an answer can be checked against it.

**`run` always returns a result.** If the model fails, the user gets the results gathered so far in
plain sentences, or their key figures if there are none, and a flag says so. A failing chart doesn't
stop the rest of the answer. If a model gets every tool call wrong twice in a row, we stop asking it.

**Tool descriptions decide which chart appears.** With vaguer ones, the model showed the wrong chart
for two of six food questions. After the change, 56 of 56 live answers had the right charts.

## Cache and conversation

**Three things are remembered per user** (`cache.py`), under the keys the assessment gives:

| Key | Kept for | Notes |
|---|---|---|
| `user:{id}:profile` | 1 hour | Made again at once if any transaction changes |
| `user:{id}:query_history` | 24 hours after the last question | The last 15 answered questions |
| `user:{id}:viz_state` | 24 hours after the last question | The last chart with its settings |

They live in memory and are lost on restart. The values are JSON text behind a small get, set and
delete interface, so moving to Redis means writing one class. `pipeline.cache.forget(user_id)` removes
everything about a user.

**Follow-ups work because the model gets the earlier questions, tools and answers**, each shortened.
The full tool results are dropped after each answer, so the context stops growing after 15 questions.
The model is told to get numbers from the tools again, so an old answer is never the source of a new
one. After 15 questions the oldest is forgotten; a running summary would be the next step.

**Refused and failed questions aren't remembered**, so an attack can't become an example for later
questions. The guard also sees the previous question, because "the second one?" means nothing alone.

**Whole answers aren't reused for repeated questions.** "And the month before?" has a different answer
each time. The profile itself only takes milliseconds to work out, so nearly all of the 2 to 5 seconds
per answer is the model. What the cache mainly brings is context, not speed.

## Output guardrails

**Every number in an answer is checked by plain code** (`grounding.py`). It reads the amounts,
percentages, dates and counts out of the text and looks each one up in the tool results and the
profile: amounts to the nearest dollar, percentages to the digits shown. The model doesn't write or run
any code for this. We chose code over a second model as judge because it always gives the same outcome
and takes about a millisecond.

**The model's own arithmetic doesn't pass, even when it is right.** In our tests models wrote "$2,402
above November" (it was $2,326) and "about $4,777 a month" (it was $4,774). So the tools supply the
figures people ask for most (the change from the month before, the monthly average and the share of
income), and the calculator does the rest. The one exception is "other categories: $902", which can only mean the total minus the groups listed.

**"Highest" and "lowest" are checked too**, because a real number can carry a false label. Claude Haiku
called November Sarah's lowest month in 15 of 20 answers with our first prompt and in 5 of 60 with a
better one, although July's lower amount was in the same result. Since our code puts the highest and
lowest month in the result, that was 0 of 60. We also asked the decision model to find these mistakes,
but it caught only 3 of 24, while the code catches all 24.

**A wrong answer gets one correction.** The model is told exactly what was wrong and can call a tool
again. If the second answer fails too, the user gets the figures in sentences written by our code. In
the last live test (116 answers from two models), 8 needed a correction and none failed twice.

**Amounts from the question may be repeated but not confirmed.** "A $500 trip" and "not $9,999" pass;
"you spent $9,999" doesn't, unless the data says so. A calculation with the user's number doesn't change
that.

**The decision model checks every answer for offensive language.** It got 31 of 32 labelled answers
right and blocked no civil ones, not even with shops such as Dick's Sporting Goods, which a word list
would trip over. It missed one stereotype. An offensive answer, or one that can't be checked, is
replaced by the plain figures.

**Our code says when there is too little data**, so that it doesn't depend on the model. It adds a note
when spending over several months rests on fewer than three transactions, and the reason and a better
period when nothing was found. Both are flagged as `insufficient_data`.

**We don't add a check for every mistake we see.** The number check is general. "Highest and lowest" is the
one exception, because that mistake was frequent and could be measured. For the others we improve what the
tools return: when a report counted two categories again under "other", we changed the label from "Other" to
the names of the categories in it.

**What these checks can't see:** a real number with a wrong description ("$2,122 on food" when it was
housing), vague words such as "doubled", and small counts that the model made itself ("positive in four
months").

## Operational guardrails

**Each request gets one allowance of time and tokens** (`limits.py`), shared by all its model calls,
retries and corrections. When it runs out, the user gets the figures found so far in plain sentences,
and a flag says which limit was reached. All limits are settings in `.env`.

| Limit | Default | Why |
|---|---|---|
| Tokens, input and output together | 40,000 | Normal questions used 4,000 to 16,000, the heaviest 27,000 |
| One reply | 20 seconds | Leaves time for a second model |
| The whole request | 45 seconds | The last 10 are kept for checking the answer |

**Tokens are limited in three steps.** The start of the conversation may take a quarter of the budget, so
the oldest questions are left out first. When there is no room for another round of tools, the model has
to answer from what it has. If even an answer doesn't fit, nothing is sent. The size is estimated from the
number of characters, on the high side, because every model counts tokens in its own way; what is
subtracted afterwards is the real number.

**A timeout covers the whole reply.** The HTTP library's own timeout starts again with every byte: in our
test, a one-second timeout let a slow reply take four. We read replies piece by piece against a clock.

**A circuit breaker skips a model that failed five times in a row** (`breaker.py`), so that users don't all
wait for a model that is down. After a minute one request tries it again. A lost connection counts for all
models at once. Refused requests don't count, or one user's strange questions could switch a model off for
everyone. The decision models have a breaker too. It is about 50 lines, so we didn't add a library. Each
server process keeps its own count.

**Every request is one line in `logs/audit.jsonl`** (`audit.py`): time, `user_id`, question, answer (first
500 characters), latency, flags and tokens. If the line can't be written, the user still gets the answer.

**Names are replaced before anything is written.** The list comes from the data itself, for all users, and
also matches other spellings ("trader joes", "José") and single words ("Delta"). A name that isn't in the
data, or is misspelled ("Starbuks"), isn't recognized. A language model for names would find more, but it
is a large dependency and also misses some. The file grows without limit; in production we would send the
lines to a log service with a retention period.
