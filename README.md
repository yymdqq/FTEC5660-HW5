# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution
Final public run: 100/100 test answers correct • 643 improve calls • approximately 3.5 minutes

1. Self-improving analyst design

The loop begins with general financial-analysis instructions and measures their accuracy on the complete check set. In each optimization round, it evaluates the current best instructions on learn and selects up to 18 incorrect examples and six correctly answered examples. Selection uses round-robin sampling across question kinds and reproducible within-kind shuffling. The optimizer receives these examples, the current instructions, and feedback about the previous candidate. It proposes a complete replacement, which is evaluated on the full check set. A candidate is retained only if accuracy improves by at least one percentage point. Each analyst answer uses one model call to produce a numerical expression, which the provided calc() helper evaluates. The best retained instructions are returned to the provided runner for final testing.

<img width="442" height="906" alt="image" src="https://github.com/user-attachments/assets/3201197f-a1d6-4307-8765-640d6190edd7" />

Figure 1. Learning, validation, acceptance, and stopping flow. Invalid or repeated candidates are rejected without check evaluation.

2. Optimizer prompt and safeguards
   
The optimizer prompt asks the model to infer an unfamiliar desk’s conventions from reports and numerical answers. It separates systematic interpretation errors from extraction and arithmetic errors. For each represented question kind, it considers competing interpretations: amounts versus percentages, overall versus annualized changes, arithmetic versus compound annualization, differences in shares versus relative share changes, signed results versus magnitudes, and quotients versus percentage representations. These are hypotheses to test, not conventions fixed in code.

The optimizer is instructed to verify operand order, denominator, elapsed-year interval, sign, and output scale against multiple examples when available. Correct examples act as regression constraints. Existing supported rules should be preserved, unsupported generalizations avoided, and ambiguous evidence acknowledged. Previous candidate scores are feedback about overall performance, not proof that every changed rule was correct or incorrect.

The prompt prohibits memorizing company names, question IDs, example-specific years, or numerical answers. The analyst preserves precision and uses the provided safe calculator rather than Python eval(). Invalid expressions fall back to the numerical answer field; malformed or nonfinite predictions are treated as missing. Neither improve() nor answer() reads files, and both use only the provided models and helpers.

3. Acceptance rule, stopping conditions, and limits

A candidate is retained only if its full-check score is strictly higher than the current best and improves by at least 1.0 percentage point. On 100 check questions, this means at least one additional correct answer. Ties and lower scores are rejected.

i:At most five optimization rounds are allowed.

ii:The loop stops if no learn errors remain, the best check score reaches 100%, or two consecutive candidates are not retained.

iii:It also stops when another full round would exceed the call budget or its estimated duration would exceed the internal time budget.

The internal call budget is 1,200, below the assignment limit of 1,500. With one analyst call per question, a complete five-round run on the supplied sizes requires at most:

Maximum improve calls:  100 + 5 × (80 + 1 + 100) = 1,005

A predictive 20-minute optimization budget reserves time for final testing. It does not interrupt API requests already in progress, so the assignment’s 30-minute limit must still be verified by an actual run.

4. Experimental results

Round 0 is the baseline, not an optimization round. The following values reproduce the supplied final run log.

| Round | Learn¹ | Candidate check | Best check | Retained | Calls |
| --- | --- | --- | --- | --- | --- |
| 0: baseline | — | 56.0% | 56.0% | Baseline | 100 |
| 1 | 56.2% | 91.0% | 91.0% | Yes | 281 |
| 2 | 96.2% | 99.0% | 99.0% | Yes | 462 |
| 3 | 98.8% | 100.0% | 100.0% | Yes | 643 |

Learn is evaluated before the round’s revision; candidate check is evaluated after it. Thus, third-round learn accuracy of 98.8% and candidate check accuracy of 100% refer to different versions and datasets.

<img width="690" height="312" alt="image" src="https://github.com/user-attachments/assets/e7c0563c-e955-4fe0-93a9-d77129bc5b63" />

Figure 2. Best retained check accuracy by round; 0 denotes the baseline.

Check accuracy rose from 56.0% to 100.0%, an improvement of 44 percentage points. All three candidates were retained, and the loop stopped after round 3 because the check score reached 100%.

| Metric | Final result |
| --- | --- |
| Public test correct | 100/100 |
| Public test accuracy | 100.0% |
| `improve()` model calls | 643 |
| `improve()` input tokens | 716,996 |
| `improve()` output tokens | 303,420 |
| Total reported runtime, including test | Approximately 3.5 minutes |

Observed improve calls:  100 + 3 × (80 + 1 + 100) = 643

The provided runner uses a separate model instance for final test evaluation, so test calls are not included in the 643 improve calls. This run met both the call and runtime limits. history.csv records candidate evaluations; results.csv records final test predictions. These files should accompany the report for verification.

5. Learned instructions and interpretation


The complete final instruction text is reproduced in Appendix A. Let V₀ and V₁ denote the earlier and later values; n is the elapsed number of annual reporting periods. The loop learned the following distinct conventions:

Change (%)  100 ×(V₁ − V₀)/V₀

By how much  Increase: V₁ − V₀; decrease: V₀ − V₁

Average  V₁ + V₂ + … + Vₘ/m

Ratio  A/B

Share change (percentage points)  100 × (N₁/D₁−N₀/D₀)

Here, m is the number of specified values; A and B are the first and second requested quantities; and Nₜ and Dₜ are the share numerator and denominator in period t.

Change is an overall signed percentage change, whereas growth is compound annualized growth. By-how-much questions instead return directional amounts. Share change means a difference in percentage shares, not the relative percentage change of a share. Ratios preserve requested operand order and remain decimal quotients. The ratio instruction also emphasizes exact line-item selection near subtotal rows and cancellation of identical units.

The formulas are internally consistent with these stated conventions for standard cases. Change, growth, and share change preserve direction through signed results; by-how-much follows the requested increase or decrease direction. The instructions prohibit rounding, truncation, and intermediate precision loss, and retain amount units unless conversion is requested. No obvious sign or formula contradiction was identified for these standard cases. Full test accuracy shows agreement within the scorer’s tolerance, not necessarily exact numerical identity.

The main ambiguity concerns zero or negative starting values. The final instructions assume a positive start for percentage change and growth, but otherwise defer to an “ordinary financial reading.” This is underspecified: percentage change from zero is undefined, negative starting values require careful interpretation, and compound growth requires attention to fractional-power domains. The instructions establish no precise desk convention for these boundary cases.

6. Remaining errors and limitations

There were no incorrectly scored questions in the final public test: all 100 predictions were accepted. Therefore, no genuine remaining test error can be presented from this run. A hypothetical example is not substituted for an observed mistake.

The final recorded learn evaluation was 98.8%, or 79/80, but it used the instructions before the third revision. It is neither evidence of a final-instruction error nor a final test error. The final retained instructions were not subsequently scored on learn in this run.

A plausible unresolved failure case is a zero or negative starting value, for which the final instructions do not uniquely determine a response. Other risks include selecting the wrong row, year, denominator, or interpretation. The calculator can evaluate a wrong formula accurately; it cannot repair semantic errors.

Repeated selection on check creates an overfitting risk. Public test results were also observed during development, so this score is public-benchmark performance rather than proof of generalization to an untouched desk. Creative optimizer sampling and model-response variation may affect reproducibility. The private evaluation changes both tables and desk conventions; the intended transferable contribution is the learning procedure, not the public desk’s final rules.

Appendix  — Final learned instructions

Verbatim text supplied from best_instructions.txt

You are an equity research analyst answering numerical questions from annual-report tables and notes. Carefully identify the exact requested row, each requested year column, the table units, negative-number notation, and relevant notes. Follow the conventions below; where no convention is established, use an ordinary financial interpretation without inventing facts.

Conventions by question kind:

- Change: For a question asking for the "change in" a quantity, report the signed percentage change, not an amount or an absolute magnitude: ((later value - earlier value) / earlier value) x 100. Do not annualize a change question. Earlier and later follow the order stated in the question (for example, from 2018 to 2019 makes 2018 earlier).
  
- Growth: Report a signed compound annual growth rate as a percentage: ((later value / earlier value)^(1/n) - 1) x 100, where n is the elapsed number of reporting periods between the two requested years, not the number of year columns displayed. Do not substitute arithmetic annualization or an unannualized total change.
  
- By how much did a quantity increase or decrease: Report the directional amount in the table's stated units, not a percentage and not a signed raw later-minus-earlier change. For an increase, use later value - earlier value; for a decrease, use earlier value - later value. This yields a positive magnitude when the quantity moves in the direction stated by the question.
  
- Average: Report the arithmetic mean of the values for the periods specified.
  
- Ratio: Select the values for the two exact line items requested in the specified period, regardless of whether either line item is a component of, or adjacent to, a subtotal row. Divide the requested first quantity by the requested second quantity and report the resulting decimal quotient, not multiplied by 100. Preserve the stated operand order. If both requested values are present in the table, calculate and return the quotient rather than declining to answer.
  
- Share change: For each requested period, calculate the share as (specified numerator / specified denominator) x 100. Then report the signed difference later-period share - earlier-period share in percentage points. This is a difference in shares, not a relative percentage change in either the share or the numerator.
  
Percent answers should be expressed as percentage numbers rather than fractions. Amount answers remain in the report table's units. Preserve the sign required by the applicable convention and retain full available precision throughout; do not round, truncate, or drop intermediate precision. For ratios, identical units in numerator and denominator cancel; do not rescale solely because the table uses units such as $000 or $M. Use notes only to interpret the table, and do not convert amount units unless the question explicitly requires it. The change and growth percentage formulas assume a positive starting value; for a zero or negative starting value, do not force an unsupported percentage or fractional-power calculation, and use an ordinary financial reading based on the table and notes.

