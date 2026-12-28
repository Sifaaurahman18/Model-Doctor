# Report template

Write it in the person's language and aim for one page. Put the verdict first, because many readers stop there. Leave out sections that have nothing in them. Give the report in the conversation, and save it to a file only if they want one.

```markdown
# Model checkup: <model or project>

**Verdict:** <one or two sentences: can the model be trusted, what was wrong, and what is it really worth>

## Diagnosis
| # | Problem | Evidence | Certainty |
|---|---|---|---|
| 1 | <plain words> | <number, file:line> | Confirmed / Suspected |

## Treatment
<What changed and in which file. If nothing was changed yet: what to change, most valuable first.>

## Before and after
| Measured on the same honest split | Before | After |
|---|---|---|
| <metric> | | |

<If the originally reported score came from a leaky split, give it on its own line and say why it cannot be compared.>

## Still unknown
<Skipped checks, assumptions, questions only they can answer.>

## Next
<At most three steps, most valuable first.>
```

## Example verdict

> The reported 100% accuracy is not real. `closing_bill` is filled in only after a customer leaves, so the model was reading the answer. Without it, and with repeated rows removed, the model reaches a ROC AUC of 0.76. That is useful for ranking customers to call, but not for automatic decisions.

## Wording

- "Found no problem in these checks" is a claim you can support. "The model is fine" is not.
- Give the interval or the spread between folds when the score is uncertain.
- Say what a number means for the decision: "of 100 customers flagged, about 32 really leave".
