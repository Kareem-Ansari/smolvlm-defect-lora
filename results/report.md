## Accuracy on 270 held-out test images (810 questions)

| Question | Before | After | Always the most common answer |
|---|---|---|---|
| Defect type | 18.5% | 97.0% | 13.3% |
| How many regions | 13.0% | 49.6% | 41.9% |
| Where is the largest | 14.8% | 27.0% | 38.5% |
| Overall | 15.4% | 57.9% |  |

## Defect type after fine-tuning: rows are the truth, columns are the model's answer

| | crazing | inclusion | patches | pitted surface | rolled-in scale | scratches | other | correct |
|---|---|---|---|---|---|---|---|---|
| **crazing** | 48 | 0 | 2 | 0 | 0 | 0 | 0 | 48/50 |
| **inclusion** | 0 | 45 | 0 | 1 | 0 | 0 | 0 | 45/46 |
| **patches** | 0 | 0 | 39 | 0 | 0 | 0 | 0 | 39/39 |
| **pitted surface** | 0 | 3 | 0 | 38 | 0 | 0 | 0 | 38/41 |
| **rolled-in scale** | 0 | 0 | 0 | 0 | 36 | 0 | 0 | 36/36 |
| **scratches** | 0 | 0 | 1 | 1 | 0 | 56 | 0 | 56/58 |

## Location after fine-tuning

| Answer | Times it was true | Times the model said it | Correct when true |
|---|---|---|---|
| top-left | 41 | 1 | 0/41 |
| top-right | 38 | 1 | 0/38 |
| bottom-left | 35 | 109 | 17/35 |
| bottom-right | 52 | 82 | 20/52 |
| center | 104 | 77 | 36/104 |

Guessing locations at random in the same proportions as the truth would score 24.5%.

## Counting after fine-tuning

- Exactly right: 134/270
- Within one of the true count: 240/270
- Average miss: 0.67 regions

| True count | Images | Exactly right | Model's most common answer |
|---|---|---|---|
| 1 | 75 | 30 | 2 (41 times) |
| 2 | 113 | 83 | 2 (83 times) |
| 3 | 47 | 21 | 2 (24 times) |
| 4 | 21 | 0 | 3 (11 times) |
| 5 | 7 | 0 | 3 (4 times) |
| 6 | 5 | 0 | 3 (3 times) |
| 7 | 1 | 0 | 2 (1 times) |
| 8 | 1 | 0 | 3 (1 times) |
