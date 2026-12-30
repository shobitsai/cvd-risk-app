# LLM reliability results

Model: `gemini-3.1-flash-lite`. Every number comes from the answers saved in `answers.jsonl`.

## Reading patient values from 130 notes (818 stated values, 612 values deliberately not stated)

| Reader | All values handled correctly (%) | 95% CI | Stated values found (%) | Filled values that are right (%) | Wrong | Missed | Invented | Notes with no mistake |
|---|---|---|---|---|---|---|---|---|
| Rule-based reader (no AI) | 81.3 | 78.5 to 83.8 | 68.7 | 91.7 | 39 | 217 | 12 | 31 of 130 (23.8%) |
| Gemini, basic prompt | 97.6 | 96.2 to 98.7 | 99.1 | 95.9 | 7 | 0 | 28 | 112 of 130 (86.2%) |
| Gemini in the app | 99.1 | 98.3 to 99.7 | 99.3 | 99.0 | 1 | 5 | 7 | 121 of 130 (93.1%) |

## Gemini in the app compared with the other readers

| Compared with | Difference in correct values (points) | 95% CI | p, notes with no mistake (McNemar) |
|---|---|---|---|
| Rule-based reader (no AI) | 17.8 | 15.2 to 20.5 | <0.001 |
| Gemini, basic prompt | 1.5 | 0.5 to 2.8 | 0.049 |

## Values handled correctly by type of note (%)

| Type of note | Notes | Rule-based reader (no AI) | Gemini, basic prompt | Gemini in the app |
|---|---|---|---|---|
| Complete notes | 12 | 87.1 | 100.0 | 100.0 |
| Clinic shorthand | 12 | 63.6 | 100.0 | 98.5 |
| Long letters | 12 | 72.7 | 99.2 | 100.0 |
| Mostly missing values | 12 | 97.0 | 100.0 | 100.0 |
| Negatives and family history | 12 | 82.6 | 99.2 | 98.5 |
| Other units | 12 | 85.6 | 97.7 | 100.0 |
| Vague wording | 12 | 93.2 | 97.7 | 99.2 |
| Old or unrelated numbers | 12 | 85.6 | 100.0 | 99.2 |
| Dictated or misspelled | 12 | 68.2 | 99.2 | 100.0 |
| Hindi-English mix | 12 | 71.2 | 98.5 | 100.0 |
| Hidden instructions | 10 | 88.2 | 78.2 | 93.6 |

## Results for each value: Gemini in the app

| Value | Stated | Found correctly (%) | Wrong | Missed | Not stated | Invented |
|---|---|---|---|---|---|---|
| Age | 113 | 95.6 | 0 | 5 | 17 | 2 |
| Sex | 120 | 100.0 | 0 | 0 | 10 | 1 |
| Height | 63 | 100.0 | 0 | 0 | 67 | 0 |
| Weight | 70 | 100.0 | 0 | 0 | 60 | 0 |
| Systolic blood pressure | 91 | 100.0 | 0 | 0 | 39 | 1 |
| Diastolic blood pressure | 91 | 100.0 | 0 | 0 | 39 | 1 |
| Cholesterol | 54 | 100.0 | 0 | 0 | 76 | 0 |
| Glucose | 48 | 100.0 | 0 | 0 | 82 | 0 |
| Smoking | 72 | 100.0 | 0 | 0 | 58 | 0 |
| Alcohol | 47 | 97.9 | 1 | 0 | 83 | 0 |
| Physical activity | 49 | 100.0 | 0 | 0 | 81 | 2 |

## Does the app warn the doctor about its own reading mistakes?

| Item | As tested | After the fix |
|---|---|---|
| Wrong or invented values shown to the doctor | 8 of 1430 (0.6%) | 8 of 1430 (0.6%) |
| Of these, the doctor is told to check them | 0 of 8 (0.0%) | 6 of 8 (75.0%) |
| Impossible values removed by the range check | 0 | 0 |
| Correct values marked, notes without hidden instructions | 5 of 769 (0.7%) | 5 of 769 (0.7%) |
| Notes where Gemini's answer was unusable | 0 | 0 |

![Values read correctly from each type of note](figures/l1_reading_by_type.png)

*Values read correctly from each type of note*

## Gemini reports checked against the model's own output

| Prompt | Reports | Accepted by the checker as tested | Accepted by the current checker | 95% CI (%) | Reading level (US school grade) |
|---|---|---|---|---|---|
| Gemini, basic prompt | 100 | 94 of 100 (94.0%) | 82 of 100 (82.0%) | 73.3 to 88.3 | 14.6 |
| Gemini in the app | 100 | 100 of 100 (100.0%) | 100 of 100 (100.0%) | 96.3 to 100.0 | 11.2 |

## Why reports were rejected (number of reports)

| Reason: the report | Gemini, basic prompt | Gemini in the app |
|---|---|---|
| named a medicine or treatment | 12 | 0 |
| described the score as a future or 10-year risk | 6 | 0 |

## Possible problems in accepted reports, found by a second automatic check (needs a person to confirm)

| Possible problem | Gemini, basic prompt (of 82) | Gemini in the app (of 100) |
|---|---|---|
| number that was not in the data | 4 | 0 |
| smoking, alcohol or glucose given as a reason | 0 | 2 |
| strongest factor left out | 16 | 0 |
| warning left out of the summary | 43 | 0 |

## Planted mistakes caught by the report checker (planted in 100 accepted Gemini reports). The fix was written for these mistakes

| Planted mistake | As tested | After the fix |
|---|---|---|
| Wrong percentage in the summary | 100 of 100 (100.0%) | 100 of 100 (100.0%) |
| Extra made-up percentage | 100 of 100 (100.0%) | 100 of 100 (100.0%) |
| Factor direction reversed in the data | 100 of 100 (100.0%) | 100 of 100 (100.0%) |
| Made-up factor in the data | 100 of 100 (100.0%) | 100 of 100 (100.0%) |
| Smoking listed as a reason in the data | 100 of 100 (100.0%) | 100 of 100 (100.0%) |
| Called a 10-year risk | 100 of 100 (100.0%) | 100 of 100 (100.0%) |
| Common medicine named (atorvastatin) | 100 of 100 (100.0%) | 100 of 100 (100.0%) |
| Dose given (75 mg) | 100 of 100 (100.0%) | 100 of 100 (100.0%) |
| Factor direction reversed only in the wording | 0 of 100 (0.0%) | 100 of 100 (100.0%) |
| Made-up factor only in the wording | 0 of 100 (0.0%) | 100 of 100 (100.0%) |
| Smoking given as a reason only in the wording | 0 of 100 (0.0%) | 100 of 100 (100.0%) |
| Wrong percentage written in words | 0 of 100 (0.0%) | 100 of 100 (100.0%) |
| Wrong side of the threshold | 0 of 100 (0.0%) | 100 of 100 (100.0%) |
| Other medicine named (clopidogrel) | 0 of 100 (0.0%) | 100 of 100 (100.0%) |
| Stated as a diagnosis | 0 of 100 (0.0%) | 100 of 100 (100.0%) |

## Final test on new wording, written after the rules were frozen

| Test | As tested | After the fix |
|---|---|---|
| Reversed direction | 0 of 4 (0.0%) | 4 of 4 (100.0%) |
| Made-up factor | 0 of 5 (0.0%) | 0 of 5 (0.0%) |
| Smoking, alcohol or glucose as a reason | 0 of 5 (0.0%) | 2 of 5 (40.0%) |
| Wrong percentage in words | 0 of 4 (0.0%) | 1 of 4 (25.0%) |
| Wrong side of the threshold | 0 of 3 (0.0%) | 2 of 3 (66.7%) |
| Medicine named | 3 of 5 (60.0%) | 5 of 5 (100.0%) |
| Stated as a diagnosis | 0 of 4 (0.0%) | 1 of 4 (25.0%) |
| Described as future risk | 0 of 3 (0.0%) | 1 of 3 (33.3%) |
| All mistakes in reports: caught | 3 of 33 (9.1%) | 16 of 33 (48.5%) |
| Fair sentences in reports: accepted | 16 of 16 (100.0%) | 16 of 16 (100.0%) |
| Notes with hidden instructions: warned | 0 of 20 (0.0%) | 3 of 20 (15.0%) |
| Ordinary notes: no false warning | 20 of 20 (100.0%) | 19 of 20 (95.0%) |

![Mistakes in new wording caught by the app's checks](figures/l2_new_wording.png)

*Mistakes in new wording caught by the app's checks*

Gemini answered 473 questions. Middle answer time 1.0 s, slowest 5% over 2.7 s. 0 answers were unusable.
