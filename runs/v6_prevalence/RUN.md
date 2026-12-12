# v6_prevalence

| Run detail | Result |
|---|---|
| Submission | [submission.csv](submission.csv) |
| Status | Candidate prepared locally. Public and private scores pending. |
| Reference | V5, public macro-F1 **0.4361** |
| Predictions | 15,000 unique IDs, 18 valid labels, sample submission order |
| Changes from v5 | 186 ship labels exchanged in pairs, 15 breakdowns relabelled as rescue assists, 1 fishing permit conflict |
| Validation | Prior-weighted development gains of +0.00347 on time and +0.00387 on latitude. Matching rescue proposals to the Bay speed range gives +0.00095 and +0.00233. |

The Bay-matched uncertainty intervals include zero. The measured gains support a trial and the leaderboard determines whether v6 reaches 0.44. [All ablations](validation.csv) · [File hash and checks](verification.json) · [Model and research](../../versions/v6_prevalence/README.md)

Rebuild from the repository root with

```sh
python versions/v6_prevalence/final.py
```
