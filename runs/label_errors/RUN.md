# label_errors

`suspected_label_errors.csv`: 617 training ships (2.5%) whose label is probably wrong. Columns: `ship_id`, `given_label`, `likely_label`, `reason`.

| Evidence | Ships |
|---|---|
| calibrated ensemble gives the given label < 1% and another label > 50% | 365 |
| label-file order: the unpaired pair-event row next to it has a look-alike label | 128 |
| contradicts a near-pure signature family | 100 |
| meets another ship but carries a different pair-event label | 24 |

Reproduce: `python versions/v4_ensemble/label_errors.py`

Code: [`versions/v4_ensemble/`](../../versions/v4_ensemble)

`label_review.csv`: the wider review written by v5 (`versions/v5_fleet_decisions/finalize.py`). It merges three methods: 907 ships flagged by at least one, 160 where two or more suggest the same replacement.
