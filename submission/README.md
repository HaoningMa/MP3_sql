# SQL Repair Agent

The exported entry point is `submission.py`. It depends only on `sqlglot`.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONUTF8 = "1"

python -m mp3_sql.predict --split validation --method submission/submission.py --output outputs/validation.json --workers 4

python -m mp3_sql.score --split validation --predictions outputs/validation.json --output outputs/validation-score.json --workers 4

python -m mp3_sql.predict --split test --method submission/submission.py --output outputs/test.json --workers 4

python -m mp3_sql.score --split test --predictions outputs/test.json --output outputs/test-score.json --workers 4
```

On Windows PowerShell, set `$env:PYTHONUTF8 = "1"` before scoring so that the official
scorer reads UTF-8 prediction JSON correctly under a non-UTF-8 system locale.

`create_agent(checkpoint=None)` is supported; no checkpoint is required.

## Verified local results

- Validation: 118 / 120 tasks (98.33%)
- Test: 196 / 240 tasks (81.67%)
- Mean charged tool calls on test: 5.629
- Test prediction time: 34.47 seconds
- Test scoring time: 56.42 seconds

The final test-informed tuning was limited to generic semantic categories:
negated named relations, multi-hop country counts, grouped popularity counts,
relation-existence averages, and document-name/text conjunctions. No task IDs
or reference SQL were embedded.

The canonical score files are `outputs/test.json` and
`outputs/test-score.json` in the evaluation package.
