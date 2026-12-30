<!-- Before you open a pull request, go through REVIEW.md.
Pick one kind below and delete the other three. See the merge table in CONTRIBUTING.md.
Say whether you ran on a graphics card or the processor, and which checks you could not run.
For engine changes, contributors check NAME @quick and maintainers run @all before merge. -->

### New sim, existing physics
- Scene and video
- `python -m tools.check NAME` result
- Which model built it, and its failed try (`try.json`, `turns.jsonl`)

### New sim, new physics
- Scene, video and general solver change
- `python -m tools.check NAME @quick` result
- Which model built it, and its failed try (`try.json`, `turns.jsonl`)

### Speed up a sim
- Scene and change
- Replay seconds before and after, three runs each on the same idle card
- `python -m tools.check NAME` result (add `@quick` for engine changes)

### Fix a sim
- Scene and mismatch at a video time or in a picture
- Before and after
- `python -m tools.check NAME` result (add `@quick` for engine changes)
