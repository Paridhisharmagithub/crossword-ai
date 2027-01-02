# Creator Improvement Log

Generated automatically by the training pipeline. Scores and policy changes are derived from recorded player attempts.

## Round 1

- Sports fan: **6/8**
- Entertainment fan: **5/8**
- Current affairs fan: **6/8**
- Average: **5.667/8**
- Personas in target range: **3/3**
- Persona-accessible clue counts: `{'sports_fan': 7, 'entertainment_fan': 4, 'current_affairs_fan': 5}`
- Accepted hypotheses: `{'sports_fan': 6, 'entertainment_fan': 8, 'current_affairs_fan': 8}`; blank guesses: `{'sports_fan': 2, 'entertainment_fan': 3, 'current_affairs_fan': 2}`
- Source-access validation failures: `{'sports_fan': 0, 'entertainment_fan': 0, 'current_affairs_fan': 0}`

### What changed
- sports candidate weight decreased (1.000 -> 0.991).
- entertainment candidate weight increased (1.000 -> 1.010).
- current_affairs: made clues less direct (0.680 -> 0.659).
- headline-support preference increased (0.350 -> 0.372).

### Interpretation

Average performance was within the target band; topic-level adjustments were used to address persona differences.
