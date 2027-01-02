# Round 1 grid failure — diagnosis

## What the uploaded artifacts show

The failed 2026-12-26 run collected 16 date-verified articles, but the post-clue candidate set was highly imbalanced: 9 sports answers, 1 entertainment answer, and no current-affairs answers. The ten answers were:

`HORNETS`, `WESTHAM`, `PUNE`, `LIVERPOOL`, `RONRIVERA`, `CARDINALS`, `BELICHICK`, `NETFLIX`, `JETS`, `TARHEELS`.

Four answers have 9 letters and one has 8 letters. Several candidates also come from the same source article. This is a poor packing/diversity profile for a 9x9 grid.

The grid diagnostics report 46 candidate subsets tried (the 10-candidate pool and the 45 possible 8-of-10 subsets), 1,052,758 search nodes, and no grid. An independent constraint-first check against the saved candidates and the current placement constraints also found no valid 8-answer arrangement. By contrast, the assignment's supplied sample answers can be arranged and validated by the unchanged grid engine.

This indicates that the saved candidate pool itself is incompatible with the current exact grid constraints; simply increasing the beam width or node limit would not solve this candidate set.

## Additional selection bug

The selector ran before clue generation and semantic clue verification. At that point `headline_answerable` had a default `False`, so the selection stage treated an unmeasured property as a verified negative. That could bias the initial candidate pool toward the source-topic persona even though many clues later proved answerable from the headline and therefore accessible to all personas.

The patch uses `None` to represent “not measured yet” and adds `selection_after_clue_verification` telemetry so that pre-verification and post-verification accessibility are not conflated.

## Topic classification bug

The generic keyword `boxing` classified “Boxing Day sales” articles as sports. The patch replaces that broad cue with more specific combat-sport phrases and adds retail/consumer-spending signals for current affairs.

## Why the grid engine is unchanged

The checker requires exactly eight intended crossword entries and connected cells. Relaxing placement rules without validating the reconstructed entries risks producing accidental extra words or merged entries. The reported failure is explained by the input candidate set; changing strict grid validation would hide the problem rather than fix it.

## What remains to be tested

The patch improves extraction guidance, compact-answer preference, topic labels, and accessibility timing. It cannot guarantee that a fresh live-news candidate set will pack. After applying it, run tests and inspect the next candidate diagnostics before spending the remaining Gemini quota on the full five-round experiment.
