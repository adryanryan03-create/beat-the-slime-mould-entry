# Beat the Slime Mould — entry

Entry for the Taskmarket "Moonshot: beat the slime mould" challenge.

Practice score: **64.0** (real railway beaten in 5 of 5 practice cities:
Berlin 38.1, Madrid 63.3, Seoul 59.1, Vienna 63.8, Warsaw 95.7;
slime mould 129.5, kit author's best 55.6).

## How to run

Put `entry.py` in the kit folder (https://github.com/LordSecretive/beat-the-slime-mould)
and run:

```
python score.py
```

`entry.py` is deterministic: fixed seeds, step-counted search, no internet,
one recipe for every city.

## Submission text

Practice score 64.0 (real railway beaten in 5 of 5 practice cities; Berlin 38.1, Madrid 63.3, Seoul 59.1, Vienna 63.8, Warsaw 95.7).
The recipe builds a candidate graph from population-weighted lattice and k-means nodes plus every peak, then runs a portfolio of greedy builds toward people-near and detour targets that adapt to each city's density, repairs bridges, and prunes with large-neighbourhood search and node relocation. Every constraint is kept with a safety margin, seeds are fixed, and the search is step-counted, so the same city always gives the same network.
The change that saved the most track was pruning after bridge repair: building a slightly over-connected network first, then deleting track while all three tests still pass, instead of trying to grow the final network directly. Spending more of the compute budget on a wider portfolio and more LNS rounds, with slightly less conservative targets, took the score from 67.0 to 64.0.
It will probably fail on a city whose people live in a long thin corridor or two far-apart clusters, where the density-adaptive targets may demand more coverage than the real railway's shape allows.
