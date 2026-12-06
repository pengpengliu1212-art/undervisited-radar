# Undervisited Radar

Ranks the games under 25,000 visits in one snapshot of Roblox game records by how
likely each is to pass 100,000 visits within the following 30 days, from the shape
of its last 14 days of daily visits, its favorites-per-visit and its session length,
with the whole platform's drift deciding how many picks to name.

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/pengpengliu1212-art/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/pengpengliu1212-art/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## Run

`python3 main.py` reads every `/input/<id>.in` and writes `/output/<id>.out` as
`{"ranked": [...]}`. `python3 fit.py <kit>` refits the coefficients `main.py` carries
on the kit's 12 public practice snapshots.
