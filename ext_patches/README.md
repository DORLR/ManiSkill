# Our changes to the four official baseline repositories

`ext/` is gitignored in this repository (each baseline is its own git checkout). This folder records our changes
so that the exact baseline code can be rebuilt from upstream.

| Baseline | Upstream | Base commit |
|---|---|---|
| DreamerV3 | https://github.com/danijar/dreamerv3 | e01491fad6434b2245a3b8ca201dd7faedcc458c |
| RLPD | https://github.com/ikostrikov/rlpd | c90fd4baf28c9c9ef40a81460a2e395092844f88 |
| TD-MPC2 | https://github.com/nicklashansen/tdmpc2 | 332f19e4aba4bffe2dc736f45ea7f7bdc585903a |
| WSRL | https://github.com/zhouzypaul/wsrl | ad4dc1248a138bc15d6e053f2d1dba1b8cfbaca2 |

Each folder holds:

- `committed.mbox`: our local commits on top of the base commit (`git format-patch --stdout base..HEAD`).
  The AutoDL container ran exactly this state (file hashes checked on 2026-12-14).
- `uncommitted.diff`: later working-tree edits on rs2 (HANDOFF sections 31 and 32: input-standardisation check,
  extra snapshots, BC tanh actor, checkpoint count). Not present on the container.

Rebuild one baseline:

```bash
git clone https://github.com/danijar/dreamerv3 ext/dreamerv3
cd ext/dreamerv3
git checkout e01491fad6434b2245a3b8ca201dd7faedcc458c
git am --keep-cr ../../ext_patches/dreamerv3/committed.mbox
git apply ../../ext_patches/dreamerv3/uncommitted.diff
```

Checked on 2026-12-14: applying both files to each upstream base reproduces all 215 code files of `ext/` on rs2
byte for byte.
