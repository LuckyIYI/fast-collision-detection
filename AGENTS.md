# M4 Mini validation

From the repository root, run the baseline and then the optional material-grid
register with the same upstream scorer.

```sh
m4build -- bash scripts/score.sh
m4build -- bash scripts/score.sh --material-register --register-ablation --json /tmp/conv-register.json
```
