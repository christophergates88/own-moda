# Owen's GPU on Modal

The Modal half of Owen's training for Gates HQ. `owen.py` is one A100 80 GB run (the same helper the other GPUs run)
and a small door that only Gates HQ 2 can open. `.github/workflows/modal.yml` deploys it.

Nothing private lives here. The Modal token stays in Gates HQ 2's private key store; the deploy job fetches it at run
time with GitHub's signed OIDC token (checked against this repo, this workflow file and `main`) and masks it in the log.
A fork, a pull request or any other workflow gets nothing.

Each run is capped by Modal itself at 97 minutes, one $5 run at Modal's price.
