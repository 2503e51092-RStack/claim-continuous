# Publishing `claim-continuous` to GitHub and Zenodo

> **Important:** Two connected repositories must **not** share one Zenodo record. Mint a **new Zenodo concept DOI** specifically for `claim-continuous` and link it to the frozen CLAIM record (`10.5281/zenodo.25120855`).

## 1. GitHub Setup

1. Create repository `2503e51092-RStack/claim-continuous`.
2. Push `main` and verify `.github/workflows/ci.yml` passes (`pytest -q tests` and `bash repro/run_all.sh`).
3. Tag release:
   ```bash
   git tag -a v0.1.0 -m "claim-continuous v0.1.0"
   git push origin v0.1.0
   ```

## 2. Zenodo Deposit & Interlinking

1. Enable GitHub–Zenodo integration for `2503e51092-RStack/claim-continuous` (or upload the release archive manually).
2. Publish release `v0.1.0` on GitHub to mint a new Zenodo concept DOI.
3. Under Zenodo **Related identifiers**, add:
   - `IsSupplementTo` → `10.5281/zenodo.25120855` (CLAIM record DOI)
   - `References` → `10.5281/zenodo.25120855` (CLAIM record DOI)
4. Update `CITATION.cff` (`doi:`) and `README.md` with the minted Zenodo DOI, then commit and re-tag if needed.
