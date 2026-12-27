# Publishing to GitHub and obtaining a Zenodo DOI

The repository has been created at:

<https://github.com/yjy0510creator/hida2027-coati-ldm-tcm>

It is public. To obtain a citable DOI for the release:

1. Sign in at <https://zenodo.org> with the same account that owns the repository (or any account
   with permission to the repository).
2. Open **Settings → GitHub** in Zenodo and enable the repository
   `yjy0510creator/hida2027-coati-ldm-tcm`. This stores a webhook; it must be enabled **before**
   the GitHub release is published.
3. In GitHub, go to **Releases → Draft a new release**, choose tag `v1.0.0`, title
   `HIDA 2027 code and data v1.0.0`, and publish it. Zenodo archives the release and mints a DOI.
4. Add the DOI badge to `README.md` and `CITATION.cff` once it is issued.

Zenodo does not accept pushes from this session because no Zenodo token is available. Do not
publish the GitHub release until the Zenodo webhook is enabled, otherwise that release will not
be archived automatically. A second release can be made later if needed.

Before any new release, run a final check:

```bash
python scripts/1621_dataset_audit.py
python scripts/1622_new_analyses.py
python scripts/1623_basis_check.py
python scripts/1629_eval_composition.py
python scripts/1644_extra_seed_eval.py
python scripts/1652_eval_singleprop_seed102.py
python scripts/1653_l2_unique_trend.py
```

and verify that no local paths or credentials are present:

```bash
git grep -n -E "C:\\\\Users|D:\\\\longyao|ghp_|zenodo_token"
```
