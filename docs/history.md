# Historical Engines & Hardware

- **OpenVINO engine (0.1–0.7.12):** retired in 0.8.0 and removed from the codebase. Its code, packaging, and records live at git tag [`openvino-history`](https://github.com/marfrit/arcint/tree/openvino-history).
- **Intel Arc A770 (Alchemist):** retired after 1.7.0; current releases target Intel Arc Pro B70 and B60 (Battlemage / Xe2).

## Retired branches

- **`qfndev` (the commit collector):** retired for the 2.0.0 release (TQ #465); the branch model is `main` + `development` (CONTRIBUTING.md). Its record — the campaign documents (`docs/campaigns/`), the design notes, the milestone and window records, the working notes and experiments — lives at git tag [`qfndev-history`](https://github.com/marfrit/arcint/tree/qfndev-history), ending at commit `d71c7ba1` (the tip of `origin/qfndev` at retirement-prep time; re-tag if the branch moves before it is deleted). Citations "(on the `qfndev` branch)" in this tree name files at that tag: `git show qfndev-history:docs/campaigns/README.md`.
