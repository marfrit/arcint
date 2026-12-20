# Record: the 1.9.6 head defaults decided by the operator on 2026-12-19

The operator's decisions for the 1.9.6 head, recorded here so the shipped values and the switch-default
cell agree in one place:

- **`GGML_OPENCL_FEWQ_EXACT` default 0** (operator, 19.12. 13:58). The exact few-column path is the
  opt-in (`1` or `2`), and a default start keeps the int8 few-column product. This supersedes the
  default value argued in `docs/decisions/2026-12-14-fewq-exact-default-basis.md`; that note's analysis
  of the evidence stays as written, only the shipped default moves back to 0.
- **The nine G1 decode levers ship ON as a set** (operator, 19.12. 08:43): `GGML_OPENCL_TOPK_NIB`,
  `GGML_OPENCL_PICK_WIDE`, `GGML_OPENCL_IDX_PAD_SG`, `GGML_OPENCL_KQ_GU_SPLIT`,
  `GGML_OPENCL_KQ_RED_SPLIT`, `GGML_OPENCL_KQ_RED_TAIL1`, `GGML_OPENCL_ROUTER_RED1`,
  `GGML_OPENCL_ROUTER_TAIL1`, `GGML_OPENCL_SHEXP_GATE_RED1`. One table row each in
  `ggml_cl_lever_default()` (`0568`); an environment override still wins verbatim, so `=0` is the off
  switch and `0/1/2` a mode. These nine leave the off-unless-proven set of
  `docs/decisions/2026-12-18-audited-levers-off-unless-proven.md` and are pinned at their shipped
  value 1 in the frozen half of `tests/python/test_lever_defaults.py`; the remaining audited switches
  keep that rule.
- **`GGML_OPENCL_KQ_ID2_PT` stays default off** (operator: 1.9.8). The parse in `0566` reads the
  variable and sets `-DID2_PT=1` only when it is given and non-zero.
- **The DFlash feature-source log lines are WARN** (`0578`): `DFlash target_feature=hc_mixed ->
  feature_source=attn_mix` and `DFlash feature_source = '…'`, so a release check sees the feature
  source without `-v`.
