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
  value in the frozen half of `tests/python/test_lever_defaults.py`; the remaining audited switches
  keep that rule.
- **The nine ship in the modes the proof arm carried** (operator audit ruling, 20.12. 21:29). The
  measured arm of the release suite carries its decode set in one lever list (`G1NINE` in its
  `run.sh`), and that list is the arm the recorded results were taken with: `TOPK_NIB=2`,
  `PICK_WIDE=1`, `IDX_PAD_SG=1`, `KQ_GU_SPLIT=1`, `KQ_RED_SPLIT=1`, `KQ_RED_TAIL1=2`,
  `ROUTER_RED1=1`, `ROUTER_TAIL1=2`, `SHEXP_GATE_RED1=1`. The table row each is therefore
  `TOPK_NIB` 2, `ROUTER_TAIL1` 2 and `KQ_RED_TAIL1` 2, the other six 1 — the value the proof was
  taken at, not a mode nobody measured. `=0` still turns a row off and `0/1/2` still reads as a mode.
- **`GGML_OPENCL_MV_Q8_FLAT_MC` default 0** (operator audit ruling, 20.12. 21:29). The flat
  few-column product changes the numerics of the products it takes and was slower alone than the flat
  kernel in the lane that wrote it (inject 8192x260 26.9 -> 37.2 us, MUL_MAT 11,030 -> 11,163 us a
  step), so it ships behind its own switch: a start asks for it with the variable, and it is off
  unless set. A `GGML_OPENCL_FEWQ_EXACT=1` start sets it to 8 by itself (that arm's own decision,
  above); with the shipped `FEWQ_EXACT=0` the int8 few-column product serves those columns first, so
  a default start reaches neither. The switch is in the audited half of the cell and pinned at 0
  (a served speed row is what would change that).
- **`GGML_OPENCL_KQ_ID2_PT` stays default off** (operator: 1.9.8). The parse in `0566` reads the
  variable and sets `-DID2_PT=1` only when it is given and non-zero.
- **The DFlash feature-source log lines are WARN** (`0578`): `DFlash target_feature=hc_mixed ->
  feature_source=attn_mix` and `DFlash feature_source = '…'`, so a release check sees the feature
  source without `-v`.
- **The off-unless-proven rule admits a prefill proof** (operator audit ruling, 20.12. 21:29): a
  prompt-side fusion cannot state a decode-path KL, so the rule now also accepts a prompt-side
  measurement - byte-exact CHECK rows on the shipped tree (0 differing), a mean KL against the
  all-off baseline arm, the argmax agreement and a byte-identical answer set (extended to this
  shape on 21.12.). See `docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`.
- **The three prefill levers ship ON** (operator ruling, 21.12. 06:30, measurement-gated): the
  prefill-on/off arm passed all three on both served models (0 differing CHECK rows, mean KL 0.0000
  nats against the all-off arm, argmax agreement 1.0000, byte-identical answers), so
  `GGML_OPENCL_CVT_FUSE` ships 7, `GGML_OPENCL_F32MM_BM` 1, `GGML_OPENCL_F32MM_GATE1` 1 and
  `GGML_OPENCL_HC_NORM_ROW` 1, each with `=0` as its kill switch. Their proofs are sections of the
  off-unless-proven record; the rows are in `docs/prefill-lever-proofs.md`.