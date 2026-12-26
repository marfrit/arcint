#!/usr/bin/env python3
'''echo "this cell runs under python3, not a shell: nothing in this file is shell text" >&2; exit 1 # '''
"""The switches 1.9.7 adds ship off, and the cell says so without a card.

off-unless-proven (docs/decisions/2026-12-18-audited-levers-off-unless-proven.md) is about the
OpenCL lever table; the serving switches of this release are read somewhere else, by arcint's own
code or by the llama.cpp patches beside it, so the same rule is held here, by reading the source:

  * every new serving switch is off with its variable unset - the parse must yield 0 (or false) for
    an unset variable, never 1 - and every one has a `_CHECK` sibling where a comparison against the
    unfused path exists;
  * the deferred drafter injection of the DFlash2 candidate is 0 (it shipped 1 in the candidate
    work, unmeasured);
  * a rejected-row condition in that path warns instead of throwing: an exception out of accept() or
    seq_rm() ends a served request, and the surface has no way to answer it.

The values are pinned per switch, with the file and the statement each pin reads, so a flip is a
deliberate edit here and a test failure there. Device-free: source text only.
"""
import os
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "src" / "exec" / "backend_llama.cpp"
SPEC = ROOT / "src" / "exec" / "llama_spec.cpp"
DFLASH = ROOT / "src" / "exec" / "llama_dflash.cpp"

# switch -> (file, the statement that decides it, the value an unset variable must yield)
PINS = {
    "ARCINT_MASK_DEV": (BACKEND,
                        'getenv("ARCINT_MASK_DEV"); return e != nullptr && std::atoi(e) != 0; }();', 0),
    "ARCINT_MASK_DEV_CHECK": (BACKEND,
                              'getenv("ARCINT_MASK_DEV_CHECK"); return e != nullptr && std::atoi(e) != 0; }();', 0),
    "ARCINT_SPEC_TOPK": (BACKEND,
                         'return e != nullptr ? std::atoi(e) != 0 : false;', 0),
    "ARCINT_DRAFT_HEAD_ARGMAX_DEV": (SPEC,
                                     'argmax_dev_ = e != nullptr && std::atoi(e) != 0;', 0),
    "ARCINT_DFLASH_DEFER_INJECT": (DFLASH,
                                   'defer_inject_ = defer_env != nullptr && std::atoi(defer_env) != 0;', 0),
    "ARCINT_DFLASH_WALK": (DFLASH,
                           'bool want_walk = walk_env != nullptr && std::atoi(walk_env) != 0;', 0),
    "ARCINT_DFLASH_WALK_CHECK": (DFLASH,
                                 'bool want_walk_check = walk_chk_env != nullptr && std::atoi(walk_chk_env) != 0;', 0),
    "ARCINT_VERIFY_WALK_DEV": (BACKEND,
                               'return e != nullptr ? std::atoi(e) != 0 : false;', 0),
    "ARCINT_MTP_MIN_P_DEV": (SPEC,
                             'min_p_dev_ = e != nullptr && std::atoi(e) != 0;', 0),
    "ARCINT_MTP_MIN_P_DEV_CHECK": (SPEC,
                                   'min_p_dev_check_ = chk != nullptr && std::atoi(chk) != 0;', 0),
}

# the llama.cpp switches this release adds, pinned the same way in the patch text that carries them
PATCH_PINS = {
    "GGML_OPENCL_GET_TENSOR_ASYNC": ("0590-*.patch",
                                     'getenv("GGML_OPENCL_GET_TENSOR_ASYNC"); return e != nullptr && atoi(e) != 0; }();'),
    "LLAMA_SAMPLED_IDS_READ_ASYNC": ("0591-*.patch",
                                     'getenv("LLAMA_SAMPLED_IDS_READ_ASYNC"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_MUL_MM_ID_IQ3_S_2D": ("0595-*.patch",
                                      'getenv("GGML_OPENCL_MUL_MM_ID_IQ3_S_2D"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_MUL_MM_ID_IQ3_S_WIDE": ("0594-*.patch",
                                        'getenv("GGML_OPENCL_MUL_MM_ID_IQ3_S_WIDE"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_KQ_ID_Q4K_UNROLL": ("0593-*.patch",
                                    'static const bool q4u_on = q4u_env != nullptr && atoi(q4u_env) != 0;'),
    "GGML_OPENCL_F32MM_K2560": ("0596-*.patch",
                                'getenv("GGML_OPENCL_F32MM_K2560"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_KQ_MM_ID_Q4K_I8": ("0592-*.patch",
                                   'getenv("GGML_OPENCL_KQ_MM_ID_Q4K_I8"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_GET_ROWS_NVFP4": ("0599-*.patch",
                                   'getenv("GGML_OPENCL_GET_ROWS_NVFP4"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_NVFP4_MM": ("0601-*.patch",
                             'getenv("GGML_OPENCL_NVFP4_MM"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_NVFP4_I8": ("0602-*.patch",
                             'getenv("GGML_OPENCL_NVFP4_I8"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_NVFP4_I8_WIDE": ("0602-*.patch",
                                  'getenv("GGML_OPENCL_NVFP4_I8_WIDE"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_MXFP4_MM": ("0603-*.patch",
                             'getenv("GGML_OPENCL_MXFP4_MM"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_Q4_0_ID_I8": ("0604-*.patch",
                                'getenv("GGML_OPENCL_Q4_0_ID_I8"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_Q4_0_ID_I8_WIDE": ("0604-*.patch",
                                     'getenv("GGML_OPENCL_Q4_0_ID_I8_WIDE"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_NGPT_SLERP_SLM": ("0597-*.patch",
                                   'getenv("GGML_OPENCL_NGPT_SLERP_SLM"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_HC_POST_RINV": ("0598-*.patch",
                                 'getenv("GGML_OPENCL_HC_POST_RINV"); return e != nullptr && atoi(e) != 0; }();'),
    "GGML_OPENCL_HC_PRE_Q8_1": ("0598-*.patch",
                                'getenv("GGML_OPENCL_HC_PRE_Q8_1"); return e != nullptr && atoi(e) != 0; }();'),
}

# the switches that must have a comparison arm beside them
CHECKS = {
    "ARCINT_SPEC_TOPK": ("ARCINT_SPEC_TOPK_CHECK", BACKEND),
    "ARCINT_VERIFY_WALK_DEV": ("ARCINT_VERIFY_WALK_DEV_CHECK", BACKEND),
    "ARCINT_MASK_DEV": ("ARCINT_MASK_DEV_CHECK", BACKEND),
    "ARCINT_MTP_MIN_P_DEV": ("ARCINT_MTP_MIN_P_DEV_CHECK", SPEC),
    "GGML_OPENCL_GET_TENSOR_ASYNC": ("GGML_OPENCL_GET_TENSOR_ASYNC_CHECK",
                                     ROOT / "contrib" / "llama.cpp" / "patches"),
}


def norm(text):
    return " ".join(text.split())


class NewSwitchDefaults(unittest.TestCase):
    def test_every_pinned_switch_ships_off(self):
        for name, (path, statement, want) in sorted(PINS.items()):
            self.assertTrue(path.is_file(), "%s is missing" % path)
            text = path.read_text() if path.is_file() else ""
            self.assertIn(norm(statement), norm(text),
                          "%s: the parse this pin reads moved: %r" % (name, statement))
            # the parse must be the "unset is off" form: `!= 0` on the variable, never `== nullptr ||`
            self.assertNotIn(name + '") == nullptr ||', text,
                             "%s ships on with the variable unset" % name)
            self.assertNotIn(name + '") != nullptr ? std::atoi(e) != 0 : true', text,
                             "%s ships on with the variable unset" % name)
            self.assertEqual(want, 0)

    def test_every_new_switch_has_its_check_arm(self):
        for switch, (check, where) in sorted(CHECKS.items()):
            if where.is_dir():
                files = sorted(where.glob("0587-*.patch")) + sorted(where.glob("0590-*.patch"))
                text = "\n".join(f.read_text(errors="replace") for f in files)
            else:
                text = where.read_text() if where.is_file() else ""
            self.assertIn(check, text, "%s has no %s arm" % (switch, check))

    def test_the_llama_side_switches_ship_off(self):
        # the two reads 0590/0591 add are pinned in the patch text: `!= 0` on the variable, so unset is off
        for name, (glob, statement) in sorted(PATCH_PINS.items()):
            files = sorted((ROOT / "contrib" / "llama.cpp" / "patches").glob(glob))
            self.assertEqual(len(files), 1, "%s: no patch matches %s" % (name, glob))
            text = files[0].read_text()
            self.assertIn(norm(statement), norm(text),
                          "%s: the parse this pin reads is not in %s" % (name, files[0].name))
            self.assertNotIn('%s"); return e == nullptr ||' % name, text,
                             "%s ships on with the variable unset" % name)

    def test_the_dflash_defer_switch_is_off_and_does_not_throw(self):
        text = DFLASH.read_text()
        self.assertIn("bool                  defer_inject_ = false;", text,
                      "the deferred injection must ship off (it shipped on in the candidate work)")
        self.assertNotIn("throw std::runtime_error(\"DFlash2 draft injection failed\")", text,
                         "a rejected-row condition throws out of accept()/seq_rm()")
        # both injection sites warn, and the warning names the row count
        self.assertEqual(text.count("log::warn(\"dflash\", \"DFlash2 draft injection"), 2,
                         "there are two injection sites (accept, a cut) and each must warn")
        for call in ("void accept(int seq, int n_accepted) override", "bool seq_rm(int seq, size_t from) override"):
            body = text.split(call, 1)[1].split("\n    }", 1)[0] if call in text else ""
            self.assertNotIn("throw", body, "%s throws on a rejected-row condition" % call)

    def test_the_switches_are_documented(self):
        rows = (ROOT / "docs" / "switches.md").read_text()
        for name in list(PINS) + [c for c, _ in CHECKS.values()] + list(CHECKS):
            self.assertIn(name, rows, "docs/switches.md has no row for %s" % name)


if __name__ == "__main__":
    unittest.main()