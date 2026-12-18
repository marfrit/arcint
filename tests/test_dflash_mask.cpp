// The drafter's mask token id (src/exec/dflash_mask.h): the vocabulary's when it has one, and
// for a drafter-only GGUF - tokenizer.ggml.model = "no_vocab", whose vocabulary resolves no mask
// token - the id the file declares in tokenizer.ggml.mask_token_id, inside the drafter's
// vocabulary.
//
// Red cases, each run and seen failing before it was restored:
//   (a) the declaration dropped (from_vocab returned unconditionally): the declaration cell
//       fails -- that is the loader's whole path for a drafter-only file;
//   (b) the bound check dropped (whatever the file says is taken): the outside-the-vocabulary
//       cell fails -- an id past the vocabulary would fill the draft's rows with it;
//   (c) the declaration read before the vocabulary: the vocabulary cell fails -- the file's
//       key is the fallback for a vocabulary without a mask token, not an override.
#include "exec/dflash_mask.h"
#include "harness.h"

using namespace lgc;

TEST(dflash_mask_from_the_vocabulary) {
    CHECK_EQ(dflash_mask_token(5, "13", 100), 5);
    CHECK_EQ(dflash_mask_token(0, nullptr, 100), 0);   // id 0 is a mask id, not a missing one
}

TEST(dflash_mask_from_the_declaration) {
    CHECK_EQ(dflash_mask_token(kDflashNoToken, "13", 100), 13);
    CHECK_EQ(dflash_mask_token(kDflashNoToken, "0", 100), 0);
    CHECK_EQ(dflash_mask_token(kDflashNoToken, "99", 100), 99);   // the vocabulary's last id
}

TEST(dflash_mask_declaration_outside_the_vocabulary) {
    CHECK_EQ(dflash_mask_token(kDflashNoToken, "100", 100), kDflashNoToken);
    CHECK_EQ(dflash_mask_token(kDflashNoToken, "-1", 100), kDflashNoToken);
    CHECK_EQ(dflash_mask_token(kDflashNoToken, "-13", 100), kDflashNoToken);
}

TEST(dflash_mask_without_a_declaration) {
    CHECK_EQ(dflash_mask_token(kDflashNoToken, nullptr, 100), kDflashNoToken);
}