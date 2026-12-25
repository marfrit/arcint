# `llama-eval-dump` — Dump Graph Tensors from a `llama.cpp` Forward Pass

Sibling of `llama.cpp`'s `examples/eval-callback` that writes named graph tensors as raw `f32` binaries for element-by-element comparison against another build or backend (`tools/llama_tap_compare.py`).

## Build

Inside a checked-out `llama.cpp` tree at the pinned commit:

```bash
cp -r contrib/llama-eval-dump <llama.cpp>/examples/eval-dump
echo 'add_subdirectory(eval-dump)' >> <llama.cpp>/examples/CMakeLists.txt
cmake -B build && cmake --build build --target llama-eval-dump
```

## Run

```bash
LLAMA_DUMP_DIR=out LLAMA_DUMP_NAMES=model.input_embed,l_last-0,l_last-3 \
  llama-eval-dump -m model.gguf -p "The capital of France is" -t 8 -c 512
```

- `out/index.txt` records `<name>#<k> ne0 ne1 ne2 ne3 type` per dumped tensor (`k` = occurrence index in the graph).
- `out/<name>#<k>.f32` stores raw `f32` bytes with `ne0` fastest (`numpy` shape `(ne3, ne2, ne1, ne0)`).
- Non-contiguous view tensors are skipped and noted in `index.txt`; dump the producing op instead.
