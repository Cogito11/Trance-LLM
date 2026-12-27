# How the CUDA engine is built

The engine builds from `trance.cu` and the headers in `native/` using `nvcc` and cuBLAS. This article is for someone reading that source for the first time. The concepts it relies on have their own articles: [tokens](article://tokens), [attention](article://attention), [blocks](article://blocks) and [training](article://training).

## The model

A standard pre-norm decoder-only Transformer. Each layer does LayerNorm, Q/K/V projections, causal attention, an output projection and a residual add, then LayerNorm, feed-forward (linear, GELU, linear) and a second residual add. Pre-norm trains more stably than putting LayerNorm after each block. A final LayerNorm and a linear head produce the vocabulary logits.

Training keeps weights, gradients and the two Adam moment buffers on the device. Inference loads just the weights. A layer holds 16 tensors: two LayerNorm gain and bias pairs, the Q, K, V and output projections with biases, and the two feed-forward weight and bias pairs.

## The tokenizer

Byte-level BPE implemented from scratch. IDs 0 to 255 are raw bytes, so any text can be encoded. ID 256 is `<eot>`, 257 is `<user>` and 258 is `<assistant>`. These three are reserved atomic tokens, never merged, which turns the loss mask and the stop condition into integer comparisons instead of text matching. Learned merges start at 259, and the vocabulary is capped at 1,024, so every token fits in 16 bits and the corpus takes half the memory it would as 32-bit integers.

- **Training merges** rescans the corpus for the most frequent adjacent pair on every iteration, so it runs only on a random sample of about 8 MB. The full dataset is still encoded and trained on; only merge discovery is sampled.
- **Encoding** uses a trie over the vocabulary and takes the longest match at each position, so the cost per character depends on the longest token, not the vocabulary size. The trie is cached and rebuilt when a tokenizer is retrained or a different model is loaded.

## Attention and the loss

Scores are `Q·Kᵗ / √dh`, then a causal softmax, then a weighted sum of V. During training, both matrix products run as one cuBLAS strided-batched call per head across the whole batch; only the softmax is a custom kernel. That kernel explicitly zeroes the masked upper triangle, so every gradient matrix product that follows is already correctly masked and the backward pass needs no masking logic of its own.

The loss is cross-entropy over assistant tokens only. The mask is built while the text is read: 1 from `<assistant>` through the closing `<eot>`, 0 elsewhere, and it survives BPE encoding. Each sequence is divided by its own count of assistant tokens, so a window that is mostly user text is not weighted differently from one that is mostly reply. See [conversation data](article://data).

Each step picks a random conversation (not a random byte offset), uses it whole if it fits in the context, or a random window inside it if not. Short conversations spill into the next one, which is harmless because `<eot>` and the mask still mark the boundaries. A batch is one flat array of `batch_size × context_length` tokens with a single forward and backward call per step.

## CUDA and cuBLAS

The linear layers dominate the cost and run through cuBLAS SGEMM, which uses tiled shared-memory matrix multiplication and its own reductions instead of the `atomicAdd`s a hand-written kernel needs. cuBLAS is column-major and Trance's data is row-major, so each call reinterprets the bytes (a row-major `M[p,q]` is a column-major `Mᵗ[q,p]`) and changes only the transpose flags and dimensions; nothing is ever physically transposed. TF32 tensor-core math is enabled at startup, which Ampere and newer GPUs use at a small, generally negligible precision cost. Everything that is not a large matrix product (embeddings, LayerNorm, GELU, Adam, softmax, cross-entropy) is a small kernel, one thread per element or row. See [CUDA, memory and model size](article://hardware).

## Generation

Generation processes the prompt in chunks of up to 128 tokens. The engine caches each layer’s keys and values, batches attention across heads and computes logits only for the last position. It then samples with temperature, top-k and top-p. It stops as soon as it samples any special token. Each message is framed as `<user>`, the message, then `<assistant>`. See [how a reply is generated](article://sampling).

## Testing the engine

`./trance test` is what to run after touching any CUDA code. It checks tokenizer training and round trips, initialization, finite outputs and causal masking, serialization, cached logits against a full forward pass, and generation, plus two checks that matter most:

- **Finite-difference gradients.** A real weight is nudged by ±0.001 and the loss change is compared with the analytic gradient, for the output layer, token embeddings and a Q projection. A subtly wrong kernel still produces *a* number; this compares it with ground truth.
- **Batch consistency.** Two sequences run together must give the same loss and gradients as two runs of one. Batching changes speed, not the math.

Extending the gradient checks to the K, V and output projections, feed-forward weights and LayerNorm gains is a sensible next step when changing those areas.

## Known limitations

- The KV cache lasts for one reply. Sliding the command-line context window changes absolute positions, so the engine rebuilds the cache when that happens.
- No context packing: a short conversation leaves the rest of its window unused.
- Special tokens in training data are found by literal string match on `<user>`, `<assistant>`, `<eot>` and `<|endoftext|>`, so a different marker convention needs a change in the data reader.
- The validation set is a fixed 64 windows. It is batched, so raising it is cheap if the curve is too noisy.
