# Turn re-read after a long reply (2026-12-09)

Copied from the author's research notes (`reports/turn-reread-20261209/README.md`; [index](../README.md)). File names without a directory are in that folder. Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Why a new user message sometimes re-reads the whole previous reply (omp2, qwen4gsq-384k, v7s).

- Cause: at temperature 1.0 the model sometimes samples a non-canonical token split (` m`+`ip`+`maps`; the tokenizer
  gives ` mip`+`maps`). The next request sends the reply back as text, the server re-tokenizes it canonically, and the
  token prefix match stops at the split. Qwen4's delta-net state can only go back to a checkpoint, and checkpoints are
  only created while reading a prompt (`tools/server/server-context.cpp` 4373-4577), the last one 4 tokens before the
  previous prompt's end. So the server re-reads the whole generation plus 4 tokens, wherever the split is.
- Not omp: omp sends reasoning and content back byte for byte (stub capture), with the same template kwargs as the probe.
- Real case: session request at 00:28:15 re-read 3,257 tokens (prev gen 3,253 + 4), 0.88 s; server f_keep 0.976 /
  f_sim 0.975 put the split 540-603 tokens into the reply's thinking.
- Trials (results.json): 16 streamed + 16 non-streamed list-heavy replies (414-6,000 tokens), each followed by a second
  user turn: 3 + 3 full re-reads. In the non-streamed ones (complete token ids from `n_probs`) all three misses sit
  exactly at a non-canonical split (` GTA`+`O`, ` m`+`ip`+`maps`, `/`+`imp`+`ost`); no split, no miss.
  Streamed `logprobs` omit some `\n` tokens, so their ids are not usable for this.
- Fix options (not tried): reuse the cached tokens when the cached text is a prefix of the new prompt's text (no
  re-read at all), or checkpoints during generation (bounds the re-read, 63 MiB each, competes with CHECKPOINTS=8).

## Fix: runtime v7t (adopted 2026-12-09)

`patches/v7t/`: prompt resync in `launch_slot_with_task`. For prompts rendered from messages, from the common prefix
the cached and prompt tokens are walked byte by byte; where both spell the same bytes the prompt takes the cached tokens
(`server_tokens::replace_text`, media after the range move with it) and the message spans move too. Control tokens and
media must be the same tokens; token-id prompts keep their tokens; `LLAMA_PROMPT_RESYNC=0` turns it off.

- results-v7t.json: 40 two-turn trials (16 streamed, 16 non-streamed, 8 streamed with an image in both user turns):
  5 splits (server log `prompt resync: ...`), 0 full re-reads.
- Seeded splits (`/completion` with token ids, then the chat request): 1 and 2 splits reuse to the end; an image after
  the range is read; a text change after or before the split still ends the prefix; the user-message checkpoint moves
  with the range (rollback to 109 / 110).
- greedy/: greedy-cmp on 6 prompts, v7s against v7t: 6/6 identical, decode the same.
- make check, runtime, smoke, integration pass on v7t.
