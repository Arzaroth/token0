# Chat

Without `tokens=` or `prompt=` on the command line, the kernel boots into a
chat on COM1, the screen (VGA text, or the framebuffer under UEFI) and the PS/2 keyboard
(`kernel/chat.asm`, `kernel/keyboard.asm`).

```
> What is the capital of France?
The capital of France is **Paris**.
[9 tokens, 368.5 tok/s prefill, 9 typed ahead, 95.4 tok/s decode, context 30/2048]
```

- **Input**: `read_line` polls COM1 and the keyboard together and echoes on
  both outputs. CR, LF and CRLF end a line; empty lines are ignored;
  backspace (BS or DEL) removes a whole UTF-8 character; other control bytes
  are dropped. Lines hold up to 4096 bytes. Once no byte has come for
  20 ms it calls an idle function; until then, and when that has nothing to
  do, it warms the model ([performance](../architecture/performance.md)).
  The pause matters on a real UART: COM1 holds 16 bytes (1.4 ms at 115200
  baud), one when its FIFO stayed off, so a forward pass started mid-paste
  would lose input.
- **Typing ahead**: the chat's idle function feeds the next turn's prompt
  into the cache while the line is still being typed, at most one prefill
  block (`prefill_max` tokens) per call so a key never waits longer than one
  block's forward pass. First the opening
  `<|im_start|>user\n`, then every pretoken of the line that ends before
  the line does: `pretoken_end` only looks forward, so typing more cannot
  change such a pretoken, and the pieces encode to the start of the whole
  line's tokens (`host/model_tests.blood` checks this against Hugging Face). Each
  fed piece leaves a mark (bytes covered, ids); a backspace past a mark, or
  a mark that ends the line again, rolls `pos` back to the previous one, and
  the cache entries past `pos` are overwritten later. `read_line` keeps the
  shortest the line has been since the last idle call (`line_low`), so a
  burst of backspaces between two calls is not missed. Command lines feed
  nothing past the opening, and a turn that ends up not fitting the context
  rolls back to where it started. At Enter the turn prefills only what
  is left, in blocks: the last pretoken and the closing template.
- **A turn**: the message goes through the chat template
  ([tokenizer](../architecture/tokenizer.md)), then greedy generation
  prints each token's bytes as it comes, until `<|im_end|>`,
  `<|endoftext|>`, `n=` tokens, or two positions before the context ends.
  The turn is then closed in the cache with `<|im_end|>` and a newline, so
  the next message continues the conversation. The status line gives the
  tokens generated, the prefill rate of the prompt tokens fed after Enter,
  how many were typed ahead (when any were), the decode rate (TSC-timed,
  printing included) and the context used.
- **Context full**: a message that does not fit (with room for one token of
  reply) is refused with `context full: /clear starts over`.
- **Output**: COM1 gets raw bytes, with LF sent as CRLF; the screen shows
  ASCII and `?` for each non-ASCII character.

| Command | Effect |
|---|---|
| `/clear` | forget the conversation (position back to 0) |
| `/think` | leave the `<think>` block to the model from the next turn |
| `/nothink` | answer directly (the default): an empty think block in the template |
| `/halt` | print `bye` and exit (QEMU status 1) |
| anything else starting with `/` | list the commands |

`prompt=` runs a single turn from the command line and exits.

## Sources

- [kernel/chat.asm](../../kernel/chat.asm), [kernel/keyboard.asm](../../kernel/keyboard.asm), [kernel/tokenizer.asm](../../kernel/tokenizer.asm),
  [host/chat_tests.blood](../../host/chat_tests.blood), [host/model_tests.blood](../../host/model_tests.blood)
