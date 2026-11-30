# Chat

Without `tokens=` or `prompt=` on the command line, the kernel boots into a
chat on COM1, the screen (VGA text, or the framebuffer under UEFI) and the PS/2 keyboard
(`kernel/chat.asm`, `kernel/keyboard.asm`).

```
> What is the capital of France?
The capital of France is **Paris**.
[9 tokens, 93.3 tok/s prefill, 104.3 tok/s decode, context 30/2048]
```

- **Input**: `read_line` polls COM1 and the keyboard together and echoes on
  both outputs. CR, LF and CRLF end a line; empty lines are ignored;
  backspace (BS or DEL) removes a whole UTF-8 character; other control bytes
  are dropped. Lines hold up to 4096 bytes.
- **A turn**: the message goes through the chat template
  ([tokenizer](../architecture/tokenizer.md)), then greedy generation
  prints each token's bytes as it comes, until `<|im_end|>`,
  `<|endoftext|>`, `n=` tokens, or two positions before the context ends.
  The turn is then closed in the cache with `<|im_end|>` and a newline, so
  the next message continues the conversation. The status line gives the
  tokens generated, the prompt's prefill rate, the decode rate (TSC-timed,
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

- `kernel/chat.asm`, `kernel/keyboard.asm`, `kernel/tokenizer.asm`,
  `tests/test_chat.py`
