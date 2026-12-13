"""Render what PR #525's chat continuation sends to Qwen3, without a server."""
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
t = tok.chat_template
i = t.find("message.role == \"assistant\"")
print("---- template, assistant branch ----")
print(t[i - 200:i + 1400])
user = [{"role": "user", "content": "Q?"}]
cases = {
    "cut in reasoning": {"role": "assistant", "content": "", "reasoning_content": "Let me think. First,"},
    "cut in content": {"role": "assistant", "content": "The answer is ", "reasoning_content": "I reasoned."},
    "content with trailing newline": {"role": "assistant", "content": "Line one\n\n", "reasoning_content": "r"},
}
for name, msg in cases.items():
    s = tok.apply_chat_template(user + [msg], tokenize=False, continue_final_message=True, add_generation_prompt=False)
    print(f"---- {name} ----\n{s!r}")
