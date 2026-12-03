import gradio as gr
from ollama import Client

MODEL_NAME = "llama3.2:latest"
SYSTEM_PROMPT = "You are a helpful, concise assistant."

client = Client(host="http://localhost:11434")


def normalize_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content)


def chat_stream(message: str, history: list[dict]):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for msg in history:
        role = msg.get("role")
        if role in {"user", "assistant", "system"}:
            messages.append({
                "role": role,
                "content": normalize_content(msg.get("content", "")),
            })

    messages.append({"role": "user", "content": normalize_content(message)})

    partial_response = ""
    stream = client.chat(
        model=MODEL_NAME,
        messages=messages,
        stream=True,
    )

    for chunk in stream:
        token = chunk.message.content or ""
        partial_response += token
        yield partial_response


demo = gr.ChatInterface(
    fn=chat_stream,
    title="Ollama Llama 3.2 Chatbot",
    description=f"Local chat powered by `{MODEL_NAME}` via Ollama.",
    examples=[
        "Explain Python decorators in 3 bullet points.",
        "Write a SQL query to find duplicate emails in a users table.",
    ],
)

if __name__ == "__main__":
    demo.launch()