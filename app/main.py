# https://github.com/habibakhaled20/MLops-Lab6.git

import gradio as gr
import ollama

MODEL_NAME = "llama3.2:3b"


def chat_with_ai(message, history):

    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant. Answer clearly and simply."
        }
    ]

    # Add previous conversation
    for item in history:

        if isinstance(item, dict):

            role = item.get("role")
            content = item.get("content", "")

            # Convert list of text blocks into a string
            if isinstance(content, list):
                content = "\n".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                    and part.get("type") == "text"
                )

            # Add only valid user and assistant messages
            if role in ["user", "assistant"] and isinstance(content, str):
                if content.strip():
                    messages.append({
                        "role": role,
                        "content": content
                    })

    # Add current message
    messages.append({
        "role": "user",
        "content": message
    })

    # Get response from Ollama
    response = ollama.chat(
        model=MODEL_NAME,
        messages=messages
    )

    return response["message"]["content"]


# Create Gradio interface
demo = gr.ChatInterface(
    fn=chat_with_ai,
    title="My Local AI Assistant",
    description="Chat with your own local AI model powered by Ollama!",
    examples=[
        "Hello! Introduce yourself.",
        "Explain Machine Learning simply.",
        "Write a Python function to calculate factorial."
    ]
)


# Launch application
if __name__ == "__main__":
    demo.launch()
