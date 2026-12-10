import gradio as gr
from orlena import handle_message

def respond(message, history):
    yield [
        gr.ChatMessage(
            role = "assistant",
            content = "Classifying User Intent....",
            metadata = {
                "title": "Intent Classification",
                "status": "pending"
            }
        )
    ]

    for intent in handle_message(message):
        yield [
            gr.ChatMessage(
                role = "assistant",
                content = f"Detected Intent: **{intent}**",
                metadata = {
                    "title": "Intent Classification",
                    "status": "done"
                }
            )
        ]

demo = gr.ChatInterface(
    fn = respond,
    title = "ORLENA",
    description = "Your AI hotel discovery and booking assistant. Response speed is subject to GPU availability.",
    save_history = True
)

demo.launch(
    auth = ("customer", "orlena123"),
    auth_message = """
    <div style="text-align: center;">
        Welcome to <b>ORLENA</b>.<br>
        Please log in to continue.
    </div>
    """
)