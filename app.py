import gradio as gr
from orlena import handle_message

def respond(message, history):
    for event in handle_message(message):
        
        if event["type"] == "intent":
            yield gr.ChatMessage(
                role = "assistant",
                content = f"Detected Intent: **{event['content']}**",
                metadata = {
                    "title": "Classifying Intent...",
                    "status": "done"
                }
            )

        elif event["type"] == "response":
            yield event["content"]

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