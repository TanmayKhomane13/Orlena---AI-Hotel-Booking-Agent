import uuid
import time
import gradio as gr
from orlena import handle_message

def respond(message, history):
    messages = []
    start_time = time.time()

    for event in handle_message(message):
        if event["type"] == "intent":
            messages.append(
                gr.ChatMessage(
                    role="assistant",
                    content=f"Detected Intent: **{event['content']}**",
                    metadata={
                        "title": "Classifying Intent...",
                        "status": "done",
                    }
                )
            )
            yield messages

        elif event["type"] == "response":
            if messages and messages[-1].metadata is None:
                messages[-1].content += event["content"]
            else:
                messages.append(
                    gr.ChatMessage(
                        role="assistant",
                        content=event["content"]
                    )
                )
            yield messages

        if messages and messages[0].metadata:
            total_time = round(time.time() - start_time, 2)
            messages[0].metadata["duration"] = total_time

        yield messages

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