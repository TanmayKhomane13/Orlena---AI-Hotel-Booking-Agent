import time
import gradio as gr
from orlena import handle_message

def respond(message, history):
    messages = []
    activity_indices = {}
    start_time = time.time()

    for event in handle_message(message):

        if event["type"] == "intent":
            messages.append(
                gr.ChatMessage(
                    role="assistant",
                    content=f"Detected Intent: **{event['content']}**",
                    metadata={
                        "title": "Classifying User Intent....",
                        "status": "done"
                    }
                )
            )

        elif event["type"] == "activity":

            stage = event["stage"]

            if event["status"] == "pending":
                messages.append(
                    gr.ChatMessage(
                        role="assistant",
                        content=event.get("content", ""),
                        metadata={
                            "title": event["title"],
                            "status": "pending"
                        }
                    )
                )

                activity_indices[stage] = len(messages) - 1

            elif event["status"] == "done":
                if stage in activity_indices:
                    index = activity_indices[stage]
                    messages[index].metadata["status"] = "done"

        elif event["type"] == "response":
            messages.append(
                gr.ChatMessage(
                    role="assistant",
                    content=event["content"]
                )
            )

        # Update total execution time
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
    share = True,
    auth = ("customer", "orlena123"),
    auth_message = """
    <div style="text-align: center;">
        Welcome to <b>ORLENA</b>.<br>
        Please log in to continue.<br>
    </div>
    """
)