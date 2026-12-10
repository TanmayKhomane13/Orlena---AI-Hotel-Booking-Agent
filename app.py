import gradio as gr

def respond(message, history):
    return f"You said: {message}"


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