
import time
import gradio as gr
from orlena import handle_message

# Store paused agent generators separately for each session
pending_agents = {}

def respond(message, history, request: gr.Request):
    messages = []
    activity_indices = {}
    start_time = time.time()

    session_id = request.session_hash

    # Handle pending booking confirmation
    if session_id in pending_agents:

        agent_generator = pending_agents[session_id]
        decision = message.strip().lower()

        if decision not in ["confirm", "cancel"]:
            yield [
                gr.ChatMessage(
                    role="assistant",
                    content="Please reply with **Confirm** or **Cancel**."
                )
            ]
            return

        try:
            event = agent_generator.send(decision)

            while True:

                if event["type"] == "activity":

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

                elif event["type"] == "confirmation":

                    details = event["booking_details"]

                    confirmation_message = f"""
## Booking Confirmation

**Hotel:** {details['hotel']}

**Room:** {details['room_type']}

**Check-in:** {details['check_in']}

**Check-out:** {details['check_out']}

**Rooms:** {details['rooms_required']}

**Nights:** {details['nights']}

**Estimated Total:** ₹{details['total_price']:,.2f}

Please reply **Confirm** or **Cancel**.
"""

                    pending_agents[session_id] = agent_generator

                    messages.append(
                        gr.ChatMessage(
                            role="assistant",
                            content=confirmation_message
                        )
                    )

                    yield messages
                    return

                elif event["type"] == "response":

                    pending_agents.pop(session_id, None)

                    messages.append(
                        gr.ChatMessage(
                            role="assistant",
                            content=event["content"]
                        )
                    )

                if messages and messages[0].metadata:
                    total_time = round(time.time() - start_time, 2)
                    messages[0].metadata["duration"] = total_time

                yield messages

                event = next(agent_generator)

        except StopIteration:
            pending_agents.pop(session_id, None)
            return

        except Exception:
            pending_agents.pop(session_id, None)
            raise

    # Handle a new user request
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

        elif event["type"] == "agent":

            agent_generator = event["generator"]

            try:
                agent_event = next(agent_generator)

                while True:

                    if agent_event["type"] == "activity":

                        stage = agent_event["stage"]

                        if agent_event["status"] == "pending":
                            messages.append(
                                gr.ChatMessage(
                                    role="assistant",
                                    content=agent_event.get("content", ""),
                                    metadata={
                                        "title": agent_event["title"],
                                        "status": "pending"
                                    }
                                )
                            )

                            activity_indices[stage] = len(messages) - 1

                        elif agent_event["status"] == "done":
                            if stage in activity_indices:
                                index = activity_indices[stage]
                                messages[index].metadata["status"] = "done"

                    elif agent_event["type"] == "confirmation":

                        details = agent_event["booking_details"]

                        confirmation_message = f"""
## Booking Confirmation

**Hotel:** {details['hotel']}

**Room:** {details['room_type']}

**Check-in:** {details['check_in']}

**Check-out:** {details['check_out']}

**Rooms:** {details['rooms_required']}

**Nights:** {details['nights']}

**Estimated Total:** ₹{details['total_price']:,.2f}

Please reply **Confirm** or **Cancel**.
"""

                        pending_agents[session_id] = agent_generator

                        messages.append(
                            gr.ChatMessage(
                                role="assistant",
                                content=confirmation_message
                            )
                        )

                        yield messages
                        return

                    elif agent_event["type"] == "response":

                        messages.append(
                            gr.ChatMessage(
                                role="assistant",
                                content=agent_event["content"]
                            )
                        )

                    agent_event = next(agent_generator)

            except StopIteration:
                pass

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

demo.launch(share = True)