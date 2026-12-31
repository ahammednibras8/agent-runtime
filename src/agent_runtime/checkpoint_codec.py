from agent_runtime.messages import Message, Role


def encode_message(message: Message) -> dict[str, object]:
    if type(message) is not Message or message.usage is not None:
        raise ValueError("Only plain messages without usage are supported")

    return {
        "type": "message",
        "role": message.role.value,
        "content": message.content,
    }


def decode_message(data: dict[str, object]) -> Message:
    match data:
        case {"type": "message", "role": str(role), "content": str(content)} if (
            len(data) == 3
        ):
            return Message(Role(role), content)
        case _:
            raise ValueError("Invalid message record")
