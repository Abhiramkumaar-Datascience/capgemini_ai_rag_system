# API Contract

This backend intentionally exposes an **OpenAI-compatible** endpoint to integrate smoothly with OpenWebUI:

## POST /v1/chat/completions

### Request (subset)
```json
{
  "model": "llama3.1",
  "messages": [
    {"role":"user","content":"Hello"}
  ],
  "stream": false,
  "user": "conversation-id-123"
}
```

### Response (subset)
```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1730000000,
  "model": "llama3.1",
  "choices": [
    {
      "index": 0,
      "message": {"role":"assistant","content":"..."},
      "finish_reason": "stop"
    }
  ]
}
```

The assistant content includes a `Sources:` section for citations.
