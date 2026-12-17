export async function getProviders() {
  const response = await fetch('/api/providers')
  if (!response.ok) throw new Error()
  return response.json()
}

/** Ask a question and call onEvent for each event the server streams (see Chatbot.stream in backend/app/services/chatbot.py). */
export async function streamChat(body, onEvent, signal) {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!response.ok) throw new Error(`The server returned an error (${response.status}).`)

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += value
    const lines = buffer.split('\n')
    buffer = lines.pop() // the last line may not be complete yet
    for (const line of lines) if (line) onEvent(JSON.parse(line))
  }
}
