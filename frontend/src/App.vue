<script setup>
import { computed, nextTick, onMounted, ref } from 'vue'
import AnswerMessage from './AnswerMessage.vue'
import { getProviders, streamChat } from './api.js'

const EXAMPLES = [
  'How does noise destroy entanglement?',
  'What are Kraus operators used for?',
  'How can decoherence be controlled?',
]
const HISTORY_MESSAGES = 6

const messages = ref([])
const question = ref('')
const providers = ref([])
const provider = ref('gemini')
const serverError = ref('')
const controller = ref(null) // set while an answer is being written
const input = ref(null)
const scroller = ref(null)

const busy = computed(() => controller.value !== null)
const missingKey = computed(() => providers.value.find((p) => p.name === provider.value)?.ready === false)

onMounted(async () => {
  input.value.focus()
  try {
    providers.value = await getProviders()
    const ready = providers.value.find((p) => p.ready)
    if (ready) provider.value = ready.name
  } catch {
    serverError.value = 'Cannot reach the server. See "Web page" in README.md.'
  }
})

/** Earlier questions with a finished answer, so the chatbot understands follow-up questions. */
function history() {
  const finished = []
  messages.value.forEach((message, i) => {
    if (message.role === 'assistant' && message.done)
      finished.push({ role: 'user', content: messages.value[i - 1].text }, { role: 'assistant', content: message.text })
  })
  return finished.slice(-HISTORY_MESSAGES)
}

async function scrollDown(always = false) {
  const box = scroller.value
  // Do not pull readers back down when they have scrolled up
  const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 120
  await nextTick()
  if (always || nearBottom) box.scrollTop = box.scrollHeight
}

async function send(text = question.value) {
  text = text.trim()
  if (!text || busy.value) return
  const body = { question: text, history: history(), provider: provider.value }
  question.value = ''
  messages.value.push(
    { role: 'user', text },
    { role: 'assistant', text: '', busy: true, done: false, passages: null, sources: [], invalid: [], error: '', stopped: false },
  )
  const answer = messages.value.at(-1)
  const current = new AbortController()
  controller.value = current
  scrollDown(true)

  try {
    await streamChat(body, (event) => {
      if (event.type === 'passages') answer.passages = event.passages
      else if (event.type === 'text') answer.text += event.text
      else if (event.type === 'error') answer.error = event.message
      else if (event.type === 'done') {
        answer.sources = event.sources
        answer.invalid = event.invalid_citations
        answer.done = true
      }
      scrollDown()
    }, current.signal)
    if (!answer.done && !answer.error) answer.error = 'The answer was cut off. Please ask again.'
  } catch (error) {
    if (current.signal.aborted) answer.stopped = true
    else answer.error = error instanceof TypeError ? 'Lost the connection to the server.' : error.message
  } finally {
    answer.busy = false
    if (controller.value === current) controller.value = null
    nextTick(() => input.value.focus({ preventScroll: true }))
  }
}

function newChat() {
  controller.value?.abort()
  messages.value = []
  input.value.focus()
}

function onEnter(event) {
  if (event.shiftKey || event.isComposing) return // Shift+Enter: new line
  event.preventDefault()
  send()
}
</script>

<template>
  <header class="top">
    <h1><span aria-hidden="true">ψ</span> Quantum paper chatbot</h1>
    <label v-if="providers.length">
      <span class="sr-only">LLM provider</span>
      <select v-model="provider" :disabled="busy">
        <option v-for="p in providers" :key="p.name" :value="p.name">{{ p.name }}{{ p.ready ? '' : ' (no key)' }}</option>
      </select>
    </label>
    <button type="button" :disabled="!messages.length" @click="newChat">New chat</button>
  </header>

  <main ref="scroller">
    <div class="column">
      <p v-if="serverError" class="notice error" role="alert">{{ serverError }}</p>
      <p v-else-if="missingKey" class="notice">
        No API key for {{ provider }}. Add it to the <code>.env</code> file, then reload this page.
      </p>

      <section v-if="!messages.length" class="welcome">
        <h2>Ask about the papers</h2>
        <p>Answers come only from the quantum physics papers in this collection. Select a number in an answer to read the passage behind it.</p>
        <ul>
          <li v-for="example in EXAMPLES" :key="example">
            <button type="button" @click="send(example)">{{ example }}</button>
          </li>
        </ul>
      </section>

      <template v-for="(message, i) in messages" :key="i">
        <p v-if="message.role === 'user'" class="question">{{ message.text }}</p>
        <AnswerMessage v-else :message="message" />
      </template>
    </div>
  </main>

  <form class="column ask" @submit.prevent="send()">
    <label class="sr-only" for="question">Your question</label>
    <textarea id="question" ref="input" v-model="question" rows="1" maxlength="2000" placeholder="Ask a question"
              @keydown.enter="onEnter"></textarea>
    <button v-if="busy" type="button" @click="controller.abort()">Stop</button>
    <button v-else type="submit" class="primary" :disabled="!question.trim()">Ask</button>
  </form>
</template>
