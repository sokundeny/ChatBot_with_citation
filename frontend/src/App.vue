<script setup>
import { computed, nextTick, onMounted, ref } from 'vue'
import AnswerMessage from './AnswerMessage.vue'
import { getProviders, search, streamChat } from './api.js'

const EXAMPLES = [
  'How does noise destroy entanglement?',
  'What are Kraus operators used for?',
  'How can decoherence be controlled?',
]
const HISTORY_MESSAGES = 6

const mode = ref('chat') // 'chat': cited answers from the LLM; 'search': passages only
const messages = ref([])
const results = ref(null) // { query, hits, busy, error } in search mode
const question = ref('')
const providers = ref([])
const provider = ref('gemini')
const serverError = ref('')
const controller = ref(null) // set while an answer is being written
const input = ref(null)
const scroller = ref(null)

const busy = computed(() => controller.value !== null)
const missingKey = computed(() => mode.value === 'chat' && providers.value.find((p) => p.name === provider.value)?.ready === false)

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

async function runSearch(text) {
  question.value = ''
  const current = { query: text, hits: [], busy: true, error: '' }
  results.value = current
  try {
    current.hits = await search(text)
  } catch (error) {
    current.error = error instanceof TypeError ? 'Lost the connection to the server.' : error.message
  } finally {
    current.busy = false
    results.value = { ...current }
    nextTick(() => input.value.focus({ preventScroll: true }))
  }
}

function setMode(next) {
  if (busy.value) return
  mode.value = next
  input.value.focus()
}

const formatRanks = (ranks) => Object.entries(ranks).map(([name, rank]) => `${name} #${rank}`).join(' · ')
const arxivLink = (hit) => (hit.paper_id?.startsWith('arxiv:') ? `https://arxiv.org/abs/${hit.paper_id.slice(6)}` : null)

async function send(text = question.value) {
  text = text.trim()
  if (!text || busy.value) return
  if (mode.value === 'search') return runSearch(text)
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
        answer.needsSources = event.needs_sources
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
  results.value = null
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
    <h1><span class="logo" aria-hidden="true">✦</span>ChatCite</h1>
    <button v-if="messages.length || results" type="button" class="ghost" @click="newChat">
      {{ mode === 'chat' ? 'New chat' : 'Clear' }}
    </button>
    <div class="switch" role="group" aria-label="Mode">
      <button type="button" :aria-pressed="mode === 'search'" :disabled="busy" @click="setMode('search')">
        <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="6.5" /><path d="M16 16l4.5 4.5" /></svg>
        Search
      </button>
      <button type="button" :aria-pressed="mode === 'chat'" :disabled="busy" @click="setMode('chat')">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 5h14v10H10l-4 4v-4H5z" /></svg>
        Chat
      </button>
    </div>
  </header>

  <main ref="scroller">
    <div class="column">
      <p v-if="serverError" class="notice error" role="alert">{{ serverError }}</p>
      <p v-else-if="missingKey" class="notice">
        No API key for {{ provider }}. Add it to the <code>.env</code> file, then reload this page.
      </p>

      <template v-if="mode === 'chat'">
        <section v-if="!messages.length" class="welcome">
          <h2>Ask the papers</h2>
          <p>Answers come only from quantum physics papers, with a source for every claim.</p>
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
      </template>

      <template v-else>
        <section v-if="!results" class="welcome">
          <h2>Search the papers</h2>
          <p>Find passages with hybrid search (BM25 + dense), without the LLM.</p>
          <ul>
            <li v-for="example in EXAMPLES" :key="example">
              <button type="button" @click="send(example)">{{ example }}</button>
            </li>
          </ul>
        </section>
        <section v-else class="results" aria-label="Search results">
          <p v-if="results.busy" class="status" role="status">Searching the papers…</p>
          <p v-else-if="results.error" class="notice error" role="alert">{{ results.error }}</p>
          <template v-else>
            <h2>{{ results.hits.length }} passages for “{{ results.query }}”</h2>
            <article v-for="(hit, i) in results.hits" :key="hit.chunk_id" class="result">
              <h3><span class="number">{{ i + 1 }}</span>{{ hit.title || 'Untitled' }}</h3>
              <p>{{ hit.text }}</p>
              <footer>
                <a v-if="arxivLink(hit)" :href="arxivLink(hit)" target="_blank" rel="noopener">Open on arXiv</a>
                <code>{{ hit.chunk_id }}</code>
                <span v-if="hit.ranks" class="ranks">{{ formatRanks(hit.ranks) }}</span>
              </footer>
            </article>
          </template>
        </section>
      </template>
    </div>
  </main>

  <div class="column dock">
    <form class="ask" @submit.prevent="send()">
      <svg class="spark" viewBox="0 0 24 24" aria-hidden="true">
        <path d="M10 2.5l1.9 5.6L17.5 10l-5.6 1.9L10 17.5l-1.9-5.6L2.5 10l5.6-1.9z" />
        <path d="M18.5 14.5l.9 2.6 2.6.9-2.6.9-.9 2.6-.9-2.6-2.6-.9 2.6-.9z" />
      </svg>
      <label class="sr-only" for="question">{{ mode === 'chat' ? 'Your question' : 'Search query' }}</label>
      <textarea id="question" ref="input" v-model="question" rows="1" maxlength="2000"
                :placeholder="mode === 'chat' ? 'Ask anything about the papers…' : 'Search the papers…'"
                @keydown.enter="onEnter"></textarea>
      <label v-if="mode === 'chat' && providers.length" class="provider">
        <span class="sr-only">LLM provider</span>
        <select v-model="provider" :disabled="busy">
          <option v-for="p in providers" :key="p.name" :value="p.name">{{ p.name }}{{ p.ready ? '' : ' (no key)' }}</option>
        </select>
      </label>
      <button v-if="busy" type="button" class="round" aria-label="Stop" @click="controller.abort()">
        <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="2" /></svg>
      </button>
      <button v-else type="submit" class="round" :aria-label="mode === 'chat' ? 'Ask' : 'Search'"
              :disabled="!question.trim() || results?.busy">
        <svg v-if="mode === 'chat'" viewBox="0 0 24 24" aria-hidden="true">
          <path d="M4 12L20 4l-5 16-3-7z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" />
        </svg>
        <svg v-else viewBox="0 0 24 24" aria-hidden="true" class="line">
          <circle cx="11" cy="11" r="6.5" /><path d="M16 16l4.5 4.5" />
        </svg>
      </button>
    </form>
  </div>
</template>
