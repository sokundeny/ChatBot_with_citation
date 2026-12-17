<script setup>
import { computed, nextTick, ref } from 'vue'
import { renderAnswer } from './markdown.js'

const props = defineProps({ message: { type: Object, required: true } })

const html = computed(() => renderAnswer(props.message.text))
const root = ref(null)
const open = ref(new Set())

// While the answer is being written, the cited numbers are not checked yet
const sources = computed(() => props.message.sources)
const status = computed(() => (props.message.passages ? 'Reading the passages…' : 'Searching the papers…'))
const uncited = computed(
  () => props.message.done && !sources.value.length && !props.message.text.includes('could not find this'),
)

function toggle(number) {
  open.value.has(number) ? open.value.delete(number) : open.value.add(number)
}

async function onClick(event) {
  const number = Number(event.target.closest('[data-source]')?.dataset.source)
  if (!sources.value.some((source) => source.number === number)) return
  open.value.add(number)
  await nextTick()
  const card = root.value.querySelector(`[data-card="${number}"]`)
  card.scrollIntoView({ block: 'nearest' })
  card.querySelector('button').focus({ preventScroll: true })
}

const arxivLink = (source) =>
  source.paper_id?.startsWith('arxiv:') ? `https://arxiv.org/abs/${source.paper_id.slice(6)}` : null
</script>

<template>
  <div ref="root" class="answer">
    <p v-if="message.busy && !message.text" class="status" role="status">{{ status }}</p>
    <div v-if="message.text" class="prose" @click="onClick" v-html="html"></div>

    <p v-if="message.error" class="notice error" role="alert">{{ message.error }}</p>
    <p v-if="message.stopped" class="notice">Stopped.</p>
    <p v-if="uncited" class="notice">This answer has no citations, so it cannot be checked.</p>
    <p v-if="message.invalid.length" class="notice">
      The answer cites passages that do not exist: {{ message.invalid.join(', ') }}
    </p>

    <section v-if="sources.length" class="sources" aria-label="Sources">
      <h2>Sources</h2>
      <article v-for="source in sources" :key="source.number" :data-card="source.number">
        <button type="button" class="source-title" :aria-expanded="open.has(source.number)"
                @click="toggle(source.number)">
          <span class="number">{{ source.number }}</span>
          <span>{{ source.title || 'Untitled' }}</span>
        </button>
        <div v-if="open.has(source.number)" class="passage">
          <p>{{ source.text }}</p>
          <footer>
            <a v-if="arxivLink(source)" :href="arxivLink(source)" target="_blank" rel="noopener">Open on arXiv</a>
            <code>{{ source.chunk_id }}</code>
          </footer>
        </div>
      </article>
    </section>
  </div>
</template>
