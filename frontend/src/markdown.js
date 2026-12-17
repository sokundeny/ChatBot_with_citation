import DOMPurify from 'dompurify'
import { Marked } from 'marked'
import markedKatex from 'marked-katex-extension'

// [1] or [1, 2] becomes buttons that open the source
const citation = {
  name: 'citation',
  level: 'inline',
  start: (text) => text.match(/\[\d/)?.index,
  tokenizer(text) {
    const match = /^\[(\d+(?:\s*,\s*\d+)*)\](?!\()/.exec(text)
    if (match) return { type: 'citation', raw: match[0], numbers: match[1].split(',').map(Number) }
  },
  renderer: ({ numbers }) =>
    numbers
      .map((n) => `<button type="button" class="cite" data-source="${n}" aria-label="Source ${n}">${n}</button>`)
      .join(''),
}

const marked = new Marked({ breaks: true })
marked.use(markedKatex({ throwOnError: false, nonStandard: true, output: 'html' }))
marked.use({ extensions: [citation] })

/** Turn the LLM's Markdown into HTML that is safe to show. */
export const renderAnswer = (text) => DOMPurify.sanitize(marked.parse(text), { FORBID_TAGS: ['img', 'form', 'input', 'style'] })
