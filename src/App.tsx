import type { FormEvent } from 'react'
import { useEffect, useRef, useState } from 'react'
import './App.css'

type ChatRole = 'user' | 'assistant'

type ChatMessage = {
  id: string
  role: ChatRole
  content: string
}

const HF_MODEL = 'meta-llama/Llama-3.3-70B-Instruct'
const HF_API = import.meta.env.PROD
  ? 'https://ai-chat-nvidia-powered.onrender.com/api/chat'
  : 'http://localhost:3001/api/chat'

const systemPrompt =
  'You are PersonaPlex, a concise assistant. Answer in Slovak by default, keep replies clear and direct, and avoid over-apologizing. Format your responses with proper paragraphs using double line breaks for better readability.'

const starterMessage: ChatMessage = {
  id: 'intro',
  role: 'assistant',
  content:
    'Ahoj, som PersonaPlex 7B. Spýtaj sa ma na čokoľvek a ja ti odpoviem stručne a priamo.',
}

const quickPrompts = [
  'Zhrň mi tento projekt v bodoch, na čo slúži a ako sa používa.',
  'Vytvor krátky onboarding text pre nového používateľa tohto chatbota.',
  'Napíš tri tipy, ako získať presnejšie odpovede od modelu.',
  'Vyrob príklad promptu pre brainstorming marketingových nápadov.',
]

function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([starterMessage])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    const el = scrollRef.current
    if (el) {
      el.scrollTop = el.scrollHeight
    }
  }, [messages])

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    if (!input.trim() || isLoading) return

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: input.trim(),
    }

    const history = [...messages, userMessage]
    setMessages(history)
    setInput('')
    await streamResponse(history)
  }

  const streamResponse = async (history: ChatMessage[]) => {
    setIsLoading(true)
    setError(null)

    const controller = new AbortController()
    abortRef.current = controller

    const assistantId = crypto.randomUUID()
    setMessages((prev) => [...prev, { id: assistantId, role: 'assistant', content: '' }])

    try {
      const response = await fetch(HF_API, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model: HF_MODEL,
          stream: true,
          temperature: 0.6,
          max_tokens: 500,
          messages: [
            { role: 'system', content: systemPrompt },
            ...history.map(({ role, content }) => ({ role, content })),
          ],
        }),
        signal: controller.signal,
      })

      if (!response.ok) {
        const detail = await response.text()
        throw new Error(detail || 'Model vrátil chybu.')
      }

      const reader = response.body?.getReader()
      if (!reader) {
        throw new Error('Stream nie je k dispozícii.')
      }

      const decoder = new TextDecoder()
      let buffer = ''

      while (true) {
        const { value, done } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() ?? ''

        for (const raw of lines) {
          const line = raw.trim()
          if (!line.startsWith('data:')) continue

          const payload = line.replace(/^data:\s*/, '')
          if (payload === '[DONE]') {
            await reader.cancel()
            return
          }

          try {
            const parsed = JSON.parse(payload)
            const delta =
              parsed.choices?.[0]?.delta?.content ??
              parsed.choices?.[0]?.message?.content ??
              ''

            if (delta) {
              setMessages((prev) =>
                prev.map((msg) =>
                  msg.id === assistantId ? { ...msg, content: msg.content + delta } : msg,
                ),
              )
            }
          } catch {
            // ignore non-JSON control lines
          }
        }
      }
    } catch (err) {
      setMessages((prev) =>
        prev.filter(
          (msg) => !(msg.id === assistantId && msg.role === 'assistant' && msg.content === ''),
        ),
      )
      setError(err instanceof Error ? err.message : 'Neznáma chyba pri volaní modelu.')
    } finally {
      setIsLoading(false)
      abortRef.current = null
    }
  }

  const handleStop = () => {
    abortRef.current?.abort()
    abortRef.current = null
    setIsLoading(false)
  }

  const handleQuickPrompt = (text: string) => {
    setInput(text)
  }

  return (
    <div className="page">
      <div className="glow glow-a" />
      <div className="glow glow-b" />
      <header className="hero">
        <div>
          <p className="eyebrow">PersonaPlex · Hugging Face</p>
          <h1>
            Moderný AI chat nad modelom <span>nvidia/personaplex-7b-v1</span>.
          </h1>
          <p className="lede">
            Streamované odpovede, okamžitá spätná väzba a čisté UI pripravené na deploy.
          </p>
          <div className="chips">
            <span className="chip">Model: {HF_MODEL}</span>
            <span className="chip">Streaming</span>
            <span className="chip">TypeScript + Vite</span>
            <span className="chip chip-success">Backend pripravený</span>
          </div>
        </div>
        <div className="info-card">
          <div>
            <p className="muted">System prompt</p>
            <p className="mono">{systemPrompt}</p>
          </div>
          <div className="cta-row">
            <span className="badge">Real-time</span>
            <span className="badge ghost">Bez backendu</span>
          </div>
        </div>
      </header>

      <main className="layout">
        <section className="chat-panel">
          <div className="chat-header">
            <div>
              <p className="muted">PersonaPlex</p>
              <strong>Konverzácia</strong>
            </div>
            <div className="actions">
              <button className="ghost" type="button" onClick={handleStop} disabled={!isLoading}>
                Stop
              </button>
            </div>
          </div>

          <div className="message-list" ref={scrollRef}>
            {messages.map((message) => (
              <div key={message.id} className={`message ${message.role}`}>
                <div className="avatar">{message.role === 'assistant' ? '🤖' : '👤'}</div>
                <div className="bubble">
                  <p>{message.content}</p>
                </div>
              </div>
            ))}
            {isLoading && (
              <div className="message assistant placeholder">
                <div className="avatar">🤖</div>
                <div className="bubble">Model odpovedá…</div>
              </div>
            )}
          </div>

          {error && <div className="error">{error}</div>}

          <form className="input-row" onSubmit={handleSubmit}>
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Zadaj otázku alebo požiadavku…"
              rows={3}
              disabled={isLoading}
            />
            <div className="input-actions">
              <button type="submit" disabled={!input.trim() || isLoading}>
                Poslať
              </button>
            </div>
          </form>
        </section>

        <aside className="side-panel">
          <div className="side-card">
            <p className="muted">Rýchle prompty</p>
            <div className="prompt-grid">
              {quickPrompts.map((prompt) => (
                <button
                  type="button"
                  key={prompt}
                  className="prompt"
                  onClick={() => handleQuickPrompt(prompt)}
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
          <div className="side-card compact">
            <p className="muted">Tip</p>
            <p>
              Sleduj dĺžku promptu a jasnosť inštrukcií. Model PersonaPlex reaguje najlepšie na
              konkrétne zadania.
            </p>
          </div>
        </aside>
      </main>
    </div>
  )
}

export default App
