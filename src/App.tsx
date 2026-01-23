import { useEffect, useRef, useState } from 'react'
import { Client } from '@gradio/client'
import './App.css'

type VoiceMessage = {
  id: string
  role: 'user' | 'assistant'
  audioUrl?: string
  text: string
  isPlaying?: boolean
}

const SPACE_URL = 'https://deboker-personaplex-sk.hf.space'

const VOICES = [
  'NATF0', 'NATF1', 'NATF2', 'NATF3',
  'NATM0', 'NATM1', 'NATM2', 'NATM3',
]

const EXAMPLE_PERSONAS = [
  'You are a friendly assistant. Be concise and clear.',
  'You are a wise teacher who explains things simply.',
  'You are a technical expert who helps with programming.',
]

function App() {
  const [messages, setMessages] = useState<VoiceMessage[]>([])
  const [isRecording, setIsRecording] = useState(false)
  const [isProcessing, setIsProcessing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [persona, setPersona] = useState(EXAMPLE_PERSONAS[0])
  const [voice, setVoice] = useState('NATF2')

  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const audioChunksRef = useRef<Blob[]>([])
  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages])

  const startRecording = async () => {
    try {
      // Check browser support
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setError('Your browser does not support audio recording. Please use Chrome, Firefox, or Edge.')
        return
      }

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })

      // Try different MIME types for browser compatibility
      const mimeType = MediaRecorder.isTypeSupported('audio/webm')
        ? 'audio/webm'
        : MediaRecorder.isTypeSupported('audio/mp4')
        ? 'audio/mp4'
        : 'audio/wav'

      const mediaRecorder = new MediaRecorder(stream, { mimeType })

      audioChunksRef.current = []

      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data)
        }
      }

      mediaRecorder.onstop = async () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: mimeType })
        await processAudio(audioBlob)
        stream.getTracks().forEach(track => track.stop())
      }

      mediaRecorder.start()
      mediaRecorderRef.current = mediaRecorder
      setIsRecording(true)
      setError(null)
    } catch (err) {
      if (err instanceof Error) {
        if (err.name === 'NotAllowedError') {
          setError('Microphone access denied. Please allow microphone access and try again.')
        } else if (err.name === 'NotFoundError') {
          setError('No microphone found. Please connect a microphone and try again.')
        } else {
          setError(`Failed to access microphone: ${err.message}`)
        }
      } else {
        setError('Failed to access microphone.')
      }
      console.error(err)
    }
  }

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop()
      setIsRecording(false)
    }
  }

  const processAudio = async (audioBlob: Blob) => {
    setIsProcessing(true)
    setError(null)

    const userAudioUrl = URL.createObjectURL(audioBlob)
    const userMessageId = crypto.randomUUID()

    setMessages(prev => [...prev, {
      id: userMessageId,
      role: 'user',
      audioUrl: userAudioUrl,
      text: 'Recorded message',
    }])

    try {
      const client = await Client.connect(SPACE_URL)

      // Convert Blob to File for Gradio
      const audioFile = new File([audioBlob], 'recording.wav', { type: 'audio/wav' })

      // Use named endpoint
      const result = await client.predict('/generate_response', {
        audio_input: audioFile,
        persona: persona,
        voice: voice,
      })

      console.log('Result:', result)
      const [audioResult, textResult] = result.data as [any, string]

      let assistantAudioUrl: string | undefined
      if (audioResult && audioResult.url) {
        assistantAudioUrl = audioResult.url
      }

      const assistantMessageId = crypto.randomUUID()
      setMessages(prev => [...prev, {
        id: assistantMessageId,
        role: 'assistant',
        audioUrl: assistantAudioUrl,
        text: textResult || 'Response without text',
      }])

      // Auto-play assistant response
      if (assistantAudioUrl) {
        const audio = new Audio(assistantAudioUrl)
        audio.play().catch(console.error)
      }

    } catch (err) {
      setError(err instanceof Error ? err.message : 'Error processing audio.')
      console.error(err)
    } finally {
      setIsProcessing(false)
    }
  }

  const playAudio = (url: string, messageId: string) => {
    const audio = new Audio(url)

    setMessages(prev => prev.map(msg =>
      msg.id === messageId ? { ...msg, isPlaying: true } : msg
    ))

    audio.onended = () => {
      setMessages(prev => prev.map(msg =>
        msg.id === messageId ? { ...msg, isPlaying: false } : msg
      ))
    }

    audio.play().catch(console.error)
  }

  return (
    <div className="page">
      <div className="glow glow-a" />
      <div className="glow glow-b" />

      <header className="hero">
        <div>
          <p className="eyebrow">PersonaPlex · Voice AI</p>
          <h1>
            🎤 Voice AI Assistant <span>PersonaPlex 7B</span>
          </h1>
          <p className="lede">
            Talk to an AI assistant with customizable personality and voice. Powered by NVIDIA PersonaPlex.
          </p>
          <div className="chips">
            <span className="chip">Speech-to-Speech</span>
            <span className="chip">Real-time</span>
            <span className="chip chip-success">Multi-language</span>
          </div>
        </div>

        <div className="info-card">
          <div>
            <label className="muted">AI Personality</label>
            <select
              value={persona}
              onChange={(e) => setPersona(e.target.value)}
              className="persona-select"
            >
              {EXAMPLE_PERSONAS.map((p, i) => (
                <option key={i} value={p}>{p.slice(0, 50)}...</option>
              ))}
            </select>
          </div>
          <div>
            <label className="muted">Voice</label>
            <select
              value={voice}
              onChange={(e) => setVoice(e.target.value)}
              className="voice-select"
            >
              {VOICES.map(v => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </div>
        </div>
      </header>

      <main className="layout">
        <section className="chat-panel">
          <div className="chat-header">
            <div>
              <p className="muted">PersonaPlex</p>
              <strong>Voice Conversation</strong>
            </div>
          </div>

          <div className="message-list" ref={scrollRef}>
            {messages.length === 0 && (
              <div className="empty-state">
                <p>👆 Click the microphone button and start speaking</p>
              </div>
            )}

            {messages.map((message) => (
              <div key={message.id} className={`message ${message.role}`}>
                <div className="avatar">{message.role === 'assistant' ? '🤖' : '👤'}</div>
                <div className="bubble">
                  {message.audioUrl && (
                    <button
                      className="audio-play-btn"
                      onClick={() => playAudio(message.audioUrl!, message.id)}
                      disabled={message.isPlaying}
                    >
                      {message.isPlaying ? '🔊' : '▶️'} Play
                    </button>
                  )}
                  <p>{message.text}</p>
                </div>
              </div>
            ))}

            {isProcessing && (
              <div className="message assistant placeholder">
                <div className="avatar">🤖</div>
                <div className="bubble">Processing your message...</div>
              </div>
            )}
          </div>

          {error && <div className="error">{error}</div>}

          <div className="voice-controls">
            <button
              className={`mic-button ${isRecording ? 'recording' : ''}`}
              onClick={isRecording ? stopRecording : startRecording}
              disabled={isProcessing}
            >
              {isRecording ? (
                <>⏹ Stop Recording</>
              ) : (
                <>🎤 Record Message</>
              )}
            </button>
            {isRecording && <span className="recording-indicator">● Recording...</span>}
          </div>
        </section>

        <aside className="side-panel">
          <div className="side-card">
            <p className="muted">How to use</p>
            <ol className="instructions">
              <li>Click the microphone button</li>
              <li>Speak your question or request</li>
              <li>Stop recording</li>
              <li>AI responds with voice and text</li>
            </ol>
          </div>

          <div className="side-card compact">
            <p className="muted">Tip</p>
            <p>
              Speak clearly and concisely. PersonaPlex supports natural conversation including interruptions.
            </p>
          </div>
        </aside>
      </main>
    </div>
  )
}

export default App
