import { useState } from 'react'
import { useStreamingNote } from './hooks/useStreamingNote'

const EXAMPLE_TRANSCRIPT = `Patient is a 45-year-old male presenting with a three-day history of worsening headache, predominantly frontal. He describes it as a dull, constant pressure. No visual changes, no nausea or vomiting. He has been stressed at work and sleeping poorly. No history of migraines. Blood pressure today is 128 over 82. Neurological exam is normal. I think this is a tension-type headache. Plan is to start paracetamol one gram four times a day, advise on sleep hygiene, and review in two weeks if not improving.`

function App() {
  const [transcript, setTranscript] = useState(EXAMPLE_TRANSCRIPT)
  const { content, isStreaming, error, generate, reset } = useStreamingNote()

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (transcript.trim().length < 10) return
    generate(transcript)
  }

  return (
    <div className="min-h-screen bg-gray-50 p-8">
      <div className="max-w-4xl mx-auto">
        <h1 className="text-3xl font-bold text-gray-900 mb-2">
          Clinical Voice AI
        </h1>
        <p className="text-gray-500 mb-8">
          AI-powered clinical documentation — paste a consultation transcript
          and watch a SOAP note generate in real-time.
        </p>

        <form onSubmit={handleSubmit} className="mb-8">
          <label
            htmlFor="transcript"
            className="block text-sm font-medium text-gray-700 mb-2"
          >
            Consultation Transcript
          </label>
          <textarea
            id="transcript"
            value={transcript}
            onChange={(e) => setTranscript(e.target.value)}
            className="w-full border border-gray-300 rounded-lg px-4 py-3 text-sm h-40 resize-none mb-4"
            placeholder="Patient presents with..."
            disabled={isStreaming}
          />
          <div className="flex gap-3">
            <button
              type="submit"
              disabled={isStreaming || transcript.trim().length < 10}
              className="bg-blue-600 text-white px-5 py-2 rounded-lg hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed font-medium"
            >
              {isStreaming ? 'Generating...' : 'Generate SOAP Note'}
            </button>
            {content && !isStreaming && (
              <button
                type="button"
                onClick={reset}
                className="bg-gray-200 text-gray-700 px-5 py-2 rounded-lg hover:bg-gray-300 font-medium"
              >
                Clear
              </button>
            )}
          </div>
        </form>

        {error && (
          <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg mb-4">
            {error}
          </div>
        )}

        {(content || isStreaming) && (
          <div className="bg-white border border-gray-200 rounded-lg p-6 shadow-sm">
            <div className="flex justify-between items-center mb-4">
              <h2 className="text-lg font-semibold text-gray-800">
                Generated SOAP Note
              </h2>
              {isStreaming && (
                <span className="flex items-center gap-2 text-sm text-blue-600">
                  <span className="w-2 h-2 bg-blue-600 rounded-full animate-pulse" />
                  Streaming...
                </span>
              )}
            </div>
            <pre className="whitespace-pre-wrap text-sm text-gray-700 font-mono leading-relaxed">
              {content}
              {isStreaming && (
                <span className="inline-block w-2 h-4 bg-blue-600 animate-pulse ml-0.5" />
              )}
            </pre>
          </div>
        )}
      </div>
    </div>
  )
}

export default App
