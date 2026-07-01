import { useState, useCallback, useRef } from 'react'

interface StreamingState {
  content: string
  isStreaming: boolean
  error: string | null
}

export function useStreamingNote() {
  const [state, setState] = useState<StreamingState>({
    content: '',
    isStreaming: false,
    error: null,
  })
  const contentRef = useRef('')

  const generate = useCallback(async (transcript: string) => {
    contentRef.current = ''
    setState({ content: '', isStreaming: true, error: null })

    try {
      const response = await fetch('/api/generate/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ transcript }),
      })

      if (!response.ok) {
        throw new Error(`Server error: ${response.status}`)
      }

      const reader = response.body?.getReader()
      if (!reader) throw new Error('No response body')

      const decoder = new TextDecoder()
      let buffer = ''

      const processChunk = async () => {
        while (true) {
          const { done, value } = await reader.read()
          if (done) break

          buffer += decoder.decode(value, { stream: true })

          const lines = buffer.split('\n\n')
          buffer = lines.pop() || ''

          for (const line of lines) {
            if (!line.startsWith('data: ')) continue
            const jsonStr = line.slice(6)

            try {
              const event = JSON.parse(jsonStr)
              if (event.done) {
                setState((prev) => ({ ...prev, isStreaming: false }))
                return
              }
              if (event.token) {
                contentRef.current += event.token
                setState((prev) => ({
                  ...prev,
                  content: contentRef.current,
                }))
              }
            } catch {
              // Skip malformed events
            }
          }
        }

        setState((prev) => ({ ...prev, isStreaming: false }))
      }

      await processChunk()
    } catch (err) {
      setState((prev) => ({
        ...prev,
        isStreaming: false,
        error: err instanceof Error ? err.message : 'Unknown error',
      }))
    }
  }, [])

  const reset = useCallback(() => {
    contentRef.current = ''
    setState({ content: '', isStreaming: false, error: null })
  }, [])

  return { ...state, generate, reset }
}
