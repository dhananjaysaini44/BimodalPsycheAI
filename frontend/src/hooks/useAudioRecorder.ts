import { useCallback, useEffect, useRef, useState } from "react";
import { encodePcm16Wav, MAX_AUDIO_BYTES } from "@/lib/audio";

interface AudioRecorderState {
  isRecording: boolean;
  elapsedSeconds: number;
  recording: Blob | null;
  error: string | null;
  start: () => Promise<void>;
  stop: () => Promise<Blob>;
  reset: () => void;
}

export function useAudioRecorder(): AudioRecorderState {
  const [isRecording, setRecording] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [recording, setRecordingBlob] = useState<Blob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const contextRef = useRef<AudioContext | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const silentGainRef = useRef<GainNode | null>(null);
  const chunksRef = useRef<Float32Array[]>([]);
  const frameCountRef = useRef(0);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const startTimeRef = useRef(0);
  const limitReachedRef = useRef(false);

  const releaseCapture = useCallback(async () => {
    processorRef.current?.disconnect();
    sourceRef.current?.disconnect();
    silentGainRef.current?.disconnect();
    streamRef.current?.getTracks().forEach((track) => track.stop());
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = null;
    if (contextRef.current && contextRef.current.state !== "closed") {
      await contextRef.current.close();
    }
    processorRef.current = null;
    sourceRef.current = null;
    silentGainRef.current = null;
    streamRef.current = null;
    contextRef.current = null;
    setRecording(false);
  }, []);

  const start = useCallback(async () => {
    if (isRecording) return;
    setError(null);
    setRecordingBlob(null);
    chunksRef.current = [];
    frameCountRef.current = 0;
    limitReachedRef.current = false;
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Microphone recording is not supported in this browser.");
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
      streamRef.current = stream;
      const context = new AudioContext();
      contextRef.current = context;
      await context.resume();
      const source = context.createMediaStreamSource(stream);
      sourceRef.current = source;
      const processor = context.createScriptProcessor(4096, 1, 1);
      processorRef.current = processor;
      const silentGain = context.createGain();
      silentGainRef.current = silentGain;
      silentGain.gain.value = 0;

      processor.onaudioprocess = (event) => {
        const samples = event.inputBuffer.getChannelData(0);
        const nextFrames = frameCountRef.current + samples.length;
        const projectedBytes =
          (nextFrames * 16_000 * 2) / context.sampleRate;
        if (projectedBytes + 44 > MAX_AUDIO_BYTES) {
          limitReachedRef.current = true;
          setError("Recording reached the 100 MiB upload limit.");
          void releaseCapture();
          return;
        }
        chunksRef.current.push(samples.slice());
        frameCountRef.current = nextFrames;
      };

      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(context.destination);
      startTimeRef.current = Date.now();
      setElapsedSeconds(0);
      setRecording(true);
      timerRef.current = setInterval(
        () => setElapsedSeconds(Math.floor((Date.now() - startTimeRef.current) / 1000)),
        500,
      );
    } catch (caught) {
      await releaseCapture();
      const message =
        caught instanceof Error ? caught.message : "Could not start microphone recording.";
      setError(message);
      throw new Error(message);
    }
  }, [isRecording, releaseCapture]);

  const stop = useCallback(async () => {
    const context = contextRef.current;
    await releaseCapture();
    if (limitReachedRef.current) {
      throw new Error("Recording reached the 100 MiB upload limit.");
    }
    if (!context || !frameCountRef.current) {
      throw new Error("Start recording and speak before uploading audio.");
    }
    const samples = new Float32Array(frameCountRef.current);
    let offset = 0;
    for (const chunk of chunksRef.current) {
      samples.set(chunk, offset);
      offset += chunk.length;
    }
    const wav = encodePcm16Wav(samples, context.sampleRate);
    setRecordingBlob(wav);
    return wav;
  }, [releaseCapture]);

  const reset = useCallback(() => {
    if (contextRef.current) void releaseCapture();
    chunksRef.current = [];
    frameCountRef.current = 0;
    limitReachedRef.current = false;
    setRecordingBlob(null);
    setElapsedSeconds(0);
    setError(null);
  }, [releaseCapture]);

  useEffect(
    () => () => {
      if (timerRef.current) clearInterval(timerRef.current);
      streamRef.current?.getTracks().forEach((track) => track.stop());
      if (contextRef.current && contextRef.current.state !== "closed") {
        void contextRef.current.close();
      }
    },
    [],
  );

  return { isRecording, elapsedSeconds, recording, error, start, stop, reset };
}

