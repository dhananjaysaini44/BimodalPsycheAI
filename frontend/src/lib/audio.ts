export const AUDIO_SAMPLE_RATE = 16_000;
export const MAX_AUDIO_BYTES = 100 * 1024 * 1024;

export function encodePcm16Wav(
  input: Float32Array,
  inputSampleRate: number,
): Blob {
  if (!input.length || inputSampleRate <= 0) {
    throw new Error("No microphone audio was recorded.");
  }

  const outputLength = Math.floor(
    (input.length * AUDIO_SAMPLE_RATE) / inputSampleRate,
  );
  const dataSize = outputLength * 2;
  if (dataSize > MAX_AUDIO_BYTES) {
    throw new Error("Recording exceeds the 100 MiB upload limit.");
  }

  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);
  const writeText = (offset: number, value: string) => {
    for (let index = 0; index < value.length; index += 1) {
      view.setUint8(offset + index, value.charCodeAt(index));
    }
  };

  writeText(0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeText(8, "WAVE");
  writeText(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, AUDIO_SAMPLE_RATE, true);
  view.setUint32(28, AUDIO_SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeText(36, "data");
  view.setUint32(40, dataSize, true);

  for (let index = 0; index < outputLength; index += 1) {
    const sourcePosition = (index * inputSampleRate) / AUDIO_SAMPLE_RATE;
    const leftIndex = Math.floor(sourcePosition);
    const rightIndex = Math.min(leftIndex + 1, input.length - 1);
    const fraction = sourcePosition - leftIndex;
    const sample =
      input[leftIndex] * (1 - fraction) + input[rightIndex] * fraction;
    const clamped = Math.max(-1, Math.min(1, sample));
    const pcm = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    view.setInt16(44 + index * 2, pcm, true);
  }

  return new Blob([buffer], { type: "audio/wav" });
}

