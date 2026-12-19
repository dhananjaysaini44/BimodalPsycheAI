import { RecordingControls } from "./RecordingControls";
import { AudioVisualizer } from "./AudioVisualizer";
import { RecordingTimer } from "./RecordingTimer";

export function VoiceRecorder() {
  return (
    <div className="flex flex-col justify-between gap-4 rounded-2xl border border-neutral-200 bg-neutral-50 p-4">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold text-neutral-700">Voice Response</span>
        <RecordingTimer />
      </div>
      <AudioVisualizer />
      <RecordingControls />
    </div>
  );
}

export default VoiceRecorder;
