import { QuestionDisplay } from "./QuestionDisplay";
import { TextResponseInput } from "./TextResponseInput";
import { VoiceRecorder } from "./VoiceRecorder";

export function ConversationPanel() {
  return (
    <section className="flex flex-col gap-5 rounded-3xl bg-white/90 p-6 shadow-sm backdrop-blur-md">
      <QuestionDisplay />
      <div className="grid gap-5 lg:grid-cols-2">
        <TextResponseInput />
        <VoiceRecorder />
      </div>
    </section>
  );
}

export default ConversationPanel;
