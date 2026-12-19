export function QuestionDisplay() {
  return (
    <div className="rounded-2xl bg-[#2F2F2F] p-6 text-[#F2EDE7]">
      <span className="text-[11px] font-medium uppercase tracking-wider text-[#8FA896]">
        Prompt 01
      </span>
      <h2 className="mt-2 font-serif italic text-2xl leading-snug text-[#F2EDE7] sm:text-3xl">
        Over the past two weeks, how have you been feeling overall, and what has
        been on your mind most?
      </h2>
      <p className="mt-2 text-xs text-[#F2EDE7]/65">
        You may respond using text, voice, or both.
      </p>
    </div>
  );
}

export default QuestionDisplay;
