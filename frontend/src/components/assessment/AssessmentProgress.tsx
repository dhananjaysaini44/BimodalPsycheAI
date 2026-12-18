export function AssessmentProgress() {
  return (
    <section className="rounded-3xl bg-white/90 p-5 shadow-sm backdrop-blur-md">
      <div className="mb-2.5 flex items-center justify-between text-xs">
        <span className="font-semibold text-neutral-800">Screening Progress</span>
        <span className="font-medium text-neutral-500">Step 1 of 5</span>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-full bg-[#2F2F2F]/15">
        <div className="h-full w-1/5 rounded-full bg-[#4F735C]" />
      </div>
    </section>
  );
}

export default AssessmentProgress;
