export function ResponsePreview() {
  return (
    <section className="rounded-3xl bg-white/90 p-5 shadow-sm backdrop-blur-md">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-neutral-900">Response Preview</h3>
        <span className="text-xs text-neutral-500">Draft saved locally</span>
      </div>
      <p className="mt-1.5 text-xs text-neutral-500">
        Your written and voice inputs will appear here for review before submission.
      </p>
    </section>
  );
}

export default ResponsePreview;
